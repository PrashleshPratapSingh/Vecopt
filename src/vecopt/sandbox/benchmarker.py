"""High-level sandbox orchestrator with persistent warm worker & timeout recovery."""

from __future__ import annotations

import atexit
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
from typing import Any, Self

from vecopt.sandbox.ast_guard import check_candidate_ast
from vecopt.schemas import ReferenceBundle, SandboxResult, TaskSpec


def _read_exact(stream: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Sandbox worker closed stdout unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class SandboxSession:
    """Manages a warm isolated worker subprocess with hard kill-and-respawn timeouts."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

    def _start(self) -> subprocess.Popen[bytes]:
        env = os.environ.copy()
        # Keep worker execution single-threaded so Polars/BLAS pools don't thrash against PyTorch/host load.
        for var in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env.setdefault(var, "1")
        proc = subprocess.Popen(
            [sys.executable, "-m", "vecopt.sandbox.worker", "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        self._proc = proc
        return proc

    def close(self, *, force: bool = False) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if not force and proc.poll() is None:
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            if sys.platform == "win32":
                # Terminate full process tree on Windows so venv shims don't orphan looping workers.
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    check=False,
                )
            else:
                proc.kill()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def request(self, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        """Send one payload to the worker; kill and raise TimeoutError on expiration."""
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                proc = self._start()
                # Ensure cold import is excluded from short candidate execution budgets.
                self._exchange(proc, {"mode": "ping"}, timeout_s=max(timeout_s, 60.0))
            return self._exchange(proc, payload, timeout_s=timeout_s)

    def _exchange(
        self,
        proc: subprocess.Popen[bytes],
        payload: dict[str, Any],
        *,
        timeout_s: float,
    ) -> dict[str, Any]:
        assert proc.stdin is not None and proc.stdout is not None
        req_bytes = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        proc.stdin.write(struct.pack("!I", len(req_bytes)))
        proc.stdin.write(req_bytes)
        proc.stdin.flush()

        result_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

        def _reader() -> None:
            try:
                hdr = _read_exact(proc.stdout, 4)
                size = struct.unpack("!I", hdr)[0]
                body = _read_exact(proc.stdout, size)
                result_q.put(("ok", pickle.loads(body)))
            except Exception as exc:  # noqa: BLE001 - propagate IPC read error to worker boundary
                result_q.put(("err", exc))

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        try:
            kind, value = result_q.get(timeout=timeout_s)
        except queue.Empty as exc:
            self.close(force=True)
            raise subprocess.TimeoutExpired(proc.args, timeout_s) from exc

        if kind == "err":
            self.close(force=True)
            raise RuntimeError(f"Sandbox worker failed: {value}")
        return value


_DEFAULT_SESSION = SandboxSession()
atexit.register(_DEFAULT_SESSION.close)


def compute_reference_bundle(
    task: TaskSpec,
    fast_cases: list[dict[str, Any]],
    scale_case: dict[str, Any],
    *,
    case_names: list[str] | None = None,
    warmup_runs: int = 1,
    timed_runs: int = 5,
    timeout_s: float = 30.0,
    session: SandboxSession | None = None,
) -> ReferenceBundle:
    """Compute reference outputs and baseline timing in an isolated subprocess."""
    sb = session or _DEFAULT_SESSION
    payload = {
        "mode": "reference",
        "task": task.to_dict(),
        "fast_cases": fast_cases,
        "scale_case": scale_case,
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
    }
    resp = sb.request(payload, timeout_s=timeout_s)
    return ReferenceBundle(
        task_id=task.task_id,
        fast_outputs=resp["fast_outputs"],
        scale_output=resp["scale_output"],
        baseline_ms=resp["baseline_ms"],
        baseline_peak_mb=resp["baseline_peak_mb"],
        case_names=case_names or [f"case_{i}" for i in range(len(fast_cases))],
    )


def evaluate_candidate(
    task: TaskSpec,
    candidate_code: str,
    ref_bundle: ReferenceBundle,
    fast_cases: list[dict[str, Any]],
    scale_case: dict[str, Any],
    *,
    warmup_runs: int = 1,
    timed_runs: int = 5,
    timeout_s: float = 10.0,
    session: SandboxSession | None = None,
) -> SandboxResult:
    """Run AST guard + two-stage equivalence & timing checks against cached reference."""
    ast_check = check_candidate_ast(candidate_code, task.entrypoint)
    total_cases = len(fast_cases) + 1

    if not ast_check.syntax_valid:
        return SandboxResult(
            ast_valid=False,
            syntax_valid=False,
            passed_cases=0,
            total_cases=total_cases,
            all_passed=False,
            baseline_ms=ref_bundle.baseline_ms,
            baseline_peak_mb=ref_bundle.baseline_peak_mb,
            error_type="SyntaxError",
            error_detail="; ".join(ast_check.violations),
        )

    if not ast_check.ast_valid:
        return SandboxResult(
            ast_valid=False,
            syntax_valid=True,
            passed_cases=0,
            total_cases=total_cases,
            all_passed=False,
            baseline_ms=ref_bundle.baseline_ms,
            baseline_peak_mb=ref_bundle.baseline_peak_mb,
            error_type="ASTViolation",
            error_detail="; ".join(ast_check.violations),
        )

    sb = session or _DEFAULT_SESSION
    payload = {
        "mode": "candidate",
        "task": task.to_dict(),
        "candidate_code": candidate_code,
        "fast_cases": fast_cases,
        "case_names": ref_bundle.case_names,
        "ref_fast_outputs": ref_bundle.fast_outputs,
        "scale_case": scale_case,
        "ref_scale_output": ref_bundle.scale_output,
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
    }

    try:
        resp = sb.request(payload, timeout_s=timeout_s)
    except subprocess.TimeoutExpired:
        return SandboxResult(
            ast_valid=True,
            syntax_valid=True,
            passed_cases=0,
            total_cases=total_cases,
            all_passed=False,
            baseline_ms=ref_bundle.baseline_ms,
            baseline_peak_mb=ref_bundle.baseline_peak_mb,
            error_type="Timeout",
            error_detail=f"Candidate execution exceeded {timeout_s:.1f}s timeout",
        )
    except Exception as exc:  # noqa: BLE001 - isolate worker failure into SandboxCrash result
        return SandboxResult(
            ast_valid=True,
            syntax_valid=True,
            passed_cases=0,
            total_cases=total_cases,
            all_passed=False,
            baseline_ms=ref_bundle.baseline_ms,
            baseline_peak_mb=ref_bundle.baseline_peak_mb,
            error_type="SandboxCrash",
            error_detail=str(exc),
        )

    if not resp["ok"]:
        return SandboxResult(
            ast_valid=True,
            syntax_valid=True,
            passed_cases=resp["passed_cases"],
            total_cases=total_cases,
            all_passed=False,
            baseline_ms=ref_bundle.baseline_ms,
            baseline_peak_mb=ref_bundle.baseline_peak_mb,
            error_type=resp["error_type"],
            error_detail=resp["error_detail"],
        )

    candidate_ms = float(resp["candidate_ms"])
    speedup = ref_bundle.baseline_ms / max(candidate_ms, 1e-4)
    return SandboxResult(
        ast_valid=True,
        syntax_valid=True,
        passed_cases=total_cases,
        total_cases=total_cases,
        all_passed=True,
        baseline_ms=ref_bundle.baseline_ms,
        candidate_ms=candidate_ms,
        speedup=speedup,
        baseline_peak_mb=ref_bundle.baseline_peak_mb,
        candidate_peak_mb=float(resp["candidate_peak_mb"]),
    )
