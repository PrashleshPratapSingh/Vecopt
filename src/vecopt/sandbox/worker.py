"""Subprocess worker executing untrusted candidate and reference code in isolation."""

from __future__ import annotations

import builtins
import contextlib
import copy
import io
import pickle
import statistics
import struct
import sys
import time
import traceback
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vecopt.sandbox.ast_guard import ALLOWED_IMPORT_ROOTS
from vecopt.sandbox.equivalence import check_outputs_equivalent

_SAFE_BUILTIN_NAMES: tuple[str, ...] = (
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "Exception",
    "IndexError",
    "KeyError",
    "LookupError",
    "RuntimeError",
    "StopIteration",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
)


def _safe_import(
    name: str,
    globals_: dict[str, Any] | None = None,
    locals_: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    """Restrict runtime dynamic imports strictly to ALLOWED_IMPORT_ROOTS."""
    if level != 0:
        raise ImportError("Relative imports are disallowed in sandbox")
    root = name.split(".", 1)[0]
    if root not in ALLOWED_IMPORT_ROOTS:
        raise ImportError(f"Disallowed import in sandbox: {name}")
    return builtins.__import__(name, globals_, locals_, fromlist, level)


def _build_restricted_env() -> dict[str, Any]:
    """Construct an isolated globals dict with stripped dangerous builtins."""
    safe_builtins = {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = _safe_import
    safe_builtins["True"] = True
    safe_builtins["False"] = False
    safe_builtins["None"] = None
    return {"__builtins__": safe_builtins, "__name__": "__vecopt_sandbox__"}


def _clone_value(value: Any) -> Any:
    """Deep-copy DataFrames, Series, NumPy arrays, or Python objects cleanly."""
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return value.copy(deep=True)
    if isinstance(value, np.ndarray):
        return value.copy()
    return copy.deepcopy(value)


def _clone_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {key: _clone_value(val) for key, val in kwargs.items()}


def _compile_entrypoint(code: str, entrypoint: str) -> Any:
    env = _build_restricted_env()
    compiled = compile(code, "<vecopt_candidate>", "exec")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compiled, env)  # noqa: S102 - executed inside restricted process & AST guard
    fn = env.get(entrypoint)
    if not callable(fn):
        raise TypeError(f"Entrypoint '{entrypoint}' is missing or not callable")
    return fn


def _call_silently(fn: Any, kwargs: dict[str, Any]) -> Any:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(**kwargs)


def _measure_scale_run(
    fn: Any,
    scale_case: dict[str, Any],
    *,
    warmup_runs: int,
    timed_runs: int,
) -> tuple[Any, float, float]:
    """Measure pure runtime (no tracemalloc distortion) plus separate memory trace pass."""
    for _ in range(warmup_runs):
        _ = _call_silently(fn, _clone_kwargs(scale_case))

    durations_ms: list[float] = []
    last_output: Any = None
    for _ in range(timed_runs):
        cloned = _clone_kwargs(scale_case)
        t0 = time.perf_counter_ns()
        last_output = _call_silently(fn, cloned)
        t1 = time.perf_counter_ns()
        durations_ms.append((t1 - t0) / 1_000_000.0)

    median_ms = float(statistics.median(durations_ms))

    # Measure Python allocation peak separately so tracemalloc hooks never skew timings.
    tracemalloc.start()
    try:
        _ = _call_silently(fn, _clone_kwargs(scale_case))
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    peak_mb = float(peak_bytes) / (1024.0 * 1024.0)
    return last_output, median_ms, peak_mb


def _handle_reference(payload: dict[str, Any]) -> dict[str, Any]:
    task = payload["task"]
    fast_cases = payload["fast_cases"]
    scale_case = payload["scale_case"]
    fn = _compile_entrypoint(task["slow_code"], task["entrypoint"])

    fast_outputs = [_call_silently(fn, _clone_kwargs(case)) for case in fast_cases]
    scale_output, baseline_ms, baseline_peak_mb = _measure_scale_run(
        fn,
        scale_case,
        warmup_runs=payload["warmup_runs"],
        timed_runs=payload["timed_runs"],
    )
    return {
        "ok": True,
        "fast_outputs": fast_outputs,
        "scale_output": scale_output,
        "baseline_ms": baseline_ms,
        "baseline_peak_mb": baseline_peak_mb,
    }


def _handle_candidate(payload: dict[str, Any]) -> dict[str, Any]:
    task = payload["task"]
    fast_cases = payload["fast_cases"]
    case_names = payload["case_names"]
    ref_fast_outputs = payload["ref_fast_outputs"]
    scale_case = payload["scale_case"]
    ref_scale_output = payload["ref_scale_output"]

    try:
        fn = _compile_entrypoint(payload["candidate_code"], task["entrypoint"])
    except Exception as exc:  # noqa: BLE001 - capture any compile-time candidate error
        return {
            "ok": False,
            "passed_cases": 0,
            "total_cases": len(fast_cases),
            "error_type": type(exc).__name__,
            "error_detail": f"{exc}",
        }

    passed = 0
    first_error_type: str | None = None
    first_error_detail: str | None = None

    for idx, (case, expected_out) in enumerate(zip(fast_cases, ref_fast_outputs, strict=True)):
        case_label = case_names[idx] if idx < len(case_names) else f"case_{idx}"
        try:
            actual_out = _call_silently(fn, _clone_kwargs(case))
            eq = check_outputs_equivalent(
                expected_out,
                actual_out,
                io_contract=task["io_contract"],
                ordered=task["ordered"],
                check_index=task["check_index"],
                strict_dtype=task["strict_dtype"],
                rtol=task["float_rtol"],
                atol=task["float_atol"],
            )
            if eq.equivalent:
                passed += 1
            elif first_error_type is None:
                first_error_type = "AssertionMismatch"
                first_error_detail = f"[{case_label}] {eq.reason}"
        except Exception as exc:  # noqa: BLE001 - record any runtime candidate failure
            if first_error_type is None:
                first_error_type = type(exc).__name__
                tb_lines = traceback.format_exc().strip().splitlines()
                tail = tb_lines[-1] if tb_lines else str(exc)
                first_error_detail = f"[{case_label}] {tail}"

    if passed < len(fast_cases):
        return {
            "ok": False,
            "passed_cases": passed,
            "total_cases": len(fast_cases),
            "error_type": first_error_type,
            "error_detail": first_error_detail,
        }

    try:
        scale_out, candidate_ms, candidate_peak_mb = _measure_scale_run(
            fn,
            scale_case,
            warmup_runs=payload["warmup_runs"],
            timed_runs=payload["timed_runs"],
        )
        eq_scale = check_outputs_equivalent(
            ref_scale_output,
            scale_out,
            io_contract=task["io_contract"],
            ordered=task["ordered"],
            check_index=task["check_index"],
            strict_dtype=task["strict_dtype"],
            rtol=task["float_rtol"],
            atol=task["float_atol"],
        )
        if not eq_scale.equivalent:
            return {
                "ok": False,
                "passed_cases": passed,
                "total_cases": len(fast_cases) + 1,
                "error_type": "ScaleAssertionMismatch",
                "error_detail": f"[scale] {eq_scale.reason}",
            }
    except Exception as exc:  # noqa: BLE001 - capture scale-run candidate failure
        return {
            "ok": False,
            "passed_cases": passed,
            "total_cases": len(fast_cases) + 1,
            "error_type": type(exc).__name__,
            "error_detail": f"[scale] {exc}",
        }

    return {
        "ok": True,
        "passed_cases": len(fast_cases) + 1,
        "total_cases": len(fast_cases) + 1,
        "candidate_ms": candidate_ms,
        "candidate_peak_mb": candidate_peak_mb,
    }


def _dispatch(payload: dict[str, Any]) -> dict[str, Any]:
    mode = payload["mode"]
    if mode == "reference":
        return _handle_reference(payload)
    if mode == "candidate":
        return _handle_candidate(payload)
    if mode == "ping":
        return {"ok": True}
    raise ValueError(f"Unknown worker mode: {mode}")


def _read_exact(stream: io.BufferedReader, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Worker pipe closed")
        buf.extend(chunk)
    return bytes(buf)


def _serve_loop() -> int:
    """Serve length-prefixed pickled evaluation requests over binary stdin/stdout."""
    in_stream = sys.stdin.buffer
    out_stream = sys.stdout.buffer
    while True:
        try:
            header = _read_exact(in_stream, 4)
        except EOFError:
            return 0
        size = struct.unpack("!I", header)[0]
        raw = _read_exact(in_stream, size)
        payload = pickle.loads(raw)
        response = _dispatch(payload)
        resp_bytes = pickle.dumps(response, protocol=pickle.HIGHEST_PROTOCOL)
        out_stream.write(struct.pack("!I", len(resp_bytes)))
        out_stream.write(resp_bytes)
        out_stream.flush()


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if args == ["--serve"]:
        return _serve_loop()
    if len(args) != 2:
        raise SystemExit(
            "Usage: python -m vecopt.sandbox.worker [--serve | <request.pkl> <response.pkl>]"
        )

    req_path = Path(args[0])
    resp_path = Path(args[1])
    with req_path.open("rb") as handle:
        payload = pickle.load(handle)

    response = _dispatch(payload)
    with resp_path.open("wb") as handle:
        pickle.dump(response, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
