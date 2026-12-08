"""Parameterized procedural task factory across all 6 optimization categories."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from vecopt.schemas import TaskSpec

_DOMAINS: tuple[dict[str, Any], ...] = (
    {
        "tag": "ecom",
        "num_a": "price",
        "num_b": "qty",
        "num_c": "discount",
        "cat_col": "tier",
        "cats": ["free", "plus", "vip"],
        "group_col": "merchant_id",
        "str_col": "sku",
        "bool_col": "is_express",
        "out_col": "net_rev",
    },
    {
        "tag": "iot",
        "num_a": "voltage",
        "num_b": "current",
        "num_c": "ambient",
        "cat_col": "zone",
        "cats": ["north", "south", "edge"],
        "group_col": "device_id",
        "str_col": "packet_tag",
        "bool_col": "is_active",
        "out_col": "power_metric",
    },
    {
        "tag": "fin",
        "num_a": "principal",
        "num_b": "rate",
        "num_c": "fee",
        "cat_col": "channel",
        "cats": ["ach", "wire", "card"],
        "group_col": "account_id",
        "str_col": "tx_ref",
        "bool_col": "is_flagged",
        "out_col": "risk_adj",
    },
    {
        "tag": "logi",
        "num_a": "weight",
        "num_b": "distance",
        "num_c": "surcharge",
        "cat_col": "carrier",
        "cats": ["air", "ground", "rail"],
        "group_col": "hub_id",
        "str_col": "waybill",
        "bool_col": "is_insured",
        "out_col": "freight_cost",
    },
    {
        "tag": "saas",
        "num_a": "seats",
        "num_b": "unit_mrr",
        "num_c": "credit",
        "cat_col": "plan",
        "cats": ["starter", "growth", "scale"],
        "group_col": "org_id",
        "str_col": "event_log",
        "bool_col": "is_annual",
        "out_col": "arr_contrib",
    },
)


def _gen_row_loop(idx: int, rng: random.Random, dom: dict[str, Any]) -> TaskSpec:
    ca, cb, cc = dom["num_a"], dom["num_b"], dom["num_c"]
    cat_col, target_cat = dom["cat_col"], rng.choice(dom["cats"])
    bool_col, out_col = dom["bool_col"], dom["out_col"]
    thresh = round(rng.uniform(20.0, 120.0), 1)
    mult = round(rng.uniform(1.05, 1.45), 2)

    slow_code = (
        "import pandas as pd\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = df.copy()\n"
        "    vals = []\n"
        "    for _, row in out.iterrows():\n"
        f"        if row[{cat_col!r}] == {target_cat!r} and pd.notna(row[{ca!r}]) and row[{ca!r}] > {thresh}:\n"
        f"            base = row[{ca!r}] * row[{cb!r}] - row[{cc!r}]\n"
        f"            vals.append(base * {mult} if row[{bool_col!r}] else base)\n"
        "        else:\n"
        f"            vals.append(row[{ca!r}] * 0.5)\n"
        f"    out[{out_col!r}] = vals\n"
        "    return out\n"
    )
    fast_code = (
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = df.copy()\n"
        f"    a = out[{ca!r}].to_numpy(dtype=np.float64)\n"
        f"    b = out[{cb!r}].to_numpy(dtype=np.float64)\n"
        f"    c = out[{cc!r}].to_numpy(dtype=np.float64)\n"
        f"    cond = out[{cat_col!r}].eq({target_cat!r}).to_numpy() & (~np.isnan(a)) & (a > {thresh})\n"
        f"    flag = out[{bool_col!r}].to_numpy(dtype=bool)\n"
        f"    hi = np.where(flag, (a * b - c) * {mult}, a * b - c)\n"
        f"    out[{out_col!r}] = np.where(cond, hi, a * 0.5)\n"
        "    return out\n"
    )
    schema = {
        "df": {
            "type": "dataframe",
            "columns": {
                ca: {"dtype": "float64", "min": -10.0, "max": thresh + 150.0, "nullable": True},
                cb: {"dtype": "float64", "min": 0.5, "max": 25.0, "nullable": True},
                cc: {"dtype": "float64", "min": 0.0, "max": 30.0, "nullable": False},
                cat_col: {"dtype": "category", "values": dom["cats"], "nullable": True},
                bool_col: {"dtype": "bool", "nullable": False},
            },
        }
    }
    return TaskSpec(
        task_id=f"proc_01_{dom['tag']}_{idx:04d}",
        category="01_row_loop",
        entrypoint="transform",
        slow_code=slow_code,
        reference_fast_code=fast_code,
        input_schema=schema,
        scale_rows=3_000,
        source="procedural",
        description=f"Procedural iterrows conditional transform ({dom['tag']})",
    )


def _gen_row_apply(idx: int, rng: random.Random, dom: dict[str, Any]) -> TaskSpec:
    ca, cb = dom["num_a"], dom["num_b"]
    bool_col, out_col = dom["bool_col"], dom["out_col"]
    t1 = round(rng.uniform(10.0, 40.0), 1)
    t2 = round(t1 + rng.uniform(30.0, 80.0), 1)
    floor_val = round(rng.uniform(1.0, 5.0), 1)
    cap_val = round(rng.uniform(200.0, 500.0), 1)

    slow_code = (
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "def _calc(row):\n"
        f"    a = row[{ca!r}]\n"
        f"    b = row[{cb!r}]\n"
        "    if pd.isna(a) or pd.isna(b):\n"
        "        return np.nan\n"
        f"    denom = b if b > {floor_val} else {floor_val}\n"
        f"    if a < {t1}:\n"
        "        score = a / denom\n"
        f"    elif a < {t2}:\n"
        "        score = (a * 1.25) / denom\n"
        "    else:\n"
        "        score = (a * 1.6) / denom\n"
        f"    if row[{bool_col!r}]:\n"
        "        score *= 1.15\n"
        f"    return float(min(max(score, 0.0), {cap_val}))\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = df.copy()\n"
        "    if len(out) == 0:\n"
        f"        out[{out_col!r}] = pd.Series([], dtype='float64', index=out.index)\n"
        "    else:\n"
        f"        out[{out_col!r}] = out.apply(_calc, axis=1)\n"
        "    return out\n"
    )
    fast_code = (
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = df.copy()\n"
        f"    a = out[{ca!r}].to_numpy(dtype=np.float64)\n"
        f"    b = out[{cb!r}].to_numpy(dtype=np.float64)\n"
        f"    denom = np.maximum(b, {floor_val})\n"
        f"    mult = np.select([a < {t1}, a < {t2}], [1.0, 1.25], default=1.6)\n"
        "    score = (a * mult) / denom\n"
        f"    flag = out[{bool_col!r}].to_numpy(dtype=bool)\n"
        "    score = np.where(flag, score * 1.15, score)\n"
        f"    out[{out_col!r}] = np.clip(score, 0.0, {cap_val})\n"
        "    return out\n"
    )
    schema = {
        "df": {
            "type": "dataframe",
            "columns": {
                ca: {"dtype": "float64", "min": 0.0, "max": t2 + 120.0, "nullable": True},
                cb: {"dtype": "float64", "min": 0.0, "max": 40.0, "nullable": True},
                bool_col: {"dtype": "bool", "nullable": False},
            },
        }
    }
    return TaskSpec(
        task_id=f"proc_02_{dom['tag']}_{idx:04d}",
        category="02_row_apply",
        entrypoint="transform",
        slow_code=slow_code,
        reference_fast_code=fast_code,
        input_schema=schema,
        scale_rows=6_000,
        source="procedural",
        description=f"Procedural tiered row-apply transform ({dom['tag']})",
    )


def _gen_concat_loop(idx: int, rng: random.Random, dom: dict[str, Any]) -> TaskSpec:
    ca, cb, out_col = dom["num_a"], dom["num_b"], dom["out_col"]
    bool_col = dom["bool_col"]
    thresh = round(rng.uniform(15.0, 90.0), 1)
    factor = round(rng.uniform(0.8, 1.5), 2)

    slow_code = (
        "import pandas as pd\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        f"    acc = pd.DataFrame({{{ca!r}: pd.Series([], dtype='float64'), {cb!r}: pd.Series([], dtype='float64'), {out_col!r}: pd.Series([], dtype='float64')}})\n"
        "    for _, row in df.iterrows():\n"
        f"        if row[{bool_col!r}] and pd.notna(row[{ca!r}]) and pd.notna(row[{cb!r}]) and row[{ca!r}] > {thresh}:\n"
        f"            part = pd.DataFrame({{{ca!r}: [float(row[{ca!r}])], {cb!r}: [float(row[{cb!r}])], {out_col!r}: [float(row[{ca!r}] + row[{cb!r}]) * {factor}]}})\n"
        "            acc = pd.concat([acc, part], ignore_index=True)\n"
        "    return acc\n"
    )
    fast_code = (
        "import pandas as pd\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        f"    mask = df[{bool_col!r}] & df[{ca!r}].notna() & df[{cb!r}].notna() & df[{ca!r}].gt({thresh}).fillna(False)\n"
        f"    out = df.loc[mask, [{ca!r}, {cb!r}]].copy().reset_index(drop=True)\n"
        f"    out[{out_col!r}] = (out[{ca!r}] + out[{cb!r}]) * {factor}\n"
        "    return out\n"
    )
    schema = {
        "df": {
            "type": "dataframe",
            "columns": {
                ca: {"dtype": "float64", "min": -20.0, "max": thresh + 140.0, "nullable": True},
                cb: {"dtype": "float64", "min": 0.0, "max": 80.0, "nullable": True},
                bool_col: {"dtype": "bool", "nullable": False},
            },
        }
    }
    return TaskSpec(
        task_id=f"proc_03_{dom['tag']}_{idx:04d}",
        category="03_concat_loop",
        entrypoint="transform",
        slow_code=slow_code,
        reference_fast_code=fast_code,
        input_schema=schema,
        ordered=True,
        check_index=False,
        scale_rows=500,
        source="procedural",
        description=f"Procedural pd.concat filter loop ({dom['tag']})",
    )


def _gen_groupby_udf(idx: int, rng: random.Random, dom: dict[str, Any]) -> TaskSpec:
    gcol, ca, out_col = dom["group_col"], dom["num_a"], dom["out_col"]
    max_groups = rng.randint(40, 250)

    slow_code = (
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = df.copy()\n"
        f"    res = pd.Series(np.nan, index=out.index, dtype='float64')\n"
        f"    for _, grp in out.groupby({gcol!r}, sort=False):\n"
        f"        vals = grp[{ca!r}].dropna()\n"
        "        if len(vals) == 0:\n"
        "            continue\n"
        "        lo = vals.min()\n"
        "        hi = vals.max()\n"
        "        span = hi - lo\n"
        "        if span == 0.0 or pd.isna(span):\n"
        "            res.loc[vals.index] = 0.0\n"
        "        else:\n"
        "            res.loc[vals.index] = (vals - lo) / span\n"
        f"    out[{out_col!r}] = res\n"
        "    return out\n"
    )
    fast_code = (
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = df.copy()\n"
        f"    grp = out.groupby({gcol!r}, sort=False)[{ca!r}]\n"
        "    lo = grp.transform('min')\n"
        "    hi = grp.transform('max')\n"
        "    span = hi - lo\n"
        f"    valid = out[{ca!r}].notna()\n"
        f"    out[{out_col!r}] = np.where(~valid, np.nan, np.where((span == 0.0) | span.isna(), 0.0, (out[{ca!r}] - lo) / span))\n"
        "    return out\n"
    )
    schema = {
        "df": {
            "type": "dataframe",
            "columns": {
                gcol: {"dtype": "int64", "min": 1, "max": max_groups, "nullable": False},
                ca: {"dtype": "float64", "min": -50.0, "max": 500.0, "nullable": True},
            },
        }
    }
    return TaskSpec(
        task_id=f"proc_04_{dom['tag']}_{idx:04d}",
        category="04_groupby_udf",
        entrypoint="transform",
        slow_code=slow_code,
        reference_fast_code=fast_code,
        input_schema=schema,
        scale_rows=20_000,
        source="procedural",
        description=f"Procedural per-group min-max scaling ({dom['tag']})",
    )


def _gen_rolling_state(idx: int, rng: random.Random, dom: dict[str, Any]) -> TaskSpec:
    ca, out_col = dom["num_a"], dom["out_col"]
    decay = round(rng.uniform(0.1, 0.9), 2)

    slow_code = (
        "import math\n"
        "import pandas as pd\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = df.copy()\n"
        f"    vals = out[{ca!r}].tolist()\n"
        "    res = []\n"
        "    for i, v in enumerate(vals):\n"
        "        if v is None or math.isnan(v):\n"
        "            res.append(math.nan)\n"
        "        elif i == 0:\n"
        "            res.append(v)\n"
        "        else:\n"
        "            prev = vals[i - 1]\n"
        "            if prev is None or math.isnan(prev):\n"
        "                res.append(v)\n"
        "            else:\n"
        f"                res.append(v - {decay} * prev)\n"
        f"    out[{out_col!r}] = res\n"
        "    return out\n"
    )
    fast_code = (
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = df.copy()\n"
        f"    s = out[{ca!r}].to_numpy(dtype=np.float64)\n"
        "    if len(s) == 0:\n"
        f"        out[{out_col!r}] = s.copy()\n"
        "        return out\n"
        "    prev = np.empty_like(s)\n"
        "    prev[0] = np.nan\n"
        "    prev[1:] = s[:-1]\n"
        f"    out[{out_col!r}] = np.where(np.isnan(s), np.nan, np.where(np.isnan(prev), s, s - {decay} * prev))\n"
        "    return out\n"
    )
    schema = {
        "df": {
            "type": "dataframe",
            "columns": {
                ca: {"dtype": "float64", "min": -100.0, "max": 800.0, "nullable": True},
            },
        }
    }
    return TaskSpec(
        task_id=f"proc_05_{dom['tag']}_{idx:04d}",
        category="05_rolling_state",
        entrypoint="transform",
        slow_code=slow_code,
        reference_fast_code=fast_code,
        input_schema=schema,
        scale_rows=80_000,
        source="procedural",
        description=f"Procedural lag decay loop ({dom['tag']})",
    )


def _gen_string_parse(idx: int, rng: random.Random, dom: dict[str, Any]) -> TaskSpec:
    scol, out_col = dom["str_col"], dom["out_col"]
    sep = rng.choice(["-", "_", ":"])
    token = rng.choice(["err", "pro", "tag", "café"])

    slow_code = (
        "import pandas as pd\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = df.copy()\n"
        "    counts = []\n"
        f"    for s in out[{scol!r}].tolist():\n"
        f"        if isinstance(s, str) and {token!r} in s.lower():\n"
        f"            counts.append(len(s.strip().split({sep!r})))\n"
        "        else:\n"
        "            counts.append(0)\n"
        f"    out[{out_col!r}] = counts\n"
        "    return out\n"
    )
    fast_code = (
        "import pandas as pd\n"
        "import polars as pl\n\n"
        "def transform(df: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = df.copy()\n"
        f"    s = pl.Series({scol!r}, out[{scol!r}].tolist(), dtype=pl.String)\n"
        "    res = pl.DataFrame({'s': s}).select(\n"
        f"        pl.when(pl.col('s').is_not_null() & pl.col('s').str.to_lowercase().str.contains({token!r}, literal=True))\n"
        f"        .then(pl.col('s').str.strip_chars().str.count_matches({sep!r}, literal=True) + 1)\n"
        "        .otherwise(0)\n"
        "        .cast(pl.Int64)\n"
        "        .alias('cnt')\n"
        "    )['cnt'].to_numpy()\n"
        f"    out[{out_col!r}] = res\n"
        "    return out\n"
    )
    schema = {
        "df": {
            "type": "dataframe",
            "columns": {
                scol: {"dtype": "string", "nullable": True},
            },
        }
    }
    return TaskSpec(
        task_id=f"proc_06_{dom['tag']}_{idx:04d}",
        category="06_string_parse",
        entrypoint="transform",
        slow_code=slow_code,
        reference_fast_code=fast_code,
        input_schema=schema,
        scale_rows=60_000,
        source="procedural",
        description=f"Procedural string split-count parse ({dom['tag']})",
    )


_GENERATORS: tuple[Callable[[int, random.Random, dict[str, Any]], TaskSpec], ...] = (
    _gen_row_loop,
    _gen_row_apply,
    _gen_concat_loop,
    _gen_groupby_udf,
    _gen_rolling_state,
    _gen_string_parse,
)


def generate_procedural_tasks(
    count_per_category: int = 10,
    *,
    seed: int = 777,
    split: str = "train",
) -> list[TaskSpec]:
    """Generate balanced parameterized tasks across all 6 anti-pattern categories."""
    rng = random.Random(seed)
    tasks: list[TaskSpec] = []
    idx = 0
    for gen_fn in _GENERATORS:
        for _ in range(count_per_category):
            dom = _DOMAINS[idx % len(_DOMAINS)]
            spec = gen_fn(idx, rng, dom)
            spec.split = split
            tasks.append(spec)
            idx += 1
    return tasks
