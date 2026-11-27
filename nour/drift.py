"""Population Stability Index and a drift report. You write this file."""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference, current, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index between two 1-D numeric samples.

    Drop NaNs from both; `ValueError` if either is then empty. Interior bin edges are
    `np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])`; a value's bin is
    `np.searchsorted(edges, x, side="right")`. Compute the proportion of each side in each bin,
    floor each proportion at `eps`, then return `sum((c - r) * ln(c / r))` over the bins.
    """
    ref = np.asarray(reference, dtype=float).ravel()
    cur = np.asarray(current, dtype=float).ravel()
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if not len(ref) or not len(cur):
        raise ValueError("Both samples must contain non-missing observations")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])
    count = len(edges) + 1
    r = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=count) / len(ref)
    c = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=count) / len(cur)
    r, c = np.maximum(r, eps), np.maximum(c, eps)
    return float(np.sum((c - r) * np.log(c / r)))


def categorical_psi(reference, current, eps: float = 1e-4) -> float:
    """PSI for a categorical column.

    Drop missing values, compare as strings. Categories are the union of both sides (so a
    category that is new in `current` still counts). Same flooring and formula as `psi`.
    """
    ref = pd.Series(reference).dropna().astype(str)
    cur = pd.Series(current).dropna().astype(str)
    if ref.empty or cur.empty:
        raise ValueError("Both samples must contain non-missing observations")
    categories = sorted(set(ref) | set(cur))
    r = np.array([(ref == category).mean() for category in categories])
    c = np.array([(cur == category).mean() for category in categories])
    r, c = np.maximum(r, eps), np.maximum(c, eps)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(ref_df, cur_df, numeric: list[str], categorical: list[str],
                 threshold: float = 0.2) -> dict:
    """Drift report over the given numeric and categorical columns.

    Returns `{"columns": {col: {"psi", "missing_rate_ref", "missing_rate_cur", "drifted"}},
    "drifted_columns": [...]}`. `drifted` is true when `psi >= threshold` or the column's
    missing rate changed by 0.1 or more (absolute). `drifted_columns` is sorted.
    """
    columns = {}
    for col in numeric + categorical:
        missing_ref = float(ref_df[col].isna().mean())
        missing_cur = float(cur_df[col].isna().mean())
        value = (psi(ref_df[col], cur_df[col]) if col in numeric
                 else categorical_psi(ref_df[col], cur_df[col]))
        columns[col] = {
            "psi": value,
            "missing_rate_ref": missing_ref,
            "missing_rate_cur": missing_cur,
            "drifted": bool(value >= threshold or abs(missing_cur - missing_ref) >= 0.1),
        }
    return {"columns": columns,
            "drifted_columns": sorted(col for col, result in columns.items() if result["drifted"])}
