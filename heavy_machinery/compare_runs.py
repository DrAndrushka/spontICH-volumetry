"""What moved between two runs: every saved number, old → new.

`inference.run()` calls `report` itself, comparing the new results with the run it just moved
into `inferential_history/`, so the list appears under the notebook cell. It covers
`results.parquet`, the summary tables and `validation_by_model.json`.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _files(folder: Path) -> set[str]:
    found = list(folder.rglob("*.parquet")) + list(folder.rglob("validation_by_model.json"))
    return {str(p.relative_to(folder)) for p in found}


def _fmt(v) -> str:
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple, np.ndarray)) or isinstance(b, (list, tuple, np.ndarray)):
        return a is not None and b is not None and list(a) == list(b)  # cells that hold a list of predictors
    return bool(pd.isna(a) and pd.isna(b)) or a == b


def _flat(o, key=""):
    """The reported numbers in the JSON, keyed by path; metric lists keyed by metric name.

    Other lists (1000 per-resample AUCs, ROC and decision-curve points, calibration bins) are
    skipped: when they move, the corrected metrics built from them move too.
    """
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _flat(v, f"{key}.{k}" if key else k)
    elif isinstance(o, list):
        if o and all(isinstance(v, dict) and "metric" in v for v in o):
            for v in o:
                yield from _flat(v, f"{key}.{v['metric']}")
    else:
        yield key, o


def _table_changes(rel, old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    if old.shape != new.shape or list(old.columns) != list(new.columns):
        return [f"{rel}: shape {old.shape} → {new.shape}"]
    # rows are named by their text columns (model, predictor, …); links and list-valued columns are left out
    first = {c: new[c].dropna().iloc[0] if new[c].notna().any() else None for c in new.columns}
    labels = [c for c, v in first.items() if isinstance(v, str) and not v.startswith("http")]
    out = []
    for i in range(len(new)):
        row = " · ".join(str(new[c].iloc[i]) for c in labels) if labels else f"row {i}"
        out += [f"{rel}: {row}  {c}: {_fmt(old[c].iloc[i])} → {_fmt(new[c].iloc[i])}"
                for c in new.columns if not _same(old[c].iloc[i], new[c].iloc[i])]
    return out


def compare(old: Path, new: Path) -> list[str]:
    """One line per number that differs between two saved result folders."""
    before, after = _files(old), _files(new)
    out = [f"{rel}: missing in the new run" for rel in sorted(before - after)]
    out += [f"{rel}: new file" for rel in sorted(after - before)]
    for rel in sorted(before & after):
        if rel.endswith(".parquet"):
            out += _table_changes(rel, pd.read_parquet(old / rel), pd.read_parquet(new / rel))
        else:
            a, b = (dict(_flat(json.loads((f / rel).read_text()))) for f in (old, new))
            out += [f"{rel}: {k}: {_fmt(a.get(k))} → {_fmt(b.get(k))}"
                    for k in sorted(a.keys() | b.keys()) if not _same(a.get(k), b.get(k))]
    return out


def report(old: Path | None, new: Path, limit: int = 30) -> str:
    if old is None:
        return "First saved run: nothing to compare yet."
    moved = compare(old, new)
    if not moved:
        return "✅ No numbers changed since the previous run."
    head = f"⚠️ {len(moved)} number{'s' if len(moved) > 1 else ''} changed since the previous run:"
    per_file = pd.Series([m.split(":")[0] for m in moved]).value_counts()
    by_file = "   " + " · ".join(f"{f} {n}" for f, n in per_file.items())
    tail = [f"… and {len(moved) - limit} more"] if len(moved) > limit else []
    return "\n".join([head, by_file, *moved[:limit], *tail])
