"""Ordered derivation definitions for the analysis notebook."""
#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Any, Callable
from library_of_stones.end_schema import Kind
#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧

@dataclass
class DERIVE:
    """One derived column: its formula, type, and audit description."""
  
    name: str
  
    sources: list[str]
  
    formula: Callable[[pd.DataFrame], pd.Series]
    # Describes the calculation for audit records.
    formula_text: str
    #"binary", "ordinal", "nominal", "continuous", "count", "datetime", "timedelta", "text" ("id" and "skip" are rejected)
    kind: Kind
    # Explains the derivation's purpose or rationale.
    note: str = ""
    # Lists allowed categories in their order.
    levels: list[Any] | None = None
    # Indicates whether categories have meaningful order.
    ordered: bool = False

#🟧🟧🟧 DERIVATIONS
# Every listed definition is built; analysis selection lives in models.py.
DERIVATIONS = [
    DERIVE(
        name="died",
        sources=["GCS_discharge"],
        formula=lambda d: d["GCS_discharge"].isna(),
        formula_text="GCS_discharge is missing (raw 0 = died, set missing in end_schema)",
        kind="binary",
        note="Secondary outcome: in-hospital death. Assumes discharge GCS is missing only for patients who died.",
    ),
    DERIVE(
        name="severe_GCS",
        sources=["GCS_admission"],
        formula=lambda d: d["GCS_admission"].astype("Float64").le(8),
        formula_text="GCS_admission <= 8",
        kind="binary",
        note="Secondary outcome: severe neurological condition on admission (GCS ≤ 8).",
    ),
    DERIVE(
        name="GCS_group_admission",
        sources=["GCS_admission"],
        formula=lambda d: pd.cut(d["GCS_admission"].astype("Float64"), bins=[-np.inf, 8, 12, np.inf], labels=["severe", "moderate", "mild"]).cat.reorder_categories(["mild", "moderate", "severe"], ordered=True),
        formula_text="GCS ≥ 13 mild / 9–12 moderate / ≤ 8 severe",
        kind="ordinal",
        note="Paper's three admission severity groups.",
        levels=["mild", "moderate", "severe"],
        ordered=True,
    ),
    DERIVE(
        name="volume_abc2_log",
        sources=["volume_abc2_cm3"],
        formula=lambda d: d["volume_abc2_cm3"].astype("Float64"),
        formula_text="copy of volume_abc2_cm3; models.py puts it on the ln(x + 1) scale (log_transform=True)",
        kind="continuous",
        note="Same values as ABC/2 volume, analysed on the log scale: risk rises steeply in small hematomas and flattens in large ones.",
    ),
    DERIVE(
        name="volume_semiauto_log",
        sources=["volume_semiauto_cm3"],
        formula=lambda d: d["volume_semiauto_cm3"].astype("Float64"),
        formula_text="copy of volume_semiauto_cm3; models.py puts it on the ln(x + 1) scale (log_transform=True)",
        kind="continuous",
        note="Same values as semi-automatic volume, analysed on the log scale.",
    ),
]
