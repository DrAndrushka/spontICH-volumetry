#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal, Optional
#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧

Kind = Literal[
    "id", "binary", "ordinal", "nominal",
    "continuous", "count", "datetime", "timedelta", "text", "skip",
    ]
DatetimeBin = Literal["year", "month", "day", "hour", "full"]

@dataclass
class ColSpec:
    """One column — kind, levels, null markers, keep/skip."""
    name: str
    kind: Kind
    # Optional declared ordering for ordinal kinds (low -> high).
    ordered_levels: Optional[list[Any]] = None
    # Values to treat as null (in addition to NaN/None).
    nulls: tuple[Any, ...] = ()
    # Value remapping applied before type coercion.
    replace: dict[Any, Any] = field(default_factory=dict)
    # Keep in analysis output (False = computed but hidden, e.g. raw IDs).
    keep: bool = True
    # For kind='datetime': bin in place. ``full`` = h/m/s when present, else day-only.
    datetime_bin: Optional[DatetimeBin] = None
    # Free-text note for the schema printout.
    note: str = ""
    # Index / "present" class for binary and categorical contrast.
    # None → inferred (binary: True; nominal: not the most frequent; ordinal: unused).
    positive_class: Any = None
    # Numeric durations require a unit; unit-bearing strings need none.
    timedelta_unit: Optional[Literal["W", "D", "h", "m", "s", "ms", "us", "ns"]] = None

ID_COLS = ["patient_id"]   # one person = one coded ID (ICH-001…); "no" is a row number and never repeats

end_schema = {
    'no': ColSpec(name='no', kind='id'),
    'year': ColSpec(name='year', kind='count'),
    'male': ColSpec(name='male', kind='binary', replace={'V': True, 'S': False}, note='True = male (V), False = female (S)'),
    'age': ColSpec(name='age', kind='continuous'),
    'AP_cm': ColSpec(name='AP_cm', kind='continuous'),
    'LL_cm': ColSpec(name='LL_cm', kind='continuous'),
    'CC_cm': ColSpec(name='CC_cm', kind='continuous'),
    'volume_abc2_cm3': ColSpec(name='volume_abc2_cm3', kind='continuous'),
    'volume_semiauto_cm3': ColSpec(name='volume_semiauto_cm3', kind='continuous', note='semi-automatic, without IVH (BEZ IVH)'),
    # Reader 2 = the experienced radiologist; volumes only, for inter-reader agreement
    'volume_abc2_r2_cm3': ColSpec(name='volume_abc2_r2_cm3', kind='continuous', note='reader 2 (experienced radiologist)'),
    'volume_semiauto_r2_cm3': ColSpec(name='volume_semiauto_r2_cm3', kind='continuous', note='reader 2 (experienced radiologist), without IVH'),
    # Not analysed: the patient ID is kept hidden for the duplicate check (keep=False, never in outputs); the rest is skipped
    'AP_cm_r2': ColSpec(name='AP_cm_r2', kind='skip', note='reader 2 diameters; blank for the first 15 patients'),
    'LL_cm_r2': ColSpec(name='LL_cm_r2', kind='skip'),
    'CC_cm_r2': ColSpec(name='CC_cm_r2', kind='skip'),
    'volume_semiauto_with_ivh_cm3': ColSpec(name='volume_semiauto_with_ivh_cm3', kind='skip', note='only in IVH patients'),
    'volume_semiauto_with_ivh_r2_cm3': ColSpec(name='volume_semiauto_with_ivh_r2_cm3', kind='skip'),
    'patient_id': ColSpec(name='patient_id', kind='id', keep=False, note='coded patient ID (ICH-001…), one per person: duplicate audit only'),
    'IVH': ColSpec(name='IVH', kind='binary', replace={'ir': True, 'nav': False}),
    'infratentorial_location_ICH': ColSpec(name='infratentorial_location_ICH', kind='binary'),
    'd_dimer_admission': ColSpec(name='d_dimer_admission', kind='continuous'),
    'GCS_admission': ColSpec(name='GCS_admission', kind='count', note='GCS 3-15, used as a number (OR per SD in the models)'),
    'ICH_score_admission': ColSpec(name='ICH_score_admission', kind='count', note='ICH score 0-6, used as a number'),
    'GCS_discharge': ColSpec(name='GCS_discharge', kind='count', nulls=(0,), note='0 = died in hospital → missing'),
}