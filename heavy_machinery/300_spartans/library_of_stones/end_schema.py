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

ID_COLS = ["study_id"]


end_schema = {
    "id": ColSpec(name="id", kind="id"),
    "study_id": ColSpec(name="study_id", kind="id"),

    "entry_year": ColSpec(name="entry_year", kind="count"),
    "age": ColSpec(name="age", kind="continuous"),
    "sex": ColSpec(name="sex", kind="nominal", replace={0: "male", 1: "female"}, positive_class="male"),

    "stage": ColSpec(name="stage", kind="ordinal", ordered_levels=["1", "2", "3"],
                     nulls=("not staged", "declined")),  # no stage: left out of the cohort

    "lab_available": ColSpec(name="lab_available", kind="skip"),
    "lab_marker": ColSpec(name="lab_marker", kind="skip"),
    "lab_pct": ColSpec(name="lab_pct", kind="skip"),
    "lab_invasion": ColSpec(name="lab_invasion", kind="skip"),
    "lab_necrosis": ColSpec(name="lab_necrosis", kind="skip"),

    "visit_date": ColSpec(name="visit_date", kind="datetime", datetime_bin="full", nulls=("no visit",)),

    "side": ColSpec(name="side", kind="nominal", replace={"1": "right", "2": "left", "3": "midline"}, positive_class="midline"),
    "location": ColSpec(name="location", kind="nominal", replace={0: "peripheral", 1: "central"}, nulls=(2,)),
    "lesion_count": ColSpec(name="lesion_count", kind="count"),
    "diameter_cm": ColSpec(name="diameter_cm", kind="continuous"),
    "lesion_volume": ColSpec(name="lesion_volume", kind="continuous", nulls=("not measured",)),

    "extra_scan": ColSpec(name="extra_scan", kind="skip"),
    "contrast_given": ColSpec(name="contrast_given", kind="skip"),

    "episode": ColSpec(name="episode", kind="ordinal", replace={"0": "primary", "1": "recurrent"},
                       ordered_levels=["primary", "recurrent"], nulls=("several",), positive_class="recurrent"),

    "margin": ColSpec(name="margin", kind="nominal", replace={1: "regular", 2: "irregular"}, nulls=(0,), positive_class="irregular"),
    "sign_a": ColSpec(name="sign_a", kind="binary"),
    "sign_b": ColSpec(name="sign_b", kind="binary"),
    "sign_c": ColSpec(name="sign_c", kind="binary"),
    "sign_l": ColSpec(name="sign_l", kind="binary", nulls=("-",)),
    "sign_m": ColSpec(name="sign_m", kind="binary", nulls=("-",)),
    "sign_n": ColSpec(name="sign_n", kind="binary", nulls=("-",)),

    "halo": ColSpec(name="halo", kind="binary"),
    "halo_volume_cm3": ColSpec(name="halo_volume_cm3", kind="continuous", nulls=("not measured",)),

    "sign_e": ColSpec(name="sign_e", kind="binary"),
    "sign_f": ColSpec(name="sign_f", kind="binary"),
    "sign_g": ColSpec(name="sign_g", kind="binary"),
    "sign_h": ColSpec(name="sign_h", kind="binary"),
    "sign_i": ColSpec(name="sign_i", kind="binary", nulls=(2.0,)),
    "sign_j": ColSpec(name="sign_j", kind="binary"),
    "spread": ColSpec(name="spread", kind="nominal", replace={0: "no_spread", 1: "spread", 2: "spread_through"}, positive_class="spread_through"),
    "sign_k": ColSpec(name="sign_k", kind="binary"),
    "sign_o": ColSpec(name="sign_o", kind="binary"),
    "sign_p": ColSpec(name="sign_p", kind="binary"),  # case: one value in every kept row, a few gaps

    "density": ColSpec(name="density", kind="continuous", nulls=("not measured", "no map")),
    }

#🟧🟧🟧 MEASUREMENT PROTOCOL (data dictionary only)
# 300 spartans is invented: every column is described as what it is in the fake data.
_SIGN = "Invented yes/no finding; 1 = present."
measurement_protocol = {
    "id": "Identifier, not a measurement.",
    "study_id": "Identifier, not a measurement.",
    "stage": "Invented reference standard, stage 1-3; stage 2-3 is the target high_stage.",
    "visit_date": "Date of the invented index visit.",
    "entry_year": "Year of the index visit.",
    "age": "Age in years at the index visit.",
    "sex": "Sex at the index visit.",
    "episode": "Primary or recurrent lesion at the index visit.",
    "diameter_cm": "Greatest lesion diameter; cm.",
    "lesion_volume": "Lesion volume; cm³.",
    "halo_volume_cm3": "Volume of the halo around the lesion; cm³; 0 when there is no halo.",
    "density": "Mean density of the lesion; arbitrary units.",
    **{name: _SIGN for name in (
        "side", "location", "lesion_count", "margin", "sign_a", "sign_b", "sign_c", "sign_l", "sign_m", "sign_n",
        "halo", "sign_e", "sign_f", "sign_g", "sign_h", "sign_i", "sign_j", "spread", "sign_k", "sign_o", "sign_p")},
}
