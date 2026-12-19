"""300 spartans: ordered derivations (invented rules for the test study)."""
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
    # Names the new derived column.
    name: str
    # Lists columns required by the formula.
    sources: list[str]
    # Computes new values from the dataframe.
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
        name="high_stage",
        sources=["stage"],
        formula=lambda d: d['stage'].astype('Float64').pipe(lambda sf: (sf == 2) | (sf == 3)),
        formula_text="stage in {2, 3}",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="halo_index",
        sources=["halo_volume_cm3", "lesion_volume"],
        formula=lambda d: d['halo_volume_cm3'] / d['lesion_volume'],
        formula_text="halo_volume_cm3 / lesion_volume",
        kind="continuous",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="sign_h_or_i",
        sources=["sign_h", "sign_i"],
        formula=lambda d: d['sign_h'].astype('boolean') | d['sign_i'].astype('boolean'),
        formula_text="sign_h OR sign_i",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="age_ge75",
        sources=["age"],
        formula=lambda d: d['age'].astype('Float64') >= 75,
        formula_text="age >= 75",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="lesion_volume_ge36",
        sources=["lesion_volume"],
        formula=lambda d: d['lesion_volume'].astype('Float64') >= 36,
        formula_text="lesion_volume >= 36 cm³",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="multiple_lesions",
        sources=["lesion_count"],
        formula=lambda d: d['lesion_count'].astype('Float64') > 1,
        formula_text="lesion_count > 1",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="spread_through",
        sources=["spread"],
        formula=lambda d: (d['spread'] == 'spread_through').where(d['spread'].notna()).astype('boolean'),
        formula_text="spread == 'spread_through'",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="irregular_margin",
        sources=["margin"],
        formula=lambda d: (d['margin'] == 'irregular').where(d['margin'].notna()).astype('boolean'),
        formula_text="margin == 'irregular'",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="male",
        sources=["sex"],
        formula=lambda d: (d['sex'] == 'male').where(d['sex'].notna()).astype('boolean'),
        formula_text="sex == 'male'",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="midline_positioning",
        sources=["side"],
        formula=lambda d: (d['side'] == 'midline').where(d['side'].notna()).astype('boolean'),
        formula_text="side == 'midline'",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="central_location",
        sources=["location"],
        formula=lambda d: (d['location'] == 'central').where(d['location'].notna()).astype('boolean'),
        formula_text="location == 'central'",
        kind="binary",
        note="Invented rule for the test study.",
    ),
#    DERIVE(
#        name="recurrent_lesion",
#        sources=["episode"],
#        formula=lambda d: (d['episode'] == 'recurrent').where(d['episode'].notna()).astype('boolean'),
#        formula_text="episode == 'recurrent'",
#        kind="binary",
#        note="Invented rule for the test study.",
#    ),
    DERIVE(
        name="halo_index_ge1",
        sources=["halo_index"],
        formula=lambda d: d['halo_index'].astype('Float64') >= 1,
        formula_text="halo_index ≥ 1",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="halo_volume_ge3.64",
        sources=["halo_volume_cm3"],
        formula=lambda d: d['halo_volume_cm3'].astype('Float64') >= 3.64,
        formula_text="halo_volume_cm3 ≥ 3.64 cm³",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="lesion_volume_ge13.95",
        sources=["lesion_volume"],
        formula=lambda d: d['lesion_volume'].astype('Float64') >= 13.95,
        formula_text="lesion_volume ≥ 13.95 cm³",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="diameter_cm_gt6",
        sources=["diameter_cm"],
        formula=lambda d: d['diameter_cm'].astype('Float64') > 6,
        formula_text="diameter_cm > 6 cm",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="diameter_cm_gt3",
        sources=["diameter_cm"],
        formula=lambda d: d['diameter_cm'].astype('Float64') > 3,
        formula_text="diameter_cm > 3 cm",
        kind="binary",
        note="Invented rule for the test study.",
    ),
    DERIVE(
        name="age_bins_10",
        sources=["age"],
        formula=lambda d: pd.cut(d["age"], bins=[-np.inf, 50, 60, 70, 80, np.inf], labels=['<50', '50-59', '60-69', '70-79', '80+'], right=False, include_lowest=True),
        formula_text="10-year age bands: <50 / 50-59 / 60-69 / 70-79 / 80+",
        kind="ordinal",
        note="Invented rule for the test study.",
        levels=["<50", "50-59", "60-69", "70-79", "80+"],
        ordered=True,
    ),
]
