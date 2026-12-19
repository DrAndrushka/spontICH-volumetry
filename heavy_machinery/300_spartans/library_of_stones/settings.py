"""300 spartans (invented test study): fixed choices the modules read: seeds and pre-specified method limits.

The knobs you turn per run (switches, m, cycles, resample counts) are in the notebook's
🎛️ RUN SETTINGS cell, and the decision-curve and cut-point rules in their own cells.
Editing a value here makes saved MICE or inference results refuse to load until rerun.
"""

# 🎲 Seeds: the same seed gives the same numbers on every machine.
MICE_SEED = 42               # R mice: the main imputation set (nested resample b uses MICE_SEED + b)
VALIDATION_SEED = 20260801   # bootstrap draws for model validation and the nested MICE resamples;
                             # every model uses the same draws, so AUC differences are paired
CUTPOINT_SEED = 20260801     # cut-point bootstraps (steps 3–6); same as validation on purpose
EDA_MEDIAN_SEED = 20260923   # EDA numeric plots: bootstrap of the group medians

# 📏 Method limits, fixed before the analysis.
MODEL_VIF_MAX = 5.0          # a model's predictors are pruned until every VIF is at or below this
FIRTH_FAILURE_SHARE = 0.05   # refit with Firth when ML fails, or fails in more than this share of resamples
                             # (no published cut-off; Heinze & Schemper 2002 for Firth itself)

# 🏷️ Display names (the machinery's graphs and tables read these; the shared ones are in heavy_machinery/design/general.py).
COLUMN_LABELS = {
    "lab_available": "Lab available",
    "stage": "Stage",
    "high_stage": "High stage",
    "lab_marker": "Lab marker",
    "lab_pct": "Lab (%)",
    "lab_pct_mid": "Lab midpoint (%)",
    "lab_pct_group": "Lab group",
    "lab_invasion": "Lab invasion",
    "lab_necrosis": "Lab necrosis",
    "visit_date": "Visit date",
    "side": "Side",
    "location": "Location",
    "lesion_count": "Lesion count",
    "multiple_lesions": "Multiple lesions",
    "diameter_cm": "Max diameter (cm)",
    "lesion_volume": "Lesion volume (cm³)",
    "extra_scan": "Extra scan",
    "contrast_given": "Contrast",
    "episode": "Episode",
    "margin": "Margin",
    "sign_a": "Sign A",
    "sign_b": "Sign B",
    "sign_c": "Sign C",
    "sign_e": "Sign E",
    "sign_f": "Sign F",
    "sign_g": "Sign G",
    "sign_h": "Sign H",
    "sign_i": "Sign I",
    "sign_j": "Sign J",
    "sign_k": "Sign K",
    "sign_l": "Sign L",
    "sign_m": "Sign M",
    "sign_n": "Sign N",
    "sign_o": "Sign O",
    "sign_p": "Sign P",
    "halo": "Halo",
    "halo_volume_cm3": "Halo volume (cm³)",
    "halo_index": "Halo index",
    "spread": "Spread",
    "density": "Density",
}
BOOL_LEVEL_LABELS = {"high_stage": ("Low stage", "High stage")}  # {column: (False, True)}
LEVEL_LABELS = {}  # {column: {level: label}}
