"""Fixed study choices the modules read: seeds and pre-specified method limits.

Per-run choices (resample counts, whether to refit) are set in the notebook. Two seeds live in
awesome_recode.py next to their analysis: inter-reader bootstrap (q2_readers, 20261207) and figure jitter (7).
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
