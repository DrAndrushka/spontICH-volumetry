"""Editable EDA and model settings used by the Marimo notebook."""
from heavy_machinery.eda import YlivertainenEDA

PREDICTOR = YlivertainenEDA.PREDICTOR

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 EDA
# EDA selects its single target and target positive class in the notebook.

# PREDICTOR(name, redundant=False, positive_class=None, log_transform=None, skip_eda_and_selection=False,
#           built_from=(), outcome=False)
# outcome=True: happens after admission (e.g. death); a possible TARGET, never a predictor of another target.
# Written once for every target: only the notebook TARGET changes.
# Continuous EDA/model ORs: True uses log1p before scaling; False uses original values.
# EDA, model fitting and automatic selection use these shared predictor settings.
# Comment out to exclude from EDA/search; explicit model lists remain independent.
# skip_eda_and_selection=True: the predictor is used only when a model you build names it
#   (the literature and experimental models below) and nowhere else: it is left out of
#   the EDA screen and out of automatic model selection.
# Do not supply redundant with skip_eda_and_selection=True; otherwise it controls the EDA Holm family.
# One Holm family includes all listed, non-redundant predictors, regardless of origin.
EDA_PREDICTORS = [

    #🟧🟧🟧 DEMOGRAPHICS
    PREDICTOR('age', log_transform=False),
    PREDICTOR('male', positive_class=True),

    #🟧🟧🟧 HEMATOMA VOLUME — reported on both scales
    # Log copies primary (rationale: derivations.py); raw mL per SD = sensitivity analysis.
    PREDICTOR('volume_abc2_cm3', log_transform=False),
    PREDICTOR('volume_semiauto_cm3', log_transform=False),
    PREDICTOR('volume_abc2_log', log_transform=True, redundant=True),       # same values, log scale; outside the EDA Holm family
    PREDICTOR('volume_semiauto_log', log_transform=True, redundant=True),   # and outside automatic selection (below)

    #🟧🟧🟧 IMAGING FEATURES
    PREDICTOR('IVH', positive_class=True),
    PREDICTOR('infratentorial_location_ICH', positive_class=True),   # only 3 patients: wide CI

    #🟧🟧🟧 LABORATORY
    PREDICTOR('d_dimer_admission', log_transform=True),   # very skewed (0.2–80 mg/L)

    #🟧🟧🟧 CLINICAL SCORES
    PREDICTOR('GCS_admission', log_transform=False),   # OR per SD of GCS points
    PREDICTOR('ICH_score_admission', log_transform=False, redundant=False,   # built from age, GCS, volume, IVH, location
              built_from=['age', 'GCS_admission', 'volume_abc2_cm3', 'IVH', 'infratentorial_location_ICH']),

    #🟧🟧🟧 Left out on purpose (reference only)
    PREDICTOR('severe_GCS', positive_class=True, redundant=True),        # copy of GCS_admission
    PREDICTOR('GCS_group_admission', positive_class='severe', redundant=True),     # copy of GCS_admission
    #PREDICTOR('AP_cm'), PREDICTOR('LL_cm'), PREDICTOR('CC_cm'),   # ABC/2 diameters
    #PREDICTOR('year', log_transform=False),

    #🟧🟧🟧 Outcome columns
    PREDICTOR('died', positive_class=True, outcome=True),
    #PREDICTOR('GCS_discharge', outcome=True),   # missing = died

]

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 MODEL SELECTION
# The target comes from the notebook TARGET cell (inference gets target=TARGET).
# Any model or candidate built from the target is dropped automatically (derivation sources, built_from).
# How many predictors the selected top-k model takes (model ID top_<k>_variables); 6 if left out.
MODEL_SELECTION_K = 3   # for every target (died: 52 deaths / 3 ≈ 17 per predictor; GCS: smallest group 22 / 3 ≈ 7)
# Defaults to the EDA candidate pool; replace this list to choose another.
# The log copies stay out: selection keeps the predictors and top_k models as they were.
LOG_SCALE_COPIES = {'volume_abc2_log', 'volume_semiauto_log'}
MODEL_SELECTION_CANDIDATES = [item.name for item in EDA_PREDICTORS
                              if not item.skip_eda_and_selection and item.name not in LOG_SCALE_COPIES]

# Added value: does this predictor add anything? Every model containing it gets a fitted twin without it,
#   "<id>_without_<predictor>" (added below EXPERIMENTAL_MODEL_VARIANTS); awesome_recode.added_value_pairs() pairs them.
ADDED_VALUE_OF = "d_dimer_admission"

# Multiplicity (Holm): one family per research question and outcome; Holm adjusts the p-values within it.
#   "Methods compared": the two volume methods on the primary outcome, the GCS group (Table 5). Added value of D-dimer and IVH
#   interaction: the ABC/2 and the semi-auto test, log scale (primary); raw-mL rows and per-step rows are
#   sensitivity analyses and get no Holm p.
#   Members: (target, table, row) — table roc / added_value / ivh, row as it appears in that table.
HOLM_FAMILIES = {
    "Methods compared": [("GCS_group_admission", "roc", "C-index")],   # primary only; mortality is secondary (Table 5)
    "D-dimer added value, death": [("died", "added_value", "mortality_abc2_log"), ("died", "added_value", "mortality_semiauto_log")],
    "D-dimer added value, GCS group": [("GCS_group_admission", "added_value", "severity_abc2_log"),
                        ("GCS_group_admission", "added_value", "severity_semiauto_log")],
    "IVH interaction, death": [("died", "ivh", "volume_abc2_cm3 · log"), ("died", "ivh", "volume_semiauto_cm3 · log")],
    "IVH interaction, GCS group": [("GCS_group_admission", "ivh", "volume_abc2_cm3 · log"), ("GCS_group_admission", "ivh", "volume_semiauto_cm3 · log")],
    # Does IVH change the agreement of the two methods? Mean ratio and spread; target None = any target.
    "IVH and agreement": [(None, "ivh_agreement", "mean"), (None, "ivh_agreement", "spread")],
}

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 LITERATURE MODELS
# Published models refitted on our data for comparison: none in this study.
LITERATURE_MODEL_VARIANTS = [
]

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 EXPERIMENTAL MODELS
# Add a model by copying one block; keys make each setting explicit.
EXPERIMENTAL_MODEL_VARIANTS = [

    #🟧 SEVERITY MODEL — ABC/2 volume, without GCS (runs for the GCS targets too)
    {
        "id": 'severity_abc2',
        "predictors": [
            'age',
            'male',
            'volume_abc2_cm3',
            'IVH',
            'd_dimer_admission',
        ],
    },

    #🟧 SEVERITY MODEL — semi-automatic volume, without GCS
    {
        "id": 'severity_semiauto',
        "predictors": [
            'age',
            'male',
            'volume_semiauto_cm3',
            'IVH',
            'd_dimer_admission',
        ],
    },

    #🟧 MORTALITY MODEL — ABC/2 volume
    {
        "id": 'mortality_abc2',
        "predictors": [
            'age',
            'male',
            'GCS_admission',
            'volume_abc2_cm3',
            'IVH',
            'd_dimer_admission',
        ],
    },

    #🟧 MORTALITY MODEL — semi-automatic volume
    {
        "id": 'mortality_semiauto',
        "predictors": [
            'age',
            'male',
            'GCS_admission',
            'volume_semiauto_cm3',
            'IVH',
            'd_dimer_admission',
        ],
    },

    #🟧 LOG-SCALE TWINS — the same four models with volume on the log scale (primary; raw versions above = sensitivity)
    {
        "id": 'severity_abc2_log',
        "predictors": [
            'age',
            'male',
            'volume_abc2_log',
            'IVH',
            'd_dimer_admission',
        ],
    },
    {
        "id": 'severity_semiauto_log',
        "predictors": [
            'age',
            'male',
            'volume_semiauto_log',
            'IVH',
            'd_dimer_admission',
        ],
    },
    {
        "id": 'mortality_abc2_log',
        "predictors": [
            'age',
            'male',
            'GCS_admission',
            'volume_abc2_log',
            'IVH',
            'd_dimer_admission',
        ],
    },
    {
        "id": 'mortality_semiauto_log',
        "predictors": [
            'age',
            'male',
            'GCS_admission',
            'volume_semiauto_log',
            'IVH',
            'd_dimer_admission',
        ],
    },
]

# Added-value twins: each model with ADDED_VALUE_OF refitted without it, validated on the same bootstrap draws.
EXPERIMENTAL_MODEL_VARIANTS += [{**v, "id": f"{v['id']}_without_{ADDED_VALUE_OF}",
                                 "predictors": [p for p in v["predictors"] if p != ADDED_VALUE_OF]}
                                for v in EXPERIMENTAL_MODEL_VARIANTS if ADDED_VALUE_OF in v["predictors"]]

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
