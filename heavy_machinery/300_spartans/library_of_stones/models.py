"""Editable EDA and model settings used by the Marimo notebook."""
from heavy_machinery.eda import YlivertainenEDA

PREDICTOR = YlivertainenEDA.PREDICTOR

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 EDA
# EDA selects its single target and target positive class in the notebook.

# PREDICTOR(name, redundant=False, positive_class=None, log_transform=None, skip_eda_and_selection=False,
#           built_from=(), outcome=False)
# built_from=[...]: columns a composite (e.g. a score) is calculated from; it leaves any analysis whose target is one of them.
# outcome=True: known only after the outcome (e.g. a lab result); a possible TARGET, never a predictor of another target.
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
    
    #PREDICTOR('sex', positive_class='male'),
    #PREDICTOR('location', positive_class='central'),
    #PREDICTOR('side', positive_class='midline'),
    #PREDICTOR('lesion_count', log_transform=False),
    #PREDICTOR('episode', positive_class='recurrent'),

    #🟧🟧🟧 FINDINGS
    PREDICTOR('sign_a', positive_class=True),
    PREDICTOR('sign_e', positive_class=True),
    PREDICTOR('sign_f', positive_class=True),
    PREDICTOR('sign_g', positive_class=True),
    PREDICTOR('sign_h', positive_class=True),
    PREDICTOR('sign_i', positive_class=True),
    PREDICTOR('sign_j', positive_class=True),
    PREDICTOR('sign_k', positive_class=True),
    PREDICTOR('sign_b', positive_class=True),
    PREDICTOR('sign_c', positive_class=True),
    PREDICTOR('sign_l', positive_class=True),
    PREDICTOR('sign_m', positive_class=True),
    PREDICTOR('sign_n', positive_class=True),
    PREDICTOR('sign_o', positive_class=True),
    
    #PREDICTOR('margin', positive_class='irregular'),
    #PREDICTOR('spread', positive_class='spread_through'),

    #🟧🟧🟧 MEASUREMENTS AND HALO
    PREDICTOR('halo', positive_class=True),
    PREDICTOR('halo_volume_cm3', log_transform=True),
    PREDICTOR('diameter_cm', log_transform=False),
    PREDICTOR('lesion_volume', log_transform=True),
    PREDICTOR('density', log_transform=False),

    #🟧🟧🟧 DERIVED FEATURES
    PREDICTOR('male', positive_class=True),
    PREDICTOR('irregular_margin', positive_class=True),
    PREDICTOR('central_location', positive_class=True),
    PREDICTOR('midline_positioning', positive_class=True),
    PREDICTOR('multiple_lesions', positive_class=True),
    PREDICTOR('halo_index', log_transform=True),
    PREDICTOR('spread_through', positive_class=True),
    #PREDICTOR('recurrent_lesion', positive_class=True),

    #🟧🟧🟧 Additional measurements
    #PREDICTOR('entry_year', log_transform=False),

    #🟧🟧🟧 Additional derived comparisons
    #PREDICTOR('halo_index_ge1', redundant=True, positive_class=True),
    #PREDICTOR('halo_volume_ge3.64', redundant=True, positive_class=True),
    #PREDICTOR('lesion_volume_ge13.95', redundant=True, positive_class=True),
    #PREDICTOR('diameter_cm_gt3', redundant=True, positive_class=True),
    #PREDICTOR('diameter_cm_gt6', redundant=True, positive_class=True),
    #PREDICTOR('age_bins_10', redundant=True, positive_class=None),  # Choose the category to compare with all others.

    #🟧🟧🟧 Used in multivariate models-only
    PREDICTOR('sign_h_or_i', positive_class=True, skip_eda_and_selection=True),
    PREDICTOR('lesion_volume_ge36', positive_class=True, skip_eda_and_selection=True),
    PREDICTOR('age_ge75', positive_class=True, skip_eda_and_selection=True),

    #🟧🟧🟧 Outcome columns
    #PREDICTOR('stage', positive_class=None),  # Choose the category to compare with all others.
    #PREDICTOR('high_stage', positive_class=True),

    #🟧🟧🟧 Excluded source columns and dates (reference only)
    #PREDICTOR('id'),
    #PREDICTOR('patient_code'),
    #PREDICTOR('lab_available'),
    #PREDICTOR('lab_marker'),
    #PREDICTOR('lab_pct', outcome=True),   # lab: known only after the outcome
    #PREDICTOR('lab_invasion', outcome=True),   # lab: known only after the outcome
    #PREDICTOR('lab_necrosis', outcome=True),   # lab: known only after the outcome
    #PREDICTOR('visit_date'),
    #PREDICTOR('extra_scan'),
    #PREDICTOR('contrast_given'),

]

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 MODEL SELECTION
# The target comes from the notebook TARGET cell (inference gets target=TARGET).
# How many predictors the selected top-k model takes (model ID top_<k>_variables); 6 if left out.
MODEL_SELECTION_K = 6
# Defaults to the EDA candidate pool; replace this list to choose another.
MODEL_SELECTION_CANDIDATES = [item.name for item in EDA_PREDICTORS if not item.skip_eda_and_selection]

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 LITERATURE MODELS
# Add a model by copying one block; keys make each setting explicit.
# ReferenceNumInOurPaper is the paper's number in OUR manuscript's reference list (the
#   superscript on figure labels); re-check it whenever the list is renumbered.
# citation is the paper as printed (here all invented).
LITERATURE_MODEL_VARIANTS = [

    {
        "id": 'alpha_2023',
        "title": 'Alpha et al. 2023 | invented published model',
        "link": '',
        "ReferenceNumInOurPaper": 8,
        "citation": 'Alpha A, et al. An invented paper for the test study. J Test 2023;1:1–2.',
        "predictors": [
            'sign_h_or_i',
            'sign_j',
            'halo',
        ],
    },

    {
        "id": 'beta_2020',
        "title": 'Beta et al. 2020 | invented published model',
        "link": '',
        "ReferenceNumInOurPaper": 7,
        "citation": 'Beta A, et al. An invented paper for the test study. J Test 2020;1:1–2.',
        "predictors": [
            'halo_volume_cm3',
            'sign_c',
        ],
    },

    {
        "id": 'gamma_2020',
        "title": 'Gamma et al. 2020 | invented published model',
        "link": '',
        "ReferenceNumInOurPaper": 9,
        "citation": 'Gamma A, et al. An invented paper for the test study. J Test 2020;1:1–2.',
        "predictors": [
            'sign_f',
            'halo',
            'irregular_margin',
            'central_location',
        ],
    },

    {
        "id": 'delta_2023',
        "title": 'Delta et al. 2023 | invented published model',
        "link": '',
        "ReferenceNumInOurPaper": 10,
        "citation": 'Delta A, et al. An invented paper for the test study. J Test 2023;1:1–2.',
        "predictors": [
            'lesion_volume_ge36',
            'irregular_margin',
            'halo',
        ],
    },

    {
        "id": 'epsilon_2012',
        "title": 'Epsilon et al. 2012 | invented published model',
        "link": '',
        "ReferenceNumInOurPaper": 11,
        "citation": 'Epsilon A, et al. An invented paper for the test study. J Test 2012;1:1–2.',
        "predictors": [
            'irregular_margin',
            'sign_c',
        ],
    },

    {
        "id": 'zeta_2014',
        "title": 'Zeta et al. 2014 | invented published model',
        "link": '',
        "ReferenceNumInOurPaper": 12,
        "citation": 'Zeta A, et al. An invented paper for the test study. J Test 2014;1:1–2.',
        "predictors": [
            'age_ge75',
            'irregular_margin',
            'sign_b',
            'sign_c',
        ],
    },

    {
        "id": 'eta_2021',
        "title": 'Eta et al. 2021 | invented published model',
        "link": '',
        "ReferenceNumInOurPaper": 13,
        "citation": 'Eta A, et al. An invented paper for the test study. J Test 2021;1:1–2.',
        "predictors": [
            'irregular_margin',
            'sign_k',
            'central_location',
        ],
    },
]

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 EXPERIMENTAL MODELS
# Add a model by copying one block; keys make each setting explicit.
EXPERIMENTAL_MODEL_VARIANTS = [

    #🟧 EXPERIMENTAL_MODEL_1
    {
        "id": 'experimental_model_1',
        "title": 'model 1 | high stage',
        "link": '',
        "predictors": [
            'sign_g',
            'sign_k',
            'sign_a',
            'lesion_volume',
            'halo_volume_cm3',
            'sign_j',
            'sign_e',
            'density',
            'irregular_margin',
        ],
    },

    #🟧 EXPERIMENTAL_MODEL_2
    {
        "id": 'experimental_model_2',
        "title": 'model 2 | high stage',
        "link": '',
        "predictors": [
            'sign_l',
            'male',
            'sign_c',
            'sign_i',
            'spread_through',
            'age',
            'sign_f',
            'sign_m',
            'sign_n',
            'sign_o',
        ],
    },
]

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
