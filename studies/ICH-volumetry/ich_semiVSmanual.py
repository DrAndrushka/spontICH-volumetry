import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    from heavy_machinery.cleaning import YlivertainenCleaning
    from heavy_machinery.missingness import YlivertainenMissingness
    from heavy_machinery.validation import YlivertainenValidation
    from heavy_machinery.dda import YlivertainenDDA
    from heavy_machinery.eda import YlivertainenEDA
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate
    from heavy_machinery.design import YlivertainenPlotStyle
    from library_of_stones.pandera_valid import schema as pandera_valid
    from library_of_stones.derivations import DERIVATIONS
    from awesome_recode import IchAnalyses, EnhancedTemporary, ManuscriptFigures   # study-specific analyses and the paper's figures

    return (
        DERIVATIONS,
        EnhancedTemporary,
        ManuscriptFigures,
        IchAnalyses,
        YlivertainenCleaning,
        YlivertainenDDA,
        YlivertainenEDA,
        YlivertainenInferenceMultivariate,
        YlivertainenMissingness,
        YlivertainenPlotStyle,
        YlivertainenValidation,
        pandera_valid,
    )


@app.cell
def _(YlivertainenPlotStyle):
    #🟧🟧🟧 DESIGN PROFILE — the pipeline's own tables and graphs (general); the paper's figures use ManuscriptFigures
    plots = YlivertainenPlotStyle(profile="general")
    return (plots,)


@app.cell
def _():
    #🟧🟧🟧 TARGET — the outcome the pipeline cells before RESULTS predict; each RESULTS cell sets its own
    #TARGET, TARGET_POSITIVE_CLASS = "GCS_group_admission", None
    TARGET, TARGET_POSITIVE_CLASS = "died", True
    return TARGET, TARGET_POSITIVE_CLASS


@app.cell
def _(YlivertainenCleaning):
    cleaning = YlivertainenCleaning(table="ICH_volumetry_coded.csv")    #🟧 both volumes by reader 1, and by reader 2 (experienced radiologist)
    cleaning.df_precleaning.head()                              #🟧🟧🟧 show starting df
    return (cleaning,)


@app.cell
def _():
    #🟧🟧🟧 RENAMING
    #cleaning.column_rename_template()                           #🟧🟧🟧 prints template to paste into library_of_stones/column_rename_map.json

    #🟧 Paste and populate column_rename_map.json
    return


@app.cell
def _(cleaning):
    cleaning.df_postrename = cleaning.apply_rename()             #🟧🟧🟧 applies column_rename_map.json
    return


@app.cell
def _():
    #🟧🟧🟧 SCHEMA - building
    #cleaning.print_schema_template()                            #🟧🟧🟧 prints template to paste into library_of_stones/end_schema.py
    #cleaning.print_column_uniques()                             #🟧🟧🟧 prints each column's raw unique values

    #🟧 Paste and populate end_schema.py
    return


@app.cell
def _(cleaning):
    #🟧🟧🟧 SCHEMA - commit
    cleaning.df_postschema = cleaning.apply_schema()
    return


@app.cell
def _(cleaning):
    #🟧🟧🟧 DUPLICATE AUDIT
    cleaning.audit_duplicates(include_first=True, drop=False)

    cleaning.dupes if len(cleaning.dupes) else print("No duplicate groups found.")     #🟧🟧🟧 review dupes per ID_COLS
    return


@app.cell
def _():
    #🟧🟧🟧 DUPE cleaning one-by-one
    index = []                                                                          #🟧🟧🟧 populate with index numbers (actual, not how they appear in this table)
    #cleaning.df_deduplicated = cleaning.df_deduplicated.drop(index=index)              #🟧🟧🟧 uncomment
    return


@app.cell
def _(YlivertainenCleaning, cleaning):
    #🟧🟧🟧 RULES THAT MAKE SENSE FOR THE DATASET (and whether dataset is logical)
    RULES = [
        YlivertainenCleaning.DatasetRule(
            column_label="volume_abc2_cm3",
            formula=lambda d: d[["AP_cm", "LL_cm", "CC_cm", "volume_abc2_cm3"]].notna().all(axis=1),   # check every row with all four values
            expected_value=lambda d: d["AP_cm"] * d["LL_cm"] * d["CC_cm"] / 2,                             # per-row expected volume
            tolerance=0.01,
            note="stored ABC/2 volume equals A*B*C/2 (±0.01 cm3)",
            active=True
        )
    ]
    cleaning.assert_rules(RULES)
    return


@app.cell
def _():
    #cleaning.df_rule_violations
    return


@app.cell
def _(cleaning):
    #🟧🟧🟧 YEAR FILTER
    YEAR_COLUMN = "year"
    ANALYSIS_YEARS: list[int] | None = None   # e.g. [2025]; None = all years
    #ANALYSIS_YEARS = [2025]

    df_yearfiltered = cleaning.apply_cohort_year_filter(YEAR_COLUMN, ANALYSIS_YEARS)
    #cleaning.cohort_year_log
    return


@app.cell
def _(cleaning):
    #🟧🟧🟧 ROW FILTER
    post_schema_row_filters = [
        cleaning.RowFilter(
            name="Adults",
            keep=lambda d: d["age"].ge(18).fillna(False),
            note="Inclusion criterion: adult patients (age ≥ 18)",
            active=True,
        ),
        cleaning.RowFilter(
            name="First admission only",
            keep=lambda d: d["no"].ne("57"),   #🟧 No. 57 = same personal code as No. 54 (2023), the later admission
            note="Repeat admission of an included patient",
            active=True,
        ),
    ]

    cleaning.apply_row_filters(post_schema_row_filters)
    #cleaning.df_rowfiltered.head()
    cleaning.row_filter_log
    return


@app.cell
def _(YlivertainenMissingness, cleaning):
    #🟧🟧🟧 MISSINGNESS
    missingness = YlivertainenMissingness(cleaning.df_rowfiltered)
    missingness.analyze_missingness()
    #missingness.summary_missing
    return (missingness,)


@app.cell
def _():
    #🟧🟧🟧 HOW TO CLASSIFY MISSINGNESS
    #missingness.guide()
    return


@app.cell
def _(missingness):
    #🟧🟧🟧 CLASSIFY ALL THE COLUMNS THAT HAVE MISSING DATA
    MCAR = []
    MAR = {}
    MNAR = []
    STRUCTURAL = {
        "GCS_discharge": lambda d: d["GCS_discharge"].isna(),   # missing = died (raw 0), GCS not assessable; never imputed
    }
    missingness.apply_missingness_policy(
        mcar=MCAR,
        mar=MAR,
        mnar=MNAR,
        structural=STRUCTURAL
        )
    return


@app.cell
def _(DERIVATIONS, cleaning):
    #🟧🟧🟧 DERIVATION
    df_postderivation = cleaning.apply_derivations(DERIVATIONS)
    #cleaning.derivation_log
    return (df_postderivation,)


@app.cell
def _(YlivertainenValidation):
    #🟧🟧🟧 PANDERA VALIDATION
    validation = YlivertainenValidation()
    #validation.pandera_template(df_postderivation)
    return (validation,)


@app.cell
def _(df_postderivation, pandera_valid, validation):
    pandera_validate = validation.pandera_validate(pandera_valid, df_postderivation)
    return


@app.cell
def _(YlivertainenDDA, cleaning, plots):
    #🟧🟧🟧 DDA

    dda = YlivertainenDDA(cleaning, plots=plots)
    dda.generate_tables()
    return (dda,)


@app.cell
def _():
    #🟧 TABLES
    #dda.tables["continuous"]
    #dda.tables["categorical"]
    #dda.tables["binary"]
    #dda.tables["timedelta"]
    #dda.tables["datetime"]
    return


@app.cell
def _(dda, plots):
    #🟧 UNIVARIATE
    x_uni = "IVH"

    plot_uni = plots.plot_univariate(dda, x_uni, bins=15)
    #plot_uni
    return


@app.cell
def _(dda, plots):
    #🟧 BIVARIATE
    x_bi = "volume_semiauto_cm3"
    y_bi = "died"

    plot_bi = plots.plot_bivariate(dda, x_bi, y_bi, bins=15)
    #plot_bi
    return


@app.cell
def _(dda, plots):
    #🟧 TRIVARIATE
    x_tri = "volume_semiauto_cm3"
    y_tri = "IVH"
    groupby_tri = "died"

    plot_tri = plots.plot_trivariate(dda, x_tri, y_tri, groupby_tri, bins=15)
    #plot_tri
    return


@app.cell
def _(TARGET, TARGET_POSITIVE_CLASS, YlivertainenEDA, cleaning, plots):
    #🟧🟧🟧 EDA
    eda = YlivertainenEDA(cleaning, target=TARGET, positive_class=TARGET_POSITIVE_CLASS, plots=plots)
    eda.run()
    return (eda,)


@app.cell
def _():
    #🟧 tables
    #eda.continuous
    #eda.binary
    #eda.categorical
    return


@app.cell
def _(eda, plots):
    #🟧 LR+ / LR- comparison
    plot_lr, title_lr, legend_lr = plots.plot_lr_forest(eda)
    #plot_lr
    #print(title_lr)
    #print(legend_lr)
    return


@app.cell
def _(eda, plots):
    #🟧 predictor graphs — choose one predictor from EDA
    predictor_eda = "IVH"
    plot_eda = plots.plot_eda(eda, predictor=predictor_eda)
    #plot_eda
    return


@app.cell
def _(
    TARGET,
    YlivertainenInferenceMultivariate,
    cleaning,
    df_postderivation,
    plots,
):
    #🟧🟧🟧 INFERENTIAL AND MULTIVARIATE
    # The analysed variables have no missing values, so MICE is off: one complete dataset (m = 1, no pooling).
    inf_resamples = 1000                                 #🟧🟧🟧 Bootstrap resamples per model (1000 - for publication, 500 - usually enough)
    inference = YlivertainenInferenceMultivariate([df_postderivation], cleaning, resamples=inf_resamples, plots=plots, target=TARGET)
    #full_inferential_table = inference.run()           #🟧🟧🟧 Uncomment to recalculate results
    full_inferential_table = inference.load()           #🟧🟧🟧 Reuse saved results
    return (inference,)


@app.cell
def _(inference):
    validation_failure_schematic = inference.validation_failure_schematic
    #inference.validation_failures               #🟧🟧🟧 shows which resamples failed and why
    #print(validation_failure_schematic)         #🟧🟧🟧 text variant of the table
    return


@app.cell
def _():
    #🟧 MODEL CHECKS
    #inference.table                             #🟧🟧🟧 shows full inference table (very full)
    #inference.model_checks                      #🟧🟧🟧 shows per-model count, EPV, VIF
    #inference.proportional_odds                 #🟧🟧🟧 ordinal only: Brant p, single OR, OR per step (≥ moderate, ≥ severe)
    #inference.single_predictors                 #🟧🟧🟧 each predictor on its own --> top_1_variable
    #inference.selection                         #🟧🟧🟧 battle to the top 3 predictors --> top_3_variables (MODEL_SELECTION_K in models.py)
    #inference.model_fit_comparison              #🟧🟧🟧 do additional variables increase the fit
    return


@app.cell
def _(inference, plots):
    #🟧 PER-MODEL OVERVIEW

    #🟧 model ids (library_of_stones/models.py): mortality_* (died) and severity_* (no GCS term) are fitted for any TARGET;
    #🟧   abc2 / semiauto, raw (mL) or _log, each with a twin _without_d_dimer_admission; also "top_3_variables"

    model_id = "severity_semiauto"

    plot_inf = plots.plot_model(inference, model_id=model_id)
    table_inf = inference.model_table(model_id)
    vs_inf = inference.model_vs_singles(model_id)
    #plot_inf                               #🟧 forest plot
    #table_inf                              #🟧 table
    #vs_inf                                 #🟧 model against each of its own predictors
    return (model_id,)


@app.cell
def _(inference, model_id, plots):
    #🟧 PER-MODEL PERFORMANCE
    dca_max_threshold = 0.8                 #🟧 decision curve end-point
    plot_roc, title_roc, legend_roc = plots.plot_roc(inference, model_id=model_id)
    plot_cal, title_cal, legend_cal = plots.plot_calibration(inference, model_id=model_id)
    plot_dca, title_dca, legend_dca = plots.plot_decision_curve(inference, model_id=model_id, max_threshold=dca_max_threshold)
    #plot_roc                               #🟧 ROC
    #plot_cal                               #🟧 calibration
    #plot_dca                               #🟧 decision curve
    return


@app.cell
def _(inference, plots):
    #🟧🟧🟧 SINGLE MARKERS VERSUS COMBINATIONS - MODEL COMPARISON
    plot_comparison, title_comparison, legend_comparison = plots.plot_overview(inference, "model_comparison")
    #inference.model_comparison             #🟧 table
    #plot_comparison                        #🟧 graph
    #print(title_comparison)
    #print(legend_comparison)
    return


@app.cell
def _(inference, plots):
    #🟧🟧🟧 SINGLE MARKERS VERSUS COMBINATIONS - MODEL GAIN
    plot_gain, title_gain, legend_gain = plots.plot_overview(inference, "model_gain")
    #inference.model_gain                   #🟧 table
    #plot_gain                              #🟧 graph
    #print(title_gain)
    #print(legend_gain)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    """)
    return


@app.cell
def _(ManuscriptFigures, df_postderivation):
    #🟧🟧🟧 RESULTS — every table and figure of the Diagnostics paper, in the paper's order and numbering
    figures = ManuscriptFigures(df_postderivation)   #🟧 Figures 4–11
    return (figures,)


@app.cell
def _(EnhancedTemporary, cleaning, df_postderivation, mo, plots):
    #🟧🟧🟧 3.1 — Who is in the cohort?  Table 1, Figure 1
    _et = EnhancedTemporary(df_postderivation, plots)
    _selection = EnhancedTemporary.q1_selection(cleaning.load_raw("ICH_volumetry_excluded_coded.csv"))   #🟧 exclusions before the data file
    _et.q1(cleaning.row_filter_log, _selection)   #🟧 Table 1 and the patient flow (exclusion sheet + cleaning filters)
    mo.vstack([_et.q1_table_cohort(),             #🟧 Table 1: baseline characteristics
               _et.q1_plot_flow()])               #🟧 Figure 1: flow diagram of patient selection
    return


@app.cell
def _(IchAnalyses, df_postderivation, mo, plots):
    #🟧🟧🟧 3.2 — How do patients differ by neurological severity on admission?  Table 2a, Table 2b
    #🟧 always the GCS group, whatever TARGET is
    _awesome = IchAnalyses(df_postderivation, "GCS_group_admission", plots)
    _rows = _awesome.characteristics_by_severity()   #🟧 age, sex, IVH, infratentorial location, in-hospital death
    mo.vstack([mo.md("**Table 2a.** Patient characteristics by neurological severity on admission."),
               _rows["groups"],                      #🟧 n (%) or median (IQR); p Holm-adjusted, except mortality (unadjusted)
               _awesome.volume_by_severity_table(),  #🟧 both volumes, Kruskal–Wallis p, Holm across the two
               _awesome.marker_by_severity_table(),  #🟧 D-dimer, Kruskal–Wallis p (one test, no Holm)
               mo.md("**Table 2b.** Pairwise comparisons between neurological severity groups."),
               _rows["pairs"],
               _awesome.volume_by_severity_pairs(),
               _awesome.marker_by_severity_pairs()])
    return


@app.cell
def _(IchAnalyses, df_postderivation, figures, mo, plots):
    #🟧🟧🟧 3.3 — Volume, D-dimer and severity  Figures 4–6
    _awesome = IchAnalyses(df_postderivation, "GCS_group_admission", plots)
    mo.vstack([figures.figure_4(),                  #🟧 Figure 4: hematoma volume by GCS group
               figures.figure_5(),                  #🟧 Figure 5: D-dimer by GCS group
               _awesome.correlations_table(),       #🟧 Spearman ρ (bootstrap 95% CI), Holm p across the 5
               figures.figure_6()])                 #🟧 Figure 6: the same as dots + CIs
    return


@app.cell
def _(IchAnalyses, cleaning, df_postderivation, figures, mo, plots):
    #🟧🟧🟧 3.4 — Which admission findings predict in-hospital death, and does D-dimer add anything?  Table 3a, 3b, Figure 7
    #🟧 always death, whatever TARGET is; own checkpoint in OUTPUT_THAT_WORKS/sections/died
    _awesome = IchAnalyses(df_postderivation, "died", plots)
    #_inf = _awesome.section_inference(cleaning, run=True)   #🟧🟧🟧 recalculate (first time, or after model changes)
    _inf = _awesome.section_inference(cleaning)              #🟧🟧🟧 reuse saved results
    mo.vstack([_awesome.death_table_show(_inf),       #🟧 Table 3a (alone) and Table 3b (adjusted) side by side
               _awesome.death_added_value_show(_inf), #🟧 added value of D-dimer: ΔAUC, LR p, Holm p (in the text)
               figures.figure_7(_inf),                #🟧 Figure 7: adjusted odds ratios, both models
               _awesome.model_specification(_inf, _awesome.DEATH_MODELS)])   #🟧 Supplementary Table S1, part A (death)
    return


@app.cell
def _(EnhancedTemporary, IchAnalyses, df_postderivation, figures, mo, plots):
    #🟧🟧🟧 3.5 — Do the two methods, and two readers, measure the same volume?  Figure 8, Table S3, Figure S1
    _awesome = IchAnalyses(df_postderivation, "died", plots)   # agreement does not use the outcome
    _et = EnhancedTemporary(df_postderivation, plots)
    _et.q2_readers()                                 #🟧 ICC(2,1) + ratio Bland–Altman per method, reader 2 / reader 1
    mo.vstack([_awesome.agreement_check(),           #🟧 median difference, Wilcoxon, ρ, mean ratio, limits (in the text)
               figures.figure_8(),                   #🟧 Figure 8: ratio Bland–Altman
               _et.q2_table_readers(),               #🟧 Supplementary Table S3: inter-reader agreement
               _et.q2_plot_readers()])               #🟧 Supplementary Figure S1: (a) ABC/2, (b) semi-automatic
    return


@app.cell
def _(IchAnalyses, cleaning, df_postderivation, figures, mo, plots):
    #🟧🟧🟧 3.6 — What is independently linked to worse neurological severity?  Table 4, Figure 9, Tables S1–S2
    #🟧 own checkpoint in OUTPUT_THAT_WORKS/sections/GCS_group_admission
    _awesome = IchAnalyses(df_postderivation, "GCS_group_admission", plots)
    #_inf = _awesome.section_inference(cleaning, run=True)   #🟧🟧🟧 recalculate (first time, or after model changes)
    _inf = _awesome.section_inference(cleaning)              #🟧🟧🟧 reuse saved results
    mo.vstack([mo.md("**Table 4.** Proportional-odds models of the GCS group (OR per SD, Brant p, step ORs)."),
               _awesome.paper_models(_inf.proportional_odds, _awesome.SEVERITY_MODELS),   #🟧 Table 4
               _awesome.added_value(_inf),           #🟧 added value of D-dimer: ΔC-index, LR p, Holm p (in the text)
               figures.figure_9(_inf),               #🟧 Figure 9: adjusted odds ratios, both models
               _awesome.model_specification(_inf, _awesome.SEVERITY_MODELS),   #🟧 Supplementary Table S1, part B (GCS group)
               _awesome.severity_univariable_table()])   #🟧 Supplementary Table S2
    return


@app.cell
def _(IchAnalyses, df_postderivation, figures, mo, plots):
    #🟧🟧🟧 3.7 — Which volume discriminates better on its own?  Table 5, Figure 10
    _awesome = IchAnalyses(df_postderivation, "GCS_group_admission", plots)
    _death = IchAnalyses(df_postderivation, "died", plots)
    mo.vstack([_death.roc_compare(),                 #🟧 Table 5, mortality row: AUC, DeLong
               _awesome.roc_compare(),               #🟧 Table 5, GCS rows: C-index (one test, Holm p = p) and AUC at GCS ≤ 12 and ≤ 8
               _awesome.roc_cutoffs(),               #🟧 Youden cut-offs (in the text)
               figures.figure_10()])                 #🟧 Figure 10: discrimination of volume alone
    return


@app.cell
def _(IchAnalyses, df_postderivation, figures, mo, plots):
    #🟧🟧🟧 3.8 — Does IVH change the agreement, or the link between volume and outcome?  Figure 11
    _death = IchAnalyses(df_postderivation, "died", plots)
    _gcs = IchAnalyses(df_postderivation, "GCS_group_admission", plots)
    mo.vstack([_death.ivh_agreement(modifier="IVH"),     #🟧 limits per group, mean-ratio and spread tests
               _death.ivh_interaction(modifier="IVH"),   #🟧 volume × IVH interaction for death (in the text)
               _gcs.ivh_interaction(modifier="IVH"),     #🟧 volume × IVH interaction for the GCS group (in the text)
               figures.figure_11()])                     #🟧 Figure 11: agreement without and with IVH
    return


if __name__ == "__main__":
    app.run()
