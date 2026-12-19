"""300 spartans: a small run of the whole machinery on the fixed invented file, real R MICE included.

Every stage in order: cleaning, missingness, derivations, validation, DDA, EDA, MICE (m 3, 10 cycles,
nested check 200 resamples), inference (200 resamples), complete case, cut-point (200 resamples).
The numbers mean nothing; it checks that every stage runs end to end. Run it now and then, not every time.
Outputs go to a temporary folder (or the one given); no study and no patient file is touched.

    .venv/bin/python heavy_machinery/300_spartans/run_spartans.py [work_dir]
"""
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="300-spartans-"))
os.environ["YLIVERTAINEN_OUTPUT_ROOT"] = str(WORK / "OUTPUT_THAT_WORKS")  # read when heavy_machinery is imported
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path[:0] = [str(HERE), str(HERE.parents[1])]  # the spartans' library_of_stones, then the repo

from heavy_machinery.cleaning import YlivertainenCleaning  # noqa: E402
from heavy_machinery.cutpoint import YlivertainenCutpoint  # noqa: E402
from heavy_machinery.dda import YlivertainenDDA  # noqa: E402
from heavy_machinery.design import YlivertainenPlotStyle  # noqa: E402
from heavy_machinery.eda import YlivertainenEDA  # noqa: E402
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate  # noqa: E402
from heavy_machinery.mice import YlivertainenMICE  # noqa: E402
from heavy_machinery.missingness import YlivertainenMissingness  # noqa: E402
from heavy_machinery.validation import YlivertainenValidation  # noqa: E402
from library_of_stones.derivations import DERIVATIONS  # noqa: E402
from library_of_stones.pandera_valid import schema as pandera_valid  # noqa: E402

TARGET, M, MAX_ITER, RESAMPLES, CORES = "high_stage", 3, 10, 200, 8
MCAR = ["density", "lesion_volume", "halo_volume_cm3", "sign_l", "sign_i", "sign_n", "sign_m", "sign_k", "sign_j", "sign_p"]


def main():
    start = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    plots = YlivertainenPlotStyle(profile="general")

    cleaning = YlivertainenCleaning(table=str(HERE / "300_spartans.xlsx"))  # the fixed file, never rebuilt
    cleaning.df_postrename = cleaning.apply_rename()
    cleaning.apply_schema()
    cleaning.audit_duplicates(include_first=True, drop=False)
    cleaning.assert_rules([YlivertainenCleaning.DatasetRule(
        column_label="halo_volume_cm3", formula=lambda d: d["halo"].eq(0).fillna(False), expected_value=0,
        note="no halo means a halo volume of 0", active=True)])
    cleaning.apply_cohort_year_filter("entry_year", None)
    cleaning.apply_row_filters([
        cleaning.RowFilter(name="Stage known", keep=lambda d: d["stage"].notna(), note="No stage", active=True),
        cleaning.RowFilter(name="Visit known", keep=lambda d: d["visit_date"].notna(), note="No visit date", active=True),
        cleaning.RowFilter(name="Side known", keep=lambda d: d["side"].astype("string").isin(["right", "left", "midline"]),
                           note="Lesion elsewhere", active=True),
        cleaning.RowFilter(name="Adults", keep=lambda d: d["age"].ge(18).fillna(False), note="Younger than 18", active=True),
        cleaning.RowFilter(name="Primary", keep=lambda d: d["episode"].astype("string").eq("primary").fillna(False),
                           note="Recurrent or several", active=True),
    ])

    missingness = YlivertainenMissingness(cleaning.df_rowfiltered)
    missingness.analyze_missingness()
    missingness.apply_missingness_policy(mcar=MCAR, mar={}, mnar=[], structural={})
    df_postderivation = cleaning.apply_derivations(DERIVATIONS)
    YlivertainenValidation().pandera_validate(pandera_valid, df_postderivation)

    YlivertainenDDA(cleaning, plots=plots).generate_tables()
    eda = YlivertainenEDA(cleaning, target=TARGET, positive_class=True, plots=plots)
    eda.run()

    def make_mice():
        return YlivertainenMICE(cleaning, missingness=missingness, m=M, max_iter=MAX_ITER, target=TARGET,
                                positive_when={"halo_volume_cm3": "halo"},
                                nested_resamples=RESAMPLES, nested_m=1, nested_iter=MAX_ITER, cores=CORES)
    try:  # case one_value_sign: MICE must stop with its overview before R
        make_mice().run()
        raise AssertionError("MICE ran with sign P, which has one observed value")
    except ValueError as stop:
        assert "one observed value" in str(stop) and "Sign P" in str(stop), stop
        print(stop)
    # the study's choice here (what awesome_recode.py would do): its 3 gaps are "no", like every observed row
    cleaning.df_rowfiltered["sign_p"] = cleaning.df_rowfiltered["sign_p"].fillna(False)
    missingness = YlivertainenMissingness(cleaning.df_rowfiltered)
    missingness.apply_missingness_policy(mcar=[c for c in MCAR if c != "sign_p"], mar={}, mnar=[], structural={})
    df_postderivation = cleaning.apply_derivations(DERIVATIONS)
    YlivertainenValidation().pandera_validate(pandera_valid, df_postderivation)
    mice = make_mice()
    mice.run()
    imputed_frames = mice.load()

    inference = YlivertainenInferenceMultivariate(imputed_frames, cleaning, resamples=RESAMPLES, plots=plots,
                                                  target=TARGET, nested=mice.nested_imputations, cores=CORES)
    inference.run()
    results = inference.load()

    complete_case = YlivertainenInferenceMultivariate([mice.complete_cases], cleaning, resamples=RESAMPLES,
                                                      plots=plots, target=TARGET, cores=CORES)
    complete_case.output_root = complete_case.output_root / "complete_case"
    complete_case.run()
    complete_case.load()
    inference.missing_data_comparison(complete_case)

    cutpoint = YlivertainenCutpoint(df_postderivation, target=TARGET,
                                    columns=["density", "diameter_cm", "lesion_volume", "halo_volume_cm3", "halo_index"],
                                    eda=eda, plots=plots, rule_out_sensitivity=.9, rule_in_specificity=.9, zero_share=.10)
    cutpoint.run(imputed_frames=imputed_frames, n_boot=RESAMPLES, max_threshold=.65)

    assert len(imputed_frames) == M and len(results) and cutpoint.raw_tables, "a stage produced nothing"
    print(f"✅ 300 spartans: every stage ran in {time.time() - start:.0f} s → {WORK}")


if __name__ == "__main__":
    main()
