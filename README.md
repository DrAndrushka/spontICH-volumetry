# ABC/2 versus semi-automatic CT volumetry in spontaneous ICH: analysis code

Statistical analysis for the article *ABC/2 Versus Semi-Automatic CT Volumetry in Spontaneous Intracerebral
Hemorrhage: Agreement and Associations with Neurological Severity and In-Hospital Mortality* (Mazule, Zālīte,
Zaguzovs, Eraslan, Balodis; submitted to *Diagnostics*).

The cohort is 123 adults with spontaneous intracerebral hemorrhage (ICH). The code compares ABC/2 and
semi-automatic hematoma volumes, relates each to neurological severity and in-hospital death, and tests
whether admission D-dimer adds to the models for both outcomes. The models are for research and need external
validation before any clinical use.

🔒 Patient data are not in this repository. They are available from the corresponding author on reasonable
request with approval of the ethics committee. With the data in place, the notebook reproduces every table and
figure of the paper.

## 🩺 Study

- **Setting:** a tertiary care hospital, admissions 2020–2025, identified by ICD-10 I61–I62.
- **Imaging:** admission non-contrast CT, 64-slice, 2.5 mm reconstructions. Each intraparenchymal hematoma
  (intraventricular blood not included) was measured with the ABC/2 formula and by semi-automatic segmentation
  in Sectra IDS7 (Sectra AB, Linköping, Sweden).
- **Readers:** a radiology resident measured all patients (reader 1); an experienced radiologist repeated both
  measurements in all patients (reader 2). Both were blinded to outcome and to each other.
- **Ethics:** approved by the Ethics Committee for Clinical Research of the Riga Stradiņš University
  Development Society (2-PĒK-4/936/2025, 15 September 2025); consent waived.
- **Primary outcome:** neurological severity on admission (`GCS_group_admission`), an ordered group: mild (GCS
  13–15), moderate (9–12) or severe (≤ 8). GCS ≤ 12 and GCS ≤ 8 are also analyzed as yes/no outcomes (the two
  steps of the ordered group).
- **Secondary outcome:** in-hospital death (`died`), taken from the discharge record, where a GCS of 0 codes
  death.

The analysis asks:

1. Does each volume rise with neurological severity, and do the two methods track it equally well?
2. Do ABC/2 and semi-automatic segmentation give the same volume, and do two readers?
3. Which admission findings are independently linked to a worse GCS group and to in-hospital death?
4. Does D-dimer add to those models?
5. Which volume method, alone, better discriminates severity and in-hospital death?
6. Does intraventricular hemorrhage (IVH) change the agreement between methods, or the link between volume and
   outcome?

## 🔄 Workflow

```mermaid
flowchart TD
    A[Coded spreadsheet] --> B[Cleaning<br/>rename, schema, rules,<br/>row filters]
    B --> C[Missingness,<br/>derived columns,<br/>final type checks]
    C --> D[Description and<br/>association tests<br/>not used in the paper]
    C --> E[Models<br/>fit, bootstrap validation,<br/>saved with a checkpoint]
    C --> F[Study analyses<br/>awesome_recode.py]
    E --> F
    F --> G[Paper tables<br/>and figures]
```

The marimo notebook `studies/ICH-volumetry/ich_semiVSmanual.py` runs these steps in order. The cleaning,
check, description and model steps use the shared pipeline in `heavy_machinery/`, which reads this study's
settings from `studies/ICH-volumetry/library_of_stones/`. Fitted models are saved once and reused; saved
results are refused if the data, the models or the code have changed since. The study analyses
(`awesome_recode.py`) build every number and figure the paper reports.

## 📊 Statistical methods

Python 3.14.10 with pandas, NumPy, SciPy, statsmodels and scikit-learn (versions pinned in `uv.lock`). Tests are
two-sided at α = 0.05.

| Purpose | Method |
|---|---|
| Summaries | Median (IQR); n (%) |
| Three or more groups | Kruskal–Wallis; χ² without continuity correction, or Fisher–Freeman–Halton exact test when an expected count is below 5 |
| Two groups | Mann–Whitney U; Fisher's exact test |
| Paired values | Wilcoxon signed-rank test |
| Correlation and trend | Spearman ρ with percentile bootstrap 95% CI |
| Agreement | Ratio Bland–Altman (log scale) with exact CIs for the limits of agreement (noncentral t); ICC(2,1), absolute agreement |
| Binary outcome | Logistic regression; Firth penalized likelihood (FLIC) when maximum likelihood fails |
| Ordered outcome | Proportional-odds (cumulative logit) regression; Brant test |
| Predictor scale | Right-skewed predictors as ln(x + 1); continuous predictors standardized (OR per SD) |
| Collinearity | Stepwise removal while any VIF exceeds 5 |
| Model p values and CIs | Wald (t distribution in multivariable models) |
| Added value of a predictor | Likelihood-ratio test; change in optimism-corrected AUC or C-index |
| Internal validation | Bootstrap optimism correction (Harrell): AUC, C-index, Brier score, calibration slope |
| Discrimination | AUC with DeLong CI and test; Harrell's C-index; Youden cut-off with Wilson CIs |
| Interaction | Product term, likelihood-ratio test |
| Equal spread | Brown–Forsythe test |
| Multiple testing | Holm within each family (families in `library_of_stones/models.py`) |
| Bootstrap | 1000 resamples (2000 for ICC) with fixed seeds |

## 🗺️ Where each table and figure comes from

| Notebook cell | Paper |
|---|---|
| 3.1 Who is in the cohort? | Table 1, Figure 1 |
| 3.2 How do patients differ by neurological severity? | Tables 2a and 2b |
| 3.3 Volume, D-dimer and severity | Figures 4, 5 and 6 |
| 3.4 Which admission findings predict in-hospital death? | Tables 3a and 3b, Figure 7, Supplementary Table S1 (part A), added value of D-dimer (text) |
| 3.5 Do the two methods, and two readers, measure the same volume? | Figure 8, Supplementary Table S3, Supplementary Figure S1, agreement numbers (text) |
| 3.6 What is independently linked to worse neurological severity? | Table 4, Figure 9, Supplementary Tables S1 (part B) and S2, added value of D-dimer (text) |
| 3.7 Which volume discriminates better on its own? | Table 5, Figure 10, Youden cut-offs (text) |
| 3.8 Does IVH change the agreement or the link with outcome? | Figure 11, agreement with and without IVH and interaction tests (text) |

Figures 2 and 3 are CT images and are not produced by code.

## ▶️ Install and run

[uv](https://docs.astral.sh/uv/) installs the pinned Python packages (`uv.lock`) into `.venv/`:

```bash
git clone https://github.com/DrAndrushka/spontICH-volumetry.git
cd spontICH-volumetry
uv sync --frozen
VENV=$PWD/.venv/bin
cd studies/ICH-volumetry
$VENV/marimo edit ich_semiVSmanual.py
```

The notebook reads two coded files in `studies/ICH-volumetry/` (study IDs in place of personal codes; no free
text, dates or times):

- `ICH_volumetry_coded.csv`, the cohort: 124 rows, one patient twice. Columns as in
  `library_of_stones/column_rename_map.json`; `Patient_ID` is the study ID.
- `ICH_volumetry_excluded_coded.csv`, the excluded patients, for the flow diagram (Figure 1): the year and
  `AxBxC/2 ml`, `semi automatic bez IVH`, `D dimēri iestājoties` and `GKS iestājoties`. Patients with no
  volume count as volumetry not done; with a volume but no D-dimer or GCS, as not recorded. The sheet has no
  reason column, so the remaining excluded patients are counted as traumatic hemorrhage, the reason the
  manuscript reports for them.

On a first run, or after a change to the models, switch three cells (one in step 1, two in step 2) from reuse
to refit, run, then switch them back:

1. INFERENTIAL AND MULTIVARIATE: uncomment `inference.run()` and comment out `inference.load()`.
2. Cells 3.4 (death) and 3.6 (GCS group): uncomment the `section_inference(cleaning, run=True)` line and
   comment out the line below it.

Results go to `studies/ICH-volumetry/OUTPUT_THAT_WORKS/`. A full refit takes about 1.5 minutes on 8 cores.

R is not needed to reproduce the paper. Only the end-to-end pipeline test and the MICE and sample-size tests
use it; they are skipped without R. Run the commands below and under Tests from the repository root:

```bash
# macOS: brew install r   (or download from https://cran.r-project.org)
Rscript -e 'install.packages("renv", repos="https://cloud.r-project.org"); renv::restore(library = .libPaths()[1], prompt = FALSE)'
```

Tested with R 4.6.1, `mice` 3.20.0 and `jsonlite` 2.0.0 (pinned in `renv.lock`).

## 🧪 Tests

```bash
.venv/bin/python -m pytest -m "not realdata"                     # pipeline tests, no patient data
.venv/bin/python heavy_machinery/300_spartans/run_spartans.py     # every stage end to end, needs R (about 30 s)
VENV=$PWD/.venv/bin; cd studies/ICH-volumetry && $VENV/python -m pytest   # study tests (formulas, D-dimer added value)
```

The pipeline is tested on 300 spartans (`heavy_machinery/300_spartans/`), an invented cohort of 300 made-up
patients. Its one file, `300_spartans.xlsx`, holds the awkward cases of real spreadsheets (text-coded numbers,
decimal commas, mixed dates, missing-value tokens, rule breaks), listed in `CASES` in `make_spartans.py`.
GitHub runs the unused-import check, the pipeline tests and the study tests on every push, and the
300-spartans end-to-end run when started by hand (`.github/workflows/checks.yml`).

## 📁 Layout

```
heavy_machinery/                 the shared pipeline
tests/                           pipeline tests
studies/ICH-volumetry/
├── ich_semiVSmanual.py          marimo notebook: inputs, order of the steps, displays
├── awesome_recode.py            this study's analyses and the paper's figures
├── library_of_stones/           this study's settings
│   ├── column_rename_map.json   sheet header → English column name
│   ├── end_schema.py            each column's type, levels and recoding
│   ├── derivations.py           derived columns
│   ├── models.py                predictors, models, log scale, Holm families
│   ├── pandera_valid.py         final type and range checks
│   └── settings.py              seeds and model-fitting limits (VIF, Firth)
├── tests/                       study tests
├── ICH_volumetry_*coded.csv     not shared (git-ignored)
└── OUTPUT_THAT_WORKS/           saved results (git-ignored)
pyproject.toml, uv.lock          Python packages, pinned
renv.lock                        R packages, pinned (tests only)
```

## ⚙️ Pipeline stages

The stages this study uses:

| Stage | File |
|---|---|
| Cleaning: rename, schema, rules, row filters, patient flow; derived columns (run after missingness) | `heavy_machinery/cleaning.py` |
| Missingness classification and policy | `heavy_machinery/missingness.py` |
| Final type checks | `heavy_machinery/validation.py` |
| Descriptive analysis | `heavy_machinery/dda.py` |
| Association tests for a yes/no or ordered outcome, Holm per family | `heavy_machinery/eda.py` |
| Logistic and proportional-odds models, bootstrap validation, checkpoints | `heavy_machinery/inferential_multivariate.py` |
| Pipeline tables and graphs (the paper's figures are drawn in `awesome_recode.py`) | `heavy_machinery/design/` |

## 📄 License and citation

MIT, see `LICENSE`. If you use this code, please cite the article (reference to be added on publication).
