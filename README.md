# ABC/2 versus semi-automatic CT volumetry in spontaneous ICH: analysis code

Statistical analysis for the article *ABC/2 Versus Semi-Automatic CT Volumetry in Spontaneous Intracerebral
Hemorrhage: Agreement and Associations with Neurological Severity and In-Hospital Mortality* (Mazule, Zālīte,
Zaguzovs, Eraslan, Balodis; submitted to *Diagnostics*).

The cohort is 123 adults with spontaneous intracerebral hemorrhage (ICH). The code compares ABC/2 and
semi-automatic hematoma volumes, relates each to neurological severity and in-hospital death, and tests
whether admission D-dimer adds to the models for both outcomes.

🔒 Patient data are not in this repository. They are available from the corresponding author on reasonable
request with approval of the ethics committee. With the data in place, the notebook reproduces every table and
figure of the paper.

The models are for research and need external validation before any clinical use.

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
flowchart LR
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

Python 3.14.10 with pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, statsmodels 0.15.0, scikit-learn 1.9.1,
matplotlib 3.11.2 and marimo 0.26.1. Tests are two-sided at α = 0.05; p values are Holm-adjusted where listed
under Multiple testing. The analyzed cohort has no missing values, so nothing is imputed. One patient was
admitted twice; the later admission is excluded. Every bootstrap uses 1000 resamples of the patients and seed
20260801 unless stated otherwise. Reporting follows STROBE and TRIPOD+AI.

### Cohort and severity groups (Table 1, Tables 2a and 2b, Figures 4 and 5)

Continuous values are median (IQR), yes/no values n (%). Across the three GCS groups: Kruskal–Wallis test for
continuous values; for yes/no values, Pearson χ² without continuity correction, or the Fisher–Freeman–Halton
exact test when an expected count is below 5. Pairs of groups: Mann–Whitney U test (continuous) or Fisher's
exact test (yes/no). Trend across the ordered groups: Spearman ρ with a percentile bootstrap 95% CI (resamples
containing one group only are skipped). The difference in ρ between the two methods uses the same resamples
for both; its p is twice the smaller share of differences on either side of 0.

### Agreement between methods and readers (Figure 8, Supplementary Table S3 and Figure S1)

Ratio Bland–Altman on r = ln(semi-automatic / ABC/2): mean ratio exp(mean r) with a t-based 95% CI; limits of
agreement exp(mean r ± 1.96 SD), with exact 95% CIs from the noncentral t distribution (Carkeet, 2015).
Patients with 0 mL by either method are left out of the ratio analyses, where the ratio is undefined. Paired
difference (all patients): Wilcoxon signed-rank test. Proportional bias, i.e. whether the gap between methods
grows with hematoma size: Spearman ρ of the ln ratio with mean volume.

Readers, per method: ICC(2,1) (two-way random effects, absolute agreement, single rater) on mL and on ln
volume (patients with 0 mL by either reader left out of both), with a percentile bootstrap 95% CI (2000
resamples, seed 20261207), and the same ratio Bland–Altman, reader 2 / reader 1.

### D-dimer correlations (Figure 6)

Spearman ρ with a percentile bootstrap 95% CI, the same resamples for every row.

### Models (Tables 3a, 3b and 4, Figures 7 and 9, Supplementary Tables S1 and S2)

Death: logistic regression. GCS group: proportional-odds (cumulative logit) regression. Each finding is first
tested alone (univariable), then in two multivariable models per outcome that differ only in the volume
method: age, sex, hematoma volume, IVH and D-dimer, plus admission GCS in the death models only (in the
GCS-group models, GCS is the outcome). Events per variable (EPV): 52 deaths / 6 ≈ 9; smallest GCS group
22 / 5 ≈ 4.

Continuous predictors are standardized, so each OR is per SD. Hematoma volume and D-dimer are right-skewed and
enter as ln(value + 1); the + 1 keeps 0 mL defined. Multivariable p values and 95% CIs use the Wald statistic
on a t distribution with n minus the number of estimated parameters (intercept or cut-points included) as
degrees of freedom; univariable fits use the Wald z. Multivariable p values are not Holm-adjusted. Predictors
are dropped one at a time while any variance inflation factor exceeds 5.

Logistic models switch from maximum likelihood to Firth's penalized likelihood (FLIC intercept) when the
full-data fit fails (no convergence, a non-finite or zero SE, or separation) or when more than 5% of the
bootstrap refits fail. Proportional-odds models are always fitted by maximum likelihood; their assumption is
checked with the Brant test (variance from 200 bootstrap refits where the analytic covariance is not positive
definite). Infratentorial hemorrhage (3 patients) has an empty cell against the GCS groups, so its OR is not
estimable in Supplementary Table S2; it is in no multivariable model. Models with raw volume (mL) are a sensitivity
analysis, not reported in the tables.

### Internal validation

Bootstrap optimism correction (Harrell). Each resample refits the model; optimism is the mean of (performance
on the resample − performance on the original patients); corrected = apparent − optimism. Resamples missing an
outcome level, or whose refit fails, are skipped. The 95% CI of a corrected measure scores the full-data model
on the same resamples (percentile) and is shifted by the optimism. Death models: AUC, Brier score and
calibration slope. GCS-group models: C-index, plus AUC and calibration slope at each step of the ordered
outcome (GCS ≤ 12 vs 13–15 and GCS ≤ 8 vs 9–15). The paper reports the corrected AUC and C-index with the
added value of D-dimer; the notebook's INFERENTIAL AND MULTIVARIATE cells show every measure.

### Added value of D-dimer (text)

Each multivariable model is refitted by maximum likelihood with and without D-dimer: likelihood-ratio test,
and the change in optimism-corrected AUC (C-index for the GCS group) on the resamples shared by both models.
Its 95% CI applies both full-data fits, unchanged, to the same resamples and is then shifted by the difference
in optimism.

### Discrimination of each volume alone (Table 5, Figure 10)

Death and each GCS step: AUC with a DeLong 95% CI (logit scale); the two methods compared by the DeLong test.
GCS group: Harrell's C-index (tied scores count ½) with a percentile bootstrap 95% CI; the two methods
compared by paired bootstrap, p as for the difference in ρ above. Youden cut-offs in mL for each method and
outcome (positive = volume ≥ cut-off), with Wilson 95% CIs for sensitivity and specificity, and a 95% CI for
the cut-off from re-picking it in every resample (percentile).

### Intraventricular hemorrhage (Figure 11, text)

Interaction: volume, IVH and volume × IVH alone in a logistic or proportional-odds model; the interaction is
tested by likelihood ratio, 1 df (Wald for a Firth fit, death models only). ORs are per doubling of
(volume + 1 mL); the raw-volume version gives them per 10 mL. Agreement: ratio Bland–Altman within each IVH group; the
difference in mean ratio by linear regression of the ln ratio on IVH, adjusted for ln mean volume; the
difference in spread by the Brown–Forsythe test on the residuals of that regression without IVH.

### Multiple testing

p values are Holm-adjusted within each family:

- Table 2a: age, sex, IVH and infratentorial location together; the two volumes together. D-dimer is one test;
  mortality is shown unadjusted.
- Table 2b: the three pairs of each row; the two volume rows together (six tests).
- Table 3a: across rows.
- D-dimer correlations (Figure 6): across rows.
- Added value of D-dimer and the IVH interaction: the ABC/2 and the semi-automatic test together, per outcome
  (two tests each).
- IVH and agreement: the mean-ratio and the spread test together.
- Table 5: the C-index comparison on the GCS group is the single primary test, unadjusted. The mortality and
  threshold rows are secondary and unadjusted.
- Raw-volume rows are sensitivity analyses and unadjusted.

## 🗺️ Where each table and figure comes from

The notebook's Results cells follow the paper's order.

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
