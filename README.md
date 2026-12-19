# Ylivertainen: ICH volumetry analysis code

This repository holds the statistical analysis of the article *ABC/2 Versus Semi-Automatic CT Volumetry
in Spontaneous Intracerebral Hemorrhage: Agreement and Associations with Neurological Severity and
In-Hospital Mortality* (submitted to *Diagnostics*). The study itself, its questions and a map from each
notebook cell to the paper's tables and figures are in `studies/ICH-volumetry/README.md`.

The code has two parts. `heavy_machinery/` is a general statistics pipeline: a spreadsheet goes in, and a
cleaned cohort, association tests, pooled logistic and proportional-odds models with internal validation,
and cut-points come out. `studies/ICH-volumetry/` holds this study's notebook, its settings and the
analyses the pipeline does not do (in `awesome_recode.py`).

Patient data are not included. The coded data files and all results (`OUTPUT_THAT_WORKS/`) are git-ignored;
the only data file in the repository is an invented test cohort (see Tests).

This is research code, not clinical decision support. The models need external validation in an
independent cohort before any clinical use.

## Layout

```
heavy_machinery/                 the pipeline, shared by every study
tests/                           pipeline tests
.github/workflows/checks.yml     lint and pipeline tests on every push
pyproject.toml, uv.lock          Python packages, pinned
renv.lock                        R packages, pinned (MICE only)
studies/ICH-volumetry/
├── ich_semiVSmanual.py          marimo notebook: inputs, order of the steps, displays
├── library_of_stones/           everything specific to this study
│   ├── column_rename_map.json   sheet header → English column name
│   ├── end_schema.py            each column's type, levels and recoding
│   ├── derivations.py           derived columns
│   ├── models.py                predictors, model sets, log scale, Holm families
│   ├── pandera_valid.py         final type and range checks
│   └── settings.py              seeds and model-fitting limits (VIF, Firth)
├── awesome_recode.py            this study's analyses and the paper's figures
├── tests/                       study tests
├── ICH_volumetry_*coded.csv     git-ignored; coded cohort and excluded patients (not shared)
└── OUTPUT_THAT_WORKS/           git-ignored; saved results with checkpoints
```

The pipeline reads the study's settings from `library_of_stones/` and writes results to its `OUTPUT_THAT_WORKS/`.

## Install

Python 3.14. `uv.lock` pins every Python package, and [uv](https://docs.astral.sh/uv/) installs them into
`.venv/`:

```bash
git clone https://github.com/DrAndrushka/spontICH-volumetry.git
cd spontICH-volumetry
uv sync --frozen
```

R is needed only for multiple imputation (MICE), which this study does not use; only the end-to-end pipeline test needs it. To install R and
the pinned R packages:

```bash
# macOS: brew install r   (or download from https://cran.r-project.org)
Rscript -e 'install.packages("renv", repos="https://cloud.r-project.org"); renv::restore(library = .libPaths()[1], prompt = FALSE)'
```

| Component | Tested | Minimum |
|-----------|--------|---------|
| R         | 4.6.1  | ≥ 4.1   |
| `mice`    | 3.20.0 | ≥ 3.16  |
| `jsonlite`| 2.0.0  | ≥ 1.8   |

Each MICE run records the R package versions it used.

## Run the study

```bash
VENV=$PWD/.venv/bin
cd studies/ICH-volumetry
$VENV/marimo edit ich_semiVSmanual.py
```

## Tests

```bash
.venv/bin/python -m pytest -m "not realdata"                     # the pipeline tests, no patient data
.venv/bin/python heavy_machinery/300_spartans/run_spartans.py     # every stage end to end, needs R (about 30 s)
VENV=$PWD/.venv/bin; cd studies/ICH-volumetry && $VENV/python -m pytest   # the ICH study tests
```

The pipeline is tested on 300 spartans (`heavy_machinery/300_spartans/`), an invented study of 300
made-up patients and invented literature models. Its one file, `300_spartans.xlsx`, holds the awkward
cases of real spreadsheets (text-coded numbers, decimal commas, mixed dates, missing-value tokens, rule
breaks), listed in `CASES` in `make_spartans.py`. The end-to-end run uses 3 imputations, 10 cycles and 200 resamples. GitHub runs
the unused-import check and the pipeline tests on every push, and the end-to-end run when started by hand
(`.github/workflows/checks.yml`).

## Pipeline stages

This study uses cleaning, missingness, validation, descriptive, association and model stages; not MICE or
cut-points.

| Stage | File |
|---|---|
| Cleaning: rename, schema, rules, year filter, row filters, derivations, flowchart | `heavy_machinery/cleaning.py` |
| Missingness classification and policy | `heavy_machinery/missingness.py` |
| Mixed-type MICE in R | `heavy_machinery/mice.py`, `heavy_machinery/scripts/run_mice.R` |
| Final type checks | `heavy_machinery/validation.py` |
| Descriptive analysis | `heavy_machinery/dda.py` |
| Association tests and diagnostic accuracy for a yes/no or ordered outcome, Holm per family | `heavy_machinery/eda.py` |
| Pooled logistic and proportional-odds models, model selection, bootstrap validation, model comparison, checkpoints | `heavy_machinery/inferential_multivariate.py` |
| Cut-points: shape of the link, zeros, cut-offs, stability, usefulness, zones | `heavy_machinery/cutpoint.py` |
| Comparison of two runs' results | `heavy_machinery/compare_runs.py` |
| Graphs and tables of the pipeline stages (the paper's figures are drawn in `awesome_recode.py`) | `heavy_machinery/design/`, rules in `heavy_machinery/design/DESIGN.md` |

Every family of P values is Holm-adjusted. Models report odds ratios and are validated by bootstrap
optimism correction; imputed data are pooled with Rubin's rules. Saved results are shown without
refitting, and results saved by older code are refused.

## License and citation

MIT, see `LICENSE`. If you use this code, please cite the article (reference to be added on publication).
