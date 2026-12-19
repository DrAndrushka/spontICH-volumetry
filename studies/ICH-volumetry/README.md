# Spontaneous ICH volumetry

Analysis code for the article *ABC/2 Versus Semi-Automatic CT Volumetry in Spontaneous Intracerebral
Hemorrhage: Agreement and Associations with Neurological Severity and In-Hospital Mortality*
(Mazule, Zālīte, Zaguzovs, Eraslan, Balodis; submitted to *Diagnostics*).

The cohort is 123 adults with spontaneous intracerebral hemorrhage (ICH). Each intraparenchymal hematoma
(IVH excluded) was measured on the admission CT with the ABC/2 formula and with semi-automatic segmentation. The code compares
the two volumes, relates each to neurological severity and in-hospital death, and tests whether
admission D-dimer adds prognostic value.

Patient data are not in this repository. The coded data files and `OUTPUT_THAT_WORKS/` are git-ignored. The
data are available from the corresponding author on reasonable request with approval of the ethics
committee.

## Outcomes and questions

- Neurological severity on admission (`GCS_group_admission`), the primary outcome: an ordered group,
  mild (GCS 13–15), moderate (9–12) or severe (≤ 8). GCS ≤ 12 and GCS ≤ 8 are secondary yes/no outcomes.
- In-hospital death (`died`), the secondary outcome. Coded from the discharge GCS, recorded as 0 for
  patients who died.

The analysis asks:

1. Does each volume rise with neurological severity, and do the two methods track it equally well?
2. Do ABC/2 and semi-automatic segmentation give the same volume (ratio Bland–Altman), and do two readers?
3. Which admission findings are independently linked to a worse GCS group (proportional-odds models) and
   to in-hospital death (logistic models)?
4. Does D-dimer add to those models (likelihood-ratio test, change in AUC or C-index)?
5. Does either volume discriminate better on its own (DeLong test, paired bootstrap C-index)?
6. Does intraventricular hemorrhage (IVH) change the agreement between methods, or the link between
   volume and outcome?

Hematoma volume and D-dimer enter the models as ln(value + 1), per SD; versions with volume in mL are
fitted as a sensitivity analysis and not shown. Every model is validated internally by bootstrap optimism
correction (1000 resamples, seed 20260801). The analysed cohort has no missing values, so MICE is not used.
Reporting follows the STROBE and TRIPOD+AI statements.

P values are Holm-adjusted within each family:

- Table 2a: the four characteristics together; the two volumes together; D-dimer is one test; mortality
  unadjusted.
- Table 2b: the three pairs of each row; the two volume rows together (six tests).
- Table 3a and the correlations (Figure 6): across rows.
- Added value of D-dimer, IVH interaction, IVH and agreement: `HOLM_FAMILIES` in `library_of_stones/models.py`.
- Table 5: one test (methods compared on the primary outcome), no adjustment; mortality and threshold rows
  are secondary, unadjusted.

## Where each table and figure comes from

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

## Files

| What | Where |
|---|---|
| Notebook (marimo): inputs, order of the steps, displays | `ich_semiVSmanual.py` |
| Analyses the shared pipeline does not do: method comparison, agreement, correlations, cut-offs, added value of D-dimer, IVH interaction, the paper's figures | `awesome_recode.py` |
| Column names, schema, derived columns, final checks | `library_of_stones/column_rename_map.json`, `end_schema.py`, `derivations.py`, `pandera_valid.py` |
| Predictors, models and Holm families | `library_of_stones/models.py` |
| Study tests | `tests/` |
| Shared pipeline stages | the root `README.md` |

Added value of D-dimer: each model with D-dimer has a twin without it (`ADDED_VALUE_OF` in `models.py`),
validated on the same bootstrap draws; `awesome_recode.added_value_pairs()` pairs them for the
likelihood-ratio test and the change in discrimination.

## Run

Install once from the repository root (see the root `README.md`), then from the root:

```bash
VENV=$PWD/.venv/bin
cd studies/ICH-volumetry
$VENV/marimo edit ich_semiVSmanual.py
```

The notebook reads two coded files in this folder (not shared; study IDs in place of personal codes; no free
text, dates or times):

- `ICH_volumetry_coded.csv`, the cohort: 124 rows (two rows are one patient, so the duplicate check leaves
  123), the columns named in `library_of_stones/column_rename_map.json`. `Patient_ID` is the study ID.
- `ICH_volumetry_excluded_coded.csv`, the excluded patients, for the flow diagram (Figure 1): the year and
  `AxBxC/2 ml`, `semi automatic bez IVH`, `D dimēri iestājoties` and `GKS iestājoties`. Patients with no volume
  count as volumetry not done; with a volume but no D-dimer or GCS, as not recorded. The sheet has no reason
  column, so `q1_selection` counts the remaining excluded patients as traumatic hemorrhage, the reason the
  manuscript reports for them.

The cells before RESULTS run the shared pipeline (cleaning, data description, exploratory analysis); the paper's
numbers come from the RESULTS cells 3.1 to 3.8. Models are fitted once and saved; later runs reuse them. On a
first run, or after a change to the models, switch three cells from reuse to refit, then back:

1. INFERENTIAL AND MULTIVARIATE: uncomment `inference.run()` and comment out `inference.load()`.
2. Cell 3.4 (death) and cell 3.6 (GCS group): uncomment the `section_inference(cleaning, run=True)` line and
   comment out the line below it.

Saved results are refused when the data, the models or the pipeline code have changed since they were saved.
Outputs go to `OUTPUT_THAT_WORKS/`. A full refit takes about 1.5 minutes on 8 cores.

Study tests, from this folder:

```bash
$VENV/python -m pytest
```

## License and citation

MIT, see `LICENSE` in the repository root. If you use this code, please cite the article (reference to be
added on publication).
