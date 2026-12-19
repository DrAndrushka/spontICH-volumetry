# Graph design guidelines

Research checked: 22 September 2026.

This document specifies graph appearance and the accompanying text for every
Ylivertainen study. There are two profiles. `general` is the house look; its whole look lives
in `general.py` and each section's graphs in its own `<section>/general.py` (see *Where the code
lives*). `neuroradiology` is a copy of every `general` file sized for one journal (see
*Neuroradiology profile*). A new profile is built by copying every `general` file as the example;
it covers DDA, EDA, and multivariate/inferential graphs.

## Where the code lives

| Graphs | File | Class |
| --- | --- | --- |
| Picks the profile and joins its files; holds no look | `style.py` | `YlivertainenPlotStyle` |
| The profile's own look: palette, fonts, labels, legends, saving, table and number formatting | `general.py` | `ProfileStyle` |
| Cleaning: the patient flowchart | `cleaning/general.py` | `CleaningDesign` |
| DDA: univariate, bivariate, trivariate | `dda/general.py` | `DDADesign` |
| Missing data, MICE convergence chains, observed vs imputed values | `missingness/general.py` | `MissingnessDesign` |
| EDA: per-predictor figures, proportion bars, raincloud | `eda/general.py` | `EDADesign` |
| Multivariate/inferential: forest, ROC, calibration, decision curve, model comparison and gain | `inferential/general.py` | `InferentialDesign` |
| Cut-point: step graphs and decision-curve panels | `cutpoint/general.py` | `CutpointDesign` |

`YlivertainenPlotStyle` in `style.py` combines the profile's class with its section classes.

**One route.** Every graph is drawn by the notebook's
`plots = YlivertainenPlotStyle(profile="general")` as `plots.plot_*(stage, …)`, from what the
stage calculated and saved; stage classes never draw. A section's graph is changed in its own
`<section>/general.py` and nowhere else. No file here calculates a statistic, and nothing here changes
matplotlib settings for the session: every figure is drawn inside `style_context()`.

**The `general` template.** SciencePlots (`science` + `nature`) with its serif font and LaTeX
replaced by Arial (mathtext in Arial too, so a citation superscript like et al$^{10}$ sets in the
body face), a closed box with inward ticks on all four sides, the `GENERAL` sizes, and embedded
fonts. Every public `plot_*` method is `@templated`: category axes and heatmaps carry no minor
ticks, and drawing code never hides a frame edge.

## Mandatory output rules

- **The title and explanatory figure legend must NEVER be part of the graph
  image.** Produce the graph, a title string, and a figure-legend string as
  three separate outputs. In the notebook, print the title beneath the graph
  and the figure legend beneath the title.
- Axes, panel letters, short group labels, data annotations, colour bars, and
  colour/symbol keys may appear inside the image. A colour/symbol key identifies
  visual encodings; it is not the explanatory figure legend.
- Keep titles and legends as editable text when placing graphs in manuscripts,
  posters, or slides. Never rasterise them into the graph. A host document's
  slide/page heading is separate from the generated figure title.
- Titles identify the variables, outcome, comparison, and analysis where needed;
  use neutral descriptions rather than claims of causation or superiority.
- Legends define the population, analysed denominator, missing-data handling,
  displayed summaries, intervals, reference lines, panels, abbreviations, and
  relevant statistical method. Distinguish observed, imputed, pooled, apparent,
  and validation-corrected results. Include only facts available from the analysis.
- A change of profile changes presentation, never cohort selection, estimates,
  transformations, tests, imputation, pooling, validation, or threshold selection.
  Missing curves, intervals, or metadata must be reported as unavailable. Do not
  calculate new inferential results inside a drawing function to fill a visual gap.

## Evidence and defaults

**Official** means a statement verified in the destination's own instructions.
**Best practice** means supported methodological or visual guidance, not journal
policy. **Project choice** means an operational choice within supported guidance, not an
empirically established optimum. The evidence table below states what sources
support, where they disagree, and what is deliberately not prescribed. A citation
supports the adjacent recommendation only; it does not validate every detail of
its graph recipe. Journal policy must not be inferred from another publisher's
house style. Chart assembly, category-to-colour assignment, and descriptive title
templates remain project choices, not external requirements.

Apply mandatory output rules, then the destination's verified requirements, then
the shared graph recipes. If a future official requirement
conflicts with the mandatory separation rule, flag the conflict; do not embed text
silently. Recheck submission specifications before final publication delivery.

No profile invents a destination-specific statistical convention where none was
found. The shared recipes are normative for every profile.

### Evidence for typography, geometry, and numerical choices

| Design decision | Evidence and its limit | Rule used here |
| --- | --- | --- |
| Journal lettering | Neuroradiology recommends 8–12 pt [S2]; Nature's own guide uses 5–7 pt [S17]. These are different house styles, not a universal optimal size. | Use 8–12 pt for Neuroradiology. Start at 9 pt as a project choice within the range; assess the final-sized graph. |
| Figure width and panel layout | Journal column widths come from production instructions; Nature's panel guide makes content and legibility determine panel size [S20]. | Size to the destination column or host container. No universal 0.75 aspect ratio, fixed row height, or fixed number of panels/rows/cells. |
| Stroke and marker sizes | Neuroradiology specifies a 0.3 pt minimum line width [S2]; the reviewed sources do not establish universal optimal marker diameters or cap sizes. | Start publication strokes at 0.5 pt (conservative project choice above that minimum), increase for visibility, and size markers/caps so endpoints remain readable. Use heavier strokes at presentation scale. Do not claim an exact diameter is research-mandated. |
| Opacity and overlap | Distribution and categorical plotting guidance supports transparent overlays, jitter, and separated panels [S21, S24]. | Tune opacity to expose overlap at final size; no universal 0.15/0.25/0.4 value. Keep estimate lines and interval boundaries distinct from faint fills. |
| Histogram bins | NumPy documents data-dependent estimators and shared edges; seaborn warns that bin size changes the visible shape [S21, S22]. | Preserve supplied bins. For a new display without edges, start with NumPy `auto` on the combined comparison sample, then inspect nearby bin widths before freezing the display choice. Never treat 15 bins as a general best practice. |
| Density smoothing | Seaborn describes bandwidth sensitivity and failures for discrete, bounded, or non-smooth distributions [S21]. | No fabricated minimum n, distinct-value count, or point-mass percentage. Density is optional and requires a defensible supplied method; omit it when assumptions are inappropriate. |
| Point sampling | Showing observations exposes distribution features; jitter/swarm layouts address overlap [S11, S24]. | Show all observations by default. No 500-point cap or outlier-enriched sample presented as representative. An explicitly requested sampled view must disclose selection and retain a full-data distribution. |
| Pagination and curve counts | Medium-specific clarity is supported [S5, S20]; the consulted sources do not prescribe six chains, eight rows, or 12 heatmap columns. | Split when minimum text size, distinct series, or unobstructed intervals cannot be maintained. Preserve complete results in continuation material. |
| Numerical precision | SAMPL asks for sensible precision, explicit denominators, and actual P values rather than NS [S25]. | Use precision justified by the measurement and uncertainty, with consistent formatting within a quantity. Do not force every ratio, AUC, and difference to an arbitrary decimal count. |
| Quantitative colour | Matplotlib specifically supports BrBG/RdBu for diverging lightness profiles and perceptually uniform sequential maps [S23]. | Use full BrBG for signed effects, viridis for ordered magnitudes, and numeric/symbol encodings for accessible interpretation. No saturation trimming. |

These are guidance and implementation criteria, not proof that an unrendered
figure is publication-ready. Some choices require checking the final figure;
this document does not invent precise constants where the evidence gives none.

## Shared appearance and statistical communication

### Colour and visual hierarchy

- White figure and axes backgrounds; black text; no gradients, 3-D effects, shadows or
  ornamental borders. Closed box with inward ticks on all four sides; no grid; reference
  lines a recipe specifies stay visible. Arial; text 8 pt, tick labels 7 pt; lines 1.2–1.3 pt;
  fonts embedded in PDF/SVG. [S5]
- **General palette (agreed 2026-12-08)**, in this order (`ProfileStyle.COLORS`): cacao pod
  `#CFA94F`, espresso `#7A6352`, dark teal `#4F7270`, pale sage `#C4CDB4`, rust `#A8664A`,
  pale blue `#BCCBD6`, plum `#6F5A73`, sand `#E1D2AE`. Light and dark alternate so neighbouring
  series stay apart in greyscale. Not significant: warm grey `#DAD4C6` for lines, `#8C8273` for
  text. Each series also gets its own dash or marker (`ProfileStyle.DASHES`).
- **Every panel shows n**: in the key for groups ("Group A (n = 42)"), else on the axis label,
  key title or panel title. Kaplan–Meier gets a number-at-risk table.
- **Nothing overlaps**: no text on text, on data, across a frame or off the figure; keys move to
  a clear spot or get headroom. Checked automatically (`tests/overlap_check.py`).
- Boxes: 18% fill and a median line in the series colour; points jittered, alpha 0.8.
- Bland–Altman: side histogram of the differences with a "1 SD" arrow; lines tagged
  "+1.96 SD / Bias / −1.96 SD" with values; the y axis names the direction ("Reader 2 − reader 1, mL");
  write SD as "spread (SD)" so it is not read as a mean.
- Never rely on hue alone. Pair categories with shape, dash, outline, or hatch.
  Keys name the group and symbol/line style. Avoid yellow as a thin line on white.
  Separate overlapping series into facets or continuation figures when their
  identities cannot be followed reliably; repeat references and keys. Never
  recycle an indistinguishable style. The limit depends on the data and medium. [S5, S20]
- Missingness: observed `#EEEEEE`, missing `#333333`; isolated gaps `#BBBBBB`
  with black outline, shared gaps `#333333`. These are distinct from numeric zero.
- Sequential numeric colour: `viridis`; signed numeric heatmaps: full `BrBG`
  centred on zero, with numeric annotations so colour is not the sole encoding.
  Matplotlib identifies BrBG as a good diverging option by its lightness profile;
  that does not guarantee every viewer can distinguish its hues. [S23] Do not truncate its range for
  stronger saturation. Avoid rainbow and red–green maps. [S7]
- Forest estimates and intervals have equal ink regardless of P value or whether
  an interval crosses the null. Do not hide rows, fade results, or assign
  “important/unimportant” colours using significance alone. Numeric P values may
  accompany effect estimates; they do not measure clinical importance. [S8]
- Apparent performance: hollow square; corrected performance: filled square.
  Both stay legible. Use translucent uncertainty/category fills only when they
  improve interpretation; set opacity by checking overlap at final size, and keep
  outlines readable. No single opacity is established here as optimal. [S21, S24]
  No row shading by default; alignment and spacing separate rows.

### Labels, scales, and layout

- Use clinical names, units, and the actual positive outcome; do not expose raw
  column names, underscores, or internal model identifiers. Wrap long labels at
  word boundaries; use horizontal categories when labels do not fit. Never shrink
  text below the profile's minimum to accommodate a crowded figure.
- Bars start at zero. Distribution proportions use 0–1 decimal units; group
  denominators are explicit. Clinical event rates and missingness use percentages.
  ROC and calibration axes use decimal probabilities. Label every scale.
- Ratio estimates use a logarithmic axis with null 1; differences use a linear axis
  with null 0. Label the actual ratio (odds ratio or likelihood ratio). Use original
  measurement units on transformed axes, and state the transformation. Do not
  silently omit zeros from a log view or add an arbitrary constant.
- Same quantity and comparison across panels: same limits, ticks, bins, and order.
  Different metrics have separate labelled axes. Keep declared clinical ordering;
  retain all rows and use pagination, except explicitly labelled ranked summaries.
- Plot limits include all finite observations, estimates, and interval endpoints.
  Reserve enough continuous-axis margin to show markers and interval ends fully,
  using meaningful tick spacing and measurement resolution for constant values;
  do not impose a universal padding percentage or half-unit. Bounded probability
  estimates use 0–1 or 0–100% axes; report an invalid supplied interval rather than
  silently clipping it to look valid. If extreme ratios
  require a cropped overview, provide an uncropped companion, boundary arrows,
  and exact interval values. Never make a clipped interval look complete.
- Counts are integers. Report proportions with their denominator. Use a consistent
  precision within each measurement or statistic, sufficient to distinguish its
  uncertainty and scientifically relevant differences. SAMPL favours sensible
  rounding and actual P values (not “NS”), allowing `P < 0.001` for very small
  values. [S25] Preserve additional decimals near a decision threshold rather than
  rounding a result onto it; this is a project safeguard. Never print P = 0.
  Every P family is Holm-adjusted, never FDR; label it Holm P.
- Put keys outside the data area, beneath axes, without a box; reserve space
  inside the graph canvas. Direct line-end labels can replace a key if they fit
  without overlap. The separate title and figure legend follow the entire canvas.
- No confidence intervals for absent or invalid estimates. Mark the relevant row
  “Not estimable”, preserve its label, and explain why in the separate legend.
  No empty graph pretending to show a result; return an unavailable status and
  explanatory strings. Zero counts are valid observations, not missing results.

### Uncertainty and completeness

- Draw supplied intervals with their actual level and method. The preferred
  reporting level is 95%, but do not relabel another level or recalculate it.
  Distinguish confidence intervals, prediction intervals, bootstrap percentile
  ranges, standard deviations, and boxplot whiskers. [S9]
- Show all analysis rows by default, including weak associations and unavailable
  tests. Keep positive-class definitions, adjustment sets, predictor increments,
  and imputation pooling visible in the separate legend as applicable.
- Legends must identify the data behind each curve separately from the data behind
  summary numbers. A corrected AUC does not make an apparent ROC curve corrected.
  Apply the same rule to calibration curves, intercepts, and slopes. [S9, S10]
- When a recommended uncertainty band or prediction distribution is not supplied,
  draw the available result and explicitly describe the omission. Supplying the
  missing analysis is separate work, not an automatic plotting operation.

## Shared graph recipes

Each recipe defines the graph and its separate title/legend content. All recipes
inherit colour, geometry, typography, numerical formatting, and missing-result
rules above. Example titles are templates, not results.

### DDA recipes

**D1 — Continuous, count, and duration distributions.** Histogram below a compact
horizontal boxplot and point strip, sharing the measurement axis. The combined
layout is a project choice; allocate height by readability, not a fixed ratio.
Keep supplied bins and proportions. When only raw display data are supplied,
start with NumPy `auto` edges computed once over all groups being compared;
inspect narrower/wider bin choices before fixing the presentation. [S22] Counts
use integer-compatible bins; durations name their units. Equal-width probability
bars sum to one. For unequal-width bins, use density (area sums to one) or explicit
interval categories, so bar area does not misleadingly represent frequency. [S26]

Density overlays are optional. Use them only with an appropriate supplied
continuous-distribution smoother and documented bandwidth/support. Discrete
values, point masses, boundaries and small samples may make a smooth misleading;
no universal n or point-mass cutoff is supported here. Clipping a kernel curve at
zero does not by itself fix boundary bias. On an equal-width probability histogram,
scale a supplied density by that width; otherwise use a separate density axis/view
with clear units. [S27]

Box: 25th–75th percentiles, median line, whiskers ending at the furthest observed
values within 1.5 interquartile ranges. Identify observations beyond the whiskers;
never remove them on that basis. [S12] Show all points by default, using jitter or
swarm placement to reveal overlap. Do not duplicate outlier symbols if all points
already appear in the strip. For dense data, separate the point display from the
summary or rasterise just the point layer; do not silently subsample. [S11, S24, S28]

Title: “Distribution of {measurement}”. Legend: analysed n, exclusions, binning,
normalisation, box/whisker definitions, and density method/scaling if used. Any
explicitly requested sampled point display states its selection and shown/total n;
the histogram and summaries still use all eligible observations.

**D2 — Binary, nominal, and ordinal frequencies.** Separated bars of within-variable
proportions; horizontal for nominal labels, declared order for ordinal categories.
Annotate count/denominator and percentage at each bar end, outside the fill.
No smoothing or inferential stars. No uncertainty by default for a descriptive
cohort inventory; if an existing analysis supplies intervals, show and define them.
Title: “Distribution of {category}”. Legend: coding, order, denominator, and excluded
missing values. An absent category with known denominator has a zero bar; n=0 is
unavailable, not a zero proportion.

**D3 — Calendar-time distributions.** Bars in actual chronological bins using
supplied edges. If none exist, select calendar intervals appropriate to the
observation span and scientific question, state them, and check that aggregation
does not conceal gaps; there is no universal monthly-bin requirement. Include empty periods
as zero only when observation coverage is known. Label dates and “Records” or
“Proportion of records” according to supplied values. No density or connecting
trend line. Title: “Records by {date variable}”. Legend: date range, time-bin unit,
coverage gaps, denominator, and exclusions; do not call record frequency incidence.

**D4 — Grouped continuous distributions and rainclouds.** For distribution
comparisons use overlaid histogram outlines with common bins, separately normalised
within groups; facet a third grouping variable with shared axes. For continuous
values by categories use horizontal points plus boxplots, optionally a half-violin
under D1's smoothing guidance. Violin width is not sample size; print n
in each group label. Use facets when overlapping outlines cease to be distinguishable at final size;
there is no fixed three-group threshold. [S21] Use one group colour consistently. No mean bars. [S11]
Title: “{Measurement} by {group}, stratified by {stratum}” (omit unused clauses).
Legend: group denominators, bin/box/density definitions, sampling, exclusions, and
which variable defines each panel. No test claims in DDA.

**D5 — Continuous pairs, including grouped/trivariate scatterplots.** Points on
labelled measurement axes; use distinct group shapes and transparency only as
needed to reveal overlap. Follow D1's full-data display rule. Show at most one supplied
descriptive smooth per group, without extrapolation or an invented uncertainty
band. Do not overlay both a straight fit and a smooth by default. Preserve all
values in any supplied trend. Facet when groups cannot be followed without occlusion. [S5]
Title: “{Y} versus {X}, by {group}”. Legend: n, units/transformations, exclusions,
point sampling, and the supplied trend method. Do not interpret a trend as causal.

**D6 — Categorical pairs and trivariate proportions.** Side-by-side bars, common
category order and group colours; facet the third category. Use percentages within
the explicitly named conditioning group. Begin at zero; retain the same 0–100%
scale across facets. Show n per conditioning group. Draw supplied binomial
intervals with caps and their true method; Wilson intervals are supported for
ordinary binomial proportions, but must not be substituted for pooled or clustered
intervals. [S13] Title: “{Category} composition within {group}”. Legend: denominator
and conditioning direction, panel mapping, exclusions, and interval method or
absence. No significance brackets.

**D7 — Missingness and gap overlap bars.** Horizontal bars of patients missing each
variable, split into isolated and shared gaps using the shared missingness colours.
Use percentages on the x-axis; bar-end labels give count and percentage. Descending
missing fraction, alphabetical ties. No whiskers or trend lines.
Title: “Missing values by variable”. Legend: total patients, analysis stage,
definitions of isolated/shared gaps, and that segments partition missing patients
within each variable, not across variables.

**D8 — Missingness pattern matrices.** Rows are distinct patterns, columns are
variables, tiles encode observed/missing; no continuous colour bar. Sort rows by
patient count descending, preserve analysis variable order, and provide a two-item
key. Aligned margins show patients per pattern, gaps per pattern, and missing
patients per variable. Use text columns rather than unrelated numerical axes.
Show all patterns over paginated figures; a separately requested top-pattern view
must state displayed and omitted patients/patterns.
Title: “Patterns of missing values”. Legend: cohort/stage, tile meanings, sorting,
counts, exclusions, and any omitted patterns. A missingness pattern alone does not
establish the mechanism causing missing data.

### EDA recipes

**E1 — Pairwise association plots.** Use D4 for continuous-by-category, D5 for two
continuous measurements, and D6 for category-by-category. For binary outcome rates
by category, use points with supplied confidence intervals instead of bars; retain
0–100%, print event count/n, and show the analysed sample's baseline rate as a
labeled dashed line. No joining of unordered categories. Title: “Association of
{predictor} with {outcome}”. Legend: pairwise sample size, positive class, effect
estimate and interval if supplied, test, unadjusted and Holm-adjusted P where
available, adjustment family, and descriptive smoother. A group's interval crossing
the cohort rate is not itself a test of between-group differences. [S8, S13]

**E2 — Association heatmaps.** Show all supplied target–predictor pairs; paginate
rather than filter on significance. Separate panels by effect statistic: signed
correlations/rank effects use a zero-centred scale fixed to their theoretical
range; unsigned bounded effects use 0–1 and a sequential map. Do not present
Cramér's V, epsilon-squared, and signed effects as interchangeable strengths on one
colour bar. Name each statistic and the direction convention. No new effects are
computed. If a statistic's domain is unknown, use a numeric table rather than an
uninterpretable colour scale. [S7]

Annotate every estimable cell with consistent meaningful precision, not just significant cells; black
or white text must meet 4.5:1 contrast against its tile (project default). Use “NA” with gray/hatching for not tested/not estimable and “—”
for self-comparisons; distinguish reasons in the legend. No stars by default.
Title: “{Effect statistic} associations with {targets}”. Legend: statistic,
positive-class/direction coding, pair-specific n (a compact mapping if n varies),
missingness handling, and where accompanying exact P / Holm P values are reported.

**E3 — Imputation chain traces.** One row per incomplete variable, two panels:
chain mean and chain variance, using the saved statistic names and units. Variance
has squared units; never relabel variance as standard deviation. x = iteration,
y = the saved chain statistic. Draw individual chains, without smoothing, averaging,
or uncertainty bands; distinguish chain identity with colour and dash. Show all
chains; split into labelled continuation blocks when individual traces cannot be
followed, retaining shared limits for each variable/statistic.
Use panel letters and axis/group labels, not embedded figure titles. [S14]
Title: “Imputation traces for {variables}”. Legend: imputed values being summarised,
chain count, iterations shown, statistic definitions and any omitted warm-up
iterations. Describe traces as diagnostics; visual mixing is not proof of valid
imputation. The standard mice plot uses mean and standard deviation, whereas this
pipeline supplies variance; preserve the actual supplied statistic.

### Neuroradiology profile (Springer Neuroradiology artwork rules, 2026-12-16)

`profile="neuroradiology"` draws every graph to the journal's submission rules. Its files are
copies of the `general` ones (`neuroradiology.py`, `<section>/neuroradiology.py`); `general` is unchanged.

- Width 84 mm (one column) or 174 mm (two columns), height at most 234 mm. Each figure is drawn
  for its final width; `template_rules` then scales the whole figure, text excepted, onto the
  nearer column width (`_fit_to_column`).
- Lettering 8–10 pt, Arial: the journal allows 8–12 pt with minimal variance in one figure.
  Lines at least 0.3 pt (0.1 mm); the thinnest drawn are 0.5 pt.
- Panels lettered a, b, c in bold lowercase, in reading order; a titled panel carries the letter
  at the start of its title. Side axes (`"<side>"`) and colour bars are not lettered.
- Lettering at least 4.5:1 against white: lighter text colours (cacao, pale sage, sand,
  the not-significant grey) are darkened until they reach it. Every series keeps its own dash
  or marker, so colour is never the only cue.
- Multi-panel grids: 3 panels across for decision curves and the cut-point panels, 4 across
  for calibration; notes go under each panel, never in a corner over the curves.
- Cut-point zones (both profiles): each zone's cut-off, share and events/patients go under the
  panel, one line per zone with a marker in the zone's colour, never as a number inside the zone.
- Black-and-white print: no two solid lines share a grey tone (treat all is dash-dot), and the
  legends name line styles and markers, never colours.
- No title or caption inside the image (the general rule). Files are saved by the study:
  EPS for vector art, TIFF at 300 dpi (halftone) or 600 dpi (combination); RGB.

### General profile: banded forests (user decision, 2026-10-03)

On `profile="general"` every forest — the model OR forest (`plot_model`) and the EDA
LR+/LR− forest (`plot_lr_forest`) — uses one banded look, drawn by
`ProfileStyle._forest_banded` in `general.py`. This overrides M1's "analysis order, no
significance-dependent fading" and M7's "same row order in both columns".

- Significant rows first, on a sand band, with a thin espresso line under the group; then
  the rest in warm grey with greyed labels. Within each group, rows run by the estimate, descending.
- Significant: OR forest — 95% CI excludes 1, with a Rubin-pooled unadjusted p column;
  LR forest — EDA Holm P < 0.05 (one test per predictor, shown in both panels).
- Espresso dots; CI bars in the panel accent (cacao for OR and LR+, espresso for LR−);
  espresso dashed null at 1 on a log axis; estimate (95% CI) and p columns at the right.
- LR forest: two panels (A LR+, B LR−), each with its own labels, values and Holm P, each
  sorted by its own LR. Binary and categorical predictors only.

### Multivariate/inferential recipes

**M1 — Unadjusted and adjusted odds-ratio forests.** One equal-size square per
estimate, horizontal confidence interval, vertical dashed null at 1 on a log axis.
Aligned columns show clinical predictor/contrast and estimate (interval). Use
analysis predictor order, not P-value sorting. Separate adjusted and unadjusted
panels; do not combine their interpretations. Reference categories are labelled
“Reference”, without fabricated intervals. No significance-dependent fading.
Title: “{Adjusted/Unadjusted} associations with {outcome}”. Legend: outcome coding,
analysed n/events, predictor increment/transform, adjustment set, interval method,
imputations and pooling where applicable. An interval containing 1 does not
establish absence of association. [S8, S9]

**M2 — ROC curves, including model-validation and cutpoint variants.** x = 1 − specificity,
y = sensitivity; square plotting area, both limits 0–1 and clearly spaced ticks
including the endpoints. Tick density follows label fit, not a prescribed 0.2 step. Use
supplied empirical curve coordinates without decorative smoothing, a gray dashed
chance diagonal, and colour/dash by model. Mark only an explicitly supplied
operating point with a distinct symbol, never auto-select the maximum.
Title: “Discrimination of {models} for {outcome}”. Legend: population/events,
curve validation status, AUC and supplied interval/method, correction method,
and operating-point selection/direction. Put corrected scalar AUC alongside
apparent AUC in the separate legend, not on a falsely labelled corrected curve. [S9]

**M3 — Calibration curves.** Square axes from 0 to 1: predicted probability on x,
observed proportion on y, with a dashed identity line. Draw supplied flexible
calibration curve and its supplied band; grouped observed points supplement the
curve, never substitute silently for it. Do not join grouped points. Include a
small aligned predicted-risk histogram beneath when supplied, using outcome
colours and a labelled frequency axis. [S10, S15]
Title: “Calibration of {model} for {outcome}”. Legend: sample/events, prediction
source, curve/smoother method, interval type, grouping rule and group sizes,
calibration intercept/slope and Brier score with each metric's own validation
status. If only grouped points exist, say “Grouped calibration; flexible curve
unavailable”. Do not claim the curve is corrected because the slope is corrected.

**M4 — Decision curves.** x = threshold probability in decimal units; y = net
benefit. Show model/rule lines, dashed treat-all and dotted treat-none at zero.
Use the threshold range supplied by the analysis; do not choose a favourable
window. Include negative net benefit where present; do not crop away poor
performance. Show supplied uncertainty bands only. [S16]
Title: “Decision curves for {models/rules}”. Legend: target/action context,
threshold range, cohort/prevalence, correction, and net-benefit units. Curves from
different patient sets use separate panels with their own treat-all baselines;
do not reuse the largest cohort's baseline for every curve. This does not authorise
changing the analysis samples or claiming clinical utility without a defined action.

**M5 — Performance comparisons and discrimination summaries.** Replace scalar AUC
bars with paired hollow/filled points for apparent/corrected estimates, linked by
a thin segment. Separate panels for AUC, Brier score, calibration slope/intercept,
or other supplied metrics; axis labels name the metric. AUC uses 0–1 with chance
0.5; slope reference 1; intercept reference 0; Brier baseline only if supplied.
Draw supplied intervals with matching marker styles. Preserve analysis order
across panels; label any explicitly requested ranking criterion.
Title: “Performance of candidate models for {outcome}”. Legend: model definitions,
n/events, validation and resampling method, corrections, and interval availability.
Do not hide poor models or represent resamples as independent patients. [S9]

**M6 — Incremental performance/gain forests.** Separate panels for comparison
against a model's own strongest predictor and against a shared comparator. One
point plus supplied paired difference interval per row; linear axis, dashed zero.
Use common limits across panels of the same metric. Title: “Change in {metric}
relative to {comparators}”. Legend: subtraction order, comparator selection,
selection-aware correction if actually performed, sample comparability and paired
interval method. No interval obtained by subtracting two marginal intervals. [S9]

**M7 — Marker likelihood-ratio panels.** Aligned LR+ and LR− forest columns, equal
squares and supplied intervals, log axes, null 1. Same row order in both columns;
keep native and threshold-derived markers in separate blocks. Independent column
limits may improve readability, but label each axis and explicitly state that
horizontal distances across columns are not comparable. Print exact LR/interval
values and marker definitions. Title: “Diagnostic likelihood ratios of {markers}”.
Legend: positive test/outcome definitions, n/events, interval method, and derivation
or selection of cutpoints. Preserve zero, infinite, and non-estimable values as
labelled boundary/status entries, never arbitrary small finite replacements.

**M8 — Combination-rule trade-offs and ranked Youden summaries.** Scatterplot with
specificity on x and sensitivity on y, both 0–1; single markers are diamonds,
AND rules squares, OR rules circles, reinforced by colour. Label only selected
rules and retain all others. If supplied, show a companion ranked dot plot of
Youden J (all rules across continuation figures; any requested ranked subset is
explicitly labelled with its selection rule and shown/total counts),
zero reference and actual negative values when present. Optional iso-J guides
are faint dotted lines, defined as sensitivity + specificity − 1 = constant.
Title: “Sensitivity and specificity of marker rules”. Legend: rule definitions,
selection/ranking, displayed/total counts, evaluation sample and validation status.
Never label 2 × AUC − 1 as the best achievable Youden J: these are different
quantities. A model benchmark requires its actual evaluated operating point/J,
or must stay in a separate AUC display.

**M9 — Count-score risks.** Points with supplied event-rate intervals at each integer
number of criteria met; x spans 0 through the total criteria count, y 0–100%.
Print event count/n by score, and show the scored cohort's prevalence as a dashed
reference. Do not join scores or imply a fitted trend. Empty scores are marked
unavailable. Title: “Observed {outcome} frequency by criteria count”. Legend:
criteria list, scored sample, missing-score handling, interval method, and
apparent/validated status. Do not call apparent frequencies individual validated
risk predictions. [S13]

**M10 — Cutpoint search and stability composites.** *(Not currently drawn: since 2026-10-02 the cut-point stage draws only the decision curves.)* Three labelled panels:
ROC (M2), supplied Youden J versus cutpoint percentile (0–100), and selected
cutpoints with bootstrap ranges on the same percentile scale. Add a horizontal
zero reference to J; mark selected thresholds only when selection metadata matches
the supplied search. In the stability panel print raw threshold, inequality, and
unit beside each row. No gray-out based on stability ratios. Title: “Cutpoint
search and stability for {measurements}”. Legend: eligible sample/strata,
percentile reference distribution, search/selection procedure, frozen versus
reselected cutpoints, resampling interval definition, and selection uncertainty.
A wide threshold range is uncertainty, not a confidence interval for patient risk.

**M11 — Risk-shape and breakpoint comparisons.** Replace unlabelled tiny sparklines
with two fully labelled panels: original measurement axis and the supplied
transformed view. Show supplied fitted risks, their uncertainty only if supplied,
and a breakpoint line plus a separately identified vertical breakpoint interval.
Risk axes share 0–1; no extrapolation beyond supplied data support. Report zero
values excluded from a logarithmic view in the separate legend, with the original
view retaining them. Title: “Risk shape across {measurement} scales”. Legend:
model/transform, adjustment if any, population, support, breakpoint method and
interval, and distinction between risk bands and breakpoint uncertainty.

**M12 — Continuous-versus-dichotomised decision differences.** Linear y-axis for
net benefit (continuous model minus threshold rule), dashed zero; x = threshold
probability. Use one line per measurement, matching M4 colours/dashes, and gaps
where the supplied eligibility mask excludes thresholds. Never connect across a
gap. Title: “Net-benefit difference: continuous measurement versus threshold rule”.
Legend: subtraction order, correction, cohort, threshold mask definition, and
any omitted ranges. A positive segment is not proof of superiority across all
thresholds. Include supplied intervals; do not invent them. [S16]

## Checks for every generated graph

- Graph family is assigned to D1–D8, E1–E3, or M1–M12; every profile uses that recipe.
  Shared helpers and unavailable-result placeholders follow the same rules.
  Table-only number formatting is outside this document's graph scope.
- Graph image contains no figure title or explanatory legend. Notebook displays
  graph, title string, then figure-legend string; the strings describe that exact
  graph and its analysis inputs, including continuation/subset information.
- Values, denominators, positive classes, transformations, interval labels, curve
  validation status, and reference quantities agree with supplied results.
- No fabricated interval, recomputed model, favourable-axis selection, invisible
  weak result, missing category disguised as zero, or mismatched cohort baseline.
- At final placement size: readable text and line styles; no clipped labels,
  hidden interval ends, overlapping keys, altered physical width, or distorted
  square probability axes. Split content when these checks fail; an arbitrary
  panel or row count must never overrule readability.
- Colour and monochrome views preserve the message. Contrast meets the profile's
  rules, and symbols/patterns supplement colour. Check empty data, constant
  variables, small/unequal groups, long labels, many categories/chains, missing
  intervals, ratios at zero/infinity, and extreme values.
- Submission-ready claims require current destination verification.

## Sources

Sources below were consulted on 22 September 2026.

- **S2 — Neuroradiology submission guidelines:** official artwork, lettering,
  caption, size-family, and accessibility instructions.
- **S5 — Rougier et al., 2014:** visual clarity and adaptation to display medium.
- **S6 — Okabe and Ito:** colour-accessible categorical figures and presentations.
- **S7 — Crameri et al., 2020:** numerical colour-map selection and distortion.
- **S8 — Wasserstein and Lazar, 2016, ASA statement:** limits of significance-only
  interpretation; supports retaining effect sizes and uncertainty.
- **S9 — TRIPOD+AI, 2024, expanded checklist item 23a:** performance estimates,
  uncertainty, and clear evaluation reporting; also applies to regression models.
- **S10 — Van Calster et al., 2019:** calibration assessment and interpretation.
- **S11 — Weissgerber et al., 2015:** show continuous-data distributions and points
  rather than hiding them behind summary bars.
- **S12 — NIST boxplot guidance:** quartiles and fence-based whisker conventions.
- **S13 — statsmodels proportion interval documentation:** Wilson and other
  interval methods; use the actual method supplied by the analysis.
- **S14 — mice trace-plot documentation:** chain summaries across iterations;
  distinction between the package's standard-deviation view and saved variance.
- **S15 — Riley et al., BMJ 2024:** calibration curves, uncertainty, and prediction
  distributions; methodological guidance, not evidence of this pipeline's validity.
- **S16 — Vickers et al., 2019:** interpretation of decision curves and reference
  strategies across threshold probabilities.

- **S17 — Nature figure specifications:** a contrasting house style, not journal policy.

- **S20 — Nature panel-building guide:** content-led arrangement, editable text,
  and source of the working panel widths.
- **S21 — seaborn distribution tutorial:** binning sensitivity, density assumptions,
  normalisation, and bandwidth limitations.
- **S22 — NumPy histogram-bin documentation:** data-dependent bin estimators and
  shared edges; the `auto` choice is a documented starting point.
- **S23 — Matplotlib colour-map documentation:** lightness, sequential maps, and
  the specific rationale for full BrBG as a diverging map.
- **S24 — seaborn categorical plotting tutorial:** jitter/swarm observations,
  boxplots, and distribution displays.
- **S25 — Lang and Altman, SAMPL:** numerical precision, denominators, uncertainty,
  and reporting P values. Its recommendations do not establish pixel geometry.

- **S26 — seaborn histogram reference:** count, proportion and density semantics.
- **S27 — seaborn density reference:** bandwidth, support, normalization and limits.
- **S28 — Matplotlib rasterization guide:** rasterising dense artists while retaining
  vector text and axes; this changes rendering, not the data sample.

[S2]: https://link.springer.com/journal/234/submission-guidelines
[S5]: https://doi.org/10.1371/journal.pcbi.1003833
[S6]: https://jfly.uni-koeln.de/color/
[S7]: https://doi.org/10.1038/s41467-020-19160-7
[S8]: https://doi.org/10.1080/00031305.2016.1154108
[S9]: https://www.bmj.com/content/bmj/suppl/2024/04/18/bmj-2023-078378.DC6/colg078378.wt1.pdf
[S10]: https://doi.org/10.1186/s12916-019-1466-7
[S11]: https://doi.org/10.1371/journal.pbio.1002128
[S12]: https://itl.nist.gov/div898/handbook/eda/section3/boxplot.htm
[S13]: https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_confint.html
[S14]: https://search.r-project.org/CRAN/refmans/mice/html/plot.mids.html
[S15]: https://www.bmj.com/content/384/bmj-2023-074820
[S16]: https://doi.org/10.1186/s41512-019-0064-7

[S17]: https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/
[S20]: https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/
[S21]: https://seaborn.pydata.org/tutorial/distributions.html
[S22]: https://numpy.org/doc/stable/reference/generated/numpy.histogram_bin_edges.html
[S23]: https://matplotlib.org/stable/users/explain/colors/colormaps.html
[S24]: https://seaborn.pydata.org/tutorial/categorical.html
[S25]: https://www.equator-network.org/wp-content/uploads/2013/03/SAMPL-Guidelines-3-13-13.pdf

[S26]: https://seaborn.pydata.org/generated/seaborn.histplot.html
[S27]: https://seaborn.pydata.org/generated/seaborn.kdeplot.html
[S28]: https://matplotlib.org/stable/gallery/misc/rasterization_demo.html
