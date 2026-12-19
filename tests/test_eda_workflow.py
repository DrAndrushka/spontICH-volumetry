"""EDA tables: explicit outcome, pairwise data, consistent inference; nothing written to disk."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from heavy_machinery.eda import YlivertainenEDA as EDA
from library_of_stones.end_schema import ColSpec


@pytest.fixture
def setup(monkeypatch, tmp_path):
    from library_of_stones import models
    rng = np.random.default_rng(37)
    frame = pd.DataFrame({
        'outcome': rng.integers(0, 2, 100).astype(bool),
        'volume': rng.lognormal(2, 1.1, 100),
        'sign': rng.integers(0, 2, 100).astype(bool),
        'location': rng.choice(['central', 'convexity', 'other'], 100),
        'derived': rng.integers(0, 2, 100).astype(bool),
        'redundant': rng.integers(0, 2, 100).astype(bool),
        'hidden': rng.integers(0, 2, 100).astype(bool),
        'model_only': rng.integers(0, 2, 100).astype(bool),
    })
    frame.loc[0, 'volume'] = np.nan
    frame.loc[1, 'location'] = None
    schema = {n: ColSpec(n, 'continuous' if n == 'volume' else 'nominal' if n == 'location' else 'binary') for n in frame}
    cleaning = SimpleNamespace(df_postderivation=frame, schema_derived=schema,
        derived_dependencies={'derived','model_only'}, derivation_columns={'eda': {'derived'}}, hidden_sources={'hidden'})
    settings = [EDA.PREDICTOR('volume', log_transform=True), EDA.PREDICTOR('sign', positive_class=True),
        EDA.PREDICTOR('location', positive_class='central'), EDA.PREDICTOR('derived', positive_class=True),
        EDA.PREDICTOR('redundant', redundant=True, positive_class=True), EDA.PREDICTOR('outcome')]
    monkeypatch.setattr(models, 'EDA_PREDICTORS', settings)
    def make():
        return EDA(cleaning, target='outcome', positive_class=True)
    return make, frame, settings


def test_three_tables_no_files_and_exclusions(setup, tmp_path, monkeypatch):
    make, frame, _ = setup
    original = frame.copy(deep=True)
    monkeypatch.chdir(tmp_path)
    engine = make()
    assert engine.run() is None
    assert set(engine.raw_tables) == {'continuous', 'binary', 'categorical'}
    assert set(engine.results.predictor) == {'volume','sign','location','derived','redundant'}
    assert engine.raw_tables['continuous'].iloc[0].n_used == 99
    assert engine.raw_tables['categorical'].iloc[0].n_used == 99
    assert set(engine.raw_tables['binary'].predictor) == {'sign','derived','redundant'}
    assert 'Holm P' in engine.binary.columns and not any('FDR' in c for c in engine.binary.columns)
    assert not hasattr(engine, 'associations')
    assert not hasattr(engine, 'paper_tables')
    assert not (tmp_path / 'eda').exists() and not (tmp_path / 'OUTPUT_THAT_WORKS').exists()
    assert 'test' not in engine.results
    pd.testing.assert_frame_equal(frame, original)


def test_continuous_or_p_matches_fit_and_holm(setup):
    import statsmodels.api as sm
    make, frame, _ = setup
    engine = make(); engine.run()
    row = engine.raw_tables['continuous'].iloc[0]
    pair = frame[['outcome','volume']].dropna()
    x = np.log1p(pair.volume)
    z = (x-x.mean())/x.std(ddof=1)
    fit = sm.Logit(pair.outcome.astype(float), sm.add_constant(z)).fit(disp=False)
    # The OR is on the declared scale only (per doubling here); per SD of log(1 + x) is never shown.
    per_doubling = sm.Logit(pair.outcome.astype(float), sm.add_constant(x / np.log(2))).fit(disp=False)
    assert row.OR == pytest.approx(np.exp(per_doubling.params['volume']))
    assert (row.OR, row.OR_lo, row.OR_hi) == (row.OR_log, row.OR_log_lo, row.OR_log_hi)
    assert row.p == pytest.approx(fit.pvalues['volume'])
    assert row.n_negative + row.n_positive == 99
    assert row.transformation == 'log1p'
    result = engine.results.set_index('predictor')
    # One test per predictor: a measurement brings only its declared scale to the family.
    family = result.loc[['volume','sign','location','derived']]
    assert family.p_holm.tolist() == pytest.approx(multipletests(family.p, method='holm')[1])
    assert 'p_holm_sd' not in result and 'p_holm_log' not in result
    assert result.loc['derived','in_holm_family']
    assert pd.isna(result.loc['redundant','p_holm'])


def test_log_scale_measurement_keeps_per_sd_as_the_other_scale(setup):
    """Declared on the log scale: per doubling is the test; per SD of the raw value is shown aside, outside Holm."""
    import statsmodels.api as sm
    make, frame, _ = setup
    engine = make(); engine.run()
    row = engine.results.set_index('predictor').loc['volume']
    pair = frame[['outcome','volume']].dropna()
    raw = pair.volume
    per_sd = sm.Logit(pair.outcome.astype(float), sm.add_constant((raw - raw.mean()) / raw.std(ddof=1))).fit(disp=False)
    per_doubling = sm.Logit(pair.outcome.astype(float), sm.add_constant(np.log1p(raw) / np.log(2))).fit(disp=False)
    assert row.model_scale == 'per doubling' and row.log_words == 'per doubling'
    assert row.sd == pytest.approx(raw.std(ddof=1))
    assert row.OR_sd == pytest.approx(np.exp(per_sd.params['volume']))
    assert row.p_sd == pytest.approx(per_sd.pvalues['volume'])
    assert row.OR_log == pytest.approx(np.exp(per_doubling.params['volume']))
    assert row.p_log == row.p
    lo, hi = np.exp(per_doubling.conf_int().loc['volume'])
    assert (row.OR_log_lo, row.OR_log_hi) == pytest.approx((lo, hi), rel=1e-3)


def test_normal_scale_measurement_keeps_per_doubling_as_the_other_scale(setup, monkeypatch):
    """Declared on the normal scale: per SD is the test; per doubling (log2 of the value) is shown aside."""
    import statsmodels.api as sm
    from library_of_stones import models
    make, frame, settings = setup
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [EDA.PREDICTOR('volume', log_transform=False), *settings[1:]])
    engine = make(); engine.run()
    row = engine.results.set_index('predictor').loc['volume']
    pair = frame[['outcome','volume']].dropna()
    per_doubling = sm.Logit(pair.outcome.astype(float), sm.add_constant(np.log2(pair.volume))).fit(disp=False)
    assert row.model_scale == 'per SD' and row.log_words == 'per doubling'
    assert (row.OR_sd, row.p_sd) == (row.OR, row.p)
    assert row.OR_log == pytest.approx(np.exp(per_doubling.params['volume']))
    assert row.p_log == pytest.approx(per_doubling.pvalues['volume'])


def test_plain_log_reported_per_ten_percent_lower(setup, monkeypatch):
    """log_transform='log' with log_step=0.9: plain log, and the OR is per 10% decrease value."""
    import statsmodels.api as sm
    from library_of_stones import models
    make, frame, settings = setup
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [EDA.PREDICTOR('volume', log_transform='log', log_step=0.9), *settings[1:]])
    engine = make(); engine.run()
    row = engine.results.set_index('predictor').loc['volume']
    pair = frame[['outcome','volume']].dropna()
    fit = sm.Logit(pair.outcome.astype(float), sm.add_constant(np.log(pair.volume))).fit(disp=False)
    assert row.transformation == 'log' and row.model_scale == 'per 10% decrease'
    assert row.OR == pytest.approx(np.exp(fit.params['volume'] * np.log(0.9)))
    assert row.OR_lo < row.OR < row.OR_hi
    assert row.p == pytest.approx(fit.pvalues['volume'])


def test_log_step_needs_a_log_scale(setup):
    with pytest.raises(ValueError, match='log_step'):
        EDA.PREDICTOR('volume', log_transform=False, log_step=0.9)


def test_no_doubling_for_negative_values(setup, monkeypatch):
    """A value below zero cannot double: the other scale is empty; Holm is unchanged (it never counts it)."""
    from library_of_stones import models
    make, frame, settings = setup
    frame.loc[5, 'volume'] = -1.0
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [EDA.PREDICTOR('volume', log_transform=False), *settings[1:]])
    engine = make(); engine.run()
    result = engine.results.set_index('predictor')
    assert pd.isna(result.loc['volume','p_log'])
    family = [result.loc['volume','p'], *result.loc[['sign','location','derived'],'p']]
    assert [result.loc['volume','p_holm'], *result.loc[['sign','location','derived'],'p_holm']] == pytest.approx(
        multipletests(family, method='holm')[1])


def test_continuous_table_is_one_line_per_measurement(setup):
    """One line per measurement, named with its scale; the OR and both Ps are the declared test's."""
    make, _, _ = setup
    engine = make(); engine.run()
    table, plots = engine.continuous, engine.plots
    r = engine.results.set_index('predictor').loc['volume']
    fmt = lambda p: engine._display_number(p, p_value=True)
    assert list(table.columns) == ['Measurement', 'No. (Outcome: Yes)', 'Outcome: No, median (IQR)',
        'Outcome: Yes, median (IQR)', 'AUC (95% CI)', 'Direction', 'OR (95% CI)', 'Raw P', 'Holm P', 'Notes']
    assert len(table) == 1
    row = table.iloc[0]
    assert row['Measurement'] == 'Volume (log scale, per doubling)'
    assert row['No. (Outcome: Yes)'] == f'{int(r.n_used)} ({int(r.n_positive)})'
    assert row['Outcome: No, median (IQR)'] == (
        f"{plots.fmt_value(r.median_negative)} ({plots.fmt_span(r.q1_negative, r.q3_negative)})")
    assert row['AUC (95% CI)'] == plots.fmt_est_ci(r.AUC, r.AUC_lo, r.AUC_hi)
    assert row['Direction'] == r.auc_direction.split(' ')[0] + ' in Outcome: Yes'
    assert row[['OR (95% CI)', 'Raw P', 'Holm P']].tolist() == [
        plots.fmt_est_ci(r.OR, r.OR_lo, r.OR_hi), fmt(r.p), fmt(r.p_holm)]


def test_scale_table_shows_both_scales_holm_only_on_the_declared_one(setup):
    make, _, _ = setup
    engine = make(); engine.run()
    r = engine.results.set_index('predictor').loc['volume']
    fmt = lambda p: engine._display_number(p, p_value=True)
    table = engine.scale_table()
    assert list(table.columns) == ['Measurement', 'Scale', 'Used', 'OR (95% CI)', 'Raw P', 'Holm P']
    assert table.Scale.tolist() == ['log scale, per doubling', f'per SD = {engine.plots.fmt_value(r.sd)}']
    assert table.Used.tolist() == ['Yes', 'No']
    assert table['Holm P'].tolist() == [fmt(r.p_holm), '']
    assert table['Raw P'].tolist() == [fmt(r.p_log), fmt(r.p_sd)]


def test_binary_table_columns_ranked_by_holm(setup):
    make, _, _ = setup
    engine = make(); engine.run()
    assert list(engine.binary.columns) == ['Feature', 'Present, n/N (%)', 'Outcome: No, n/N (%)',
        'Outcome: Yes, n/N (%)', 'OR (95% CI)', 'Raw P', 'Holm P', 'Sensitivity (95% CI)', 'Specificity (95% CI)',
        'PPV (95% CI)', 'NPV (95% CI)', 'LR+ (95% CI)', 'LR− (95% CI)', 'Notes']
    raw = engine.raw_tables['binary']
    assert raw.p_holm.dropna().is_monotonic_increasing and pd.isna(raw.p_holm.iloc[-1])
    outside = engine.binary.set_index('Feature').loc['Redundant']
    assert outside['Holm P'] == '' and 'Outside Holm family' in outside['Notes']


def test_binary_reversal_and_matching_wald_p(setup, monkeypatch):
    from library_of_stones import models
    make, _, settings = setup
    engine = make(); engine.run()
    first = engine.results.set_index('predictor').loc['sign']
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [EDA.PREDICTOR('sign', positive_class=False)])
    engine.run()
    second = engine.results.iloc[0]
    assert second.OR == pytest.approx(1/first.OR)
    assert second.p == pytest.approx(first.p)
    assert second.TP == first.FN and second.FP == first.TN
    se = np.sqrt(sum(1/first[k] for k in ['TP','FP','FN','TN']))
    assert first.p == pytest.approx(2*norm.sf(abs(np.log(first.OR)/se)))


def test_category_one_vs_rest_missing_and_labels(setup, monkeypatch):
    from library_of_stones import models
    make, frame, _ = setup
    engine = make(); engine.run()
    row = engine.raw_tables['categorical'].iloc[0]
    assert row.TP == ((frame.location == 'central') & frame.outcome).sum()
    assert row.FP == ((frame.location == 'central') & ~frame.outcome).sum()
    shown = engine.categorical.iloc[0]
    assert shown['Feature'] == 'Location: Central' and 'Central vs all other categories.' in shown['Notes']
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [EDA.PREDICTOR('location', positive_class='convexity')])
    engine.run()
    assert engine.results.iloc[0].TP == ((frame.location == 'convexity') & frame.outcome).sum()
    assert engine.results.iloc[0].n_used == 99


def test_invalid_target_and_category_rejected(setup, monkeypatch):
    from library_of_stones import models
    make, frame, _ = setup
    engine = make()
    engine.target = 'location'
    with pytest.raises(ValueError, match='binary'):
        engine.run()
    engine.target = 'outcome'
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [EDA.PREDICTOR('location', positive_class='typo')])
    with pytest.raises(ValueError, match='positive_class'):
        engine.run()


def test_empty_selection_and_constant_predictor(setup, monkeypatch):
    from library_of_stones import models
    make, frame, _ = setup
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [])
    engine = make(); engine.run()
    assert all(getattr(engine,n).empty for n in engine.raw_tables)
    frame['sign'] = True
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [EDA.PREDICTOR('sign', positive_class=True)])
    engine = make(); engine.run()
    assert np.isnan(engine.results.iloc[0].OR)
    assert np.isnan(engine.results.iloc[0].p)
    assert engine.results.iloc[0].n_used == 100


def test_display_precision():
    from types import SimpleNamespace
    from heavy_machinery.design import YlivertainenPlotStyle
    _GENERAL_EDA = SimpleNamespace(plots=YlivertainenPlotStyle(profile="general"))
    assert EDA._display_number(_GENERAL_EDA, .0002, p_value=True) == '< 0.001'
    assert EDA._display_number(_GENERAL_EDA, .12, p_value=True) == '0.12'
    assert EDA._display_number(_GENERAL_EDA, .005) == '0.005'
    assert EDA._display_number(_GENERAL_EDA, 1.20) == '1.20'


def test_zero_cell_has_no_or_and_a_fisher_p(setup, monkeypatch):
    from library_of_stones import models
    from scipy.stats import fisher_exact
    make, frame, _ = setup
    frame['sign'] = frame.outcome
    engine = make()
    monkeypatch.setattr(models,'EDA_PREDICTORS',[EDA.PREDICTOR('sign',positive_class=True)])
    engine.run()
    r=engine.results.iloc[0]
    table=[[int(r.TP),int(r.FP)],[int(r.FN),int(r.TN)]]
    expected=fisher_exact(table)[1]
    assert np.isnan(r.OR) and r.p_test == 'Fisher'
    assert r.p == pytest.approx(expected)
    assert engine.binary.iloc[0].Notes.startswith('No OR or LR:')


def test_numeric_types_negative_log_and_auc_direction(setup, monkeypatch):
    from library_of_stones import models
    make, frame, _ = setup
    frame['volume'] = 20-frame.outcome.astype(float)*10+np.arange(len(frame))*.001
    engine=make()
    monkeypatch.setattr(models,'EDA_PREDICTORS',[EDA.PREDICTOR('volume',log_transform=False)])
    engine.run()
    assert engine.results.iloc[0].auc_direction == 'Lower (observed)'
    engine.df_preeda.loc[2,'volume']=-1
    monkeypatch.setattr(models,'EDA_PREDICTORS',[EDA.PREDICTOR('volume',log_transform=True)])
    with pytest.raises(ValueError,match='nonnegative'):
        engine.run()
    engine.df_preeda['volume']=pd.to_timedelta(np.arange(100),unit='D')
    engine.schema['volume']=ColSpec('volume','timedelta')
    monkeypatch.setattr(models,'EDA_PREDICTORS',[EDA.PREDICTOR('volume',log_transform=False)])
    engine.run()
    assert 'days' in engine.continuous.iloc[0].Notes
    assert engine.results.iloc[0].n_used==100
    engine.df_preeda['volume']=np.arange(100)
    engine.schema['volume']=ColSpec('volume','count')
    engine.run()
    assert engine.results.iloc[0].table_kind=='continuous'


def test_target_reversal_swaps_groups(setup):
    make, _, _=setup
    engine=make();engine.run()
    old=engine.results.set_index('predictor')
    engine.positive_class=False;engine.run()
    new=engine.results.set_index('predictor')
    for name in ['volume','sign','location']:
        assert new.loc[name,'OR']==pytest.approx(1/old.loc[name,'OR'])
        assert new.loc[name,'p']==pytest.approx(old.loc[name,'p'])
        assert new.loc[name,'n_positive']==old.loc[name,'n_negative']


@pytest.mark.parametrize('positive_class', [True, False])
def test_continuous_no_is_total_with_the_positive_group(setup, positive_class, tmp_path):
    make, frame, _ = setup
    engine = make()
    engine.positive_class = positive_class
    engine.run()
    pair = frame[['outcome', 'volume']].dropna()
    header = f"No. (Outcome: {'Yes' if positive_class else 'No'})"
    assert engine.continuous[header].iloc[0] == f'{len(pair)} ({int(pair.outcome.eq(positive_class).sum())})'
    assert not any(column.endswith(' N') for column in engine.continuous.columns)


@pytest.mark.parametrize('redundant', [True])
def test_skip_eda_and_selection_rejects_explicit_redundant(redundant):
    with pytest.raises(ValueError, match='redundant.*skip_eda_and_selection'):
        EDA.PREDICTOR('sign', skip_eda_and_selection=True, redundant=redundant)


def test_skip_eda_and_selection_excluded_from_eda(setup, monkeypatch):
    from library_of_stones import models
    make, frame, settings = setup
    item = EDA.PREDICTOR('model_only', positive_class=False, skip_eda_and_selection=True)
    numeric = EDA.PREDICTOR('not_in_eda_frame', log_transform=True, skip_eda_and_selection=True)
    monkeypatch.setattr(models, 'EDA_PREDICTORS', settings + [item, numeric])
    engine = make()
    engine.run()
    assert 'model_only' not in set(engine.results.predictor)
    assert 'model_only' not in set(engine.raw_tables['binary'].predictor)


def test_skip_eda_and_selection_configuration():
    from library_of_stones import models
    names = {'sign_h_or_i', 'lesion_volume_ge36', 'age_ge75'}
    specs = {s.name: s for s in models.EDA_PREDICTORS}
    for name in names:
        assert name in specs
        assert specs[name].skip_eda_and_selection
        assert specs[name].positive_class is True
    assert not names.intersection(models.MODEL_SELECTION_CANDIDATES)
    assert models.MODEL_SELECTION_CANDIDATES == [s.name for s in models.EDA_PREDICTORS if not s.skip_eda_and_selection]
    explicit = {p for v in models.LITERATURE_MODEL_VARIANTS for p in v['predictors']}
    assert names <= explicit


def test_sensitivity_and_specificity_print_as_percent(setup):
    make, _, _ = setup
    engine = make(); engine.run()
    raw = engine.results.set_index('predictor').loc['sign']
    row = engine.binary.set_index('Feature').loc['Sign']
    pct = engine.plots.fmt_pct
    assert row['Sensitivity (95% CI)'] == (
        f"{pct(raw.sensitivity)} ({pct(raw.sensitivity_lo)}–{pct(raw.sensitivity_hi)})")
    assert row['Specificity (95% CI)'].startswith(pct(raw.specificity)) and row['Specificity (95% CI)'].endswith('%)')
    assert '%' not in row['OR (95% CI)']


def test_binary_counts_are_whole_and_rates_are_percent(setup):
    make, _, _ = setup
    engine = make(); engine.run()
    raw = engine.results.set_index('predictor').loc['sign']
    row = engine.binary.set_index('Feature').loc['Sign']
    pct = engine.plots.fmt_pct
    assert row['Outcome: Yes, n/N (%)'] == f"{int(raw.TP)}/{int(raw.n_positive)} ({pct(raw.TP / raw.n_positive)})"
    assert row['Outcome: No, n/N (%)'] == f"{int(raw.FP)}/{int(raw.n_negative)} ({pct(raw.FP / raw.n_negative)})"
    present = int(raw.TP + raw.FP)
    assert row['Present, n/N (%)'] == f"{present}/{int(raw.n_used)} ({pct(present / raw.n_used)})"
    assert row['PPV (95% CI)'].endswith('%)') and row['NPV (95% CI)'].endswith('%)')


def test_holm_limits_correction_to_declared_family():
    raw = pd.DataFrame({'target':['y']*3,'predictor':['a','b','redundant'],'p':[.01,.04,.001]})
    result = EDA._apply_holm(raw, holm_family=['a','b'])
    assert result.p_holm.iloc[:2].to_numpy() == pytest.approx(multipletests([.01,.04],method='holm')[1])
    assert pd.isna(result.p_holm.iloc[2])
    assert 'holm_significant' not in result
    with pytest.raises(TypeError):
        EDA._apply_holm(raw)
