import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from test_inference_reuse import setup  # noqa: F401  (pytest fixture, used by name)
from heavy_machinery.design import YlivertainenPlotStyle


@pytest.fixture
def overview_setup(setup, monkeypatch):
    obj, engine, raw = setup
    raw.loc[1] = raw.iloc[0]
    raw.loc[1, 'model_id'] = 'top_1_variable'
    rows = pd.DataFrame([
        dict(target='high_stage', model_id='one', n_predictors=2, auc_apparent=.75,
             auc_corrected=.6746, best_own_single='x', best_own_auc_corrected=.65,
             delta_own_corrected=.0246, delta_own_ci_lo_corrected=-.02, delta_own_ci_hi_corrected=.08,
             reference='x', delta_ref_corrected=.0002, delta_ref_ci_lo_corrected=-.03, delta_ref_ci_hi_corrected=.04,
             gain_interval_method='fixture'),
        dict(target='high_stage', model_id='top_1_variable', n_predictors=1,
             auc_apparent=.72, auc_corrected=.6744, reference='x', gain_interval_method='fixture')])
    details = {}
    for row in rows.to_dict('records'):
        details['high_stage/' + row['model_id']] = dict(imputations=20, n=352, events=105,
            n_bootstrap=1000, metrics=[dict(metric=metric, apparent=a, optimism_corrected=c)
            for metric, a, c in [('AUC',row['auc_apparent'],row['auc_corrected']),
                                  ('Brier score',.18,.19),('Calibration slope',1.,.9)]])
    original = obj._run_inferential
    def stage(*a, **kw):
        result = original(*a, **kw)
        folder = Path(kw['output_root']) / 'inferential' / 'tables'
        rows.to_parquet(folder / 'model_overview.parquet', index=False)
        (folder / 'validation_by_model.json').write_text(json.dumps(details))
        return result
    monkeypatch.setattr(obj, '_run_inferential', stage)
    return obj, engine, rows


def test_two_tables_sorted_and_precision_preserved(overview_setup):
    obj, _, rows = overview_setup
    obj.run()
    for name in ['model_comparison', 'model_gain']:
        table = getattr(obj, name)
        assert list(table.model_id) == ['one','top_1_variable']
    assert obj.model_comparison.auc_corrected.tolist() == ['0.67','0.67']
    pd.testing.assert_frame_equal(obj._overview_results, rows)
    assert obj.model_comparison.loc[0, 'brier_corrected'] == '0.19'


def test_load_recreates_tables_figures_and_captions_without_calculations(overview_setup, monkeypatch):
    obj, engine, rows = overview_setup
    obj.run()
    other = engine()
    from functools import wraps
    monkeypatch.setattr(other, '_calculate', wraps(other._calculate)(lambda **k: pytest.fail('fitting ran')))
    from heavy_machinery.inferential_multivariate import ModelValidation
    from heavy_machinery.inferential_multivariate import VariableSelection
    monkeypatch.setattr(ModelValidation, 'validate_imputed_frames', lambda *a, **k: pytest.fail('resampling ran'))
    monkeypatch.setattr(VariableSelection, 'select_variables_imputed', lambda *a, **k: pytest.fail('selection ran'))
    other.load()
    bounds = [c for c in rows if 'ci_lo' in c or 'ci_hi' in c]
    pd.testing.assert_frame_equal(other._overview_frame()[bounds], rows[bounds])
    for name in ['model_comparison','model_gain']:
        pd.testing.assert_frame_equal(getattr(obj,name),getattr(other,name))
        outputs = [YlivertainenPlotStyle(profile="general").plot_overview(x, name) for x in (obj,other)]
        assert outputs[0][1:] == outputs[1][1:]
        if name == 'model_gain':
            # The loaded gain whiskers are the saved CI bounds, not recalculated ones.
            for ax, arm in zip(outputs[1][0].axes, ('own', 'ref')):
                expected = rows.loc[0, [f'delta_{arm}_ci_lo_corrected', f'delta_{arm}_ci_hi_corrected']].to_numpy(dtype=float)
                assert any(np.asarray(line.get_xdata()).shape == (2,) and
                           np.allclose(line.get_xdata(), expected) for line in ax.lines)
        pixels = []
        for fig, title, legend in outputs:
            assert title and legend and not fig.texts
            assert title not in [ax.get_title() for ax in fig.axes]
            fig.draw_without_rendering()
            pixels.append(np.asarray(fig.canvas.buffer_rgba()).copy())
            plt.close(fig)
        np.testing.assert_array_equal(*pixels)


def test_missing_or_inconsistent_overview_fails_clearly(overview_setup):
    obj, _, _ = overview_setup
    with pytest.raises(ValueError, match='overview'): YlivertainenPlotStyle(profile="general").plot_overview(obj, 'model_gain')
    obj.run()
    obj.validation_results['high_stage/one']['metrics'][0]['optimism_corrected'] = .9
    with pytest.raises(ValueError, match='disagree'): YlivertainenPlotStyle(profile="general").plot_overview(obj, 'model_comparison')


def test_corrupt_overview_rejected(overview_setup):
    obj, engine, _ = overview_setup
    obj.run()
    (Path(obj.output_root)/'inferential/tables/model_overview.parquet').write_bytes(b'broken')
    with pytest.raises(ValueError, match='Damaged'): engine().load()


def test_actual_small_run_and_new_object_load(tmp_path, monkeypatch):
    from test_imputed_validation import frames
    from library_of_stones.end_schema import ColSpec
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    from heavy_machinery.inferential_multivariate import ModelValidation
    from heavy_machinery.inferential_multivariate import ModelComparison
    data = frames()
    schema = {c: ColSpec(c, 'binary' if c == 'y' else 'continuous') for c in data[0]}
    obj = Inf(data, schema, resamples=8, target='high_stage')
    obj.output_root = tmp_path
    variants = [Inf.InferentialModelVariant('pair', 'Pair', '', 'y', ('x','z'), True),
                Inf.InferentialModelVariant('top_1_variable', 'Selected single', '', 'y', ('x',), True)]
    monkeypatch.setattr(obj, '_select_notebook_models', lambda *a, **k: (variants, ['x', 'z']))
    obj.run()
    other = Inf(data, schema, resamples=8, target='high_stage')
    other.output_root = tmp_path
    monkeypatch.setattr(ModelValidation, 'validate_model_variants', lambda *a, **k: pytest.fail('fitting on load'))
    monkeypatch.setattr(ModelComparison, 'run_comparison_stage', lambda *a, **k: pytest.fail('resampling on load'))
    other.load()
    for name in ['model_comparison', 'model_gain']:
        pd.testing.assert_frame_equal(getattr(obj, name), getattr(other, name))
        a, b = YlivertainenPlotStyle(profile="general").plot_overview(obj, name), YlivertainenPlotStyle(profile="general").plot_overview(other, name)
        assert a[1:] == b[1:]
        assert '151 patients' in a[2]
        plt.close(a[0]); plt.close(b[0])


def test_unknown_overview_name_is_refused(overview_setup):
    obj, _, _ = overview_setup
    obj.run()
    with pytest.raises(ValueError, match='model_comparison'):
        YlivertainenPlotStyle(profile="general").plot_overview(obj, 'model_discrimination')


def test_overview_figures_use_the_labels_and_explain_the_superscripts(overview_setup):
    obj, _, _ = overview_setup
    obj.run()
    for name in ("model_comparison", "model_gain"):
        fig, _, legend = YlivertainenPlotStyle(profile="general").plot_overview(obj, name)
        labels = [t.get_text().split("\n")[0] for t in fig.axes[0].get_yticklabels()]
        expected = ["One [2]", "Top 1 variable"] if name == "model_comparison" else ["One [2]"]  # gain omits self-comparison
        assert labels == expected
        assert "superscripts are reference numbers" in legend


def test_model_gain_shows_each_gain_with_its_ci_in_one_column(overview_setup):
    obj, _, _ = overview_setup
    obj.run()
    gain = obj.model_gain.set_index('model_id')
    assert not [c for c in gain.columns if '_ci_' in c]
    assert gain.loc['one', 'delta_own_corrected'] == '0.02 (-0.02–0.08)'
    assert gain.loc['one', 'delta_ref_corrected'] == '0.00 (-0.03–0.04)'
    assert gain.loc['top_1_variable', 'delta_own_corrected'] == ''
    # The graph still reads the unjoined numbers.
    assert obj._overview_frame()['delta_own_ci_lo_corrected'].notna().any()


def test_model_comparison_shows_each_corrected_metric_with_its_ci(overview_setup):
    obj, _, _ = overview_setup
    obj.run()
    obj.validation_results['high_stage/one'].update(
        auc_ci_corrected=[.60, .74], brier_ci_corrected=[.16, .22], slope_ci_corrected=[.61, 1.20])
    table = obj.model_comparison.set_index('model_id')
    assert table.loc['one', 'auc_corrected'] == '0.67 (0.60–0.74)'
    assert table.loc['one', 'brier_corrected'] == '0.19 (0.16–0.22)'
    assert table.loc['one', 'calibration_slope_corrected'] == '0.90 (0.61–1.20)'
    assert table.loc['top_1_variable', 'auc_corrected'] == '0.67'   # saved before the CI existed

def test_calibration_table_shows_the_corrected_ici_e50_e90_without_an_interval(overview_setup):
    obj, _, _ = overview_setup
    obj.run()
    obj.validation_results['high_stage/one']['calibration'] = {
        'smooth': {'ICI': .031, 'E50': .024, 'E90': .071, 'apparent': {'ICI': .01, 'E50': .008, 'E90': .02}}}
    table = obj.calibration.set_index('Model')
    assert list(table.columns) == ['ICI', 'E50', 'E90']
    assert table.loc['one', 'ICI'] == '0.03' and table.loc['one', 'E90'] == '0.07'
    assert 'top_1_variable' not in table.index          # saved before S4: no smooth calibration

def test_gain_plot_says_what_each_comparator_is_in_plain_words(overview_setup):
    """Fig 5 wording: panel titles name the comparator and how it was chosen; no code names."""
    obj, _, _ = overview_setup
    obj.run()
    fig = YlivertainenPlotStyle(profile="general").plot_overview(obj, 'model_gain')[0]
    own, ref = fig.axes[:2]
    assert own.get_title() == "A · Versus the model’s own predictor\nwith the highest AUC"
    assert ref.get_title().startswith("B · Versus ") and ref.get_title().endswith(
        "\n(highest single-predictor AUC in this cohort)")
    assert "_" not in ref.get_title()
    labels = [t.get_text() for t in own.get_yticklabels()]
    assert any("\nOwn best predictor: " in label for label in labels)
    assert not any("_" in label.split("\n")[-1] for label in labels)
    plt.close(fig)

def test_shrunk_intercept_keeps_the_average_risk_and_is_the_ml_intercept_without_shrinkage():
    import statsmodels.api as sm
    from heavy_machinery.inferential_multivariate import ModelValidation
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(400, 2))
    y = (rng.random(400) < 1 / (1 + np.exp(-(-1 + Z @ [.8, -.5])))).astype(float)
    fit = sm.Logit(y, sm.add_constant(Z)).fit(disp=0)
    assert np.isclose(ModelValidation.shrunk_intercept([Z], [y], fit.params[1:], 1.), fit.params[0], atol=1e-6)
    a = ModelValidation.shrunk_intercept([Z], [y], fit.params[1:], .8)
    assert np.isclose((1 / (1 + np.exp(-(a + .8 * Z @ fit.params[1:])))).mean(), y.mean(), atol=1e-6)

def test_shrunken_table_multiplies_each_coefficient_by_the_corrected_slope(tmp_path):
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    from library_of_stones.end_schema import ColSpec
    rng = np.random.default_rng(3)
    frames = []
    for _ in range(2):
        x, b = rng.normal(10, 2, 300), rng.random(300) < .4
        y = rng.random(300) < 1 / (1 + np.exp(-(-6 + .5 * x + .7 * b)))
        frames.append(pd.DataFrame({'high_stage': y, 'x': x, 'b': b}))
    schema = {'high_stage': ColSpec('high_stage', 'binary'), 'x': ColSpec('x', 'continuous'), 'b': ColSpec('b', 'binary')}
    obj = Inf(frames, schema, target='high_stage', resamples=1000)
    obj.plots = YlivertainenPlotStyle(profile="general")
    rows, _ = Inf._fit_multivariable_logistic(frames, schema, 'high_stage', ['x', 'b'], measured=frames[0])
    obj.results = rows.assign(model_id='one', target_positive_class=True)
    obj.validation_results = {'high_stage/one': {'metrics': [{'metric': 'Calibration slope', 'optimism_corrected': .9}]}}
    table = obj.shrunken
    assert list(table.columns) == ['Model', 'Predictor', 'OR', 'OR shrunk', 'Shrinkage', 'Intercept shrunk']
    assert len(table) == 2 and set(table['Shrinkage']) == {'0.90'}
    assert table['OR shrunk'].tolist() == [obj.plots.fmt_est(v) for v in obj._per_step(obj.results)['or'] ** .9]
