"""Journal layout of the EDA tables (goal 5): Table A binary features, Table B measurements.

Rows by raw P; Holm-significant rows bold, the rest plain (never faded); notes become footnote letters.
The full tables (``eda.binary`` / ``eda.continuous``) stay as they are, for the supplement.
"""
import numpy as np
import pandas as pd
from test_eda_workflow import setup  # noqa: F401  (pytest fixture, used by name)
from heavy_machinery.eda import YlivertainenEDA as EDA


def _run(setup, monkeypatch, strong=False):
    make, frame, _ = setup
    if strong:   # one sign that tracks the outcome: Holm significant, no zero cell
        flip = np.random.default_rng(5).random(len(frame)) < .15
        frame['sign'] = frame.outcome ^ flip
    engine = make()
    engine.run()
    return engine


def test_table_binary_has_the_journal_columns_ordered_by_raw_p(setup, monkeypatch):
    engine = _run(setup, monkeypatch)
    table = engine._report_table('binary')[0]
    assert list(table.columns) == ['Feature', 'Outcome: No, n/N (%)', 'Outcome: Yes, n/N (%)',
                                   'Sensitivity, % (95% CI)', 'Specificity, % (95% CI)',
                                   'LR+ (95% CI)', 'LR− (95% CI)', 'OR (95% CI)', 'P', 'Holm P']
    raw = engine.raw_tables['binary']
    assert table.Feature.str.rstrip('ᵃᵇᶜᵈᵉ').tolist() == [engine._feature_label(r) for r in raw.sort_values('p').itertuples()]
    sign = raw.set_index('predictor').loc['sign']
    row = table.set_index(table.Feature.str.rstrip('ᵃᵇᶜᵈᵉ')).loc['Sign']
    assert row['Outcome: Yes, n/N (%)'] == f"{int(sign.TP)}/{int(sign.n_positive)} ({100 * sign.TP / sign.n_positive:.1f})"
    assert row['Sensitivity, % (95% CI)'] == (f"{100 * sign.sensitivity:.1f} ({100 * sign.sensitivity_lo:.1f}–"
                                              f"{100 * sign.sensitivity_hi:.1f})")
    assert '%' not in row['Sensitivity, % (95% CI)'] + row['Outcome: Yes, n/N (%)']


def test_outside_holm_family_gets_a_footnote_letter_not_a_holm_p(setup, monkeypatch):
    engine = _run(setup, monkeypatch)
    table, _, footnotes = engine._report_table('binary')
    row = table.set_index(table.Feature.str.rstrip('ᵃᵇᶜᵈᵉ')).loc['Redundant']
    assert row['Holm P'] == '' and row['P'][-1] in 'ᵃᵇᶜᵈᵉ'
    assert f"{row['P'][-1]} Outside the Holm family" in footnotes


def test_holm_significant_rows_are_bold_and_the_rest_plain(setup, monkeypatch):
    engine = _run(setup, monkeypatch, strong=True)
    table, bold, _ = engine._report_table('binary')
    raw = engine.raw_tables['binary'].sort_values('p').reset_index(drop=True)
    assert bold.tolist() == (raw.in_holm_family & raw.p_holm.lt(.05)).tolist()
    assert bold.any() and not bold.all()
    html = engine.table_binary.text
    assert html.count('<b>') == bold.sum() * len(table.columns)
    assert 'opacity' not in html and 'color' not in html   # never faded


def test_zero_cell_shows_a_dash_with_its_footnote(setup, monkeypatch):
    from library_of_stones import models
    make, frame, _ = setup
    frame['sign'] = frame.outcome
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [EDA.PREDICTOR('sign', positive_class=True)])
    engine = make(); engine.run()
    table, _, footnotes = engine._report_table('binary')
    row = table.iloc[0]
    assert row['OR (95% CI)'][0] == '—' and row['LR+ (95% CI)'] == '—'
    assert f"{row['OR (95% CI)'][-1]} No OR or LR" in footnotes


def test_table_measurements_puts_the_scale_in_its_own_column(setup, monkeypatch):
    engine = _run(setup, monkeypatch)
    table = engine._report_table('continuous')[0]
    assert list(table.columns) == ['Measurement', 'Scale and unit', 'Outcome: No, median (IQR)',
                                   'Outcome: Yes, median (IQR)', 'OR (95% CI)', 'P', 'Holm P']
    assert table.Measurement.tolist() == ['Volume']
    assert table['Scale and unit'].tolist() == ['log scale, per doubling']
    full = engine.continuous.iloc[0]
    assert table.iloc[0]['Outcome: Yes, median (IQR)'] == full['Outcome: Yes, median (IQR)']
    assert pd.notna(table.iloc[0]['OR (95% CI)'])
