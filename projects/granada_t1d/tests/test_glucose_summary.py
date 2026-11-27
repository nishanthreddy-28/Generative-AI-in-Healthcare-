import numpy as np
import pandas as pd
import pytest
from healthcare_app.cgm import aggregate_cgm
from healthcare_app.glucose_summary import measured_summary
from healthcare_app.charts import range_bar, week_chart


def test_weighted_metrics_match_actual_observed_readings_with_missing_bins():
    values = np.concatenate([np.full(64, 60.), np.full(80, 150.), np.full(96, 240.)])
    frame = pd.DataFrame({'timestamp': [str(t) for day, n in enumerate([64, 80, 96])
                                      for t in pd.date_range(f'2026-09-{day+1:02}', periods=n, freq='15min')],
                          'glucose_mg_dl': values})
    daily, _ = aggregate_cgm(frame)
    window = daily.set_index(pd.to_datetime(daily.date))
    summary = measured_summary({'observed_window': window}, daily)
    assert summary['mean'] == pytest.approx(values.mean())
    assert summary['low'] == pytest.approx(64/240*100)
    assert summary['in_range'] == pytest.approx(80/240*100)
    assert summary['high'] == pytest.approx(96/240*100)
    assert summary['coverage'] == pytest.approx(240/288*100)
    assert summary['cv'] == pytest.approx(values.std(ddof=1)/values.mean()*100)
    assert sum(v['value'] for v in range_bar(summary)['data']['values']) == pytest.approx(100)
    # The chat facts must describe the same weighted value as the cards.
    from healthcare_app.patient_context import build_context
    fake = {'observed_window': window, 'point': window, 'artifact_fingerprint': 'fixture',
            'window_dates': ('2026-09-01', '2026-09-03'), 'seed': 1}
    context = build_context(simulation=fake, daily=daily)
    assert f"{values.mean():.2f} mg/dL" in next(f['text'] for f in context['facts'] if f['id'] == 'O1')


def test_summary_only_uses_the_selected_model_window():
    daily = pd.DataFrame({'date': ['2026-09-01', '2026-09-02'], 'glucose_mean': [100., 300.],
                          'glucose_std': [10., 20.], 'readings_count': [96, 96],
                          'tir_70_180': [100., 0.], 'tbr_below_70': [0., 0.]})
    window = daily.iloc[:1].set_index(pd.to_datetime(daily.date.iloc[:1]))
    summary = measured_summary({'observed_window': window}, daily)
    assert summary['mean'] == 100 and summary['in_range'] == 100 and summary['high'] == 0
