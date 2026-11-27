"""Descriptive summaries computed from observed bins, separate from forecasts."""
import numpy as np


def simulated_summary(result):
    point = result['point']
    return {'mean': float(point.glucose_mean.mean()), 'in_range': float(point.tir_70_180.mean()),
            'low': float(point.tbr_below_70.mean()),
            'high': float(100-point.tir_70_180.mean()-point.tbr_below_70.mean()),
            'start': point.index[0], 'end': point.index[-1], 'coverage': None, 'days': len(point),
            'basis': 'Generated research scenarios', 'cv': float(point.glucose_cv.mean())}


def measured_summary(result, daily=None):
    window = result['observed_window']
    if daily is None:
        return {'mean': float(window.glucose_mean.mean()), 'in_range': float(window.tir_70_180.mean()),
                'low': float(window.tbr_below_70.mean()),
                'high': float(100-window.tir_70_180.mean()-window.tbr_below_70.mean()),
                'start': window.index[0], 'end': window.index[-1], 'coverage': None,
                'basis': 'Average of daily summaries', 'days': len(window), 'cv': None}
    observed = daily.set_index('date').loc[window.index.strftime('%Y-%m-%d')]
    n = observed.readings_count.to_numpy(dtype=float)
    means = observed.glucose_mean.to_numpy(dtype=float)
    count = n.sum()
    mean = float(np.average(means, weights=n))
    low = float(np.average(observed.tbr_below_70, weights=n))
    tir = float(np.average(observed.tir_70_180, weights=n))
    pooled_variance = float(np.sum((n-1)*observed.glucose_std.to_numpy()**2 + n*(means-mean)**2)/(count-1))
    return {'mean': mean, 'in_range': tir, 'low': low, 'high': max(0., 100-tir-low),
            'cv': float(np.sqrt(pooled_variance)/mean*100), 'start': window.index[0], 'end': window.index[-1],
            'coverage': float(count/(len(window)*96)*100), 'days': len(window),
            'basis': 'Measured 15-minute bins'}
