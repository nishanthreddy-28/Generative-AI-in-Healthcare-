"""Independently rebuild report targets and verify the serving release and holdouts."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import hashlib
import importlib.util
import json
import numpy as np
import pandas as pd
from healthcare_app.report_scenarios import ReportScenarioSimulator, center_paths, draw_paths
from healthcare_app.cgm_feasibility import central_validity
from healthcare_app.cgm import CORE


def verify():
    simulator = ReportScenarioSimulator()
    metadata = simulator.metadata
    for name, expected in metadata['input_source_hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    spec = importlib.util.spec_from_file_location('verify_report_training', ROOT/'Phase_5_Application/train_report_scenarios.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    splits = json.loads((simulator.directory/'patient_splits.json').read_text())
    original = json.loads((ROOT/'Phase_5_Application/models/cgm/clinicagen_001/patient_splits.json').read_text())
    assert splits == original
    flat = [p for group in splits.values() for p in group]
    assert len(flat) == len(set(flat))
    daily = pd.read_csv(ROOT/'Phase_5_Application/models/cgm/clinicagen_001/daily_cgm.csv')
    labs = pd.read_csv(ROOT/'Phase_1_Data_Preparation/raw_data/Biochemical_parameters.csv')
    bundle, conflicts = module.build_episodes(daily, labs, splits)
    train = bundle['train']
    np.testing.assert_allclose(simulator.arrays['a1c'], [r['a1c'] for r in train])
    for i, row in enumerate(train):
        condition = (row['a1c']-metadata['a1c_mean'])/metadata['a1c_std']
        base = np.asarray(metadata['ridge_intercept'])+condition*np.asarray(metadata['ridge_slope'])
        reconstructed = base+simulator.arrays['residuals'][i]*np.asarray(metadata['target_std'])
        np.testing.assert_allclose(reconstructed, row['target'], atol=1e-10)
    assert metadata['selected_sampler'] == min(metadata['validation'], key=lambda k: metadata['validation'][k]['energy_score'])
    def allowed(row):
        neighbours = np.unique(simulator.arrays['owner_codes'][np.abs(simulator.arrays['a1c']-row['a1c']) <= 1])
        return metadata['a1c_min'] <= row['a1c'] <= metadata['a1c_max'] and len(neighbours) >= 8
    calibration_errors = []
    for row in filter(allowed, bundle['calibration']):
        center = center_paths(draw_paths(row['a1c'], 100, 42, metadata, simulator.arrays, simulator.generator))
        calibration_errors.append(np.abs(center-row['target']))
    errors = np.stack(calibration_errors)
    level = min(1, np.ceil((len(errors)+1)*.8)/len(errors))
    np.testing.assert_allclose(np.quantile(errors, level, axis=0, method='higher'), simulator.radius)
    coverage, mae, widths = [], [], []
    states = 0
    for row in filter(allowed, bundle['test']):
        paths = draw_paths(row['a1c'], 100, 42, metadata, simulator.arrays, simulator.generator)
        center = center_paths(paths)
        assert central_validity(paths)['valid'].all() and central_validity(center)['valid'].all()
        states += paths.shape[0]*paths.shape[1]
        lower, upper = center-simulator.radius, center+simulator.radius
        lower[:, 0] = np.maximum(lower[:, 0], 40); upper[:, 0] = np.minimum(upper[:, 0], 500)
        lower[:, 1:3] = np.maximum(lower[:, 1:3], 0); upper[:, 1:3] = np.minimum(upper[:, 1:3], 100)
        lower[:, 3] = np.maximum(lower[:, 3], 0)
        coverage.append(((row['target'] >= lower) & (row['target'] <= upper)).mean(0))
        mae.append(np.abs(center-row['target']).mean(0))
        widths.append((upper-lower).mean(0))
    np.testing.assert_allclose(np.mean(coverage, axis=0), list(metadata['calibration']['test_marginal_coverage'].values()))
    return {'selected_sampler': metadata['selected_sampler'], 'train_patients': metadata['counts']['train']['patients'],
            'train_episodes': len(train), 'validation_patients': len(bundle['validation']),
            'calibration_patients': len(calibration_errors), 'test_patients': len(coverage),
            'serving_day_states_checked': states, 'invalid_day_states': 0, 'patient_splits_unchanged': True,
            'source_hashes_unchanged': True, 'conflicting_lab_rows_excluded': conflicts,
            'serving_central_mae': dict(zip(CORE, np.mean(mae, axis=0).tolist())),
            'serving_test_marginal_coverage': dict(zip(CORE, np.mean(coverage, axis=0).tolist())),
            'serving_mean_clipped_interval_width': dict(zip(CORE, np.mean(widths, axis=0).tolist())),
            'validation': metadata['validation'], 'test_distribution_scores': metadata['test'],
            'note': 'GAN narrowly selected on validation. Baseline had a better held-out test energy score; no superiority claim.'}


if __name__ == '__main__':
    report = verify()
    target = ROOT/'docs/verification/report_scenario_metrics.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2))
