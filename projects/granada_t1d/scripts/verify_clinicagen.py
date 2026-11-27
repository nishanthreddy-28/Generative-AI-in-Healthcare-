"""Independent saved-release checks. No fitting, downloads or external calls."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'Phase_5_Application'))
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from train_corrected_release import windows
from healthcare_app.cgm import CORE
from healthcare_app.cgm_feasibility import central_validity
from healthcare_app.trajectory_v2 import CorrectedSimulator, constrain_core


def verify():
    simulator = CorrectedSimulator()
    splits = json.loads((simulator.directory / 'patient_splits.json').read_text())
    groups = [set(ids) for ids in splits.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
    daily = pd.read_csv(simulator.directory / 'daily_cgm.csv')
    train = daily[daily.Patient_ID.isin(splits['train'])][CORE].to_numpy(float)
    np.testing.assert_allclose(train.mean(0), simulator.mean)
    np.testing.assert_allclose(train.std(0), simulator.std)
    entries = windows(daily[daily.Patient_ID.isin(splits['test'])])
    before_invalid, after_invalid, gan_invalid, total, projected = 0, 0, 0, 0, 0
    errors, coverage = [], []
    for patient in splits['test']:
        frame = daily[daily.Patient_ID == patient].copy()
        # Select the exact saved held-out test window, not an arbitrary later
        # 30-day window without a known future target.
        observed, truth = entries[patient][-1]
        days = pd.to_datetime(frame.date)
        found = None
        for _, segment in frame.groupby(days.diff().dt.days.ne(1).cumsum()):
            values = segment[CORE].to_numpy(np.float32)
            for start in range(0, len(values)-89, 15):
                if np.array_equal(values[start:start+30], observed) and np.array_equal(values[start+30:start+90], truth):
                    found = segment.iloc[start:start+30].copy()
        assert found is not None
        result = simulator.run(found, 100, seed=42)
        core = result['simulations'][..., :4]
        gan = result['conditional_gan_simulations'][..., :4]
        after_invalid += int((~central_validity(core)['valid']).sum())
        gan_invalid += int((~central_validity(gan)['valid']).sum())
        total += len(core)*core.shape[1]
        projected += result['sampling_diagnostics']['projected_days']
        point = result['point'][CORE].to_numpy()
        rng = np.random.default_rng(42)
        old = constrain_core(point[None] + ((rng.normal(size=(100, simulator.factor.shape[1])) @ simulator.factor.T) + rng.normal(size=(100, 240))*simulator.diagonal).reshape(100, 60, 4))
        before_invalid += int((~central_validity(old)['valid']).sum())
        errors.append(np.abs(point-truth).mean(0))
        coverage.append((np.abs(point-truth) <= simulator.radius).mean(0))
    expected = simulator.metadata['test_metrics'][simulator.metadata['selected_model']]
    np.testing.assert_allclose(np.mean(errors, axis=0), list(expected['mae'].values()), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.mean(coverage, axis=0), list(expected['nominal_80_interval_coverage'].values()), rtol=1e-5)
    assert after_invalid == gan_invalid == 0
    before = ROOT / 'docs/verification/original_artifact_hashes.json'
    preserved = None
    if before.exists():
        hashes = json.loads(before.read_text())
        changed = [name for name, digest in hashes.items() if hashlib.file_digest((ROOT / name).open('rb'), 'sha256').hexdigest() != digest]
        assert not changed, changed
        preserved = len(hashes)
    return {'test_patients': len(splits['test']), 'patient_groups_disjoint': True, 'training_only_scaler_matches': True,
            'central_mae_unchanged': dict(zip(CORE, np.mean(errors, axis=0).tolist())),
            'marginal_coverage_unchanged': dict(zip(CORE, np.mean(coverage, axis=0).tolist())),
            'sampled_day_states_per_generator': total, 'old_gaussian_moment_violations': before_invalid,
            'constrained_default_moment_violations': after_invalid, 'constrained_gan_moment_violations': gan_invalid,
            'default_projected_day_states': projected, 'original_artifacts_hash_verified': preserved,
            'selected_sampler': simulator.metadata['selected_sampler'], 'generator_evaluation': simulator.metadata['generator_evaluation'],
            'limitation': 'Bounded mathematical feasibility and internal held-out metrics are not physiological or external clinical validation.'}


if __name__ == '__main__':
    out = ROOT / 'docs/verification'
    out.mkdir(parents=True, exist_ok=True)
    result = verify()
    (out / 'cgm_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k != 'generator_evaluation'}, indent=2))
