"""Isolated seven-day report scenario release. HbA1c percent only; no CGM at serving."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import argparse
import copy
import hashlib
import json
from datetime import timedelta
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.linear_model import Ridge
from healthcare_app.cgm import CORE
from healthcare_app.report_scenarios import ReportGenerator, ReportCritic, draw_paths, center_paths, ridge_curve, UNIT_SOURCE
from healthcare_app.cgm_generator import energy_score
from healthcare_app.cgm_feasibility import central_validity


def build_episodes(daily, labs, splits):
    labs = labs[labs.Name.eq('Glycated hemoglobin (A1c)')].copy()
    labs['Value'] = pd.to_numeric(labs.Value, errors='coerce')
    labs['day'] = pd.to_datetime(labs.Reception_date, errors='coerce').dt.date
    # Conflicting same-day results cannot be arbitrarily selected.
    conflicts = labs.groupby(['Patient_ID', 'day']).Value.transform('nunique').gt(1)
    labs = labs[~conflicts & labs.Value.between(3, 20)].drop_duplicates(['Patient_ID', 'day'])
    daily = daily.copy()
    daily['day'] = pd.to_datetime(daily.date).dt.date
    groups = {owner: group.set_index('day') for owner, group in daily.groupby('Patient_ID')}
    bundle = {}
    for split, owners in splits.items():
        rows = []
        for owner, group in labs[labs.Patient_ID.isin(owners)].groupby('Patient_ID', sort=True):
            glucose = groups.get(owner)
            if glucose is None:
                continue
            candidates = []
            for lab in group.sort_values('day').itertuples():
                if pd.isna(lab.day):
                    continue
                dates = [lab.day+timedelta(days=i) for i in range(1, 8)]
                if all(day in glucose.index for day in dates):
                    target = glucose.loc[dates, CORE].to_numpy(dtype=float)
                    if np.isfinite(target).all() and central_validity(target)['valid'].all():
                        candidates.append({'owner': owner, 'date': str(lab.day), 'a1c': float(lab.Value), 'target': target})
            rows.extend(candidates if split == 'train' else candidates[-1:])
        bundle[split] = rows
    return bundle, int(conflicts.sum())


def train(directory, epochs=120):
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('Use a new output directory; existing releases are never overwritten.')
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(73)
    np.random.seed(73)
    torch.use_deterministic_algorithms(True)
    source = ROOT/'Phase_5_Application/models/cgm/clinicagen_001'
    splits = json.loads((source/'patient_splits.json').read_text())
    flat = [p for owners in splits.values() for p in owners]
    if len(flat) != len(set(flat)):
        raise ValueError('Patient splits overlap.')
    daily = pd.read_csv(source/'daily_cgm.csv')
    lab_path = ROOT/'Phase_1_Data_Preparation/raw_data/Biochemical_parameters.csv'
    bundle, conflicts = build_episodes(daily, pd.read_csv(lab_path), splits)
    train_rows = bundle['train']
    counts = pd.Series([r['owner'] for r in train_rows]).value_counts()
    weights = np.array([1/counts[r['owner']] for r in train_rows], dtype=float)
    weights /= weights.sum()
    a1c = np.array([r['a1c'] for r in train_rows])
    target = np.stack([r['target'] for r in train_rows])
    mean = float(np.average(a1c, weights=weights))
    std = float(np.sqrt(np.average((a1c-mean)**2, weights=weights)))
    c = (a1c-mean)/std
    ridge = Ridge(alpha=1.).fit(c[:, None], target.reshape(-1, 28), sample_weight=weights*len(target))
    target_mean = np.average(target.mean(1), axis=0, weights=weights)
    scale = np.sqrt(np.average(((target-target_mean)**2).mean(1), axis=0, weights=weights)).clip(1.)
    metadata = {'version': 'report_001', 'features': ['hba1c_percent'], 'horizon': 7,
                'unit_source': UNIT_SOURCE, 'lab_date_basis': 'Laboratory reception date; result availability time is not provided.',
                'a1c_mean': mean, 'a1c_std': std, 'a1c_min': float(a1c.min()), 'a1c_max': float(a1c.max()),
                'ridge_intercept': ridge.intercept_.reshape(7, 4).tolist(),
                'ridge_slope': ridge.coef_[:, 0].reshape(7, 4).tolist(), 'target_std': scale.tolist(),
                'selected_sampler': 'matched_residual', 'seed': 73,
                'input_source_hashes': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in (lab_path, source/'daily_cgm.csv', source/'patient_splits.json')},
                'counts': {split: {'patients': len({r['owner'] for r in rows}), 'episodes': len(rows)} for split, rows in bundle.items()},
                'conflicting_lab_rows_excluded': conflicts,
                'limitations': ['Research scenarios, not measured history or validated personal predictions.',
                               'HbA1c alone leaves large uncertainty; diet, insulin and activity effects are not modelled.',
                               'Single Granada cohort; no external or prospective clinical validation.',
                               'Daily moment feasibility does not establish physiological time-series validity.']}
    residuals = (target-ridge_curve(a1c, metadata))/scale
    owners = sorted(counts.index)
    arrays = {'a1c': a1c, 'residuals': residuals,
              'owner_counts': np.array([counts[r['owner']] for r in train_rows]),
              'owner_codes': np.array([owners.index(r['owner']) for r in train_rows])}
    def supported(value):
        return metadata['a1c_min'] <= value <= metadata['a1c_max'] and len(np.unique(arrays['owner_codes'][np.abs(a1c-value) <= 1])) >= 8
    supported_bundle = {split: [r for r in rows if supported(r['a1c'])] for split, rows in bundle.items()}
    metadata['supported_evaluation_counts'] = {s: len(rows) for s, rows in supported_bundle.items() if s != 'train'}
    if min(len(supported_bundle[s]) for s in ('validation', 'calibration', 'test')) < 15:
        raise ValueError('Insufficient held-out report examples after support checks.')
    generator, critic = ReportGenerator(), ReportCritic()
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(.5, .9))
    opt_d = torch.optim.Adam(critic.parameters(), lr=2e-4, betas=(.5, .9))
    dataset = TensorDataset(torch.tensor(c[:, None], dtype=torch.float32), torch.tensor(residuals, dtype=torch.float32))
    sampler = WeightedRandomSampler(torch.tensor(weights), len(target), replacement=True, generator=torch.Generator().manual_seed(73))
    loader = DataLoader(dataset, batch_size=64, sampler=sampler)
    def evaluate(split, candidate, paths_count=48):
        rows = supported_bundle[split]
        scores, mae = [], []
        for index, row in enumerate(rows):
            paths = draw_paths(row['a1c'], paths_count, 400+index, metadata, arrays, generator, candidate)
            scores.append(float(energy_score(paths[None], row['target'][None], scale)[0]))
            mae.append(np.abs(center_paths(paths)-row['target']).mean(0))
        return {'energy_score': float(np.mean(scores)), 'central_mae': dict(zip(CORE, np.mean(mae, axis=0).tolist())), 'patients': len(rows)}
    best, state, history = float('inf'), None, []
    for epoch in range(epochs):
        generator.train(); critic.train()
        for condition, real in loader:
            opt_d.zero_grad()
            fake = generator(condition, torch.randn(len(real), 16))
            loss_d = nn.functional.binary_cross_entropy_with_logits(critic(condition, real), torch.full((len(real), 1), .9))
            loss_d += nn.functional.binary_cross_entropy_with_logits(critic(condition, fake.detach()), torch.zeros(len(real), 1))
            loss_d.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 1.); opt_d.step()
            opt_g.zero_grad()
            fake = generator(condition, torch.randn(len(real), 16))
            adversarial = nn.functional.binary_cross_entropy_with_logits(critic(condition, fake), torch.ones(len(real), 1))
            moments = (fake.mean(0)-real.mean(0)).square().mean() + (fake.std(0)-real.std(0)).square().mean()
            loss_g = adversarial + 2*moments
            loss_g.backward(); nn.utils.clip_grad_norm_(generator.parameters(), 1.); opt_g.step()
        if (epoch+1) % 10 == 0 or epoch == 0:
            generator.eval()
            score = evaluate('validation', 'conditional_gan')['energy_score']
            history.append({'epoch': epoch+1, 'validation_energy_score': score})
            if score < best:
                best, state = score, copy.deepcopy(generator.state_dict())
            print(f'Report GAN epoch {epoch+1}: validation energy {score:.4f}', flush=True)
    generator.load_state_dict(state); generator.eval()
    validation = {name: evaluate('validation', name) for name in ('conditional_gan', 'matched_residual')}
    metadata['selected_sampler'] = min(validation, key=lambda name: validation[name]['energy_score'])
    metadata['validation'] = validation
    metadata['training_history'] = history
    metadata['test'] = {name: evaluate('test', name) for name in ('conditional_gan', 'matched_residual')}
    # Calibrate the exact deterministic serving centre and seed, with one
    # episode per calibration patient. No calibration labels select the model.
    errors = []
    for row in supported_bundle['calibration']:
        center = center_paths(draw_paths(row['a1c'], 100, 42, metadata, arrays, generator))
        errors.append(np.abs(center-row['target']))
    errors = np.stack(errors)
    level = min(1., np.ceil((len(errors)+1)*.8)/len(errors))
    radius = np.quantile(errors, level, axis=0, method='higher')
    coverage, widths = [], []
    for row in supported_bundle['test']:
        center = center_paths(draw_paths(row['a1c'], 100, 42, metadata, arrays, generator))
        coverage.append((np.abs(center-row['target']) <= radius).mean(0))
        widths.append(2*radius.mean(0))
    metadata['calibration'] = {'patients': len(errors), 'nominal_marginal_coverage': .8,
                               'test_marginal_coverage': dict(zip(CORE, np.mean(coverage, axis=0).tolist())),
                               'mean_interval_width': dict(zip(CORE, np.mean(widths, axis=0).tolist())),
                               'center_paths': 100, 'center_seed': 42,
                               'note': 'Marginal per-day research intervals; no whole-path or individual guarantee.'}
    torch.save(generator.state_dict(), directory/'generator.pt')
    np.savez_compressed(directory/'training_residuals.npz', **arrays)
    np.savez_compressed(directory/'calibration.npz', radius=radius)
    (directory/'release.json').write_text(json.dumps(metadata, indent=2, allow_nan=False))
    (directory/'patient_splits.json').write_text(json.dumps(splits, indent=2))
    required = ['release.json', 'generator.pt', 'training_residuals.npz', 'calibration.npz']
    (directory/'manifest.json').write_text(json.dumps({name: hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in required}, indent=2))
    print(json.dumps({'selected': metadata['selected_sampler'], 'validation': validation, 'test': metadata['test'], 'calibration': metadata['calibration']}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'Phase_5_Application/models/report/report_001')
    parser.add_argument('--epochs', type=int, default=120)
    args = parser.parse_args()
    train(args.output, args.epochs)
