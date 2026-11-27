"""New isolated GAN release; frozen existing VAE/forecaster/calibration retained.

Train GAN on training patients, choose checkpoint/sampler on validation patients,
then measure held-out test performance. Original artifacts are never overwritten.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import argparse
import copy
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from train_corrected_release import windows
from healthcare_app.trajectory_v2 import CorrectedSimulator, constrain_core
from healthcare_app.cgm_generator import ResidualTrajectoryGenerator, ResidualTrajectoryCritic, sample_generator, energy_score
from healthcare_app.cgm_feasibility import project_sensitivity, central_validity


def train(outdir, epochs):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    source = ROOT / 'Phase_5_Application/models/cgm/release_001'
    simulator = CorrectedSimulator(source)
    splits = json.loads((source / 'patient_splits.json').read_text())
    daily = pd.read_csv(source / 'daily_cgm.csv')
    entries = windows(daily)
    bundle = {}
    for name in ('train', 'validation', 'test'):
        rows, owners = [], []
        for patient in splits[name]:
            candidates = entries[patient]
            if name == 'test':
                candidates = candidates[-1:]
            elif len(candidates) > 40:
                candidates = [candidates[i] for i in np.linspace(0, len(candidates)-1, 40).astype(int)]
            rows.extend(candidates); owners.extend([patient] * len(candidates))
        x, y = np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])
        tensor = torch.tensor((x - simulator.mean) / simulator.std, dtype=torch.float32)
        with torch.inference_mode():
            z, _ = simulator.vae.encode(tensor)
            point = constrain_core(simulator.forecaster(tensor, z).numpy() * simulator.std + simulator.mean)
        bundle[name] = {'x': tensor, 'z': z, 'y': y, 'point': point, 'owners': np.array(owners)}
    z_mean, z_std = bundle['train']['z'].mean(0), bundle['train']['z'].std(0).clamp_min(.01)
    for data in bundle.values():
        data['condition'] = torch.cat([(data['z'] - z_mean) / z_std, data['x'][:, -1]], dim=1)
    residual = (bundle['train']['y'] - bundle['train']['point']) / simulator.std
    offset = residual.mean(axis=(0, 1)).astype(np.float32)
    scale = residual.std(axis=(0, 1)).clip(.01).astype(np.float32)
    target = torch.tensor((residual - offset) / scale, dtype=torch.float32)
    generator, critic = ResidualTrajectoryGenerator(), ResidualTrajectoryCritic()
    opt_g, opt_d = torch.optim.Adam(generator.parameters(), lr=.0003), torch.optim.Adam(critic.parameters(), lr=.0003)
    loader = DataLoader(TensorDataset(bundle['train']['condition'].clone(), target), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    best, state, history = float('inf'), None, []
    def predict(data, candidate):
        if candidate == 'conditional_gan':
            residuals = sample_generator(generator, data['condition'], offset, scale, 16, 42) * simulator.std
        else:
            rng = np.random.default_rng(42)
            n = len(data['y']) * 16
            residuals = ((rng.normal(size=(n, simulator.factor.shape[1])) @ simulator.factor.T) + rng.normal(size=(n, 240)) * simulator.diagonal).reshape(len(data['y']), 16, 60, 4)
        proposals = constrain_core(data['point'][:, None] + residuals)
        paths, diagnostics = project_sensitivity(proposals)
        return paths, diagnostics
    def evaluate(data, candidate):
        paths, diagnostics = predict(data, candidate)
        scores = energy_score(paths, data['y'], simulator.std)
        balanced = float(np.mean([scores[data['owners'] == p].mean() for p in np.unique(data['owners'])]))
        return {'energy_score': balanced, 'sample_glucose_std': float(paths[..., 0].std(axis=1).mean()),
                'sampling': diagnostics, 'central_invalid_days': int((~central_validity(data['point'])['valid']).sum())}
    for epoch in range(epochs):
        generator.train(); critic.train()
        for condition, real in loader:
            opt_d.zero_grad()
            fake = generator(condition, torch.randn(len(real), 16))
            d_loss = F.binary_cross_entropy_with_logits(critic(real, condition), torch.full((len(real), 1), .9)) + F.binary_cross_entropy_with_logits(critic(fake.detach(), condition), torch.zeros(len(real), 1))
            d_loss.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1); opt_d.step()
            opt_g.zero_grad()
            adv = F.binary_cross_entropy_with_logits(critic(fake, condition), torch.ones(len(real), 1))
            moments = (fake.mean(0) - real.mean(0)).square().mean() + (fake.std(0) - real.std(0)).square().mean()
            g_loss = adv + 2 * moments
            g_loss.backward(); torch.nn.utils.clip_grad_norm_(generator.parameters(), 1); opt_g.step()
        generator.eval()
        score = evaluate(bundle['validation'], 'conditional_gan')['energy_score']
        history.append({'epoch': epoch + 1, 'validation_energy_score': score})
        if score < best:
            best, state = score, copy.deepcopy(generator.state_dict())
        print('GAN epoch', epoch + 1, 'validation energy', round(score, 5), flush=True)
    generator.load_state_dict(state); generator.eval()
    validation = {name: evaluate(bundle['validation'], name) for name in ('gaussian_residual', 'conditional_gan')}
    selected = min(validation, key=lambda name: validation[name]['energy_score'])
    test = {name: evaluate(bundle['test'], name) for name in validation}
    # New release files only. Input data/splits are copied for reproducibility.
    outdir.mkdir(parents=True, exist_ok=False)
    for name in ('pattern_vae.pt', 'pattern_forecaster.pt', 'calibration.npz', 'patient_splits.json', 'daily_cgm.csv', 'data_quality.json'):
        shutil.copyfile(source / name, outdir / name)
    torch.save({'state_dict': state, 'z_mean': z_mean, 'z_std': z_std,
                'offset': torch.tensor(offset), 'scale': torch.tensor(scale)}, outdir / 'conditional_generator.pt')
    metadata = copy.deepcopy(simulator.metadata)
    metadata.update({'clinicagen_version': 1, 'selected_sampler': selected,
                     'generation': 'Validation-selected residual sampler; conditional GAN and Gaussian comparator both evaluated after bounded 96-reading construction. No causal treatment model.',
                     'generator_evaluation': {'validation': validation, 'test': test, 'history': history,
                                              'selection': 'Patient-averaged multivariate energy score on validation; test never used for selection',
                                              'paths_per_condition': 16, 'seed': 42},
                     'base_release': 'release_001; frozen central prediction and original marginal calibration unchanged'})
    (outdir / 'release.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    required = ('release.json', 'pattern_vae.pt', 'pattern_forecaster.pt', 'calibration.npz', 'conditional_generator.pt')
    manifest = {name: hashlib.sha256((outdir / name).read_bytes()).hexdigest() for name in required}
    (outdir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Selected sampler:', selected, 'Test energy scores:', {k: v['energy_score'] for k, v in test.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir', type=Path, default=ROOT / 'Phase_5_Application/models/cgm/clinicagen_001')
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    if args.outdir.exists():
        parser.error('Use a new release directory; existing artifacts are never overwritten.')
    if not 1 <= args.epochs <= 40:
        parser.error('Epoch budget must be between 1 and 40.')
    train(args.outdir, args.epochs)
