"""HbA1c-conditioned research scenarios. Generated values are never observations."""
from pathlib import Path
from datetime import datetime, timedelta
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from .cgm import CORE
from .cgm_feasibility import project_sensitivity
from .records import canonical_unit
from .trajectory_v2 import constrain_core

UNIT_SOURCE = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10733323/#Tab5'


class ReportGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(17, 64), nn.LeakyReLU(.2), nn.Linear(64, 64),
                                 nn.LeakyReLU(.2), nn.Linear(64, 28))

    def forward(self, condition, noise):
        return self.net(torch.cat([condition, noise], dim=-1)).reshape(-1, 7, 4)


class ReportCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(29, 64), nn.LeakyReLU(.2), nn.Linear(64, 32),
                                 nn.LeakyReLU(.2), nn.Linear(32, 1))

    def forward(self, condition, target):
        return self.net(torch.cat([condition, target.flatten(1)], dim=-1))


def report_condition(analysis):
    rows = [f for f in analysis.get('findings', []) if f['test'] == 'hba1c']
    if not rows:
        raise ValueError('For report-based scenarios, upload a dated HbA1c result in %. Other report values are still shown below.')
    if any(not r.get('date') for r in rows):
        raise ValueError('An HbA1c date is missing. Upload a report with an unambiguous HbA1c test date to generate dated scenarios.')
    latest = max(r['date'] for r in rows)
    rows = [r for r in rows if r['date'] == latest]
    if any(r.get('comparator') or canonical_unit('hba1c', r.get('unit')) != '%' for r in rows):
        raise ValueError('Report-based scenarios currently need an exact HbA1c value in %. Other units or less-than/greater-than values are not converted.')
    if len({float(r['value']) for r in rows}) != 1:
        raise ValueError('The latest report contains conflicting HbA1c values. Upload one unambiguous latest result for scenarios.')
    return {'a1c': float(rows[0]['value']), 'date': latest, 'finding_id': rows[0]['id']}


def center_paths(paths):
    # Keep the scenario centre compatible with a bounded glucose distribution.
    return project_sensitivity(np.asarray(paths).mean(axis=0))[0]


def ridge_curve(a1c, metadata):
    c = (np.asarray(a1c, dtype=float).reshape(-1) - metadata['a1c_mean']) / metadata['a1c_std']
    return np.asarray(metadata['ridge_intercept'])[None] + c[:, None, None]*np.asarray(metadata['ridge_slope'])[None]


def draw_paths(a1c, count, seed, metadata, arrays, generator=None, sampler=None):
    sampler = sampler or metadata['selected_sampler']
    rng = np.random.default_rng(seed)
    base = ridge_curve([a1c], metadata)[0]
    scale = np.asarray(metadata['target_std'])
    if sampler == 'conditional_gan':
        if generator is None:
            raise ValueError('The report GAN is unavailable.')
        condition = torch.full((count, 1), float((a1c-metadata['a1c_mean'])/metadata['a1c_std']))
        torch_rng = torch.Generator().manual_seed(seed)
        with torch.inference_mode():
            residuals = generator(condition, torch.randn(count, 16, generator=torch_rng)).numpy()
        proposals = base[None] + residuals*scale
    elif sampler == 'matched_residual':
        distance = np.abs(arrays['a1c']-a1c)
        weights = np.exp(-.5*(distance/.6)**2) / arrays['owner_counts']
        weights /= weights.sum()
        indices = rng.choice(len(weights), size=count, p=weights)
        # Residuals are recentered for the supplied HbA1c and jittered, rather
        # than exposing an unmodified real patient trajectory.
        residuals = arrays['residuals'][indices] + rng.normal(0, .03, (count, 7, 4))
        proposals = base[None] + residuals*scale
    else:
        raise ValueError('Unknown report scenario sampler.')
    return project_sensitivity(constrain_core(proposals))[0]


class ReportScenarioSimulator:
    def __init__(self, directory=None):
        self.directory = Path(directory or Path(__file__).resolve().parents[2]/'Phase_5_Application/models/report/report_001')
        manifest = json.loads((self.directory/'manifest.json').read_text())
        required = {'release.json', 'generator.pt', 'training_residuals.npz', 'calibration.npz'}
        if set(manifest) != required:
            raise ValueError('The report scenario release is incomplete.')
        for name in required:
            if hashlib.sha256((self.directory/name).read_bytes()).hexdigest() != manifest[name]:
                raise ValueError('A report scenario artifact changed. Scenarios withheld.')
        self.metadata = json.loads((self.directory/'release.json').read_text())
        if self.metadata['features'] != ['hba1c_percent'] or self.metadata['horizon'] != 7 or self.metadata['selected_sampler'] not in {'conditional_gan', 'matched_residual'}:
            raise ValueError('Unsupported report scenario release.')
        self.generator = ReportGenerator()
        self.generator.load_state_dict(torch.load(self.directory/'generator.pt', weights_only=True, map_location='cpu'))
        self.generator.eval()
        torch.set_num_threads(2)
        with np.load(self.directory/'training_residuals.npz', allow_pickle=False) as a:
            self.arrays = {k: a[k].copy() for k in ('a1c', 'residuals', 'owner_counts', 'owner_codes')}
        with np.load(self.directory/'calibration.npz', allow_pickle=False) as a:
            self.radius = a['radius'].copy()
        scale = np.asarray(self.metadata['target_std'])
        if scale.shape != (4,) or not np.isfinite(scale).all() or (scale <= 0).any() or self.radius.shape != (7, 4) or not np.isfinite(self.radius).all() or (self.radius < 0).any():
            raise ValueError('Invalid report scenario scaling or intervals.')
        n = len(self.arrays['a1c'])
        if not n or self.arrays['residuals'].shape != (n, 7, 4) or any(self.arrays[k].shape != (n,) for k in ('owner_counts', 'owner_codes')):
            raise ValueError('Invalid report scenario training representation.')
        if any(not np.isfinite(a).all() for a in self.arrays.values()) or (self.arrays['owner_counts'] <= 0).any():
            raise ValueError('Invalid report scenario training values.')
        if not np.isfinite([self.metadata[k] for k in ('a1c_mean', 'a1c_std', 'a1c_min', 'a1c_max')]).all() or self.metadata['a1c_std'] <= 0:
            raise ValueError('Invalid HbA1c normalization.')
        for key in ('ridge_intercept', 'ridge_slope'):
            values = np.asarray(self.metadata[key])
            if values.shape != (7, 4) or not np.isfinite(values).all():
                raise ValueError('Invalid conditional scenario trend.')
        self.fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()

    def run(self, analysis, n_paths=100, seed=42):
        if not (analysis.get('user_reviewed') or analysis.get('automatically_validated')):
            raise ValueError('A validated report is required for scenarios.')
        if isinstance(n_paths, bool) or not isinstance(n_paths, int) or not 20 <= n_paths <= 200:
            raise ValueError('Use 20 to 200 report scenarios.')
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError('Use a nonnegative 32-bit integer seed.')
        condition = report_condition(analysis)
        value = condition['a1c']
        neighbours = len(np.unique(self.arrays['owner_codes'][np.abs(self.arrays['a1c']-value) <= 1.0]))
        if not self.metadata['a1c_min'] <= value <= self.metadata['a1c_max'] or neighbours < 8:
            raise ValueError('This HbA1c value has too little matching Granada training data for report-based scenarios. Actual report values are still shown.')
        paths = draw_paths(value, n_paths, seed, self.metadata, self.arrays, self.generator)
        reference = paths if n_paths == 100 and seed == 42 else draw_paths(value, 100, 42, self.metadata, self.arrays, self.generator)
        central = center_paths(reference)
        dates = pd.date_range(datetime.fromisoformat(condition['date'])+timedelta(days=1), periods=7)
        low = central-self.radius
        high = central+self.radius
        low[:, 0] = np.maximum(low[:, 0], 40); high[:, 0] = np.minimum(high[:, 0], 500)
        low[:, 1:3] = np.maximum(low[:, 1:3], 0); high[:, 1:3] = np.minimum(high[:, 1:3], 100)
        low[:, 3] = np.maximum(low[:, 3], 0)
        return {'mode': 'report_scenarios', 'condition': condition, 'point': pd.DataFrame(central, index=dates, columns=CORE),
                'core_interval_low': pd.DataFrame(low, index=dates, columns=CORE),
                'core_interval_high': pd.DataFrame(high, index=dates, columns=CORE),
                'simulations': paths, 'seed': seed, 'artifact_fingerprint': self.fingerprint,
                'selected_sampler': self.metadata['selected_sampler'], 'matching_training_patients': neighbours,
                'metadata': self.metadata, 'has_measured_history': False}
