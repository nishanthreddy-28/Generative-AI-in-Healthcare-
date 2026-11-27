"""Conditional GAN for residual glucose trajectories, separate from calibration.

Condition: frozen CGM VAE mean and final observed core state. Output: 60x4
normalized residuals around the frozen forecaster. No future values at serving.
"""
import numpy as np
import torch
from torch import nn


class ResidualTrajectoryGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(36, 128), nn.LayerNorm(128), nn.LeakyReLU(.2),
                                 nn.Linear(128, 128), nn.LeakyReLU(.2), nn.Linear(128, 240))

    def forward(self, condition, noise):
        return self.net(torch.cat([condition, noise], dim=-1)).reshape(-1, 60, 4)


class ResidualTrajectoryCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(260, 128), nn.LeakyReLU(.2), nn.Linear(128, 64), nn.LeakyReLU(.2), nn.Linear(64, 1))

    def forward(self, residual, condition):
        return self.net(torch.cat([residual.flatten(1), condition], dim=-1))


def sample_generator(generator, condition, offset, scale, n_paths, seed):
    rng = torch.Generator().manual_seed(seed)
    with torch.inference_mode():
        generated = generator(condition.repeat_interleave(n_paths, dim=0),
                              torch.randn(len(condition) * n_paths, 16, generator=rng)).numpy()
    return generated.reshape(len(condition), n_paths, 60, 4) * scale + offset


def energy_score(paths, truth, std):
    """Multivariate energy score per patient/window; lower is better."""
    x = (np.asarray(paths) / std).reshape(len(paths), paths.shape[1], -1)
    y = (np.asarray(truth) / std).reshape(len(truth), -1)
    distance = np.linalg.norm(x - y[:, None], axis=-1).mean(axis=1)
    pair = np.zeros(len(paths))
    for i in range(x.shape[1]):
        pair += np.linalg.norm(x[:, i:i+1] - x, axis=-1).mean(axis=1)
    return distance - .5 * pair / x.shape[1]
