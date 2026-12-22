"""Exact maximum-weight matching with one private dummy per vehicle."""

import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor


def solve_matching(scores, legal):
    scores = np.asarray(scores, dtype=np.float64)
    legal = np.asarray(legal, dtype=bool)
    if scores.ndim != 2 or legal.shape != (scores.shape[0], scores.shape[1] - 1):
        raise ValueError("expected scores[N,M+1], legal[N,M]")
    n, m = legal.shape
    if not n:
        return np.empty(0, dtype=np.int64)
    if not np.isfinite(scores[:, -1]).all() or not np.isfinite(scores[:, :m][legal]).all():
        raise ValueError("legal and dummy scores must be finite")
    augmented = np.full((n, m + n), -np.inf, dtype=np.float64)
    augmented[:, :m] = np.where(legal, scores[:, :m], -np.inf)
    augmented[np.arange(n), m + np.arange(n)] = scores[:, -1]
    rows, cols = linear_sum_assignment(augmented, maximize=True)
    action = np.full(n, -1, dtype=np.int64)
    real = cols < m
    action[rows[real]] = cols[real]
    return action


def project_legal_noise(noise: Tensor, legal: Tensor) -> Tensor:
    """Remove each row's common shift on legal real edges plus its dummy.

    ``noise`` ends in ``[N,M+1]`` and can have leading sample dimensions.
    Illegal coordinates are set to zero before centering. The resulting
    Gaussian has covariance ``sigma**2 * P``; sigma remains the edge-noise
    standard deviation before projection, rather than a row-dependent scale.
    """
    if not isinstance(noise, Tensor) or noise.ndim < 2 or not noise.is_floating_point():
        raise ValueError("noise must be a floating tensor ending in [N,M+1]")
    if not isinstance(legal, Tensor) or legal.dtype != torch.bool:
        raise ValueError("legal must be a boolean tensor [N,M]")
    if legal.shape != (noise.shape[-2], noise.shape[-1] - 1):
        raise ValueError("legal shape does not match the noise coordinates")
    if legal.device != noise.device:
        raise ValueError("legal and noise must share a device")
    full_legal = torch.cat(
        (legal, torch.ones((legal.shape[0], 1), dtype=torch.bool, device=legal.device)), dim=-1
    )
    finite_noise = torch.where(full_legal, noise, 0.0)
    if not bool(torch.isfinite(finite_noise).all()):
        raise ValueError("legal and dummy noise must be finite")
    count = full_legal.sum(dim=-1, keepdim=True)
    mean = finite_noise.sum(dim=-1, keepdim=True) / count
    return torch.where(full_legal, finite_noise - mean, 0.0)


def gaussian_policy_scores(logits, legal, inverse_temperature, sigma, rng):
    """NumPy behavior scores for the fixed Gaussian perturb-and-match law.

    Every legal real edge and private dummy receives iid N(0,sigma**2) noise
    before removing its row mean. Projection changes only an action-independent
    row shift and therefore leaves the iid Gaussian matching distribution
    exactly unchanged. Illegal coordinates get zero noise and remain masked.
    """
    logits = np.asarray(logits, dtype=np.float64)
    legal = np.asarray(legal, dtype=bool)
    if logits.ndim != 2 or legal.shape != (logits.shape[0], logits.shape[1] - 1):
        raise ValueError("expected logits[N,M+1], legal[N,M]")
    beta, sigma = float(inverse_temperature), float(sigma)
    if not math.isfinite(beta) or beta <= 0 or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("inverse_temperature and sigma must be positive and finite")
    full_legal = np.concatenate((legal, np.ones((len(legal), 1), dtype=bool)), axis=-1)
    if not np.isfinite(logits[full_legal]).all():
        raise ValueError("legal and dummy logits must be finite")
    noise = rng.normal(0.0, sigma, size=logits.shape)
    noise = np.where(full_legal, noise, 0.0)
    noise -= noise.sum(-1, keepdims=True) / full_legal.sum(-1, keepdims=True)
    noise = np.where(full_legal, noise, 0.0)
    return np.where(full_legal, beta * logits + noise, -np.inf)


def pretrain_scores(scores, legal, cfg, step, rng):
    """Perturb legal and dummy utilities at the current Q standard deviation."""
    out = np.array(scores, dtype=np.float64, copy=True)
    q_real, q_dummy = out[:, :-1], out[:, -1]
    legal_vals = q_real[legal] if legal.any() else np.array([], dtype=np.float64)
    pool = np.concatenate([legal_vals, q_dummy])
    statistic = float(pool.std()) if pool.size else 0.0  # population, ddof=0
    temperature = max(
        cfg.pretrain_temperature_min,
        cfg.pretrain_temperature_start * cfg.pretrain_temperature_decay**step,
    )
    scale = cfg.pretrain_noise_coef * max(statistic, cfg.pretrain_noise_floor) * temperature
    if temperature <= 0.0 or scale <= 0.0:
        return out
    if legal.any():
        noise_real = rng.standard_normal(size=legal.sum()) * scale
        q_real[legal] = q_real[legal] + noise_real
    noise_dummy = rng.standard_normal(size=q_dummy.shape) * scale
    q_dummy[:] = q_dummy + noise_dummy
    return out
