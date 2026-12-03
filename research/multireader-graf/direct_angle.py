"""Four-coefficient direct-angle comparator."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize
import refinement as base


def features(raw, location=None, scale=None):
    angles = base.direction(raw['pose'].double()).numpy()
    original = raw['original_alpha'].double().numpy()
    signed = (angles[..., 1] - angles[..., 0] + 180.) % 360. - 180.
    rel = (angles - angles.mean(axis=1, keepdims=True) + 90.) % 180. - 90.
    effect = rel * np.where(signed[..., None] >= 0., 1., -1.) * np.array([-1., 1.])
    spread = original.std(axis=1)
    if location is None:
        weight = raw['weight'].double().numpy()
        weight /= weight.sum()
        location = float((spread * weight).sum())
        scale = float(np.sqrt(((spread - location) ** 2 * weight).sum()))
    spread_z = ((spread - location) / max(scale, 1e-8)).clip(-2., 2.)
    design = np.concatenate((effect, effect * spread_z[:, None, None]), axis=2)
    return original, design, location, scale


def fit(raw):
    original, design, location, scale = features(raw)
    centered = lambda value: value - value.mean(dim=1, keepdim=True)
    candidate, x = torch.from_numpy(original), torch.from_numpy(design)
    p = torch.as_tensor(raw['p_64'], dtype=torch.float64)
    actual = raw['reader_alpha'].double()
    actual_variance = centered(actual).square().mean(dim=1)
    weight = raw['weight'].double()

    def objective(vector):
        coef = torch.tensor(vector, dtype=torch.float64, requires_grad=True)
        pred = candidate + (x * coef[None, None, :]).sum(dim=2)
        error = (centered(pred) - centered(actual)) / 4.
        absolute = error.abs()
        huber = torch.where(absolute < 1., .5 * error.square(), absolute - .5).mean(1)
        mean = (pred * p).sum(1, keepdim=True)
        variance = ((pred - mean).square() * p).sum(1).clamp_min(.25)
        loss = base.base.rowavg(.28 * huber + .12 * (variance.log() + actual_variance / variance),
                                weight) + .05 * coef.square().sum()
        loss.backward()
        return float(loss.detach()), coef.grad.detach().numpy()

    outcome = minimize(objective, np.zeros(4), jac=True, method='L-BFGS-B',
                       bounds=[(-.35, .35)] * 4, options={'ftol': 1e-11, 'gtol': 1e-7, 'maxiter': 100})
    if not outcome.success:
        raise RuntimeError(outcome.message)
    return dict(params=outcome.x.tolist(), sd_mean=location, sd_scale=scale,
                optimizer_iterations=int(outcome.nit), loss=float(outcome.fun))


def predict(raw, config):
    original, design, _, _ = features(raw, config['sd_mean'], config['sd_scale'])
    output = original + (design * np.asarray(config['params'])[None, None, :]).sum(axis=2)
    return output - output.mean(axis=1, keepdims=True)
