"""Image-conditioned paired rotations and their fitting objective."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize
import refinement as parent

OUTPUT_LIMIT = torch.tensor([5.,9.], dtype=torch.float64)
AXIS_SCALE = torch.tensor([3.,5.], dtype=torch.float64)
RIDGE = .035


def weighted_center(array, p):
    return array - (p[:, :, None] * array).sum(1, keepdim=True)


def axes(directions):
    a, b = directions.unbind(-1)
    return torch.stack((.5 * (a + b), b - a), dim=-1)


def line_angles(poses):
    return parent.direction(poses)


def axial(directions, reference):
    return parent.direction_difference(directions, reference)


def local_context(raw, direction_axes, p):
    n = len(direction_axes)
    strips = raw['features'][..., 142:196].double().reshape(n, 5, 2, 9, 3)
    contrast = 0.5 * ((strips[..., 1] - strips[..., 0]).abs() +
                      (strips[..., 1] - strips[..., 2]).abs())
    contrast = (p[:, :, None] * contrast.mean(3)).sum(1)
    predicted_spread = ((p[:, :, None] * direction_axes.square()).sum(1) + .01).sqrt()
    alpha = (p * raw['original_alpha'].double()).sum(1, keepdim=True)
    return torch.cat((predicted_spread.log(), contrast, alpha / 15.), dim=1)


def target_bundle(raw, pose, p):
    direction = line_angles(pose)
    anchor = direction[:, :1]
    basis = weighted_center(axes(axial(direction, anchor)), p)
    data = {
        'pose': pose,
        'p': p,
        'axes': basis,
        'context': local_context(raw, basis, p),
    }
    if 'line_angles' in raw:
        actual = raw['line_angles'].double()
        group = axes(axial(actual, anchor))
        data.update(target_group=group - group.mean(1, keepdim=True),
                    actual_direction=actual, actual_pose=raw['native_target'].double(),
                    actual_alpha=raw['reader_alpha'].double(), weight=raw['weight'].double())
    return data


def design(data, center, scale):
    z = ((data['context'] - center) / scale).clamp(-2., 2.)
    return torch.cat((torch.ones((len(z), 1), dtype=z.dtype), z), dim=1)


def angle_change(data, matrix, x, strength):
    gains = torch.einsum('nf,abf->nab', x, matrix)
    shift = torch.einsum('nab,nrb->nra', gains, data['axes'])
    shift = OUTPUT_LIMIT * (shift / OUTPUT_LIMIT).tanh()
    shift = strength * weighted_center(shift, data['p'])
    c, d = shift.unbind(-1)
    physical = torch.stack((c - 0.5 * d, c + 0.5 * d), dim=-1)
    return shift, physical


def rotate(poses, rotation_degrees):
    a, b = poses[:, :, [0, 3]], poses[:, :, [1, 2]]
    edge = 0.5 * (b - a)
    middle = 0.5 * (a + b)
    x, y = edge.unbind(-1)
    rotation = rotation_degrees * (math.pi / 180.)
    c, s = rotation.cos(), rotation.sin()
    new_edge = torch.stack((x * c - y * s, x * s + y * c), dim=-1)
    low, high = middle - new_edge, middle + new_edge
    return torch.stack((low[:, :, 0], high[:, :, 0],
                        high[:, :, 1], low[:, :, 1], poses[:, :, 4]), dim=2)


def energy(a, b, probability):
    scale = AXIS_SCALE
    a, b = a / scale, b / scale
    mixed = (a[:, :, None] - b[:, None]).square().sum(-1).add(1e-10).sqrt()
    pair = (a[:, :, None] - a[:, None]).square().sum(-1).add(1e-10).sqrt()
    acc = (mixed.mean(2) * probability).sum(1)
    penalty = (pair * probability[:, :, None] * probability[:, None]).sum((1, 2))
    return acc - 0.5 * penalty


def huber_values(error):
    return F.smooth_l1_loss(error, torch.zeros_like(error), reduction='none')


def objective(data, matrix, x):
    delta, rotation = angle_change(data, matrix, x, 1.)
    poses = rotate(data['pose'], rotation)
    shape = energy(data['axes'] + delta, data['target_group'], data['p'])
    direction = huber_values(axial(line_angles(poses), data['actual_direction']) / 5.).mean((1, 2))
    point = huber_values((poses[:, :, :4] - data['actual_pose'][:, :, :4]) / 6.).mean((1, 2, 3))
    motion = (rotation / 8.).square().mean((1, 2))
    return parent.base.rowavg(shape + .35 * direction + .20 * point + .03 * motion, data['weight'])


def select_scores(poses, data):
    direction = axial(line_angles(poses), data['actual_direction']).abs().mean((1, 2))
    points = (poses - data['actual_pose']).norm(dim=-1).mean((1, 2))
    alpha = parent.base.alpha(poses)
    moment = ((alpha - (alpha * data['p']).sum(1, keepdim=True)).square() * data['p']).sum(1)
    observed_sd = data['actual_alpha'].std(dim=1, correction=0)
    sd = (moment.clamp_min(.25).sqrt() - observed_sd).abs()
    return {key: float(parent.base.rowavg(value, data['weight']))
            for key, value in (('direction_mae', direction), ('named_mre', points), ('sd_mae', sd))}


def fit_model(data, x):
    dimensions = (2, 2, x.shape[1])

    def penalized(values):
        vector = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        loss = objective(data, vector.reshape(dimensions), x) + RIDGE * vector.square().sum()
        loss.backward()
        return float(loss.detach()), vector.grad.detach().numpy()

    n = math.prod(dimensions)
    best = minimize(penalized, np.zeros(n), jac=True, bounds=[(-.65, .65)] * n, method='L-BFGS-B',
                    options=dict(ftol=1e-10, gtol=1e-7, maxiter=220))
    if not best.success:
        raise RuntimeError(f'Rotation optimization failed: {best.message}')
    print(f'Energy model converged in {best.nit} iterations, score {best.fun:.8f}', flush=True)
    return torch.from_numpy(best.x).reshape(dimensions), dict(iterations=int(best.nit),
                                                               penalized_objective=float(best.fun))
