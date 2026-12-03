"""Geometry and direction codebook estimators from the study implementation."""
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.distance import cdist
from center import wrap, directions, alpha, handedness, rotated


def lines(p):
    return p[..., [[0, 1], [3, 2]], :]


def perpendicular(v):
    return torch.stack((-v[..., 1], v[..., 0]), -1)


def unit(v):
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-8)


def opening(v):
    b, h = v.unbind(-2)
    return torch.rad2deg(torch.atan2((perpendicular(b) * h).sum(-1), (b * h).sum(-1)))


def vectors(line):
    return line[..., 1, :] - line[..., 0, :]


def frame(anchor):
    v = vectors(lines(anchor))
    t = unit(v[..., 0, :])
    sign = torch.where(opening(v) < 0., -1., 1.)
    return torch.stack((t, sign[..., None] * perpendicular(t)), -2)


def to_local(delta, axes):
    return torch.einsum("n...d,nad->n...a", delta, axes)


def cluster(x, k, weights, seed):
    x = x.detach().numpy()
    # Direct component-wise squared distances avoid platform GEMM flags and cancellation.
    rng = np.random.default_rng(seed)
    centers = np.empty((k, x.shape[1]))
    centers[0] = x[rng.choice(len(x), p=weights/weights.sum())]
    closest = np.full(len(x), np.inf)
    for j in range(1,k):
        closest = np.minimum(closest, cdist(x, centers[j-1:j], "sqeuclidean")[:,0])
        sampling = closest * weights
        centers[j] = x[rng.choice(len(x), p=sampling/sampling.sum())]
    previous = None
    for _ in range(180):
        dist = cdist(x, centers, "sqeuclidean")
        labels = dist.argmin(1)
        if previous is not None and np.array_equal(labels, previous):
            break
        previous = labels
        for code in range(k):
            mask = labels == code
            if mask.any():
                centers[code] = np.average(x[mask], axis=0, weights=weights[mask])
            else:
                centers[code] = x[np.argmax(weights * dist.min(1))]
    labels = cdist(x, centers, "sqeuclidean").argmin(1)
    assert np.isfinite(centers).all() and len(np.unique(labels)) == k
    check = np.argmin(np.sum((x[::7,None] - centers[None])**2,axis=-1),axis=1)
    np.testing.assert_array_equal(check, labels[::7])
    return SimpleNamespace(cluster_centers_=centers, labels_=labels)


def chart(anchor_angles, reader_angles):
    return handedness(anchor_angles)[:, None, None] * wrap(reader_angles - anchor_angles[:, None])


def costs(proposals, observed):
    e = wrap(proposals[:, None] - observed[:, :, None])
    ea = alpha(proposals)[:, None] - alpha(observed)[:, :, None]
    return np.square(e).mean(axis=-1) + np.square(ea)


def winner(proposals, observed):
    return costs(proposals, observed).argmin(axis=-1)


def patient_weights(groups):
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1. / counts[inv]
    return weights / weights.sum()


def initialize(target, w, k, seed):
    # Seed Euclidean k-means++ in the local two-direction and signed-opening coordinates.
    x = np.column_stack((target / np.sqrt(2), wrap(target[:, 1] - target[:, 0])))
    rng = np.random.default_rng(seed)
    centers = np.empty((k, 3))
    centers[0] = x[rng.choice(len(x), p=w)]
    closest = np.full(len(w), np.inf)
    for j in range(1, k):
        closest = np.minimum(closest, cdist(x, centers[j-1:j], "sqeuclidean")[:, 0])
        weight = w * closest
        centers[j] = x[rng.choice(len(x), p=weight / weight.sum())]
    for _ in range(32):
        labels = cdist(x, centers, "sqeuclidean").argmin(1)
        new = np.stack([np.average(x[labels == j], axis=0, weights=w[labels == j]) for j in range(k)])
        if np.max(np.abs(new - centers)) < 1e-7:
            break
        centers = new
    return np.stack([np.average(target[labels == j], axis=0, weights=w[labels == j]) for j in range(k)])


def learn(ref, observed, weights, k, seed):
    count = observed.shape[1]
    target = chart(ref, observed).reshape(-1, 2)
    w = np.repeat(weights / count, count)
    open_ref = np.repeat(alpha(ref), count)
    goal = alpha(observed).ravel()
    words = initialize(target, w, k, seed)
    last = np.inf
    for _ in range(64):
        # Piecewise-quadratic angular objective. Reflections are already canonicalized.
        err = wrap(words[None] - target[:, None])
        signed = wrap(open_ref[:, None] + words[:, 1] - words[:, 0])
        ae = np.abs(signed) - goal[:, None]
        d = (err**2).mean(-1) + ae**2
        idx = d.argmin(-1)
        rows = np.arange(len(idx))
        obj = float(np.dot(w, d[rows, idx]))
        if last - obj < 1.e-8:
            break
        last = obj
        sign = np.where(signed[rows, idx] < 0., -1., 1.)
        grad = err[rows, idx] + 2 * (sign * ae[rows, idx])[:, None] * np.array([-1., 1.])
        membership = np.bincount(idx, w, minlength=k)
        step = np.stack([np.bincount(idx, w * grad[:, j], minlength=k) for j in range(2)], -1)
        step = (step / np.maximum(membership[:, None], 1e-12)) @ np.array([[.6, .4], [.4, .6]])
        # Reduce only if the step crosses a winding/absolute-value branch and increases loss.
        for rate in (1., .5, .25, .125, .0625):
            trial = wrap(words - rate * step)
            err_trial = wrap(trial[idx] - target)
            ang_trial = np.abs(wrap(open_ref + trial[idx, 1] - trial[idx, 0]))
            new_objective = np.dot(w, (err_trial**2).mean(-1) + (ang_trial - goal)**2)
            if new_objective <= obj:
                words = trial
                break
    current = costs(rotated(ref, words), observed).min(-1).mean(1)
    return float(np.dot(weights, current)), words
