"""Coordinate codebooks and classification layer for the common interval center."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def wrap(deg):
    return (deg + 180.) % 360. - 180.


def directions(points):
    p = np.asarray(points, dtype=np.float64)
    vectors = p[..., [1, 2], :] - p[..., [0, 3], :]
    if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=-1) < 1e-8):
        raise ValueError("Directed line undefined for nonfinite or coincident endpoints")
    return np.rad2deg(np.arctan2(vectors[..., 1], vectors[..., 0]))


def alpha(angles):
    return np.abs(wrap(angles[..., 1] - angles[..., 0]))


def handedness(ref):
    return np.where(wrap(ref[..., 1] - ref[..., 0]) < 0, -1., 1.)


def pose(anchor, g):
    # Replay old five-point G exactly, including the sign of the directed angular opening.
    b, h = anchor[:, 1] - anchor[:, 0], anchor[:, 2] - anchor[:, 3]
    directions(anchor)
    t = b / np.linalg.norm(b, axis=-1, keepdims=True)
    cross = b[:, 0] * h[:, 1] - b[:, 1] * h[:, 0]
    theta = np.arctan2(cross, (b * h).sum(axis=1))
    normal = np.where(theta < 0., -1., 1.)[:, None] * np.stack((-t[:, 1], t[:, 0]), axis=-1)
    axes = np.stack((t, normal), axis=1)
    return anchor[:, None] + np.einsum("gpj,njk->ngpk", g, axes)


def rotated(ref, corrections):
    return wrap(ref[..., None, :] + handedness(ref)[..., None, None] * corrections)


def candidates(anchor_points, weights):
    anchor = np.asarray(anchor_points, dtype=np.float64)
    dual = rotated(directions(pose(anchor, weights["g"])), weights["m"])
    return {"dual": dual.reshape(len(anchor), -1, 2),
            "single": rotated(directions(anchor), weights["single"])}


def anatomy(points):
    lines = points[..., [[0, 1], [3, 2]], :].astype(np.float64)
    vector = lines[..., 1, :] - lines[..., 0, :]
    norm = np.linalg.norm(vector,axis=-1,keepdims=True)
    if np.any(norm < 1e-7):
        raise ValueError('Undefined direction for a zero-length line')
    unit = vector / norm
    theta = np.degrees(np.arctan2(unit[..., 1],unit[..., 0]))
    # Dropping P5 orthogonally onto the infinite anchor lines makes the center independent of
    # sliding the pair of image-anchor endpoints along their own line.
    origin = lines[..., 0, :]
    centers = origin + ((points[..., 4, None, :] - origin) * unit).sum(-1,keepdims=True) * unit
    return theta, centers


def bilinear(image, xy):
    x = np.clip(xy[...,0],0,image.shape[1]-1)
    y = np.clip(xy[...,1],0,image.shape[0]-1)
    i, j = x.astype(int), y.astype(int)
    u, v = x-i, y-j
    i2, j2 = np.minimum(i+1,image.shape[1]-1), np.minimum(j+1,image.shape[0]-1)
    return (1-u)*(1-v)*image[j,i] + u*(1-v)*image[j,i2] + (1-u)*v*image[j2,i] + u*v*image[j2,i2]


def unit_vectors(degrees):
    radians = np.deg2rad(degrees)
    return np.stack((np.cos(radians),np.sin(radians)),-1)


def descriptors(frames, anchor, directions):
    reference, centers = anatomy(anchor)
    n,k = directions.shape[:2]
    scale = np.array([frames.shape[2], frames.shape[1]])
    ref_geometry = np.concatenate(((centers / scale).reshape(n,4), unit_vectors(reference).reshape(n,4)),axis=-1)
    relative = unit_vectors(directions - reference[:,None]).reshape(n,k,4)
    features = np.empty((n,k,82),dtype=np.float32)
    features[:,:,:8] = ref_geometry[:,None,:]
    features[:,:,8:12] = relative
    along = np.linspace(-24.,24.,7)[:,None]
    across = np.linspace(-6.,6.,5)[:,None]
    for i, image in enumerate(frames):
        tangent = unit_vectors(directions[i])
        normal = np.stack((-tangent[...,1],tangent[...,0]),axis=-1)
        sites = centers[i][None,:,None,:] + tangent[:,:,None,:] * along
        values = bilinear(image, sites[:,:,:,None,:] + normal[:,:,None,None,:] * across)
        features[i,:,12:] = ((values-image.mean()) / max(8.,image.std())).reshape(k,70)
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite strip descriptor')
    return features


class PairScore(nn.Module):
    def __init__(self, dim, k):
        super().__init__()
        self.energy = nn.Sequential(nn.Linear(dim,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
        self.atom_prior = nn.Parameter(torch.zeros(k))

    def forward(self, value):
        return self.energy(value).squeeze(-1) + self.atom_prior


def crps(prob, angles, obs):
    samples, idx = angles.sort(dim=1)
    weight = prob.gather(1,idx)
    half_pair = (weight*samples*(2*weight.cumsum(1)-weight-1)).sum(1)
    distance = (prob[:,:,None]*(angles[:,:,None]-obs[:,None,:]).abs()).sum(1).mean(1)
    return distance - half_pair
