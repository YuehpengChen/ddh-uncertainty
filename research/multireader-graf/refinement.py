"""Refinement of complete drawing coordinates and its training loss."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import drawings as base

LATENT = 32
READOUT_INPUT = LATENT + 19


def centered(values):
    return values - values.mean(dim=1, keepdim=True)


def image_glimpse(x,pose,span):
    """Sample point-centered alternatives and direction context in the original crop."""
    n=len(pose)
    a=torch.linspace(-8.,8.,5,device=x.device,dtype=x.dtype)
    py,px=torch.meshgrid(a,a,indexing='ij')
    window=torch.stack((px,py),-1).reshape(25,2)
    loc=pose[:,:,:,None,:]+window[None,None,None]/span[:,None,None,None,None]
    root,edge=base.lines(pose)
    root,edge=root[:,:,:2],edge[:,:,:2]
    length=edge.square().sum(-1).clamp_min(1e-7).sqrt()
    unit=edge/length[...,None]
    v=torch.stack((-unit[...,1],unit[...,0]),-1)
    t=torch.linspace(.08,.92,9,device=x.device,dtype=x.dtype)
    r=x.new_tensor([-4.,0.,4.])
    rays=(root[:,:,:,None,None]+edge[:,:,:,None,None]*t.reshape(1,1,1,9,1,1)+
          v[:,:,:,None,None]*r.reshape(1,1,1,1,3,1)/span.reshape(-1,1,1,1,1,1))
    combined=torch.cat((loc.reshape(n,5,125,2),rays.reshape(n,5,54,2)),dim=2)
    high=x-F.avg_pool2d(x,5,stride=1,padding=2,count_include_pad=False)
    z=F.grid_sample(torch.cat((x,3.*high),1),combined.clamp(-1.,1.),
                    mode='bilinear',padding_mode='zeros',align_corners=True)
    pixels=z.permute(0,2,1,3).flatten(2)
    geom=torch.cat((pose.flatten(2),unit.flatten(2),length,base.alpha(pose)[...,None]/90.),dim=-1)
    return torch.cat((geom,pixels),dim=-1)


def direction(poses):
    _, lines = base.lines(poses)
    bony = lines[..., :2, :]
    return torch.atan2(bony[..., 1], bony[..., 0]) * (180. / math.pi)


def direction_difference(angle, reference):
    return (angle - reference + 90.).remainder(180.) - 90.


class GeometryRefiner(nn.Module):
    def __init__(self, location, scale):
        super().__init__()
        self.register_buffer('location', location.clone())
        self.register_buffer('scale', scale.clone())
        self.encoder = nn.Sequential(nn.Linear(len(location), 48), nn.LayerNorm(48), nn.SiLU(),
                                     nn.Linear(48, LATENT), nn.SiLU())
        self.update = nn.Sequential(nn.Linear(2 * READOUT_INPUT, 32), nn.SiLU(), nn.Linear(32, 6))
        self.reader = nn.Parameter(torch.zeros(5, 6))
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def features(self, values):
        normalized = ((values - self.location) / self.scale).clamp(-6., 6.)
        return torch.cat((self.encoder(normalized), normalized[..., :17], normalized[..., -2:]), dim=-1)

    def forward(self, values, poses):
        h = self.features(values)
        pooled = h.mean(dim=1, keepdim=True).expand_as(h)
        parameters = (self.update(torch.cat((h, pooled), dim=-1)) + self.reader).reshape(-1, 5, 2, 3).tanh()
        shift = parameters[..., :2] * 8.
        angle = parameters[..., 2] * (8. * math.pi / 180.)
        halfedge = 0.5 * (poses[:, :, [1, 2]] - poses[:, :, [0, 3]])
        hx, hy = halfedge.unbind(-1)
        sine, cosine_delta = angle.sin(), angle.cos() - 1.
        change = torch.stack((cosine_delta * hx - sine * hy,
                              sine * hx + cosine_delta * hy), dim=-1)
        first, second = shift - change, shift + change
        xy = torch.stack((first[:, :, 0], second[:, :, 0],
                          second[:, :, 1], first[:, :, 1]), dim=2)
        return torch.cat((centered(xy), torch.zeros_like(poses[:, :, 4:])), dim=2)


def geometry_loss(model, data, rows, device):
    feature, original, target, angle, weight = (data[key][rows].to(device) for key in
                                                ('features', 'pose', 'target', 'line_angles', 'weight'))
    delta = model(feature, original)
    poses = original + delta
    point_error = (centered(poses[:, :, :4]) - target[:, :, :4]) / 5.
    direction_error = direction_difference(direction(poses), angle) / 5.
    position = F.smooth_l1_loss(point_error, torch.zeros_like(point_error), reduction='none').mean((1, 2, 3))
    orient = F.smooth_l1_loss(direction_error, torch.zeros_like(direction_error), reduction='none').mean((1, 2))
    length = (delta[:, :, :4] / 8.).square().mean((1, 2, 3))
    return base.rowavg(position + 0.35 * orient + 0.035 * length, weight)
