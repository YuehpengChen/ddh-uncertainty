"""Five complete landmark drawings, their line-evidence weights and training objectives."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import map_coordinates

PIXELS = 160
MARGIN_NATIVE = 56.



def crops(frames, anchor):
    lower, upper = anchor.min(axis=1), anchor.max(axis=1)
    origin = (lower + upper) * .5
    span = (upper - lower).max(axis=1) * .5 + MARGIN_NATIVE
    grid_y, grid_x = np.meshgrid(np.linspace(-1., 1., PIXELS, dtype=np.float32),
                                 np.linspace(-1., 1., PIXELS, dtype=np.float32), indexing='ij')
    result = np.empty((len(anchor), 1, PIXELS, PIXELS), dtype=np.uint8)
    for image, center, scale, destination in zip(frames, origin, span, result, strict=True):
        coordinates = np.stack((center[1] + scale * grid_y, center[0] + scale * grid_x))
        map_coordinates(image, coordinates, output=destination[0], order=1,
                        mode='constant', cval=0, prefilter=False)
    return result, origin, span


def lines(pts):
    root=pts[..., [0,3,3],:]
    direction=pts[..., [1,2,4],:]-root
    return root,direction


def alpha(pts):
    _,u=lines(pts)
    a,b=u[...,0,:],u[...,1,:]
    cross=a[...,0]*b[...,1]-a[...,1]*b[...,0]
    dot=(a*b).sum(-1)
    return torch.atan2(cross.abs()+1e-10,dot+1e-10)*(180./math.pi)


class Generator(nn.Module):
    """Predict an image-dependent common pose and five centered reader offsets."""

    def __init__(self,template):
        super().__init__()
        self.register_buffer('template',template)
        layers=(nn.Conv2d(1,12,5,stride=2,padding=2),nn.GroupNorm(3,12),nn.SiLU(),
                nn.Conv2d(12,20,3,stride=2,padding=1),nn.GroupNorm(4,20),nn.SiLU(),
                nn.Conv2d(20,28,3,stride=2,padding=1),nn.GroupNorm(4,28),nn.SiLU(),
                nn.AdaptiveAvgPool2d((5,5)))
        self.encoder=nn.Sequential(*layers)
        self.hidden=nn.Sequential(nn.Linear(28*25+10,96),nn.LayerNorm(96),nn.SiLU(),
                                  nn.Linear(96,60))
        nn.init.normal_(self.hidden[-1].weight,std=.006)
        nn.init.zeros_(self.hidden[-1].bias)

    def forward(self,image,anchor):
        thumb=F.avg_pool2d(image,2)
        h=self.encoder(thumb).flatten(1)
        raw=self.hidden(torch.cat((h,anchor.flatten(1)),dim=1))
        common=.35*raw[:,:10].reshape(len(raw),1,5,2).tanh()
        d=.35*raw[:,10:].reshape(len(raw),5,5,2).tanh()
        return anchor[:,None]+self.template+common+d-d.mean(1,keepdim=True)


class Evidence(nn.Module):
    """Score the complete candidate from line samples with differentiable coordinates."""

    def __init__(self):
        super().__init__()
        self.register_buffer('t',torch.linspace(.06,.94,10).view(1,1,1,10,1,1))
        self.register_buffer('r',torch.tensor([-.025,0.,.025]).view(1,1,1,1,3,1))
        self.net=nn.Sequential(nn.Linear(194,80),nn.LayerNorm(80),nn.SiLU(),
                               nn.Linear(80,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.normal_(self.net[-1].weight,std=.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,image,pose):
        root,delta=lines(pose)
        length=delta.square().sum(-1).clamp_min(1e-8).sqrt()
        tangent=delta/length[...,None]
        normal=torch.stack((-tangent[...,1],tangent[...,0]),dim=-1)
        loc=root[:,:,:,None,None,:]+delta[:,:,:,None,None,:]*self.t+normal[:,:,:,None,None,:]*self.r
        loc=loc.reshape(len(pose),pose.shape[1],90,2)
        tex=image-F.avg_pool2d(image,5,stride=1,padding=2,count_include_pad=False)
        values=F.grid_sample(torch.cat((image,3.*tex),dim=1),loc.clamp(-1.,1.),
                             mode='bilinear',padding_mode='zeros',align_corners=True)
        values=values.permute(0,2,1,3).flatten(2)
        angle=alpha(pose)[...,None]/90.
        geom=torch.cat((pose.flatten(2),length,angle),dim=-1)
        return self.net(torch.cat((geom,values),dim=-1)).squeeze(-1)


def rowavg(v,w):
    return (v*w).sum()/w.sum()


def variance_loss(a,p,actual):
    center=(a*p).sum(1,keepdim=True)
    d=a-center
    v=(d*d*p).sum(1).clamp_min(.25)
    obs=(actual-actual.mean(1,keepdim=True)).square().mean(1)
    return v.log()+obs/v


def position_loss(pose,obs,span):
    difference=(pose-obs)*span[:,None,None,None]/8.
    return F.smooth_l1_loss(difference,torch.zeros_like(difference),reduction='none').mean((1,2,3))


def warm_loss(gen,data):
    x,a,y,truth,span,w=data
    pose=gen(x,a)
    ge=position_loss(pose,y,span)
    angle=alpha(pose)
    mean=angle.mean(1,keepdim=True)
    center=truth.mean(1,keepdim=True)
    centered=((angle-mean)-(truth-center))/5.
    diff=F.smooth_l1_loss(centered,torch.zeros_like(centered),reduction='none').mean(1)
    mu=F.smooth_l1_loss(mean[:,0]/5.,center[:,0]/5.,reduction='none')
    var=variance_loss(angle,torch.full_like(angle,.2),truth)
    return rowavg(ge+.35*diff+.12*mu+.09*var,w)


def stage2_objective(gen,scorer,data,update):
    x,a,y,truth,span,w=data
    pose=gen(x,a)
    if not update:
        pose=pose.detach()
    mixed=y.clone()
    mixed[:,:,2]=y[:,:,2].roll(1,dims=1)
    logits=scorer(x,torch.cat((pose,y,mixed),dim=1))
    p=.9*logits[:,:5].softmax(1)+.02
    compatibility=F.softplus(logits[:,10:]-logits[:,5:10]).mean(1)
    # Whole-geometry likelihood mixes entire 5-point proposals, not separate points.
    displacement=(pose[:,None]-y[:,:,None])*span[:,None,None,None,None]/9.
    log_geometry=-.5*displacement.square().sum((3,4))
    geometry=-(log_geometry+p[:,None].log()).logsumexp(2).mean(1)/6.
    angles=alpha(pose)
    relative=angles-(p*angles).sum(1,keepdim=True)
    observed=truth-truth.mean(1,keepdim=True)
    ed=(p[:,:,None]*(relative[:,:,None]-observed[:,None]).abs()).sum(1).mean(1)
    pair=(p[:,:,None]*p[:,None]*abs(relative[:,:,None]-relative[:,None])).sum((1,2))
    crps=ed-.5*pair
    v=variance_loss(angles,p,truth)
    named=position_loss(pose,y,span)
    return rowavg(geometry+.45*named+.11*crps+.15*v+.18*compatibility,w)
