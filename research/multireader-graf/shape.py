"""Five-atom standardized shared-shape distribution and its quantiles."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MIN_MASS,MAX_MASS=.058,.23
BASE=np.array([-1.,-.24,0.,.24,1.])


def normalized_law(logits,h):
    left,right=(MIN_MASS+(MAX_MASS-MIN_MASS)*logits[...,:2].sigmoid()).unbind(-1)
    mid=(1.-left-right)/3.
    p=torch.stack((left,mid,mid,mid,right),dim=-1)
    log_ratio=.55*logits[...,2].tanh()
    multipliers=torch.stack((log_ratio.exp(), log_ratio.exp(), torch.ones_like(log_ratio),
                             (-log_ratio).exp(), (-log_ratio).exp()),dim=-1)
    a=torch.as_tensor(BASE,dtype=p.dtype,device=p.device)*multipliers
    z=a-(p*a).sum(-1,keepdim=True)
    z=math.sqrt(1.-h*h)*z/(p*z*z).sum(-1,keepdim=True).sqrt()
    return z,p


def cdf(x,a,p,h):
    return (p[:,None]*torch.special.ndtr((x[:,:,None]-a[:,None])/h)).sum(-1)


def quantiles(a,p,h,training=False):
    q=a.new_tensor([.05,.95])
    with torch.no_grad():
        lo=a.new_full((len(a),2),-5.)
        hi=-lo
        for _ in range(30):
            m=(lo+hi)/2.
            test=cdf(m,a,p,h)<q
            lo=torch.where(test,m,lo)
            hi=torch.where(test,hi,m)
        z=(lo+hi)/2.
    if not training:
        return z
    f=cdf(z,a,p,h)
    with torch.no_grad():
        d=(z[:,:,None]-a[:,None])/h
        pdf=(p[:,None]*(-.5*d*d).exp()).sum(-1)/(h*math.sqrt(2.*math.pi))
    return z-(f-f.detach())/pdf.clamp_min(1e-4)


def bounds(logits,mu,sd,h,training=False):
    a,p=normalized_law(logits,h)
    q=quantiles(a,p,h,training)
    return mu[:,None]+sd[:,None]*q,a,p,q
