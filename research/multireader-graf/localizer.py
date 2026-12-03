"""Base image-to-heatmap predictor and native patch correction."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_LANDMARKS = 5
D = 64
GRID = np.linspace(0.,1.,D,dtype=np.float32)
SEG = np.array([[0,1],[3,2]])


def _conv(in_channels: int, out_channels: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.SiLU(),
    )


class PointPredictor(nn.Module):
    """Five quarter-resolution heatmaps and features from the same feature pyramid."""

    feature_dim = 80 + _LANDMARKS * 32

    def __init__(self) -> None:
        super().__init__()
        self.half_resolution = _conv(1, 16, stride=2)
        self.quarter_resolution = nn.Sequential(_conv(16, 32, stride=2), _conv(32, 32))
        self.eighth_resolution = nn.Sequential(_conv(32, 48, stride=2), _conv(48, 48))
        self.sixteenth_resolution = nn.Sequential(_conv(48, 80, stride=2), _conv(80, 80))
        self.fuse_eighth = _conv(80 + 48, 48)
        self.fuse_quarter = nn.Sequential(_conv(48 + 32, 32), _conv(32, 32))
        self.heatmaps = nn.Conv2d(32, _LANDMARKS, kernel_size=1)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized interleaved x/y means and pooled image features."""
        quarter = self.quarter_resolution(self.half_resolution(image))
        eighth = self.eighth_resolution(quarter)
        deepest = self.sixteenth_resolution(eighth)
        context = F.interpolate(deepest, size=eighth.shape[-2:], mode="bilinear", align_corners=False)
        context = self.fuse_eighth(torch.cat((eighth, context), dim=1))
        context = F.interpolate(context, size=quarter.shape[-2:], mode="bilinear", align_corners=False)
        spatial = self.fuse_quarter(torch.cat((quarter, context), dim=1))

        heatmaps = self.heatmaps(spatial)
        height, width = heatmaps.shape[-2:]
        weights = heatmaps.flatten(2).softmax(dim=-1)
        mass = weights.reshape(-1, _LANDMARKS, height, width)
        x_grid = (torch.arange(width, device=image.device, dtype=mass.dtype) + 0.5) / width
        y_grid = (torch.arange(height, device=image.device, dtype=mass.dtype) + 0.5) / height
        x = (mass.sum(dim=-2) * x_grid).sum(dim=-1)
        y = (mass.sum(dim=-1) * y_grid).sum(dim=-1)
        mean = torch.stack((x, y), dim=-1).flatten(1)

        point_features = torch.bmm(weights, spatial.flatten(2).transpose(1, 2)).flatten(1)
        global_features = deepest.mean(dim=(-2, -1))
        features = torch.cat((global_features, point_features), dim=1)
        return mean, features


def coord(anchor):
    lo=anchor.min(-2)-35.
    hi=anchor.max(-2)+35.
    span=np.maximum(hi-lo,100.)
    lo=(hi+lo-span)*.5
    return lo.astype("f"),span.astype("f")


def distance(grid,points):
    # A separate finite-segment field for both lines, in native pixels.
    start=points[:,SEG[:,0]]
    v=points[:,SEG[:,1]]-start
    dx=grid[:,None,:,:,:]-start[:,:,None,None,:]
    t=np.clip((dx*v[:,:,None,None,:]).sum(-1)/np.maximum(1e-8,(v*v).sum(-1))[:,:,None,None],0.,1.)
    return np.sqrt(((dx-t[...,None]*v[:,:,None,None,:])**2).sum(-1))


def batch_arrays(frames,rows,anchors,points=None):
    anchor=np.asarray(anchors,dtype="f")
    lo,span=coord(anchor)
    xs=lo[:,0,None]+GRID[None,:]*span[:,0,None]
    ys=lo[:,1,None]+GRID[None,:]*span[:,1,None]
    grid=np.stack(np.broadcast_arrays(xs[:,None,:],ys[:,:,None]),-1)
    xc=np.clip(grid[...,0],0,616); yc=np.clip(grid[...,1],0,562)
    xl=xc.astype(int); yl=yc.astype(int)
    xu=np.minimum(xl+1,616); yu=np.minimum(yl+1,562)
    wx=xc-xl; wy=yc-yl; idx=rows[:,None,None]
    gray=((1-wx)*(1-wy)*frames[idx,yl,xl]+wx*(1-wy)*frames[idx,yl,xu]+
          (1-wx)*wy*frames[idx,yu,xl]+wx*wy*frames[idx,yu,xu]).astype("f")
    gray=(gray-gray.mean((1,2),keepdims=True))/np.maximum(gray.std((1,2),keepdims=True),8.)
    diff=grid[:,None]-anchor[:,:,None,None,:]
    pdist2=(diff**2).sum(-1)
    lp=-pdist2/(2*9**2)
    dist=distance(grid,anchor)
    ll=np.clip((3.-dist)/2.5,-12.,2.)
    X=np.concatenate((gray[:,None],np.exp(-pdist2/(2*8**2)),np.exp(-dist**2/(2*5**2))),1)
    obj={"x":X.astype("f"),"lo":lo,"span":span,"plog":lp.astype("f"),"llog":ll.astype("f")}
    if points is not None:
        y=np.array(points,dtype="f")
        mass=np.zeros_like(lp)
        line=np.zeros_like(ll)
        for r in range(5):
            log_density=-((grid[:,None]-y[:,r,:,None,None,:])**2).sum(-1)/(2*4**2)
            log_density-=log_density.max((2,3),keepdims=True)
            m=np.exp(log_density)
            mass+=m/np.maximum(m.sum((2,3),keepdims=True),1e-15)/5.
            line+=np.exp(-distance(grid,y[:,r])**2/(2*3**2))/5.
        obj.update(target=mass.astype("f"),lines=line.astype("f"),point=y.mean(1),truth=y)
    return obj


def block(a,b,d=1):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=d,dilation=d),nn.GroupNorm(3,b),nn.SiLU())


class Geo(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=block(8,12)
        self.local=block(12,12)
        self.context=nn.Sequential(nn.AvgPool2d(2),block(12,12),block(12,12,2))
        self.head=nn.Conv2d(12,7,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("g",torch.linspace(0.,1.,D))
    def forward(self,d):
        h=self.first(d["x"])
        h=h+self.local(h)+F.interpolate(self.context(h),size=(D,D),mode="bilinear",align_corners=True)
        out=self.head(h)
        seg=out[:,5:]
        corr=torch.cat([seg[:,0:1],seg[:,0:1],seg[:,1:2],seg[:,1:2],torch.zeros_like(seg[:,0:1])],1)
        heat=d["plog"]+out[:,:5]+.5*torch.tanh(corr)
        prob=heat.flatten(2).softmax(-1).reshape_as(heat)
        unit=torch.stack(((prob.sum(2)*self.g).sum(-1),(prob.sum(3)*self.g).sum(-1)),dim=-1)
        xy=d["lo"][:,None]+d["span"][:,None]*unit
        return heat,d["llog"]+seg,xy
