"""Archived training loops for generator pretraining and fixed or joint scoring."""
import copy, math
import numpy as np
import torch
from torch import nn
from drawings import Generator, Evidence, warm_loss, stage2_objective

STAGE1_EPOCHS, STAGE2_EPOCHS, BATCH = 24, 18, 48


def batch(data,idx,device,labels):
    im=data['image_cpu'][idx].to(device=device,dtype=torch.float32)/255.
    mean=im.mean((2,3),keepdim=True)
    sd=im.std((2,3),keepdim=True,unbiased=False)
    x=((im-mean)/sd.clamp_min(.05)).clamp(-5.,5.)
    a=data['anchors_cpu'][idx].to(device)
    if not labels:
        return x,a
    return x,a,*(data[k][idx].to(device) for k in ('points_cpu','alpha_cpu','span_cpu','weight_cpu'))


def validation(model,score,select,device,stage):
    losses=[]
    weights=[]
    with torch.no_grad():
        for i in np.array_split(np.arange(len(select['ids'])),math.ceil(len(select['ids'])/BATCH)):
            z=batch(select,i,device,True)
            value=warm_loss(model,z) if stage==1 else stage2_objective(model,score,z,False)
            losses.append(float(value))
            weights.append(float(z[-1].sum()))
    return float(np.average(losses,weights=weights))


def train_stage1(template,fit,select,seed,device):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Generator(template).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.01)
    trace=[]
    best=(float('inf'),None,None)
    for ep in range(1,STAGE1_EPOCHS+1):
        for j in np.array_split(rng.permutation(len(fit['ids'])),math.ceil(len(fit['ids'])/BATCH)):
            loss=warm_loss(model,batch(fit,j,device,True))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
            opt.step()
        v=validation(model,None,select,device,1)
        trace.append([ep,v])
        if v<best[0]:
            best=(v,ep,copy.deepcopy({k:w.detach().cpu() for k,w in model.state_dict().items()}))
        if ep%6==0:
            print('Stage 1',seed,'epoch',ep,'best selection',round(best[0],5),flush=True)
    return best,trace


def train_stage2(arm,seed,template,best1,fit,select,device):
    torch.manual_seed(seed+1100)
    rng=np.random.default_rng(seed+1100)
    model=Generator(template).to(device)
    model.load_state_dict(best1)
    scorer=Evidence().to(device)
    update=(arm=='joint')
    model.requires_grad_(update)
    groups=[{'params':scorer.parameters(),'lr':.0015}]
    if update:
        groups.append({'params':model.parameters(),'lr':.00035})
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    trace=[]
    best=(float('inf'),None,None)
    grads=None
    for ep in range(1,STAGE2_EPOCHS+1):
        for j in np.array_split(rng.permutation(len(fit['ids'])), math.ceil(len(fit['ids'])/BATCH)):
            data=batch(fit,j,device,True)
            obj=stage2_objective(model,scorer,data,update)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            if grads is None:
                grads=float(sum(v.grad.abs().sum().item() for v in model.parameters() if v.grad is not None))
                assert (grads>0.)==update
            nn.utils.clip_grad_norm_([*scorer.parameters(),*model.parameters()],4.,error_if_nonfinite=True)
            opt.step()
        val=validation(model,scorer,select,device,2)
        trace.append([ep,val])
        if val<best[0]:
            best=(val,ep,{n:copy.deepcopy({k:w.detach().cpu() for k,w in m.state_dict().items()})
                          for n,m in (('stage1',model),('stage2',scorer))})
        if ep%6==0:
            print('Stage 2',arm,seed,'epoch',ep,'best selection',round(best[0],5),flush=True)
    if not update:
        assert all(torch.equal(v,best1[k]) for k,v in best[2]['stage1'].items())
    return best,trace,grads
