"""Exact bounded standardized-offset search from the clinical comparison."""
import numpy as np

LIMIT = 4.
PAD = 1e-6
NUMERICAL_MARGIN = 3e-11


def offsets_to_bounds(interval,sd,lower,upper):
    l,u=interval.T
    u=np.clip(u+sd*upper,PAD,180.)
    l=np.clip(l+sd*lower,0.,u-PAD)
    return np.column_stack((l,u))


def mask_weights(p,mask):
    _,inv=np.unique(p,return_inverse=True)
    n=np.bincount(inv,weights=mask.sum(1))
    by=n[inv]
    w=np.divide(1.,by,out=np.zeros_like(by),where=by>0.)
    return (w[:,None]*mask)/np.count_nonzero(n)


def best_shift(interval,y,sd,low_weight,all_weight,target,cap):
    low=low_weight>0.
    l,u=interval.T
    breakpoint=(y-u[:,None])/sd[:,None]
    lower_event=(y-l[:,None])/sd[:,None]
    order=np.argsort(-lower_event.ravel(),kind='stable')
    ordered=lower_event.ravel()[order]
    # Small shifts compensate only final floating-point rounding at equality.
    critical=np.unique(np.clip(np.r_[-LIMIT,breakpoint.ravel()+NUMERICAL_MARGIN,LIMIT],-LIMIT,LIMIT))
    best=None
    feasible=0
    tie=lambda z:(z['width'],z['interval_score'],abs(z['upper'])+abs(z['lower']))
    for t in critical:
        upper=np.clip(u+sd*t,PAD,180.)
        before=y<=upper[:,None]
        missed=float(((~before)*all_weight).sum())
        if missed>cap+1e-12:
            continue
        free=low & before & (y>=upper[:,None]-PAD)
        need=target-float(low_weight[free].sum())
        if need<=0.:
            a=LIMIT
        else:
            belongs=before & ~free & low
            wt=(low_weight*belongs).ravel()[order]
            scores=np.cumsum(wt)
            if scores[-1]<need-1e-12:
                continue
            index=int(np.searchsorted(scores,need-1e-12))
            a=min(LIMIT,float(ordered[index])-NUMERICAL_MARGIN)
        if a < -LIMIT:
            continue
        bounds=offsets_to_bounds(interval,sd,a,t)
        ll,uu=bounds.T
        cov=float((((y>=ll[:,None])&(y<=uu[:,None]))*low_weight).sum())
        if cov<target-1e-12:
            continue
        w=float(((uu-ll)*all_weight.sum(1)).sum())
        distance=np.maximum(ll[:,None]-y,0.)+np.maximum(y-uu[:,None],0.)
        score=w+20.*float((distance*all_weight).sum())
        forced=int(np.count_nonzero((l+sd*a<0.)|(l+sd*a>uu-PAD)|
                                    (u+sd*t<PAD)|(u+sd*t>180.)))
        row=dict(lower=a,upper=float(t),width=w,upper_miss=missed,low_coverage=cov,
                 interval_score=score,projected_intervals=forced)
        feasible+=1
        if best is None or tie(row)<tie(best):
            best=row
    assert best is not None
    return dict(pick=best,upper_events_considered=len(critical),feasible_upper_events=feasible)
