"""Lower-tail-matched offsets, guarded endpoints and patient split conformal."""
import numpy as np

ARMS = ("drawings","heatmap","direct_alpha","shared_codebook")
PAD, LIMIT, MARGIN = 1e-6,4.,3e-11


def mask_weights(patient, mask):
    _, inv = np.unique(patient, return_inverse=True)
    n = np.bincount(inv.reshape(-1), weights=mask.sum(1))
    weights = np.divide(1., n, out=np.zeros_like(n), where=n>0)
    return (weights[inv.reshape(-1),None]*mask) / (n>0).sum()


def bounds(center, shape, sigma, lower, upper):
    native = center[:,None] + sigma[:,None]*shape
    hi = np.clip(native[:,1]+sigma*upper, PAD, 180.)
    lo = np.clip(native[:,0]+sigma*lower, 0., hi-PAD)
    return lo, hi


def summarize_cal(y, bound, lw, aw):
    lo, hi = bound
    under, over = y<lo[:,None], y>hi[:,None]
    width = hi-lo
    exceed = np.maximum(lo[:,None]-y, 0.) + np.maximum(y-hi[:,None], 0.)
    return dict(width=float((aw.sum(1)*width).sum()),
                low_coverage=float((lw*(~under & ~over)).sum()),
                low_lower_miss=float((lw*under).sum()), upper_miss=float((aw*over).sum()),
                interval_score=float((aw*(width[:,None]+20*exceed)).sum()))


def match_cal(packet, arm, original, targets, lw, aw):
    y, sigma, shape, center = packet["y"], packet["scales"][arm], packet["shape"], packet["center"]
    base = center[:,None] + sigma[:,None]*shape
    low = lw>0
    lower_bp = ((y-base[:,0,None])/sigma[:,None]).ravel()
    order = np.argsort(-lower_bp,kind="stable")
    ordered = lower_bp[order]
    upper_bp = (y-base[:,1,None])/sigma[:,None]
    critical = np.unique(np.clip(np.r_[-LIMIT, upper_bp.ravel()+MARGIN, original["upper"], LIMIT], -LIMIT,LIMIT))
    def maximal_lower(upper, eligible, desired):
        # Lower bound is projected to upper-epsilon. Such "free" observations stay above
        # it even when the nominal lower endpoint exceeds them.
        free = eligible & (y>=upper[:,None]-PAD)
        needed = desired - float(lw[free].sum())
        if needed<=1e-12:
            return LIMIT
        cum = np.cumsum(((eligible & ~free)*lw).ravel()[order])
        if cum[-1] < needed-1e-12:
            return -np.inf
        ix = np.searchsorted(cum, needed-1e-12)
        return min(LIMIT, float(ordered[ix])-MARGIN)
    best = None
    for t in critical:
        upper=np.clip(base[:,1]+sigma*t,PAD,180.)
        before=y<=upper[:,None]
        if np.sum(aw*~before) > targets["upper_miss"]+1e-12:
            continue
        # The maximum lower intercept that protects BOTH low coverage and lower misses.
        a=min(maximal_lower(upper,low,1-targets["low_lower_miss"]),
              maximal_lower(upper,low & before, targets["low_coverage"]))
        candidates = {a}
        if t==original["upper"]:
            candidates.add(original["lower"])
        for a0 in candidates:
            if a0 < -LIMIT:
                continue
            z=summarize_cal(y,bounds(center,shape,sigma,a0,t),lw,aw)
            if z["low_coverage"]<targets["low_coverage"]-1e-12 or z["low_lower_miss"]>targets["low_lower_miss"]+1e-12:
                continue
            rank=(z["width"], z["interval_score"], abs(a0)+abs(t))
            if best is None or rank<best[0]:
                best=(rank,dict(lower=float(a0),upper=float(t),**z))
    if best is None:
        raise RuntimeError(f"No setting in the prespecified offset family for {arm}")
    return best[1]


def guarded(packet, reference, t):
    lo,hi=reference
    floor=np.maximum(lo+PAD,np.minimum(60.,hi))
    sigma=packet["scales"]["drawings"]
    native=packet["center"]+sigma*packet["shape"][1]
    out=np.minimum(180.,np.maximum(floor,native+t*sigma))
    return lo,out


def calibrate(packet, picks):
    y, seed = packet["y"], 20261203
    if y.ndim != 2 or y.shape[1] != 5 or len(set(packet["patient"])) < 9 or not (y < 60).any():
        raise ValueError("Calibration needs five readings/image, at least nine patients and a low reading.")
    lw=mask_weights(packet["patient"],y<60)
    aw=mask_weights(packet["patient"],np.ones_like(y,bool))
    def original(k):
        return bounds(packet["center"],packet["shape"],packet["scales"][k],picks[k]["lower"],picks[k]["upper"])
    ref=original("heatmap"); target=summarize_cal(y,ref,lw,aw)
    matched={a:match_cal(packet,a,picks[a],target,lw,aw) for a in ARMS}
    # Integer counts in both guards are upper-tail step functions; include all breakpoints.
    sd=packet["scales"]["drawings"]
    bp=(y-(packet["center"]+sd*packet["shape"][1])[:,None])/sd[:,None]
    grid=np.unique(np.clip(np.r_[-LIMIT,bp.ravel()+MARGIN,LIMIT],-LIMIT,LIMIT))
    for t in grid:
        b=guarded(packet,ref,t); metrics=summarize_cal(y,b,lw,aw)
        if metrics["upper_miss"]<=target["upper_miss"]+1e-12:
            break
    else:
        raise RuntimeError("Upper guard not attainable")
    rng=np.random.default_rng(seed)
    residual=[]
    for person in sorted(set(packet["patient"])):
        img=rng.choice(np.flatnonzero(packet["patient"]==person)); reader=rng.integers(5)
        residual.append(abs(y[img,reader]-packet["center"][img]))
    k=int(np.ceil(.90*(len(residual)+1)))
    return dict(heatmap_reference=target, matched=matched, original=picks,
                guarded=dict(upper=float(t), **metrics),
                conformal=dict(seed=seed,order_statistic=k, patients=len(residual),
                               radius=float(np.sort(residual)[k-1])))


def make_all(packet, plan):
    def apply(k,v):
        return bounds(packet["center"],packet["shape"],packet["scales"][k],v["lower"],v["upper"])
    out={(stage,k):apply(k, plan[stage][k]) for stage in ("original","matched") for k in ARMS}
    ref=out["original","heatmap"]
    hybrid=guarded(packet,ref,plan["guarded"]["upper"])
    np.testing.assert_array_equal(hybrid[0],ref[0])
    assert np.all(hybrid[1]>=np.minimum(60.,ref[1]))
    out["guarded","heatmap_lower_drawing_upper"]=hybrid
    rad=plan["conformal"]["radius"]; c=packet["center"]
    out["conformal","absolute_residual"]=np.clip(c-rad,0,180),np.clip(c+rad,0,180)
    return out
