"""Original density localizer objective, optimization and checkpoint selection."""
from pathlib import Path
import argparse, hashlib, math, random
import numpy as np
import torch
from torch.nn import functional as F
from localizer import PointPredictor

IMAGE_SIZE = [617.,563.]*5
SHAPE, SIGMA, ORDERS = (40,44),12.,((0,1),(3,2),(3,4))
PLAN = dict(epochs=24,batch=64)


def cpu_state(model):
    return {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()}


def angles_radians(points):
    points = (points * points.new_tensor(IMAGE_SIZE)).reshape(*points.shape[:-1], 5, 2)
    baseline = points[..., 1, :] - points[..., 0, :]
    bony_roof = points[..., 2, :] - points[..., 3, :]
    cartilage = points[..., 4, :] - points[..., 3, :]

    def orientation(vector):
        return torch.atan2(vector[..., 1], vector[..., 0] + 1e-7)

    return torch.stack(
        (orientation(bony_roof) - orientation(baseline), orientation(baseline) - orientation(cartilage)),
        dim=-1,
    )


def wrap_radians(value):
    return (value + math.pi).remainder(2 * math.pi) - math.pi


def batches(indices, batch_size, generator=None):
    if generator is not None:
        indices = indices[torch.randperm(len(indices), generator=generator)]
    yield from indices.split(batch_size)


def point_validation(model, images, labels, rater_angles, indices, batch_size):
    model.eval()
    sums = torch.zeros(3, device=images.device)
    mapping = images.new_tensor(IMAGE_SIZE)
    for index in batches(indices, batch_size):
        index = index.to(images.device)
        means, _ = model(images[index])
        targets = labels[index].mean(dim=1)
        deltas = ((means - targets) * mapping).reshape(-1, 5, 2)
        radial = deltas.norm(dim=-1).mean(dim=1)
        angle_error = wrap_radians(angles_radians(means)[:, None, :] - rater_angles[index])
        angle_error = angle_error.abs().mean(dim=1) * (180.0 / math.pi)
        sums += torch.cat((radial[:, None], angle_error), dim=1).sum(dim=0)
    radial, alpha, beta = (sums / len(indices)).cpu().tolist()
    if not all(math.isfinite(value) for value in (radial, alpha, beta)):
        raise ValueError("Non-finite point validation metric")
    return {"mre_px": radial, "alpha_individual_mae_deg": alpha, "beta_individual_mae_deg": beta}

def safe_digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def density_targets(labels):
    size = labels.new_tensor(IMAGE_SIZE[:2])
    points = labels.reshape(-1, 5, 5, 2) * size
    gy = (torch.arange(SHAPE[0], dtype=labels.dtype, device=labels.device) + .5) / SHAPE[0]
    gx = (torch.arange(SHAPE[1], dtype=labels.dtype, device=labels.device) + .5) / SHAPE[1]
    y, x = torch.meshgrid(gy, gx, indexing='ij')
    grid = torch.stack((x, y), dim=-1).flatten(0, 1) * size
    rows = []
    for source in points.split(64):
        distance = (source[..., None, :] - grid).square().sum(-1)
        rows.append((-distance / (2. * SIGMA**2)).softmax(-1).mean(1))
    return torch.cat(rows)


def edge_vectors(points, arm):
    native = (points * points.new_tensor(IMAGE_SIZE)).reshape(*points.shape[:-1], 5, 2)
    start = native[..., [a for a, _ in ORDERS], :]
    tip = native[..., [b for _, b in ORDERS], :]
    if arm is None:
        return tip - start
    # Each valid donor permutation uses every tip once per image and edge.
    shifted = [torch.roll(tip, shifts=offset, dims=1) if arm == 'mismatched' else tip
               for offset in (1, 2, 3, 4)]
    return torch.stack([candidate - start for candidate in shifted], dim=-2)


def edge_values(vector):
    length = vector.norm(dim=-1).clamp_min(1.)
    return vector / length[..., None], length.log()


def edge_loss(mean, unit, log_length):
    direction, length = edge_values(edge_vectors(mean, None))
    angular = (1. - (direction[:, None, :, None] * unit).sum(-1)).mean()
    measured = length[:, None, :, None].expand_as(log_length).contiguous()
    linear = F.smooth_l1_loss(measured, log_length.contiguous(), beta=.20)
    return angular + .25 * linear


def fit(images, labels, training, selecting, arm, seed, leaf, trace_hook=None):
    # Only these development tensors exist inside this training routine.
    device = images.device
    torch.manual_seed(seed)
    random.seed(seed)
    model = PointPredictor().to(device)
    initial = {k: safe_digest(v.numpy()) for k, v in cpu_state(model).items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    epochs, batch = PLAN['epochs'], PLAN['batch']
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.00012)
    generator = torch.Generator().manual_seed(seed)
    truth_angles = angles_radians(labels)
    targets = density_targets(labels)
    line_target = None if arm == 'density_only' else edge_values(edge_vectors(labels, arm))
    captured = []
    handle = model.heatmaps.register_forward_hook(lambda _mod, _inputs, out: captured.append(out))
    best, progress = None, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = images.new_zeros(())
        for b in batches(training, batch, generator):
            b = b.to(device)
            optimizer.zero_grad(set_to_none=True)
            mean, _ = model(images[b])
            logits = captured.pop().flatten(2)
            loss = F.smooth_l1_loss(mean, labels[b].mean(dim=1), beta=.025)
            loss = loss - .015 * (targets[b] * logits.log_softmax(dim=-1)).sum(-1).mean()
            if epoch > 3:
                diff = wrap_radians(angles_radians(mean)[:, None, :] - truth_angles[b])
                loss = loss + .02 * F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=.20)
                if line_target is not None:
                    loss = loss + .035 * edge_loss(mean, *(value[b] for value in line_target))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(b)
        scheduler.step()
        handle.remove()
        measured = point_validation(model, images, labels, truth_angles, selecting, batch)
        handle = model.heatmaps.register_forward_hook(lambda _mod, _inputs, out: captured.append(out))
        score = measured['mre_px'] + .5 * measured['alpha_individual_mae_deg']
        average = float(total.cpu()) / len(training)
        if captured or not math.isfinite(score) or not math.isfinite(average):
            raise ValueError('Captured logits or training metrics are invalid')
        progress.append(dict(epoch=epoch, score=score, training_loss=average, **measured))
        if trace_hook is not None:
            trace_hook(progress[-1])
        if best is None or score < best['score']:
            best = dict(epoch=epoch, score=score, metrics=measured, state_dict=cpu_state(model))
    handle.remove()
    with leaf.open('xb') as out:
        torch.save(best, out)
    model.load_state_dict(best['state_dict'], strict=True)
    digest = hashlib.sha256(leaf.read_bytes()).hexdigest()
    return model, {k: best[k] for k in ('epoch', 'score', 'metrics')} | {
        'initialization_sha256': initial, 'weight_sha256': digest, 'trace': progress,
        'parameters': sum(p.numel() for p in model.parameters()),
    }


def fit_masks(groups, fixed=None):
    """Use supplied study roles or create patient-excluded demonstration folds."""
    if fixed is None:
        patients = np.random.default_rng(505).permutation(np.unique(groups))
        if len(patients)<9:
            raise ValueError("At least nine fitting patients are needed for three folds.")
        outer = np.array_split(patients,3)
        columns = []
        for i, hold in enumerate(outer):
            remaining = np.concatenate([v for j,v in enumerate(outer) if j!=i])
            validation = np.random.default_rng(501+i).permutation(remaining)[:max(1,round(.15*len(remaining)))]
            columns.append(np.where(np.isin(groups,hold),"hold",np.where(np.isin(groups,validation),"select","fit")))
        fixed = np.column_stack(columns)
    if fixed.shape != (len(groups),3) or not np.all((fixed=="hold").sum(1)==1):
        raise ValueError("Each development patient needs exactly one held-out fold.")
    for column in fixed.T:
        if set(column)!={"fit","select","hold"} or any(len(set(column[groups==g]))!=1 for g in np.unique(groups)):
            raise ValueError("All three roles must be patient-disjoint within each fold.")
    return fixed


def main():
    parser = argparse.ArgumentParser(description="Fit the three-fold, two-initialization heatmap stage.")
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path,help="New checkpoint directory")
    parser.add_argument("--epochs",type=int,default=24)
    args=parser.parse_args()
    if args.epochs<1 or args.output.exists():
        raise ValueError("Use positive epochs and a new output directory.")
    torch.set_num_threads(1)
    PLAN["epochs"]=args.epochs
    with np.load(args.data,allow_pickle=False) as f:
        fitrows=f["role"]=="fit"
        images=torch.from_numpy(f["frames"][fitrows,None]).float()/255.
        images=F.interpolate(images,(160,176),mode="bilinear",align_corners=False)
        labels=torch.from_numpy(f["points"][fitrows]).float().flatten(2)/torch.tensor(IMAGE_SIZE)
        groups=f["patient"][fitrows]
        masks=fit_masks(groups,f["locator_roles"][fitrows] if "locator_roles" in f else None)
    args.output.mkdir(parents=True)
    (args.output/"input.sha256").write_text(hashlib.sha256(args.data.read_bytes()).hexdigest()+"\n")
    oof=np.empty((len(groups),5,2),dtype=np.float32)
    for i,seeds in enumerate(((20286003,20286104),(20286019,20286120),(20286031,20286132))):
        tr,sel,hold=(torch.from_numpy(np.flatnonzero(masks[:,i]==s)) for s in ("fit","select","hold"))
        pred=[]
        for seed in seeds:
            chk=args.output/f"fold{i+1}_seed{seed}.pt"
            model,info=fit(images,labels,tr,sel,"density_only",seed,chk)
            with torch.no_grad():
                pred.append(torch.cat([model(images[r])[0] for r in hold.split(64)]).reshape(-1,5,2).numpy())
            print(f"fold {i+1}, seed {seed}, selected epoch {info['epoch']}",flush=True)
        oof[hold]=np.mean(pred,axis=0)*np.array([617.,563.])
    np.save(args.output/"oof_anchor.npy",oof)


if __name__=="__main__":
    main()
