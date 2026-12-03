"""Archived clinical refiner training and selection loops."""
import copy, math
import numpy as np
import torch
from refinement import GeometryRefiner, geometry_loss, direction_difference, direction

EPOCHS, BATCH = 24, 64


def batches(size, rng=None):
    rows = np.arange(size) if rng is None else rng.permutation(size)
    return np.array_split(rows, math.ceil(size / BATCH))


def geometry_validation(model, data, device):
    metrics, weights = [], []
    with torch.no_grad():
        for rows in batches(len(data['ids'])):
            f, orig, actual, theta = (data[key][rows].to(device) for key in
                                      ('features', 'pose', 'native_target', 'line_angles'))
            pose = orig + model(f, orig)
            errors = direction_difference(direction(pose), theta).abs().mean(dim=(1, 2))
            point_dist = (pose - actual).norm(dim=-1).mean(dim=(1, 2))
            metrics.append(torch.stack((errors, point_dist), dim=1).cpu())
            weights.append(data['weight'][rows])
    m, w = torch.cat(metrics), torch.cat(weights)
    orientation, mre = (m * w[:, None]).sum(dim=0) / w.sum()
    return dict(score=float(orientation / 5. + mre / 8.),
                direction_mae=float(orientation), named_mre=float(mre))


def train_geometry(seed, data, select, location, scale, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GeometryRefiner(location, scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.035)
    trace = []
    best = None
    for epoch in range(EPOCHS + 1):
        if epoch > 0:
            model.train()
            for rows in batches(len(data['ids']), rng):
                loss = geometry_loss(model, data, rows, device)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
                optimizer.step()
        model.eval()
        now = geometry_validation(model, select, device) | dict(epoch=epoch)
        trace.append(now)
        if best is None or now['score'] < best[0]['score'] - 1e-7:
            best = (now, copy.deepcopy(model.state_dict()))
    print(f'geometry {seed}: {best[0]}', flush=True)
    model.load_state_dict(best[1])
    return model.requires_grad_(False), trace, best[0]
