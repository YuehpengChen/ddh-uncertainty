"""Portable single-run image stages using the study's released architectures and losses."""

import copy

import numpy as np
import torch
from torch.nn import functional as F

import drawings
import localizer
import refinement


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32)


def subset(data, rows):
    return {key: value[rows] for key, value in data.items()}


def train(model, objective, fit, select, epochs, lr, rng, weights, batch=12):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best, selected, checkpoint = np.inf, None, None
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(fit)
        for rows in np.array_split(order, int(np.ceil(len(order) / batch))):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(rows)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 4.0, error_if_nonfinite=True
            )
            optimizer.step()
        model.eval()
        with torch.no_grad():
            scores = []
            for rows in np.array_split(select, int(np.ceil(len(select) / batch))):
                scores.append((float(objective(rows)), float(weights[rows].sum())))
            score = np.average(
                [value for value, _ in scores], weights=[weight for _, weight in scores]
            )
        if not np.isfinite(score):
            raise RuntimeError("A selection objective was nonfinite.")
        if score < best:
            best, selected, checkpoint = (
                score,
                epoch + 1,
                copy.deepcopy(model.state_dict()),
            )
    model.load_state_dict(checkpoint)
    model.eval()
    return selected


def stages(frames, observed, patients, partitions, epochs, seed, locator_dir=None):
    fit, select = partitions["fit"], partitions["select"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    _, inverses, counts = np.unique(patients, return_inverse=True, return_counts=True)
    weights = tensor(1.0 / counts[inverses])
    # Observed landmarks below are supplied only for fitting and selection rows.
    labels = torch.zeros(len(frames), 5, 5, 2)
    for rows in (fit, select):
        labels[rows] = tensor(observed(rows))
    resize = F.interpolate(
        tensor(frames[:, None]) / 255.0,
        (160, 176),
        mode="bilinear",
        align_corners=False,
    )
    base = localizer.PointPredictor()
    history, hooks = {}, []
    handle = base.heatmaps.register_forward_hook(
        lambda _, __, result: hooks.append(result)
    )
    grid_y = (torch.arange(40) + 0.5) / 40 * 563
    grid_x = (torch.arange(44) + 0.5) / 44 * 617
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    grid = torch.stack((xx, yy), -1).view(1, 1, 1, -1, 2)
    limits = tensor([617.0, 563.0])

    def locator_objective(rows):
        xy, _ = base(resize[rows])
        logits = hooks.pop().flatten(2)
        truth = labels[rows]
        mass = (
            (-(truth[..., None, :] - grid).square().sum(-1) / (2 * 12.0**2))
            .softmax(-1)
            .mean(1)
        )
        location = F.smooth_l1_loss(
            xy.reshape(-1, 5, 2), truth.mean(1) / limits, beta=0.025, reduction="none"
        ).mean((1, 2))
        density = -(mass * logits.log_softmax(-1)).sum(-1).mean(1)
        return drawings.rowavg(location + 0.015 * density, weights[rows])

    if locator_dir is None:
        history["heatmap"] = train(
            base, locator_objective, fit, select, epochs, 0.002, rng, weights
        )
        base_xy = []
        with torch.no_grad():
            for chunk in resize.split(12):
                means, _ = base(chunk)
                hooks.pop()
                base_xy.append(means.reshape(-1, 5, 2) * limits)
        handle.remove()
        anchors = torch.cat(base_xy).numpy()
    else:
        # Fitting rows use their held-fold forecasts. Other rows use all six networks.
        handle.remove()
        out = [j for role, ids in partitions.items() if role != "fit" for j in ids]
        anchors = np.empty((len(frames), 5, 2), dtype=np.float32)
        anchors[fit] = np.load(locator_dir / "oof_anchor.npy", allow_pickle=False)
        saved = sorted(locator_dir.glob("fold*_seed*.pt"))
        if len(saved) != 6:
            raise ValueError(
                "The locator checkpoint directory must contain exactly six checkpoints."
            )
        native = np.zeros((len(out), 5, 2), dtype=np.float64)
        epochs_selected = []
        with torch.no_grad():
            for path in saved:
                record = torch.load(path, map_location="cpu", weights_only=True)
                base.load_state_dict(record["state_dict"])
                base.eval()
                preds = torch.cat([base(chunk)[0] for chunk in resize[out].split(12)])
                native += (preds.reshape(-1, 5, 2) * limits).numpy() / len(saved)
                epochs_selected.append(record["epoch"])
        anchors[out] = native
        history["heatmap"] = epochs_selected
    rows = np.arange(len(frames))
    patch_x = {
        k: tensor(v) for k, v in localizer.batch_arrays(frames, rows, anchors).items()
    }
    annotated = np.concatenate((fit, select))
    local_lookup = np.full(len(frames), -1)
    local_lookup[annotated] = np.arange(len(annotated))
    target_patch = localizer.batch_arrays(
        frames, annotated, anchors[annotated], observed(annotated)
    )
    target_patch = {
        key: tensor(target_patch[key]) for key in ("target", "point", "lines")
    }
    patch = localizer.Geo()

    def patch_objective(rows):
        heat, line, xy = patch(subset(patch_x, rows))
        targets = subset(target_patch, local_lookup[rows])
        pt = (
            -(targets["target"].flatten(2) * heat.flatten(2).log_softmax(-1))
            .sum(-1)
            .mean(1)
        )
        cc = F.smooth_l1_loss(xy / 4.0, targets["point"] / 4.0, reduction="none").mean(
            (1, 2)
        )
        mask = targets["lines"]
        bce = (
            F.binary_cross_entropy_with_logits(line, mask, reduction="none")
            * (1 + 5 * mask)
        ).mean((1, 2, 3))
        pred = line.sigmoid()
        dice = (
            1.0
            - (2 * (pred * mask).sum((2, 3)) + 1e-5)
            / ((pred + mask).sum((2, 3)) + 1e-5)
        ).mean(1)
        return drawings.rowavg(pt + 0.6 * cc + 0.5 * (bce + dice), weights[rows])

    history["patch"] = train(
        patch, patch_objective, fit, select, epochs, 0.003, rng, weights
    )
    with torch.no_grad():
        anchors = torch.cat(
            [
                patch(subset(patch_x, ids))[2]
                for ids in torch.arange(len(rows)).split(12)
            ]
        ).numpy()
    crop, origin, span = drawings.crops(frames, anchors)
    image = tensor(crop) / 255.0
    image = (
        (image - image.mean((2, 3), keepdim=True))
        / image.std((2, 3), unbiased=False, keepdim=True).clamp_min(0.05)
    ).clamp(-5, 5)
    origin, span = tensor(origin), tensor(span)
    anchor = (tensor(anchors) - origin[:, None]) / span[:, None, None]
    truth = (labels - origin[:, None, None]) / span[:, None, None, None]
    true_alpha = drawings.alpha(truth)

    def batch(index):
        return tuple(
            x[index] for x in (image, anchor, truth, true_alpha, span, weights)
        )

    template = ((truth[fit] - anchor[fit, None]) * weights[fit, None, None, None]).sum(
        0
    ) / weights[fit].sum()
    generator = drawings.Generator(template)
    history["generator"] = train(
        generator,
        lambda i: drawings.warm_loss(generator, batch(i)),
        fit,
        select,
        epochs,
        0.0018,
        rng,
        weights,
    )
    generator.requires_grad_(False)
    scorer = drawings.Evidence()
    history["scorer"] = train(
        scorer,
        lambda i: drawings.stage2_objective(generator, scorer, batch(i), False),
        fit,
        select,
        epochs,
        0.0015,
        rng,
        weights,
    )
    with torch.no_grad():
        pose = torch.cat(
            [generator(image[i], anchor[i]) for i in torch.arange(len(rows)).split(12)]
        )
        p = torch.cat(
            [
                0.9 * scorer(image[i], pose[i]).softmax(1) + 0.02
                for i in torch.arange(len(rows)).split(12)
            ]
        )
        native = origin[:, None, None] + span[:, None, None, None] * pose
        alpha = drawings.alpha(native)
        glimpse = torch.cat(
            [
                refinement.image_glimpse(image[i], pose[i], span[i])
                for i in torch.arange(len(rows)).split(12)
            ]
        )
        features = torch.cat((glimpse, alpha[..., None] / 90, 5 * p[..., None]), -1)
    net = refinement.GeometryRefiner(
        features[fit].mean((0, 1)), features[fit].std((0, 1)).clamp_min(0.05)
    )
    refdata = dict(
        features=features,
        pose=native,
        target=refinement.centered(labels),
        line_angles=refinement.direction(labels),
        weight=weights,
    )
    history["refiner"] = train(
        net,
        lambda i: refinement.geometry_loss(net, refdata, i, "cpu"),
        fit,
        select,
        epochs,
        0.0012,
        rng,
        weights,
    )
    with torch.no_grad():
        refined = (native + net(features, native)).double()
    raw = dict(
        features=features,
        original_alpha=alpha,
        native_target=labels,
        line_angles=refdata["line_angles"],
        reader_alpha=true_alpha,
        weight=weights,
        pose=native,
        p_64=p.double().numpy(),
    )
    return anchors, raw, refined, history
