"""Train and evaluate a portable, single-initialization image-to-interval pipeline."""

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import torch

import books
import calibration
import center
import drawings
import rotation
import scale
import shape
from train_images import stages, subset, tensor, train


def validate(frames, points, groups, role):
    n = len(frames)
    if frames.dtype != np.uint8 or frames.shape != (n, 563, 617):
        raise ValueError("frames must be uint8 [N,563,617].")
    if not np.issubdtype(points.dtype, np.number) or points.shape != (n, 5, 5, 2):
        raise ValueError("points must have shape [N,5 readers,5 points,2 coordinates].")
    if (
        role.shape != (n,)
        or groups.shape != (n,)
        or set(role) != {"fit", "select", "cal", "late"}
    ):
        raise ValueError(
            "Expected four nonempty patient-disjoint groups: fit, select, cal, late."
        )
    for group in np.unique(groups):
        if len(np.unique(role[groups == group])) != 1:
            raise ValueError("A patient ID occurs in more than one partition.")
    if np.sum(role == "fit") < 8:
        raise ValueError(
            "Eight geometry codes require at least eight distinct fitting geometries."
        )


def fit_center(frames, anchor, observed, patients, split, epochs, seed):
    fit, select = split["fit"], split["select"]
    labels = observed(fit)
    w = books.patient_weights(patients[fit])
    fit_anchor = torch.from_numpy(anchor[fit]).double()
    basis = books.frame(fit_anchor)
    residual = books.to_local(
        torch.from_numpy(labels.mean(1)).double() - fit_anchor, basis
    )
    clusters = books.cluster(residual.flatten(1), 8, w, seed)
    g = clusters.cluster_centers_.reshape(8, 5, 2)
    refs = center.directions(center.pose(anchor, g))
    angles = center.directions(labels)
    chosen_g = books.costs(refs[fit], angles).mean(axis=1).argmin(-1)
    _, m = books.learn(refs[fit, chosen_g], angles, w, 8, seed)
    dirs = center.rotated(refs, m).reshape(len(frames), 64, 2)
    x = tensor(center.descriptors(frames, anchor, dirs))
    x[..., 12:] = 0
    x = ((x - x[fit].mean((0, 1))) / x[fit].std((0, 1)).clamp_min(0.03)).clamp(-15, 15)
    ang = tensor(center.alpha(dirs))
    winners = torch.zeros((len(frames), 5), dtype=torch.long)
    reader = torch.zeros_like(winners, dtype=torch.float32)
    for ix in (fit, select):
        actual = center.directions(observed(ix))
        winners[ix] = torch.from_numpy(books.winner(dirs[ix], actual))
        reader[ix] = tensor(center.alpha(actual))
    wg = tensor(books.patient_weights(patients))
    model = center.PairScore(82, 64)

    def objective(ix):
        logits = model(x[ix]).log_softmax(1)
        nll = -logits.gather(1, winners[ix]).mean(1)
        return drawings.rowavg(
            nll + center.crps(logits.exp(), ang[ix], reader[ix]) / 10, wg[ix]
        )

    epoch = train(
        model, objective, fit, select, epochs, 0.002, np.random.default_rng(seed), wg
    )
    with torch.no_grad():
        return (model(x).softmax(1) * ang).sum(1).numpy().astype(float), epoch


def fit_rotations(raw, refined, spl):
    packet = rotation.target_bundle(raw, refined, torch.as_tensor(raw["p_64"]))
    fit, sel = (subset(packet, spl[k]) for k in ("fit", "select"))
    w = fit["weight"] / fit["weight"].sum()
    mean = (w[:, None] * fit["context"]).sum(0)
    std = (w[:, None] * (fit["context"] - mean).square()).sum(0).sqrt().clamp_min(0.025)
    mat, _ = rotation.fit_model(fit, rotation.design(fit, mean, std))
    baseline = rotation.select_scores(raw["pose"][spl["select"]].double(), sel)
    choices = []
    for strength in scale.STRENGTHS:
        _, turn = rotation.angle_change(
            sel, mat, rotation.design(sel, mean, std), strength
        )
        measures = rotation.select_scores(
            rotation.rotate(sel["pose"], turn) if strength else sel["pose"], sel
        )
        if (
            measures["direction_mae"] < baseline["direction_mae"]
            and measures["named_mre"] < baseline["named_mre"]
        ):
            choices.append((measures["sd_mae"], strength))
    chosen = min(choices, default=(None, 0.0))[1]
    _, turn = rotation.angle_change(
        packet, mat, rotation.design(packet, mean, std), chosen
    )
    result = rotation.rotate(refined, turn) if chosen else refined
    return result, chosen


def endpoints(mu, sigma, reader, split, patients, epochs):
    # The demonstration refits one shared (image-invariant) standardized shape.
    # The private study comparator inherited a frozen shape from a prior experiment.
    theta = torch.nn.Parameter(torch.tensor([[-1.6, -1.6, 0.0]], dtype=torch.float64))
    opt = torch.optim.Adam([theta], lr=0.003)
    best, best_value = theta.detach().clone(), np.inf
    for _ in range(epochs):
        for role in ("fit", "select"):
            ix = split[role]
            obs = torch.as_tensor(reader(ix)).double()
            w = torch.from_numpy(books.patient_weights(patients[ix]))
            ends = shape.bounds(
                theta.expand(len(ix), -1),
                torch.from_numpy(mu[ix]),
                torch.from_numpy(sigma[ix]),
                0.12,
                role == "fit",
            )[0]
            lo, hi = ends.unbind(1)
            below = (lo[:, None] - obs).clamp_min(0)
            above = (obs - hi[:, None]).clamp_min(0)
            loss = (
                w
                * (
                    hi
                    - lo
                    + 20 * (below + above).mean(1)
                    + 15 * (below * (obs < 57.0)).mean(1)
                )
            ).sum()
            if role == "fit":
                opt.zero_grad()
                loss.backward()
                opt.step()
            elif float(loss.detach()) < best_value:
                best_value, best = float(loss.detach()), theta.detach().clone()
    atoms, probability = shape.normalized_law(best, 0.12)
    return shape.quantiles(atoms, probability, 0.12).numpy()[0]


def evaluate(bounds, y, patient):
    lo, hi = bounds.T
    inside = (y >= lo[:, None]) & (y <= hi[:, None])
    low = y < 60.0
    w = calibration.mask_weights(patient, np.ones_like(low))
    width = float(np.sum((hi - lo) * w.sum(1)))
    distance = np.maximum(lo[:, None] - y, 0.0) + np.maximum(y - hi[:, None], 0.0)
    return dict(
        patient_weighted_width_deg=width,
        patient_weighted_interval_score_deg=width + 20 * float(np.sum(w * distance)),
        patient_weighted_coverage=float(np.sum(w * inside)),
        patient_weighted_upper_miss=float(np.sum(w * (y > hi[:, None]))),
        patient_weighted_lower_miss=float(np.sum(w * (y < lo[:, None]))),
        patient_weighted_low_coverage=(
            float(np.sum(calibration.mask_weights(patient, low) * inside))
            if low.any()
            else None
        ),
        low_readings=int(low.sum()),
        covered_low_readings=int((low & inside).sum()),
    )


def main(args):
    if args.output.exists() or (args.forecasts and args.forecasts.exists()):
        raise FileExistsError(args.output)
    if args.epochs < 1 or not 0 < args.low_target <= 1 or not 0 <= args.upper_cap < 1:
        raise ValueError("Invalid epochs or calibration constraints.")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    with np.load(args.data, allow_pickle=False) as data:
        frames, points, groups, role = (
            data[k] for k in ("frames", "points", "patient", "role")
        )
    validate(frames, points, groups, role)
    spl = {key: np.where(role == key)[0] for key in ("fit", "select", "cal", "late")}
    allowed = {"fit", "select"}

    def observed(rows):
        if not set(role[rows]).issubset(allowed):
            raise RuntimeError("A partition was accessed before its phase.")
        x = np.asarray(points[rows], dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite reader coordinates.")
        center.directions(x)
        return x

    def reader(rows):
        return center.alpha(center.directions(observed(rows)))

    print("Fitting image stages", flush=True)
    if (
        args.locator_dir
        and (args.locator_dir / "input.sha256").read_text().strip()
        != hashlib.sha256(args.data.read_bytes()).hexdigest()
    ):
        raise ValueError("Pretrained localizers belong to a different input data file.")
    anchors, raw, refined, history = stages(
        frames, observed, groups, spl, args.epochs, args.seed, args.locator_dir
    )
    print("Fitting paired rotations and shared center", flush=True)
    poses, strength = fit_rotations(raw, refined, spl)
    mu, history["center"] = fit_center(
        frames, anchors, observed, groups, spl, args.epochs, args.seed
    )
    p = raw["p_64"]
    p = p / p.sum(1, keepdims=True)
    a = drawings.alpha(poses).numpy()
    spread = np.sqrt(
        np.maximum(0.25, (p * (a - (p * a).sum(1, keepdims=True)) ** 2).sum(1))
    )
    z = endpoints(mu, spread, reader, spl, groups, args.epochs)
    initial = rotation.target_bundle(
        {"features": raw["features"], "original_alpha": raw["original_alpha"]},
        raw["pose"].double(),
        torch.as_tensor(p),
    )
    local = initial["context"].numpy()
    x = np.column_stack(
        (
            np.log(spread),
            mu,
            local[:, :2],
            (p * (raw["original_alpha"].numpy() < 60)).sum(1),
            local[:, 2:4],
        )
    )

    def scale_data(ix):
        resid = reader(ix) - mu[ix, None]
        req = np.where(resid < 0, resid / z[0], resid / z[1])
        return dict(
            x=x[ix],
            sigma=spread[ix],
            y=np.log(np.maximum(0.5, req) / spread[ix, None]),
            weight=books.patient_weights(groups[ix]),
        )

    width_model = scale.fit_width(scale_data(spl["fit"]), scale_data(spl["select"]))
    sd = scale.adjusted_sigma(dict(x=x, sigma=spread), width_model)
    base = mu[:, None] + sd[:, None] * z
    allowed.add("cal")
    ci = spl["cal"]
    y = reader(ci)
    if not (y < 60.0).any():
        raise ValueError("Calibration requires at least one reading below 60 degrees.")
    low_w = calibration.mask_weights(groups[ci], y < 60)
    all_w = calibration.mask_weights(groups[ci], np.ones_like(y, dtype=bool))
    edge = calibration.offsets_to_bounds(
        base[ci], sd[ci], -calibration.LIMIT, calibration.LIMIT
    )
    best_possible = evaluate(edge, y, groups[ci])
    feasible = (
        best_possible["patient_weighted_low_coverage"] >= args.low_target - 1e-12
        and best_possible["patient_weighted_upper_miss"] <= args.upper_cap + 1e-12
    )
    if feasible:
        pick = calibration.best_shift(
            base[ci], y, sd[ci], low_w, all_w, args.low_target, args.upper_cap
        )["pick"]
        offsets = (pick["lower"], pick["upper"])
    else:
        offsets = None
    # Seal bounds before requesting held-out readings.
    ix = spl["late"]
    bounds = (
        calibration.offsets_to_bounds(base[ix], sd[ix], *offsets) if feasible else None
    )
    if args.forecasts:
        if not feasible:
            raise RuntimeError(
                "No intervals can be exported because calibration was infeasible."
            )
        np.savez_compressed(
            args.forecasts,
            row_index=ix,
            pose=poses[ix].numpy(),
            probability=p[ix],
            alpha=a[ix],
            center=mu[ix],
            base_sigma=spread[ix],
            adjusted_sigma=sd[ix],
            bounds=bounds,
        )
    allowed.add("late")
    actual = reader(ix)
    result = dict(
        portable_single_run=True,
        patient_counts={k: len(np.unique(groups[v])) for k, v in spl.items()},
        selected_epochs=history,
        rotation_strength=strength,
        width_strength=width_model["chosen"]["strength"],
        calibration_feasible=bool(feasible),
        calibration_low_target=args.low_target,
        calibration_upper_cap=args.upper_cap,
        calibration_offsets=offsets,
        calibration_widest_allowed=best_possible,
        evaluation=evaluate(bounds, actual, groups[ix]) if feasible else None,
        raw_dispersion_mae_deg=float(
            np.average(
                np.abs(spread[ix] - actual.std(1)),
                weights=books.patient_weights(groups[ix]),
            )
        ),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "output", type=Path, help="New JSON file receiving aggregate results"
    )
    parser.add_argument(
        "--epochs", type=int, default=3, help="Maximum epochs per portable neural stage"
    )
    parser.add_argument(
        "--locator-dir",
        type=Path,
        help="Use six study_locator checkpoints and fit out-of-fold anchors",
    )
    parser.add_argument(
        "--forecasts",
        type=Path,
        help="Optional new NPZ for late predictions, five drawings and weights",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--low-target", type=float, default=0.9058243499419969)
    parser.add_argument("--upper-cap", type=float, default=0.057028112449799204)
    main(parser.parse_args())
