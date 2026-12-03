"""Run original two-seed training loops or fit widths using external out-of-fold stage arrays."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import books
import center
import drawings
import refinement
import scale
import study_center
import study_drawings
import study_refinement


def ids_and_splits(packet):
    group, role = packet["patient"], packet["role"]
    if (
        group.ndim != 1
        or group.shape != role.shape
        or set(role) != {"fit", "select", "cal", "late"}
    ):
        raise ValueError(
            "Provide consistent patient and role vectors covering all four roles."
        )
    if any(len(np.unique(role[group == g])) != 1 for g in np.unique(group)):
        raise ValueError("Patient overlap between partitions.")
    fit, select = (np.flatnonzero(role == key) for key in ("fit", "select"))
    return group, fit, select


def labeled(packet, keys, rows):
    return {
        key: torch.as_tensor(packet[key][rows], dtype=torch.float32) for key in keys
    }


def drawing_model(packet, fit, sel, predict):
    group = packet["patient"]

    def prepare(rows):
        x = labeled(packet, ("anchor", "points", "span"), rows)
        return dict(
            image_cpu=torch.from_numpy(packet["crop"][rows]),
            anchors_cpu=x["anchor"],
            points_cpu=x["points"],
            alpha_cpu=drawings.alpha(x["points"]),
            span_cpu=x["span"],
            ids=rows,
            weight_cpu=torch.from_numpy(books.patient_weights(group[rows])).float(),
        )

    f, s = prepare(fit), prepare(sel)
    wt = f["weight_cpu"]
    template = (
        (f["points_cpu"] - f["anchors_cpu"][:, None]) * wt[:, None, None, None]
    ).sum(0) / wt.sum()
    forecast = dict(
        image_cpu=torch.from_numpy(packet["crop"][predict]),
        anchors_cpu=torch.from_numpy(packet["anchor"][predict]).float(),
    )
    bag, probs, records = [], [], []
    for seed in (17, 43):
        best, _ = study_drawings.train_stage1(template, f, s, seed, "cpu")
        weights, trace, grads = study_drawings.train_stage2(
            "fixed", seed, template, best[2], f, s, "cpu"
        )
        gen, scorer = drawings.Generator(template), drawings.Evidence()
        gen.load_state_dict(weights[2]["stage1"])
        scorer.load_state_dict(weights[2]["stage2"])
        gs, ps = [], []
        with torch.no_grad():
            for index in np.array_split(
                np.arange(len(predict)), max(1, int(np.ceil(len(predict) / 32)))
            ):
                im, anchor = study_drawings.batch(forecast, index, "cpu", False)
                poses = gen(im, anchor)
                gs.append(poses.double().numpy())
                ps.append((0.9 * scorer(im, poses).softmax(1) + 0.02).double().numpy())
        bag.append(np.concatenate(gs))
        probs.append(np.concatenate(ps))
        records.append(
            dict(seed=seed, generator_epoch=best[1], scorer_epoch=weights[1])
        )
    coords = np.mean(bag, axis=0)
    prob = np.mean(probs, axis=0)
    return (
        dict(
            native=packet["origin"][predict, None, None]
            + packet["span"][predict, None, None, None] * coords,
            probability=prob / prob.sum(1, keepdims=True),
        ),
        records,
    )


def geometry_model(packet, fit, sel, predict):
    def prepare(rows):
        x = labeled(packet, ("features", "native", "points"), rows)
        return dict(
            features=x["features"],
            pose=x["native"],
            native_target=x["points"],
            target=refinement.centered(x["points"]),
            line_angles=refinement.direction(x["points"]),
            ids=rows,
            weight=torch.from_numpy(
                books.patient_weights(packet["patient"][rows])
            ).float(),
        )

    f, s = prepare(fit), prepare(sel)
    flat = f["features"].flatten(0, 1)
    center0, width = flat.mean(0), flat.std(0).clamp_min(0.03)
    px = labeled(packet, ("features", "native"), predict)
    changes, records = [], []
    for seed in (17, 43):
        net, _, record = study_refinement.train_geometry(
            seed, f, s, center0, width, "cpu"
        )
        with torch.no_grad():
            deltas = [
                net(ff, pp).double().numpy()
                for ff, pp in zip(px["features"].split(64), px["native"].split(64))
            ]
        changes.append(np.concatenate(deltas))
        records.append(dict(seed=seed, epoch=record["epoch"]))
    return dict(refined=packet["native"][predict] + np.mean(changes, axis=0)), records


def center_model(packet, fit, sel, predict):
    # For this stage labels are read only from fitting patients; the original schedule is fixed.
    rows = np.r_[fit, predict]
    flag = np.arange(len(rows)) < len(fit)
    observed = np.zeros((len(rows), 5))
    targets = np.zeros((len(rows), 5), dtype=np.int64)
    observed[flag] = packet["alpha"][fit]
    targets[flag] = packet["target_code"][fit]
    feats = packet["features"][rows].astype(np.float32, copy=True)
    feats[..., 12:] = 0.0
    angles = packet["candidate_alpha"][rows]
    probabilities = []
    for seed in (17, 43):
        p, _ = study_center.fit_model(
            feats, targets, angles, observed, packet["patient"][rows], flag, seed
        )
        probabilities.append(p[~flag])
    p = np.mean(probabilities, axis=0)
    return dict(center=(p * angles[~flag]).sum(1), probability=p), [
        dict(seed=s, epochs=32) for s in (17, 43)
    ]


def width_model(packet, fit, sel, predict):
    # Inputs to this fitter must be external out-of-fold forecasts on fit rows.
    def data(rows, labels):
        sigma = packet["sigma"][rows]
        if np.any(sigma <= 0) or not np.isfinite(sigma).all():
            raise ValueError("Nonfinite or nonpositive method-specific scale.")
        x = packet["x"][rows]
        np.testing.assert_allclose(x[:, 0], np.log(sigma), atol=1e-6)
        np.testing.assert_allclose(x[:, 1], packet["center"][rows], atol=1e-6)
        d = dict(x=x, sigma=sigma)
        if labels:
            residual = packet["alpha"][rows] - packet["center"][rows, None]
            q = packet["shape"]
            radius = np.where(residual < 0, residual / q[0], residual / q[1])
            d.update(
                y=np.log(np.maximum(0.5, radius) / sigma[:, None]),
                weight=books.patient_weights(packet["patient"][rows]),
            )
        return d

    config = scale.fit_width(data(fit, True), data(sel, True))
    return dict(sigma=scale.adjusted_sigma(data(predict, False), config)), [config]


def run(mode, packet, out, crossfit):
    if out.exists() or out.suffix != ".npz":
        raise ValueError("Supply a new .npz output filename.")
    group, fit, sel = ids_and_splits(packet)
    method = {
        "drawings": drawing_model,
        "refiner": geometry_model,
        "center": center_model,
        "width": width_model,
    }[mode]
    if mode == "width" or crossfit:
        fold = packet["fold"]
        if (
            fold.shape != group.shape
            or set(fold[fit]) != {0, 1, 2}
            or any(len(set(fold[(group == g)])) != 1 for g in np.unique(group[fit]))
        ):
            raise ValueError(
                "Supply each fitting patient's original held-out fold 0, 1 or 2."
            )
    if mode == "width" and crossfit:
        raise ValueError(
            "Width directly consumes externally computed out-of-fold base scales."
        )
    outputs, trace = {}, []
    plans = [
        (
            "full",
            fit,
            (
                np.arange(len(group))
                if not crossfit
                else np.flatnonzero(packet["role"] != "fit")
            ),
        )
    ]
    if crossfit:
        plans.extend(
            (f"fold{f}", fit[fold[fit] != f], fit[fold[fit] == f]) for f in range(3)
        )
    for name, training, predict in plans:
        values, summary = method(packet, training, sel, predict)
        trace.append(
            dict(
                phase=name,
                training_patients=len(np.unique(group[training])),
                selected=summary,
            )
        )
        for key, v in values.items():
            if key not in outputs:
                outputs[key] = np.full(
                    (len(group), *v.shape[1:]), np.nan, dtype=np.float64
                )
            outputs[key][predict] = v
    if not all(np.isfinite(v).all() for v in outputs.values()):
        raise RuntimeError("Missing or nonfinite stage forecasts.")
    np.savez_compressed(
        out,
        **outputs,
        role=packet["role"],
        patient=group,
        history=json.dumps(trace),
        **({"fold": packet["fold"]} if "fold" in packet else {}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("drawings", "refiner", "center", "width"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--crossfit",
        action="store_true",
        help="Exclude each fitting patient's fold when producing their forecasts",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.input, allow_pickle=False) as f:
        run(args.mode, {k: f[k] for k in f.files}, args.output, args.crossfit)
