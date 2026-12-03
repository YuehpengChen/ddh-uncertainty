"""Exercise the original two-seed schedules and fold-excluded interfaces on simulated arrays."""

import argparse
from pathlib import Path

import numpy as np
import torch

import center
import drawings
import refinement
from study_stages import run


def test(out):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    rng = np.random.default_rng(19)
    n = 24
    role = np.array(["fit"] * 12 + ["select"] * 4 + ["cal"] * 4 + ["late"] * 4)
    patient = np.arange(n)
    fold = np.r_[np.arange(12) % 3, [-1] * 12]
    fields = dict(role=role, patient=patient, fold=fold)
    base = np.array(
        [[-0.48, -0.19], [0.35, -0.19], [0.13, -0.71], [-0.12, -0.17], [0.5, -0.49]]
    )
    anchor = np.float32(base + rng.normal(0.0, 0.03, (n, 5, 2)))
    target = np.float32(anchor[:, None] + rng.normal(0.0, 0.035, (n, 5, 5, 2)))
    crop = rng.integers(0, 256, (n, 1, 160, 160), dtype=np.uint8)
    origin = np.tile([310.0, 279.0], (n, 1))
    span = np.full(n, 70.0, dtype="f")
    common = dict(
        **fields, crop=crop, origin=origin, span=span, anchor=anchor, points=target
    )
    run("drawings", common, out / "drawings.npz", True)
    with np.load(out / "drawings.npz", allow_pickle=False) as f:
        native = torch.from_numpy(f["native"]).float()
        p = torch.from_numpy(f["probability"]).float()
        np.testing.assert_allclose(p.sum(1).numpy(), 1.0, atol=2e-6)
    xy = (native - torch.from_numpy(origin).float()[:, None, None]) / torch.from_numpy(
        span
    )[:, None, None, None]
    im = torch.from_numpy(crop).float() / 255.0
    im = (im - im.mean((2, 3), keepdim=True)) / im.std(
        (2, 3), unbiased=False, keepdim=True
    ).clamp_min(0.05)
    with torch.no_grad():
        feat = refinement.image_glimpse(im, xy, torch.from_numpy(span))
        feat = torch.cat(
            (feat, drawings.alpha(native)[..., None] / 90.0, 5.0 * p[..., None]), -1
        )
    real = origin[:, None, None] + span[:, None, None, None] * target
    run(
        "refiner",
        dict(**fields, native=native.numpy(), features=feat.numpy(), points=real),
        out / "refiner.npz",
        True,
    )
    actual = center.alpha(center.directions(real))
    cand = np.repeat(
        center.alpha(center.directions(anchor))[:, None], 64, axis=1
    ) + rng.normal(0.0, 4.0, (n, 64))
    target_code = np.abs(cand[:, None] - actual[:, :, None]).argmin(2)
    run(
        "center",
        dict(
            **fields,
            features=rng.normal(0.0, 1.0, (n, 64, 82)),
            candidate_alpha=cand,
            target_code=target_code,
            alpha=actual
        ),
        out / "center.npz",
        True,
    )
    with np.load(out / "center.npz", allow_pickle=False) as f:
        mu = f["center"]
    with np.load(out / "refiner.npz", allow_pickle=False) as f:
        angles = drawings.alpha(torch.from_numpy(f["refined"])).numpy()
    prob = p.numpy()
    sd = np.sqrt(
        np.maximum(
            0.25, (prob * (angles - (prob * angles).sum(1, keepdims=True)) ** 2).sum(1)
        )
    )
    x = np.column_stack((np.log(sd), mu, rng.normal(0.0, 1.0, (n, 5))))
    run(
        "width",
        dict(
            **fields,
            alpha=actual,
            sigma=sd,
            center=mu,
            shape=np.array([-1.65, 1.65]),
            x=x
        ),
        out / "width.npz",
        False,
    )
    with np.load(out / "width.npz", allow_pickle=False) as f:
        assert f["sigma"].shape == (n,) and np.isfinite(f["sigma"]).all()
    print(
        "Original two-seed drawing, refiner and center schedules; three patient-excluded forecasts and width stage passed."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(1)
    test(parser.parse_args().output)
