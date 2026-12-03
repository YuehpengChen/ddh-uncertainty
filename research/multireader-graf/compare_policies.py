"""Apply study interval policies to two patient-disjoint sets of per-image forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np

import calibration
from interval_policies import ARMS, calibrate, make_all
from run_pipeline import evaluate


def get_packet(path):
    with np.load(path, allow_pickle=False) as f:
        packet = {k: f[k] for k in ("patient", "center", "shape", "y")}
        packet["scales"] = {k: f[k] for k in ARMS}
    n = len(packet["center"])
    if (
        packet["patient"].shape != (n,)
        or packet["y"].shape != (n, 5)
        or packet["shape"].shape != (2,)
    ):
        raise ValueError("Invalid patient, y or standardized shape dimensions.")
    if not all(
        np.isfinite(t).all() for t in (packet["center"], packet["shape"], packet["y"])
    ):
        raise ValueError("Nonfinite center, shape or observations.")
    if not packet["shape"][0] < 0 < packet["shape"][1]:
        raise ValueError("The standardized shape must straddle zero.")
    if any(
        s.shape != (n,) or not np.isfinite(s).all() or np.any(s <= 0)
        for s in packet["scales"].values()
    ):
        raise ValueError("Each method needs one finite positive scale per image.")
    return packet


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    cal = get_packet(args.calibration)
    picks = json.loads(args.offsets.read_text())
    if set(picks) != set(ARMS) or any(
        not np.isfinite([v["lower"], v["upper"]]).all() for v in picks.values()
    ):
        raise ValueError(
            "Supply original lower and upper offsets for all four methods."
        )
    plan = calibrate(cal, picks)
    late = get_packet(args.late)
    if np.intersect1d(cal["patient"], late["patient"]).size:
        raise ValueError("Calibration and evaluation patients overlap.")
    np.testing.assert_array_equal(cal["shape"], late["shape"])
    predictions = make_all({k: v for k, v in late.items() if k != "y"}, plan)
    estimates = {
        "/".join(arm): evaluate(np.column_stack(bound), late["y"], late["patient"])
        for arm, bound in predictions.items()
    }
    args.output.write_text(
        json.dumps(
            dict(calibration=plan, evaluation=estimates), indent=2, allow_nan=False
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calibration", "late", "offsets", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
