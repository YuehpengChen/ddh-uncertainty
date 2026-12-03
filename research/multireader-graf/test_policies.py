"""Check matching, guarded and subgroup metrics on fabricated numeric forecasts."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np

from compare_policies import get_packet, main
from interval_policies import ARMS, calibrate, make_all


def simulate(path, first, seed):
    rng = np.random.default_rng(seed)
    patients = np.repeat(np.arange(first, first + 25), 2)
    center = rng.uniform(48.0, 69.0, len(patients))
    scale = rng.uniform(3.0, 5.0, len(patients))
    y = np.clip(
        center[:, None] + scale[:, None] * rng.normal(size=(len(center), 5)), 0, 180
    )
    methods = {k: scale * (1.0 + i * 0.03) for i, k in enumerate(ARMS)}
    np.savez(path, patient=patients, shape=[-1.68, 1.68], center=center, y=y, **methods)


def test_policy_invariants():
    # This test keeps all generated files in a new temporary directory.
    folder = Path(tempfile.mkdtemp(prefix="graf-policy-test-"))
    c, h = folder / "cal.npz", folder / "late.npz"
    simulate(c, 100, 80)
    simulate(h, 200, 92)
    orig = {k: dict(lower=0.0, upper=0.0) for k in ARMS}
    op = folder / "offsets.json"
    op.write_text(json.dumps(orig))
    report = folder / "results.json"
    main(SimpleNamespace(calibration=c, late=h, offsets=op, output=report))
    result = json.loads(report.read_text())
    p = get_packet(h)
    predictions = make_all(
        {k: v for k, v in p.items() if k != "y"}, result["calibration"]
    )
    ref = predictions["original", "heatmap"]
    guard = predictions["guarded", "heatmap_lower_drawing_upper"]
    np.testing.assert_array_equal(guard[0], ref[0])
    lo_read = p["y"] < 60
    covered_ref = (p["y"] >= ref[0][:, None]) & (p["y"] <= ref[1][:, None])
    covered_guard = (p["y"] >= guard[0][:, None]) & (p["y"] <= guard[1][:, None])
    assert np.all(covered_guard[lo_read & covered_ref])
    assert np.any(ref[1] < 60.0) and np.any(ref[1] >= 60.0)
    assert result["calibration"]["conformal"]["order_statistic"] == 24
    assert len(result["evaluation"]) == 10
    score = result["calibration"]["heatmap_reference"]
    for arm in result["calibration"]["matched"].values():
        assert arm["low_coverage"] >= score["low_coverage"] - 1e-12
        assert arm["upper_miss"] <= score["upper_miss"] + 1e-12
        assert arm["low_lower_miss"] <= score["low_lower_miss"] + 1e-12


if __name__ == "__main__":
    test_policy_invariants()
    print(
        "Patient splits, matched targets, guarded low readings and conformal rank passed."
    )
