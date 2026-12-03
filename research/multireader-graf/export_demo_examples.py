"""Export three late-split examples from the pinned public synthetic Graf pipeline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

REVISION = "fa18ba48756d2c7d62def4ccd6b4aba0cdb247e2"
PINNED_URL = f"https://github.com/YuehpengChen/ddh-uncertainty/tree/{REVISION}/research/multireader-graf"


def alpha(points):
    baseline = points[..., 1, :] - points[..., 0, :]
    roof = points[..., 2, :] - points[..., 3, :]
    det = baseline[..., 0] * roof[..., 1] - baseline[..., 1] * roof[..., 0]
    return np.degrees(np.arctan2(np.abs(det), (baseline * roof).sum(axis=-1)))


def close_view(p1, p2, width, height):
    """Common 140 by 110 px display window centered on that scan's combined drawings."""
    xy = np.concatenate([p1, p2]).reshape((-1, 2))
    midpoint = (xy.min(axis=0) + xy.max(axis=0)) / 2
    side = np.array([140, 110])
    origin = np.clip(np.rint(midpoint - side / 2).astype(int), 0, np.array([width, height]) - side)
    assert np.all(xy >= origin + 3) and np.all(xy <= origin + side - 3)
    return [*origin.tolist(), *side.tolist()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("simulated", type=Path)
    ap.add_argument("forecasts", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    assets = args.output / "cases"
    assets.mkdir(parents=True, exist_ok=True)
    with np.load(args.simulated, allow_pickle=False) as sim, np.load(args.forecasts, allow_pickle=False) as forecast:
        rows = forecast["row_index"]
        assert np.array_equal(np.flatnonzero(sim["role"] == "late"), rows)
        assert len(rows) >= 3
        refs = sim["points"][rows].astype(np.float64)
        reader_angles = alpha(refs)
        reader_sd = reader_angles.std(axis=1, ddof=0)
        reader_mean = reader_angles.mean(axis=1)
        poses = forecast["pose"]
        weights = forecast["probability"]
        angles = forecast["alpha"]
        np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-9)
        assert (weights >= 0).all()
        np.testing.assert_allclose(alpha(poses), angles, rtol=0, atol=1e-8)
        weights_mean = (weights * angles).sum(axis=1)
        weights_sd = np.sqrt((weights * (angles - weights_mean[:, None])**2).sum(axis=1))
        np.testing.assert_allclose(np.maximum(.5, weights_sd), forecast["base_sigma"], atol=1e-9)
        median = min(set(range(len(rows))) - {int(reader_sd.argmin()), int(reader_sd.argmax())}, key=lambda j: (abs(reader_mean[j] - 60.), rows[j]))
        choices = [
            ("low", "Lower reader disagreement", "Smallest five-reader standard deviation among held-out synthetic cases.", int(reader_sd.argmin())),
            ("threshold", "Near 60°", "Five-reader mean nearest 60° among the remaining held-out synthetic cases.", median),
            ("high", "Higher reader disagreement", "Largest five-reader standard deviation among held-out synthetic cases.", int(reader_sd.argmax())),
        ]
        cases = []
        for name, label, selection, j in choices:
            idx = int(rows[j])
            frame = sim["frames"][idx]
            height, width = frame.shape
            image_rel = f"cases/{name}.png"
            png = args.output / image_rel
            Image.fromarray(frame).save(png)
            assert np.array_equal(np.asarray(Image.open(png)), frame)
            bounds = forecast["bounds"][j]
            assert 0 <= bounds[0] < bounds[1] <= 180
            cases.append(dict(
                id=name, label=label, selection=selection, rowIndex=idx,
                image=image_rel, width=width, height=height,
                viewBox=close_view(poses[j], refs[j], width, height),
                readerMean=float(reader_mean[j]), readerSD=float(reader_sd[j]),
                predictedMean=float(weights_mean[j]), predictedSD=float(weights_sd[j]),
                center=float(forecast["center"][j]), interval=bounds.tolist(),
                readers=[dict(id=code, points=pt.tolist(), alpha=float(a))
                         for code, pt, a in zip("ABCDE", refs[j], reader_angles[j])],
                drawings=[dict(id=k + 1, points=pt.tolist(), alpha=float(a), weight=float(w))
                          for k, (pt, a, w) in enumerate(zip(poses[j], angles[j], weights[j]))],
            ))
        source=dict(
            type="Precomputed predictions on simulated grayscale line images",
            revision=REVISION, url=PINNED_URL, generatedBy="synthetic.py",
            pipeline="run_pipeline.py with six study_locator.py localizers; portable synthetic example",
            syntheticSeed=271, modelSeed=17, portableNeuralEpochs=3,
            splitCounts={key:int(np.count_nonzero(sim["role"] == key)) for key in ("fit","select","cal","late")},
            inputsSha256=sha(args.simulated), predictionsSha256=sha(args.forecasts),
            pointOrder=["P1","P2","P3","P4","P5"], coordinateFrame="Original pixel x,y with downward-positive y; viewBox is a display crop only.",
        )
        manifest = json.dumps(dict(source=source, cases=cases), indent=2, allow_nan=False, ensure_ascii=False)
        (args.output / "examples.js").write_text("window.grafExamples = " + manifest + ";\n", encoding="utf-8")
        for c in cases:
            print(c['id'],c['rowIndex'],c['viewBox'],c['readerMean'],c['readerSD'],c['predictedSD'],c['interval'])

if __name__ == "__main__":
    main()
