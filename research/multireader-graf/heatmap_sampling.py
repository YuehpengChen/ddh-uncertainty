"""Independent Graf alpha sampling on the base and fold-specific patch heatmaps."""

import numpy as np


def sample(p, xy, samples, seed):
    """p: [4,K], xy: [K,2] native-pixel coordinates shared across the four maps."""
    if p.ndim != 2 or p.shape[0] != 4 or xy.shape != (p.shape[1], 2) or samples < 2:
        raise ValueError(
            "Expected four maps on one coordinate table and at least two draws."
        )
    if (
        not np.isfinite(p).all()
        or np.any(p < 0)
        or np.any(p.sum(1) <= 0)
        or not np.isfinite(xy).all()
    ):
        raise ValueError("Invalid probability mass or coordinates.")
    probability = p / p.sum(1, keepdims=True)
    # Diagnose impossible lines even when different grid entries coincide in native space.
    for j, k in ((0, 1), (3, 2)):
        left = xy[probability[j] > 0]
        right = xy[probability[k] > 0]
        if np.all(left == left[0]) and np.all(right == left[0]):
            raise ValueError("Two endpoints always coincide.")
    cdf = np.cumsum(probability, axis=1)
    cdf[:, -1] = 1.0
    rng = np.random.default_rng(seed)
    angles = []
    valid_total, rejected = 0, 0
    for _ in range(1000):
        u = rng.random((4, samples - valid_total))
        sampled = np.stack(
            [xy[np.searchsorted(cdf[j], u[j], side="right")] for j in range(4)]
        )
        a, b = sampled[1] - sampled[0], sampled[2] - sampled[3]
        ok = np.any(a != 0, axis=1) & np.any(b != 0, axis=1)
        e = np.degrees(
            np.arctan2(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), (a * b).sum(1))
        )
        angles.append(e[ok])
        valid_total += int(ok.sum())
        rejected += int((~ok).sum())
        if valid_total == samples:
            x = np.concatenate(angles)
            return (
                np.array([x.std(), x.mean(), *np.quantile(x, [0.05, 0.95])]),
                rejected,
            )
    raise RuntimeError("Too many draws produced coincident endpoints.")


def base_map(maps, seed, draws=16384):
    maps = np.asarray(maps, dtype=np.float64)
    if maps.ndim != 3 or maps.shape[1:] != (40, 44) or maps.shape[0] < 4:
        raise ValueError("Expected at least four 40 x 44 base maps.")
    yy, xx = np.indices((40, 44))
    xy = np.stack((xx.ravel() * 617.0 / 44, yy.ravel() * 563.0 / 40), axis=1)
    return sample(maps[:4].reshape(4, -1), xy, draws, seed)


def native_patch(maps, origins, spans, seed, draws=16384):
    maps = np.asarray(maps, dtype=np.float64)
    if maps.ndim != 4 or maps.shape[1] < 4 or maps.shape[2:] != (64, 64):
        raise ValueError(
            "Expected one or more folds and at least four 64 x 64 patch maps."
        )
    if np.shape(origins) != (len(maps), 2) or np.shape(spans) != (len(maps), 2):
        raise ValueError(
            "Each fold needs native (x,y) origin and positive (width,height) span."
        )
    if not np.isfinite(spans).all() or np.any(np.asarray(spans) <= 0):
        raise ValueError("Patch spans must be finite and positive.")
    yy, xx = np.indices((64, 64))
    unit = np.stack((xx.ravel(), yy.ravel()), axis=1) / 63.0
    xyz = np.asarray(origins)[:, None, :] + unit[None] * np.asarray(spans)[:, None, :]
    masses = maps[:, :4].reshape(len(maps), 4, -1)
    if np.any(masses.sum(-1) <= 0):
        raise ValueError("Empty patch map.")
    masses = masses / masses.sum(-1, keepdims=True)
    return sample(
        masses.transpose((1, 0, 2)).reshape(4, -1), xyz.reshape(-1, 2), draws, seed
    )


if __name__ == "__main__":
    # All mass is on a 90-degree line pair. A second native grid repeats the first.
    base = np.zeros((5, 40, 44))
    for j, (y, x) in enumerate(((12, 10), (12, 20), (4, 16), (18, 16))):
        base[j, y, x] = 1.0
    np.testing.assert_allclose(base_map(base, 9)[0], [0, 90, 90, 90], atol=1e-12)
    patch = np.zeros((2, 5, 64, 64))
    patch[:, :, :40, :44] = base
    np.testing.assert_allclose(
        native_patch(patch, np.zeros((2, 2)), np.ones((2, 2)) * 63, 9)[0],
        [0, 90, 90, 90],
        atol=1e-12,
    )
    print("Independent base and native-patch line sampling passed.")
