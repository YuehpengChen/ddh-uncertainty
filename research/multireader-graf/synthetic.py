"""Create computer-generated lines and five simulated readers. No patient inputs."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


def generate(path, patients=48, seed=271, images_per_patient=1):
    if patients < 32 or images_per_patient < 1:
        raise ValueError(
            "Use at least 32 simulated patients and one image per patient."
        )
    rng = np.random.default_rng(seed)
    grid_y, grid_x = np.ogrid[:563, :617]
    frames, annotations, roles, patient_ids = [], [], [], []
    boundaries = np.asarray([0.50, 0.65, 0.80]) * patients
    for patient in range(patients):
        split = ("fit", "select", "cal", "late")[
            np.searchsorted(boundaries, patient, side="right")
        ]
        angle = rng.uniform(48.0, 69.0)
        for _ in range(images_per_patient):
            origin = np.array([308.0, 281.0]) + rng.normal(0.0, 8.0, 2)
            base = rng.uniform(-0.16, 0.16)
            roof = base - np.deg2rad(angle + rng.normal(0.0, 1.0))
            p4 = origin + [4.0, 12.0]
            vec = lambda theta: np.array([np.cos(theta), np.sin(theta)])
            p = np.stack(
                (
                    origin - 32 * vec(base),
                    origin + 32 * vec(base),
                    p4 + 51 * vec(roof),
                    p4,
                    p4 + [23.0, -45.0],
                )
            )
            signal = np.zeros((563, 617))
            for i, j in ((0, 1), (3, 2), (3, 4)):
                x, y = p[i]
                dx, dy = p[j] - p[i]
                t = np.clip(
                    ((grid_x - x) * dx + (grid_y - y) * dy) / (dx * dx + dy * dy), 0, 1
                )
                signal += 65 * np.exp(
                    -((grid_x - x - t * dx) ** 2 + (grid_y - y - t * dy) ** 2) / 11
                )
            noise = gaussian_filter(rng.normal(0.0, 21.0, signal.shape), 0.45)
            frames.append(np.uint8(np.clip(32.0 + signal + noise, 0.0, 255.0)))
            panel = p + rng.normal(0.0, rng.uniform(1.0, 3.0), (5, 5, 2))
            panel[:, 2] += np.linspace(-4.0, 4.0, 5)[:, None] * vec(roof + np.pi / 2)
            annotations.append(panel)
            roles.append(split)
            patient_ids.append(patient)
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(
        path,
        frames=np.stack(frames),
        points=np.float32(annotations),
        role=np.array(roles),
        patient=np.array(patient_ids),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--patients", type=int, default=48)
    parser.add_argument("--images-per-patient", type=int, default=1)
    args = parser.parse_args()
    generate(args.output, args.patients, images_per_patient=args.images_per_patient)
