#!/usr/bin/env python3
"""Compare saved 90% angle intervals with fixed and re-estimated scaling.

This CPU/NumPy tool reads saved endpoints and individual-rater angles. It does
not load images, models, checkpoints, or landmark predictions. It writes only
aggregate CSV/JSON summaries, never image identifiers or per-image arrays.

JSON and NPZ inputs use the same fields (NPZ must contain no object arrays):
  methods: unique method names, shape [M]
  angles: ["alpha", "beta"]
  endpoints_deg: [M, N, 2, 2], with axes method/image/lower-upper/angle
  rater_angles_deg: [N, Rmax, 2]
  rater_valid: Boolean [N, Rmax]; padded invalid angles may be null/NaN
  calibration_indices: unique integer image indices
  assessment_indices: unique integer image indices
The two partitions must be nonempty, disjoint, and together cover all N images.
Optional schema_version=1 and nominal_level=0.9 document the fixed input schema.

Example:
  python paired_interval_score_bootstrap.py --input intervals.json \
      --output-dir new_results --replicates 2000 --seed 20261030
Optional repeated --contrast FIRST:SECOND selects paired comparisons by name.
Existing output files are never overwritten. The default contrast order for
the five study methods is full-diagonal, full-block, block-diagonal, and
heatmap-mixture; other method sets default to all pairs in input order.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sys
from typing import Mapping, Sequence

import numpy as np


LEVEL = 0.9
ANGLES = ("alpha", "beta")
STUDY_METHODS = (
    "token_full_Gaussian", "token_block_Gaussian", "token_diagonal_Gaussian",
    "token_native_mixture", "heatmap_native_Gaussian",
)
STUDY_CONTRASTS = ((0, 2), (0, 1), (1, 2), (4, 3))
OUTPUT_NAMES = ("summary.json", "paired_interval_scores.csv", "condition_summary.csv")


@dataclass(frozen=True)
class SavedIntervals:
    methods: tuple[str, ...]
    endpoints_deg: np.ndarray
    rater_angles_deg: np.ndarray
    rater_valid: np.ndarray
    calibration_indices: np.ndarray
    assessment_indices: np.ndarray


@dataclass(frozen=True)
class BootstrapResult:
    """Internal arrays aid verification; write_aggregates never exports them."""

    summary: dict
    paired_rows: list[dict]
    condition_rows: list[dict]
    fixed_boot: np.ndarray
    refit_boot: np.ndarray
    refit_scales: np.ndarray
    calibration_draws: np.ndarray
    assessment_draws: np.ndarray


def file_sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def _indices(value, name: str, n_images: int) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1 or arr.size == 0 or arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a nonempty one-dimensional integer array")
    if np.any(arr < 0) or np.any(arr >= n_images):
        raise ValueError(f"{name} contains an out-of-range image index")
    arr = np.array(arr, dtype=np.int64, copy=True)
    if np.unique(arr).size != arr.size:
        raise ValueError(f"{name} must not contain duplicate indices")
    return arr


def dataset_from_mapping(fields: Mapping) -> SavedIntervals:
    """Validate a public-schema mapping without changing its source arrays."""
    required = {
        "methods", "angles", "endpoints_deg", "rater_angles_deg", "rater_valid",
        "calibration_indices", "assessment_indices",
    }
    missing = required - set(fields)
    unknown = set(fields) - required - {"schema_version", "nominal_level"}
    if missing or unknown:
        raise ValueError(f"Invalid input fields: missing={sorted(missing)}, unknown={sorted(unknown)}")
    if "schema_version" in fields:
        version = np.asarray(fields["schema_version"])
        if version.ndim or version.dtype.kind not in "iu" or int(version) != 1:
            raise ValueError("schema_version must be the integer 1")
    if "nominal_level" in fields:
        level = np.asarray(fields["nominal_level"])
        if level.ndim or level.dtype.kind not in "fiu" or not math.isclose(
                float(level), LEVEL, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Only nominal_level 0.9 is supported")
    methods_array = np.asarray(fields["methods"])
    if methods_array.ndim != 1 or methods_array.dtype.kind not in "US":
        raise ValueError("methods must be a one-dimensional array of strings")
    methods = tuple(str(x) for x in methods_array)
    if len(methods) < 2 or len(set(methods)) != len(methods) or any(
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) for name in methods):
        raise ValueError("Provide at least two unique method names using letters, digits, and underscores")
    angle_array = np.asarray(fields["angles"])
    if angle_array.ndim != 1 or tuple(angle_array.tolist()) != ANGLES:
        raise ValueError('angles must be ["alpha", "beta"] in that order')
    try:
        endpoints = np.array(fields["endpoints_deg"], dtype=np.float64, copy=True)
        refs = np.array(fields["rater_angles_deg"], dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("Endpoint and rater angle arrays must be numeric and rectangular") from exc
    valid = np.asarray(fields["rater_valid"])
    if endpoints.ndim != 4 or endpoints.shape[0] != len(methods) or endpoints.shape[2:] != (2, 2):
        raise ValueError("endpoints_deg must have shape [M, N, 2, 2] (bounds before angles)")
    n_images = endpoints.shape[1]
    if n_images < 2 or not np.isfinite(endpoints).all():
        raise ValueError("Provide finite saved endpoints for at least two images")
    if np.any(endpoints[:, :, 1, :] <= endpoints[:, :, 0, :]):
        raise ValueError("Every saved upper endpoint must exceed its lower endpoint")
    if refs.ndim != 3 or refs.shape[0] != n_images or refs.shape[2] != 2 or refs.shape[1] < 1:
        raise ValueError("rater_angles_deg must have shape [N, Rmax, 2]")
    if valid.dtype.kind != "b" or valid.shape != refs.shape[:2]:
        raise ValueError("rater_valid must be Boolean with shape [N, Rmax]")
    valid = np.array(valid, dtype=bool, copy=True)
    if np.any(valid.sum(axis=1) == 0) or not np.isfinite(refs[valid]).all():
        raise ValueError("Each image needs at least one rater with two finite angles")
    # Padding never contributes to scores, including when represented by null/NaN.
    refs = np.where(valid[:, :, None], refs, 0.0)
    cal = _indices(fields["calibration_indices"], "calibration_indices", n_images)
    assessment = _indices(fields["assessment_indices"], "assessment_indices", n_images)
    if np.intersect1d(cal, assessment).size:
        raise ValueError("Calibration and assessment partitions must be disjoint")
    if not np.array_equal(np.sort(np.concatenate([cal, assessment])), np.arange(n_images)):
        raise ValueError("The two partitions must together cover every input image")
    for array in (endpoints, refs, valid, cal, assessment):
        array.setflags(write=False)
    return SavedIntervals(methods, endpoints, refs, valid, cal, assessment)


def load_input(path: Path | str) -> SavedIntervals:
    path = Path(path)
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as stream:
            fields = json.load(stream)
        if not isinstance(fields, dict):
            raise ValueError("JSON input must be an object containing the documented fields")
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            fields = {key: archive[key] for key in archive.files}
    else:
        raise ValueError("Input must be a .json or .npz file")
    return dataset_from_mapping(fields)


def integer_image_weights(counts: np.ndarray) -> tuple[np.ndarray, int]:
    """Rater weights LCM/R give each calibration image exactly the same mass."""
    counts = np.asarray(counts)
    if counts.ndim != 1 or not counts.size or counts.dtype.kind not in "iu" or np.any(counts < 1):
        raise ValueError("Rater counts must be positive integers")
    common = math.lcm(*(int(x) for x in counts))
    # Python integers avoid overflow for unusual collections of rater counts.
    dtype = np.int64 if common * len(counts) <= np.iinfo(np.int64).max else object
    return np.array([common // int(x) for x in counts], dtype=dtype), common


def _weighted_rank(weights: np.ndarray, level: float = LEVEL) -> int:
    fraction = Fraction(str(level))
    if not 0 < fraction < 1:
        raise ValueError("Quantile level must lie strictly between zero and one")
    total = sum(int(x) for x in weights)
    if total <= 0:
        raise ValueError("Quantile weights must have positive total mass")
    return (fraction.numerator * total + fraction.denominator - 1) // fraction.denominator


def weighted_left_quantile(values: np.ndarray, weights: np.ndarray, level: float = LEVEL) -> float:
    """Left empirical quantile: first cumulative integer weight reaching ceil(pW).

    This is an empirical calibration quantile, without a conformal finite-sample
    rank correction or interpolation between observed normalized deviations.
    """
    values, weights = np.asarray(values), np.asarray(weights)
    if values.ndim != 1 or values.shape != weights.shape or not values.size:
        raise ValueError("Quantile values and weights must be aligned nonempty vectors")
    if not np.isfinite(values).all() or any(int(x) != x or x < 0 for x in weights):
        raise ValueError("Quantile values must be finite and weights nonnegative integers")
    rank = _weighted_rank(weights, level)
    order = np.argsort(values, kind="stable")
    index = np.searchsorted(np.cumsum(weights[order]), rank, side="left")
    return float(values[order[index]])


def image_interval_scores(center, half, scale, refs, valid) -> np.ndarray:
    """Method x image x angle; average raters within each image in degrees."""
    lo = center - half * scale[:, None, :]
    hi = center + half * scale[:, None, :]
    score = (hi - lo)[:, :, None, :] + 20 * (
        np.maximum(lo[:, :, None, :] - refs[None, :, :, :], 0)
        + np.maximum(refs[None, :, :, :] - hi[:, :, None, :], 0)
    )
    return np.where(valid[None, :, :, None], score, 0).sum(2) / valid.sum(1)[None, :, None]


def shared_resampling_indices(n_calibration: int, n_assessment: int, replicates: int, seed: int):
    """Preserve the study RNG order: all calibration draws, then all assessment."""
    rng = np.random.default_rng(seed)
    cal = rng.integers(0, n_calibration, (replicates, n_calibration))
    assessment = rng.integers(0, n_assessment, (replicates, n_assessment))
    return cal, assessment


def resolve_contrasts(methods: Sequence[str], contrasts=None) -> list[tuple[int, int]]:
    if contrasts is None:
        if set(methods) == set(STUDY_METHODS):
            contrasts = [(STUDY_METHODS[a], STUDY_METHODS[b]) for a, b in STUDY_CONTRASTS]
        else:
            contrasts = list(itertools.combinations(methods, 2))
    pairs = []
    for pair in contrasts:
        if len(pair) != 2 or pair[0] not in methods or pair[1] not in methods or pair[0] == pair[1]:
            raise ValueError("Each contrast needs two distinct method names present in the input")
        indices = (methods.index(pair[0]), methods.index(pair[1]))
        if indices in pairs:
            raise ValueError("Duplicate contrasts are not allowed")
        pairs.append(indices)
    if not pairs:
        raise ValueError("Provide at least one paired contrast")
    return pairs


def bootstrap_analysis(data: SavedIntervals, replicates: int = 2000, seed: int = 20261030,
                       contrasts=None) -> BootstrapResult:
    """Refit each method/angle scale in each independent image bootstrap draw."""
    if isinstance(replicates, bool) or not isinstance(replicates, (int, np.integer)) or replicates < 2:
        raise ValueError("replicates must be an integer of at least 2")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    pairs = resolve_contrasts(data.methods, contrasts)
    endpoints, refs, valid = data.endpoints_deg, data.rater_angles_deg, data.rater_valid
    cal, assessment = data.calibration_indices, data.assessment_indices
    center, half = endpoints.mean(2), (endpoints[:, :, 1] - endpoints[:, :, 0]) / 2
    m_count = len(data.methods)
    cal_valid = valid[cal]
    base_weight, common = integer_image_weights(cal_valid.sum(1))
    weights = np.broadcast_to(base_weight[:, None], cal_valid.shape)
    scores = np.abs(refs[None, cal] - center[:, cal, None]) / half[:, cal, None]
    if not np.isfinite(scores[:, cal_valid, :]).all():
        raise ValueError("Normalized calibration deviations overflow; check endpoint widths")
    fixed_scales = np.array([
        [weighted_left_quantile(scores[m, :, :, a][cal_valid], weights[cal_valid])
         for a in range(2)] for m in range(m_count)
    ])
    fixed_scores = image_interval_scores(center[:, assessment], half[:, assessment], fixed_scales,
                                         refs[assessment], valid[assessment])
    fixed_means = fixed_scores.mean(1)
    cal_draws, assessment_draws = shared_resampling_indices(len(cal), len(assessment), replicates, seed)
    fixed_boot = fixed_scores[:, assessment_draws, :].mean(2).transpose(1, 0, 2)
    row = np.broadcast_to(np.arange(len(cal))[:, None], cal_valid.shape)[cal_valid]
    flat_weight = weights[cal_valid]
    ordered = {}
    for m in range(m_count):
        for a in range(2):
            values = scores[m, :, :, a][cal_valid]
            order = np.argsort(values, kind="stable")
            ordered[m, a] = (values[order], row[order], flat_weight[order])
    refit_scales = np.zeros((replicates, m_count, 2))
    refit_boot = np.zeros_like(refit_scales)
    for b in range(replicates):
        multiplicity = np.bincount(cal_draws[b], minlength=len(cal))
        for m in range(m_count):
            for a in range(2):
                values, image_rows, rater_weights = ordered[m, a]
                repeated_weights = rater_weights * multiplicity[image_rows]
                rank = _weighted_rank(repeated_weights)
                index = np.searchsorted(np.cumsum(repeated_weights), rank, side="left")
                refit_scales[b, m, a] = values[index]
        per_image = image_interval_scores(center[:, assessment], half[:, assessment], refit_scales[b],
                                          refs[assessment], valid[assessment])
        refit_boot[b] = per_image[:, assessment_draws[b], :].mean(1)
    if not all(np.isfinite(x).all() for x in (fixed_means, fixed_boot, refit_scales, refit_boot)):
        raise ValueError("Nonfinite interval scores; check input magnitudes and widths")
    paired_rows, condition_rows = [], []
    for first, second in pairs:
        for a, angle in enumerate(ANGLES):
            fixed_delta = fixed_boot[:, first, a] - fixed_boot[:, second, a]
            refit_delta = refit_boot[:, first, a] - refit_boot[:, second, a]
            ci0, ci1 = np.quantile(fixed_delta, [.025, .975]), np.quantile(refit_delta, [.025, .975])
            paired_rows.append(dict(
                first=data.methods[first], second=data.methods[second], angle=angle,
                point_difference_deg=float(fixed_means[first, a] - fixed_means[second, a]),
                fixed_ci95_low=float(ci0[0]), fixed_ci95_high=float(ci0[1]),
                refit_ci95_low=float(ci1[0]), refit_ci95_high=float(ci1[1]),
                refit_bootstrap_mean_difference_deg=float(refit_delta.mean()),
                fixed_ci_includes_zero=bool(ci0[0] <= 0 <= ci0[1]),
                refit_ci_includes_zero=bool(ci1[0] <= 0 <= ci1[1]),
                bootstrap_replicates=int(replicates),
            ))
    for m, method in enumerate(data.methods):
        for a, angle in enumerate(ANGLES):
            ci0 = np.quantile(fixed_boot[:, m, a], [.025, .975])
            ci1 = np.quantile(refit_boot[:, m, a], [.025, .975])
            sci = np.quantile(refit_scales[:, m, a], [.025, .975])
            condition_rows.append(dict(
                method=method, angle=angle, scale=float(fixed_scales[m, a]),
                bootstrap_scale_ci95_low=float(sci[0]), bootstrap_scale_ci95_high=float(sci[1]),
                point_interval_score_deg=float(fixed_means[m, a]),
                fixed_ci95_low=float(ci0[0]), fixed_ci95_high=float(ci0[1]),
                refit_ci95_low=float(ci1[0]), refit_ci95_high=float(ci1[1]),
            ))
    summary = dict(
        status="complete", schema_version=1, unit="degrees", nominal_coverage=LEVEL,
        bootstrap_replicates=int(replicates), seed=int(seed), numpy_version=np.__version__,
        calibration_images=len(cal), assessment_images=len(assessment),
        methods=list(data.methods), angles=list(ANGLES),
        lower_score_is_better=True, no_training_or_neural_inference=True,
        calibration_integer_weight_lcm=common,
        bootstrap="Independently resample calibration and assessment images with replacement; "
                  "reuse each draw across every method and both angles. Generate all calibration "
                  "index draws before generating assessment draws.",
        calibration="Each sampled image has equal total weight; its raters have weight LCM/R. "
                    "Use the left empirical 90th quantile with rank ceil(0.9 * total weight); "
                    "no finite-sample conformal rank correction.",
        interval="Keep each method's saved midpoint; multiply its half-width by its own angle-specific scale.",
        score="Central 90% interval score: width + 20*((lower-y)_+ + (y-upper)_+); "
              "average raters within images, then images equally.",
        confidence_interval="Paired percentile 95% intervals, exploratory and unadjusted for multiplicity. "
                            "Both CI variants use the original fitted-coefficient point difference; "
                            "only the refit variant re-estimates coefficients inside each replicate.",
        limitations=[
            "Conditional on the supplied saved endpoints and observed partition; no new independent cohort.",
            "Image resampling does not account for patient clustering or model-training variability.",
            "Raters, stochastic endpoint generation, and fitted model weights are not resampled.",
            "Percentile bootstrap intervals do not provide distribution-free clinical coverage guarantees.",
        ],
        paired_contrasts=paired_rows, condition_metrics=condition_rows,
    )
    return BootstrapResult(summary, paired_rows, condition_rows, fixed_boot, refit_boot,
                           refit_scales, cal_draws, assessment_draws)


def write_aggregates(result: BootstrapResult, output_dir: Path | str,
                     input_path: Path | str | None = None, input_digest: str | None = None) -> None:
    """Write only three aggregate files, refusing existing targets and input aliases."""
    output_dir = Path(output_dir).resolve()
    targets = [output_dir / name for name in OUTPUT_NAMES]
    input_path = Path(input_path).resolve() if input_path is not None else None
    if any(target.exists() or target.is_symlink() for target in targets):
        raise FileExistsError("Output targets already exist; choose a new output directory")
    if input_path is not None and any(target.resolve() == input_path for target in targets):
        raise ValueError("Output must not overwrite the input")
    if input_path is not None and input_digest != file_sha256(input_path):
        raise ValueError("Input changed during analysis; no output was written")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(result.summary)
    if input_digest is not None:
        summary["input_sha256"] = input_digest
    with targets[0].open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    for target, rows in zip(targets[1:], (result.paired_rows, result.condition_rows)):
        with target.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="Saved endpoint/rater JSON or NPZ")
    parser.add_argument("--output-dir", required=True, type=Path, help="Aggregate output directory; no overwrite")
    parser.add_argument("--replicates", default=2000, type=int)
    parser.add_argument("--seed", default=20261030, type=int)
    parser.add_argument("--contrast", action="append", metavar="FIRST:SECOND")
    args = parser.parse_args(argv)
    try:
        contrasts = None
        if args.contrast is not None:
            contrasts = [entry.split(":") for entry in args.contrast]
        digest = file_sha256(args.input)
        result = bootstrap_analysis(load_input(args.input), args.replicates, args.seed, contrasts)
        write_aggregates(result, args.output_dir, args.input, digest)
    except (ValueError, TypeError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"Completed {args.replicates} bootstrap replicates; wrote aggregate CSV/JSON only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
