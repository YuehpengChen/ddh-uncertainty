"""Synthetic tests for saved-interval calibration/assessment bootstrapping.

No clinical inputs or model inference are required. Run from research/code:
  python -m unittest discover -s tests -p test_paired_interval_score_bootstrap.py -v
"""

import copy
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import paired_interval_score_bootstrap as tool


def fixture_mapping():
    return json.loads((CODE / "fixtures/synthetic_saved_intervals.json").read_text())


def literal_scale(data, method, angle, sampled_calibration):
    """Independently expand equal-image integer weights into literal rater rows."""
    counts = data.rater_valid[data.calibration_indices].sum(1)
    common = math.lcm(*(int(c) for c in counts))
    values = []
    for local_i in sampled_calibration:
        image_i = data.calibration_indices[local_i]
        lo, hi = data.endpoints_deg[method, image_i, :, angle]
        center, half = (lo + hi) / 2, (hi - lo) / 2
        for ref in data.rater_angles_deg[image_i, data.rater_valid[image_i], angle]:
            values.extend([abs(ref - center) / half] * (common // int(counts[local_i])))
    values.sort()
    return values[math.ceil(0.9 * len(values)) - 1]


def literal_image_score(data, method, angle, image_i, scale):
    lo, hi = data.endpoints_deg[method, image_i, :, angle]
    center, half = (lo + hi) / 2, (hi - lo) / 2
    lo, hi = center - scale * half, center + scale * half
    values = [hi - lo + 20 * (max(lo - y, 0) + max(y - hi, 0))
              for y in data.rater_angles_deg[image_i, data.rater_valid[image_i], angle]]
    return sum(values) / len(values)


class EmpiricalQuantileTests(unittest.TestCase):
    def test_left_quantile_keeps_exact_rank_boundary(self):
        self.assertEqual(tool.weighted_left_quantile(np.array([0., 10.]), np.array([9, 1])), 0.)
        self.assertEqual(tool.weighted_left_quantile(np.array([0., 10.]), np.array([1, 1])), 10.)

    def test_lcm_generalizes_two_and_five_rater_weights(self):
        weights, common = tool.integer_image_weights(np.array([2, 3, 5]))
        self.assertEqual(common, 30)
        np.testing.assert_array_equal(weights, [15, 10, 6])
        np.testing.assert_array_equal(weights * np.array([2, 3, 5]), [30, 30, 30])
        weights, common = tool.integer_image_weights(np.array([2, 5]))
        self.assertEqual(common, 10)
        np.testing.assert_array_equal(weights, [5, 2])

    def test_equal_image_weight_differs_from_pooling_rater_rows(self):
        # One high-deviation rater versus ten low-deviation raters: each IMAGE
        # still has half the mass. Pooled rater rows give the wrong 90th quantile.
        values = np.array([10.] + [0.] * 10)
        image_weight, _ = tool.integer_image_weights(np.array([1, 10]))
        weights = np.array([image_weight[0]] + [image_weight[1]] * 10)
        self.assertEqual(tool.weighted_left_quantile(values, weights), 10.)
        self.assertEqual(tool.weighted_left_quantile(values, np.ones(11, dtype=int)), 0.)

    def test_arbitrary_precision_weights_do_not_overflow(self):
        counts = np.array([43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97])
        weights, common = tool.integer_image_weights(counts)
        self.assertGreater(common, np.iinfo(np.int64).max)
        self.assertEqual(weights.dtype, object)
        values = np.arange(len(weights), dtype=float)
        rank = (9 * sum(weights) + 9) // 10
        cumulative, expected = 0, None
        for value, weight in zip(values, weights):
            cumulative += weight
            if cumulative >= rank:
                expected = value
                break
        self.assertEqual(tool.weighted_left_quantile(values, weights), expected)


class BootstrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = tool.dataset_from_mapping(fixture_mapping())

    def test_rng_draws_all_calibration_before_all_assessment(self):
        cal, assessment = tool.shared_resampling_indices(4, 3, 17, 20261030)
        rng = np.random.default_rng(20261030)
        np.testing.assert_array_equal(cal, rng.integers(0, 4, (17, 4)))
        np.testing.assert_array_equal(assessment, rng.integers(0, 3, (17, 3)))

    def test_literal_repeated_rater_rows_match_every_bootstrap_value(self):
        result = tool.bootstrap_analysis(self.data, replicates=13, seed=123)
        original_cal = np.arange(len(self.data.calibration_indices))
        for method in range(len(self.data.methods)):
            for angle in range(2):
                fixed_scale = literal_scale(self.data, method, angle, original_cal)
                condition = result.condition_rows[method * 2 + angle]
                self.assertEqual(condition["scale"], fixed_scale)
                expected_point = np.mean([
                    literal_image_score(self.data, method, angle, i, fixed_scale)
                    for i in self.data.assessment_indices
                ])
                self.assertAlmostEqual(condition["point_interval_score_deg"], expected_point, places=12)
                for b in range(13):
                    refit_scale = literal_scale(self.data, method, angle, result.calibration_draws[b])
                    self.assertEqual(result.refit_scales[b, method, angle], refit_scale)
                    sampled_images = self.data.assessment_indices[result.assessment_draws[b]]
                    expected_refit = np.mean([
                        literal_image_score(self.data, method, angle, i, refit_scale)
                        for i in sampled_images
                    ])
                    expected_fixed = np.mean([
                        literal_image_score(self.data, method, angle, i, fixed_scale)
                        for i in sampled_images
                    ])
                    self.assertAlmostEqual(result.refit_boot[b, method, angle], expected_refit, places=11)
                    self.assertAlmostEqual(result.fixed_boot[b, method, angle], expected_fixed, places=11)

    def test_refit_responds_to_calibration_resampling(self):
        result = tool.bootstrap_analysis(self.data, replicates=80, seed=7)
        self.assertTrue(np.any(np.ptp(result.refit_scales, axis=0) > 0))
        self.assertFalse(np.allclose(result.fixed_boot, result.refit_boot))
        changed = fixture_mapping()
        for image in changed["calibration_indices"]:
            for r, valid in enumerate(changed["rater_valid"][image]):
                if valid:
                    changed["rater_angles_deg"][image][r] = [100., 120.]
        other = tool.bootstrap_analysis(tool.dataset_from_mapping(changed), replicates=80, seed=7)
        self.assertNotEqual(result.condition_rows[0]["scale"], other.condition_rows[0]["scale"])

    def test_identical_methods_and_shared_pairing_have_zero_contrasts(self):
        mapping = fixture_mapping()
        mapping["methods"] = ["first", "second"]
        mapping["endpoints_deg"] = [mapping["endpoints_deg"][0], copy.deepcopy(mapping["endpoints_deg"][0])]
        result = tool.bootstrap_analysis(tool.dataset_from_mapping(mapping), replicates=80, seed=8)
        np.testing.assert_array_equal(result.fixed_boot[:, 0], result.fixed_boot[:, 1])
        np.testing.assert_array_equal(result.refit_boot[:, 0], result.refit_boot[:, 1])
        for row in result.paired_rows:
            for field in ["point_difference_deg", "fixed_ci95_low", "fixed_ci95_high",
                          "refit_ci95_low", "refit_ci95_high"]:
                self.assertEqual(row[field], 0.)

    def test_deterministic_and_seed_sensitive(self):
        a = tool.bootstrap_analysis(self.data, replicates=30, seed=42)
        b = tool.bootstrap_analysis(self.data, replicates=30, seed=42)
        c = tool.bootstrap_analysis(self.data, replicates=30, seed=43)
        self.assertEqual(a.summary, b.summary)
        np.testing.assert_array_equal(a.fixed_boot, b.fixed_boot)
        np.testing.assert_array_equal(a.refit_boot, b.refit_boot)
        self.assertFalse(np.array_equal(a.calibration_draws, c.calibration_draws))
        self.assertFalse(np.array_equal(a.assessment_draws, c.assessment_draws))

    def test_point_estimates_do_not_change_with_bootstrap_choices(self):
        a = tool.bootstrap_analysis(self.data, replicates=20, seed=1)
        b = tool.bootstrap_analysis(self.data, replicates=37, seed=2)
        self.assertEqual([r["point_difference_deg"] for r in a.paired_rows],
                         [r["point_difference_deg"] for r in b.paired_rows])

    def test_method_reordering_preserves_named_contrasts(self):
        mapping = fixture_mapping()
        order = [4, 2, 0, 3, 1]
        mapping["methods"] = [mapping["methods"][i] for i in order]
        mapping["endpoints_deg"] = [mapping["endpoints_deg"][i] for i in order]
        a = tool.bootstrap_analysis(self.data, replicates=15, seed=10)
        b = tool.bootstrap_analysis(tool.dataset_from_mapping(mapping), replicates=15, seed=10)
        self.assertEqual(a.paired_rows, b.paired_rows)

    def test_score_averages_raters_then_equal_weight_images(self):
        center = np.zeros((1, 2, 2))
        half = np.ones((1, 2, 2))
        refs = np.array([[[3., 3.], [0., 0.], [0., 0.]],
                         [[0., 0.], [0., 0.], [0., 0.]]])
        valid = np.array([[True, False, False], [True, True, True]])
        scores = tool.image_interval_scores(center, half, np.ones((1, 2)), refs, valid)
        np.testing.assert_array_equal(scores[0, :, 0], [42., 2.])
        self.assertEqual(scores.mean(1)[0, 0], 22.)

    def test_invalid_parameters_and_contrasts(self):
        for kwargs in [dict(replicates=0), dict(replicates=True), dict(seed=-1), dict(seed=True),
                       dict(contrasts=[]), dict(contrasts=[("missing", self.data.methods[0])]),
                       dict(contrasts=[(self.data.methods[0], self.data.methods[0])]),
                       dict(contrasts=[(self.data.methods[0], self.data.methods[1])] * 2)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                tool.bootstrap_analysis(self.data, **kwargs)


class InputValidationTests(unittest.TestCase):
    def test_malformed_inputs_are_rejected(self):
        mutations = [
            lambda d: d.update(calibration_indices=[]),
            lambda d: d.update(calibration_indices=[0, 0, 1, 2, 3]),
            lambda d: d.update(assessment_indices=[3, 4, 5, 6, 7]),
            lambda d: d.update(assessment_indices=[4, 5, 6]),
            lambda d: d.update(assessment_indices=[4, 5, 6, 8]),
            lambda d: d.update(calibration_indices=[0., 1., 2., 3.]),
            lambda d: d.update(angles=["beta", "alpha"]),
            lambda d: d.update(nominal_level=.95),
            lambda d: d.update(schema_version=2),
            lambda d: d.update(methods=["same"] * 5),
            lambda d: d.update(rater_valid=np.asarray(d["rater_valid"], dtype=int)),
            lambda d: d["rater_valid"].__setitem__(0, [False] * 5),
            lambda d: d["rater_angles_deg"][0][0].__setitem__(0, float("nan")),
            lambda d: d["endpoints_deg"][0][0].__setitem__(1, d["endpoints_deg"][0][0][0]),
            lambda d: d["endpoints_deg"][0][0][0].__setitem__(0, float("inf")),
            lambda d: d.update(unrecognized_field="not accepted"),
        ]
        for i, mutate in enumerate(mutations):
            value = fixture_mapping()
            mutate(value)
            with self.subTest(mutation=i), self.assertRaises(ValueError):
                tool.dataset_from_mapping(value)

    def test_invalid_padding_is_ignored_without_mutating_inputs(self):
        mapping = fixture_mapping()
        original = copy.deepcopy(mapping)
        data = tool.dataset_from_mapping(mapping)
        self.assertEqual(mapping, original)
        self.assertTrue(np.isfinite(data.rater_angles_deg).all())
        self.assertFalse(data.endpoints_deg.flags.writeable)
        self.assertFalse(data.rater_angles_deg.flags.writeable)


class FileAndCLITests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="saved_interval_bootstrap_test_"))

    def tearDown(self):
        # Respect macOS workspace deletion rules for scratch files. Elsewhere,
        # remove only this freshly-created test directory, never input fixtures.
        if sys.platform == "darwin" and Path("/usr/bin/trash").exists():
            subprocess.run(["/usr/bin/trash", str(self.temp)], check=True, capture_output=True)
        else:
            shutil.rmtree(self.temp)

    def test_json_npz_parity_and_aggregate_only_outputs(self):
        original = fixture_mapping()
        json_path = self.temp / "saved.json"
        json_path.write_text(json.dumps(original))
        fields = {key: np.asarray(value) for key, value in original.items()}
        fields["rater_angles_deg"] = np.asarray(original["rater_angles_deg"], dtype=float)
        # Optional scalar nominal_level and absent schema_version are supported.
        fields.pop("schema_version")
        fields["nominal_level"] = np.array(.9)
        npz_path = self.temp / "saved.npz"
        np.savez_compressed(npz_path, **fields)
        a = tool.bootstrap_analysis(tool.load_input(json_path), replicates=20)
        b = tool.bootstrap_analysis(tool.load_input(npz_path), replicates=20)
        self.assertEqual(a.summary, b.summary)
        digest = tool.file_sha256(json_path)
        out = self.temp / "out"
        tool.write_aggregates(a, out, json_path, digest)
        self.assertEqual(set(p.name for p in out.iterdir()), set(tool.OUTPUT_NAMES))
        self.assertEqual(tool.file_sha256(json_path), digest)
        saved = json.loads((out / "summary.json").read_text())
        self.assertEqual(len(saved["paired_contrasts"]), 8)
        self.assertEqual(len(saved["condition_metrics"]), 10)
        for key in ["endpoints_deg", "rater_angles_deg", "rater_valid", "calibration_indices",
                    "assessment_indices", "calibration_draws", "assessment_draws", "image_ids"]:
            self.assertNotIn(key, saved)
        with (out / "paired_interval_scores.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 8)
        old_summary = (out / "summary.json").read_bytes()
        with self.assertRaises(FileExistsError):
            tool.write_aggregates(a, out, json_path, digest)
        self.assertEqual((out / "summary.json").read_bytes(), old_summary)

    def test_cli_runs_and_refuses_to_overwrite_input_or_outputs(self):
        source = self.temp / "summary.json"
        source.write_text(json.dumps(fixture_mapping()))
        digest = tool.file_sha256(source)
        command = [sys.executable, str(CODE / "paired_interval_score_bootstrap.py"),
                   "--input", str(source), "--output-dir", str(self.temp / "out"),
                   "--replicates", "20", "--seed", "12"]
        success = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(success.returncode, 0, success.stderr)
        rejected = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(rejected.returncode, 0)
        collision = command.copy()
        collision[collision.index("--output-dir") + 1] = str(self.temp)
        rejected = subprocess.run(collision, capture_output=True, text=True)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertEqual(tool.file_sha256(source), digest)

    def test_input_changed_before_write_is_detected(self):
        path = self.temp / "saved.json"
        path.write_text(json.dumps(fixture_mapping()))
        digest = tool.file_sha256(path)
        result = tool.bootstrap_analysis(tool.load_input(path), replicates=5)
        path.write_text(path.read_text() + "\n")
        out = self.temp / "out"
        with self.assertRaises(ValueError):
            tool.write_aggregates(result, out, path, digest)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
