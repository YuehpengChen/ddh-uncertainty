# Source attribution

The functions and classes listed below are extracted from the study authors’ local research implementation. No code from a different clinical dataset was substituted. The hashes identify the complete archived source files before extraction. Core numerical functions retain their archived calculations. The portable drivers, simulations, general input checks and equivalent module names are new. Its module imports, fixed constants and synthetic test harness expose them independently of cohort, checkpoint, filesystem and training-job code.

- `code/models.py` — _conv, PointPredictor. Source SHA-256 `1c36d32afa9d4f700991f3a0fa59779cf4608be9fd8095994e803cb77a0f97dd`.
- `current_panel_transport/geometry_stage1.py` — coord, distance, batch_arrays, block, Geo. Source SHA-256 `936acc07a75ceb001deb0e9880f8a2ff0a9ff3372d34a9d582807e1bc82d7796`.
- `ddh_joint_pose_generation_20261127/prepare.py` — crops. Source SHA-256 `7951b34c596e350985904739e5a4e249e4a39234bbb5769c4e87492e90e97e41`.
- `ddh_joint_pose_generation_20261127/train_joint.py` — lines, alpha, Generator, Evidence, rowavg, variance_loss, position_loss, warm_loss, stage2_objective. Source SHA-256 `21823c5e4da1a05a6797ac489b29699ef23d1555a2760d6021b2f936a18b069b`.
- `ddh_directed_pair_refinement_graf60_20261127/train_refinement.py` — centered. Source SHA-256 `170962f103820d57dd1d9c04f7113068a076483039bc4f10b6384e0bda4e1779`.
- `ddh_directed_pair_refinement_20261127/refine.py` — image_glimpse. Source SHA-256 `2fd3ea0ac3f1c195cbae1a838ff2b673b73a00e2851d7c579522ac69c5658f8f`.
- `ddh_pose_geometry_link_20261127/train_pose_link.py` — direction, direction_difference, GeometryRefiner, geometry_loss. Source SHA-256 `77c0b0575d7071d88ff88b3a121e46d2bc76aee5fddb60bc9a9c9009ee978987`.
- `ddh_joint_rotation_energy_20261127/train_rotation_energy.py` — weighted_center, axes, line_angles, axial, local_context, target_bundle, design, angle_change, rotate, energy, huber_values, objective, select_scores, fit_model. Source SHA-256 `9657a8f9c2ac0081ad940748155d1441d3806820a456c96043d3cfbdd4504edb`.
- `ddh_pose_geometry_link_20261127/direct_line_offset.py` — features, fit, predict. Source SHA-256 `095d7cd2cc1fcb49529fa4568269d36e97354f2ac6c36767fff92e4a0aab83a4`.
- `direction_measurement_codebooks/direction_book.py` — wrap, directions, alpha, handedness, pose, rotated, candidates. Source SHA-256 `18fef38f1bd2a9c4c93d461f8699b41e6797c1e3b052b293491c99a1e769202c`.
- `direction_measurement_codebooks/stage3_direction.py` — anatomy, bilinear, unit_vectors, descriptors, PairScore, crps. Source SHA-256 `97d118f13186af4a9af1cfee7dcaa21a58799ae88f66a997fd02fabb5ef0d3f6`.
- `ddh_adopted_adaptive_full_20261127/weighted_tail.py` — normalized_law, cdf, quantiles, bounds. Source SHA-256 `4b194276a357864006a16bf2915b5ac325e51f1b72252677cab191c8362601cb`.

Two module references were rewired to the corresponding extracted implementations: the image-glimpse helper uses `drawings`, and the geometric-refinement head imports its mean-centering function locally. The standalone numerical comparison uses the study’s mathematical functions; it does not depend on a particular scanner or individual annotation.

- `dual_measurement_codebooks/oracle.py` — lines, perpendicular, unit, opening, vectors, frame, to_local, cluster. Source SHA-256 `5965ea794f5ea373aa1e1f0bb237929c400d6733dbdf4b8b2d5756a0840996a9`.

- `direction_measurement_codebooks/direction_book.py` — chart, costs, winner, patient_weights, initialize, learn. Source SHA-256 `18fef38f1bd2a9c4c93d461f8699b41e6797c1e3b052b293491c99a1e769202c`.

- `ddh_rotation_width_allocation_20261127/train_width.py` — gains, robust_loss, true_pinball, fit_model, tune_intercept. Source SHA-256 `bc060d9071a8059e2275858d1a6a5baf0955d139b817310b6e2055b08dd59111`.

- `ddh_side_three_width_20261127.qCW1K7/compare.py` — fit_width, adjusted_sigma. Source SHA-256 `2deab9a994d19f322a630ba1f5409acc807800da5d8743de9ca8a1f09edf6400`.

- `ddh_equal_target_interval_20261127/compare_intervals.py` — offsets_to_bounds, mask_weights, best_shift. Source SHA-256 `deb112dd2bc563a3edc31bc98412f68a760f084817643b742bc277db1fc709eb`.

- `ddh_joint_pose_generation_20261127/train_joint.py` — batch, validation, train_stage1, train_stage2. Source SHA-256 `21823c5e4da1a05a6797ac489b29699ef23d1555a2760d6021b2f936a18b069b`.

- `ddh_pose_geometry_link_20261127/train_pose_link.py` — batches, geometry_validation, train_geometry. Source SHA-256 `77c0b0575d7071d88ff88b3a121e46d2bc76aee5fddb60bc9a9c9009ee978987`.

- `direction_measurement_codebooks/stage3_direction.py` — fit_model. Source SHA-256 `97d118f13186af4a9af1cfee7dcaa21a58799ae88f66a997fd02fabb5ef0d3f6`.

- `code/train_pilot.py` — cpu_state, angles_radians, wrap_radians, batches, point_validation. Source SHA-256 `3551f62cc892395a3ef334f23724e8538e1902d6602fd5acd903d2401096142c`.

- `paired_line_locator/train_paired_locator.py` — safe_digest, density_targets, edge_vectors, edge_values, edge_loss, fit. Source SHA-256 `19669d877e0ca1d76d7121aba33207f2231efe6f7d9c49deb7128d36bc08f856`.

- `jbhi_clinical_revision_20261203/run.py` — mask_weights, bounds, summarize_cal, match_cal, guarded, calibrate, make_all. Source SHA-256 `02fde2d8c67226a559a8f2be6343936f2a4a4f473f9c028c660e4d788aa47bce`.

The public heatmap samplers implement the standard base and native patch variants from the clinical analysis. They accept input arrays directly, detect unsupported degenerate inputs and do not load any study checkpoint. The policy function that fits calibration offsets generalizes the original exact cohort-size check to the documented minimum sample size.
