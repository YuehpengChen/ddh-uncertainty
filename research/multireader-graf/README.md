# Multi-reader Graf alpha measurements

This directory implements five complete landmark drawings from an image, their predicted probabilities, and a calibrated interval for reader measurements. Each drawing contains P1–P5 in native image coordinates. The angle between P1→P2 and P4→P3 gives Graf α. Displaying these two segments lets a reader inspect the anatomical origin of each proposed angle. The separate shared center and calibrated endpoints need not lie on any individual proposed drawing.

[Explore three synthetic scans in the interactive viewer](https://yuehpengchen.github.io/ddh-uncertainty/multireader-graf/). Select a complete drawing to see its two measurement lines, angle, and weight. The viewer uses precomputed predictions from the simulated example below.

## Run the simulated example

Tested on CPU with Python 3.12.7, NumPy 2.1.3, SciPy 1.13.1 and PyTorch 2.10.0. Run these commands from this directory in a new Python environment. Every generated filename and checkpoint directory must be new.

```sh
python -m pip install -r requirements.txt
python synthetic.py simulated.npz
python study_locator.py simulated.npz six_locators
python run_pipeline.py simulated.npz evaluation.json --locator-dir six_locators --forecasts predictions.npz
python test_policies.py
python heatmap_sampling.py
python smoke_test.py
```

To rebuild the viewer assets from the generated arrays, install Pillow and run `python export_demo_examples.py simulated.npz predictions.npz viewer_assets`. The export selects the smallest and largest simulated reader standard deviations among nine held-out scans and the remaining scan whose mean reader angle is closest to 60°. It writes grayscale PNGs and `examples.js` for the static viewer.

The locator command fits six networks from scratch over 24 epochs each. Within each of the three patient-held folds, two initializations train on the fitting subset and select a checkpoint using an inner selection subset. Each fitting image receives an out-of-fold anchor. Other images receive the mean of the six networks. Omitting `--locator-dir` trains one shorter demonstration localizer instead.

The drawing pipeline trains a native patch correction, complete-drawing generator, frozen-generator scorer, geometry refiner, paired-line rotation, eight geometry codes, eight direction codes, a 64-pair center classifier and an image-specific width head. It fits the offset constraints on calibration patients and computes patient-weighted interval and dispersion metrics on the late group. The optional forecast file contains the row index, five complete drawings, five probabilities, candidate angles, separate center, raw and adjusted scales, and final endpoints for each late image. A single pair of standardized offsets applies to all images in the same method.

```text
image -> heatmaps -> corrected landmarks -> five complete drawings -> five angles + weights
                      |                                             |
                      +-> 8 geometry x 8 direction codes -> center    +-> spread
                                                             |            |
                                              shared shape + center + adjusted spread
                                                                    |
                                                     calibration -> prediction interval
```

### Dataset interface

| NPZ array | Form | Meaning |
| --- | --- | --- |
| `frames` | uint8 [N,563,617] | Native grayscale (height, width) |
| `points` | float [N,5,5,2] | Consistently ordered readers × P1–P5 × (x,y), native pixels |
| `patient` | string or integer [N] | Same key for all images from one patient |
| `role` | Unicode [N] | `fit`, `select`, `cal`, `late`. Each patient has precisely one role |
| `locator_roles` | optional Unicode [N,3] | Each fitting patient has `fit`, `select` or `hold` within each fold and is held out exactly once. Other rows are ignored. Supply prespecified folds here. |

The example generator draws lines mathematically and simulates five sets of coordinates by varying their endpoints. Its images are not sonograms. Synthetic scores check execution and carry no clinical meaning. For the original cohort, use the archived, patient-stratified fold assignments. The generator's fold rule is for simulated data. The portable implementation uses in-memory arrays and batches network updates. Keep local input, predictions and checkpoints outside the public repository.

### Interval policies

`compare_policies.py calibration.npz evaluation.npz offsets.json result.json` compares the original, lower-tail-matched, guarded and patient-level split-conformal policies. Each NPZ contains a patient key per image, `center[N]`, two standardized `shape` endpoints, `y[N,5]` in degrees, and positive scales named `drawings`, `heatmap`, `direct_alpha`, and `shared_codebook`. The JSON maps these four methods to `{"lower": number, "upper": number}` from their original calibration. Use patient-disjoint groups and exactly the same standardized shape in both files. Numeric comparisons use equal weight per patient. The lower-tail-matched search keeps the heatmap calibration limits for low-reading coverage, low-reading lower misses, and all-reading upper misses. The guarded policy copies the heatmap lower bound and constrains the new upper bound to preserve every low reading it previously covered. Split conformal samples one image and one reader per calibration patient, and uses the rank `ceil(0.9(n+1))` of absolute center errors. Its target is a randomly selected reading from a new patient under exchangeability. `test_policies.py` exercises the full file interface on simulated data.

`heatmap_sampling.base_map` independently samples the first four base-localizer marginals on the 40×44 grid. `heatmap_sampling.native_patch` samples the same landmarks on equally weighted fold-specific corrected 64×64 grids. Pass the native origin and span of each fold to preserve the physical coordinates. Both return SD, mean, 5th and 95th percentiles of sampled α, followed by the count of degenerate draws. Both use 16,384 valid draws by default. For role-indexed reproducibility, pass `[20261203, role_index, image_index_within_role]` as seed with role order fit, select, cal, late.

## Relation to the clinical experiment

The study used 437 patients for fitting, 65 for selection, 83 for calibration and 306 for later evaluation. The original matched protocol copied its low-reading coverage target (0.9058243499419969) and upper-miss cap (0.057028112449799204) from the archived calibration reference. The public driver takes these values by default and reports an infeasible calibration explicitly. `--low-target` and `--upper-cap` select another operating point.

The public end-to-end runner is a portable refit on user-supplied arrays. It reuses the numerical study modules but uses a single patch head on the locator outputs, a small selection-based neural schedule for the drawing modules, one downstream initialization, and a shared standardized shape refitted on the supplied fitting data. It uses in-sample data for fitting later width stages. The study used fold-specific patch heads, staged out-of-fold features, two downstream seeds, and frozen common center and shape forecasts shared across methods. For these reasons the portable driver does not replay the reported clinical table values. Original data loaders, clinical images, coordinates, patient lists, trained clinical checkpoints and per-image study predictions are not included. The public interval-policy functions can be used directly with privately held locked forecasts to reproduce the corresponding policy calculations.

| Source | Contents |
| --- | --- |
| `study_locator.py`, `localizer.py` | Clinical density-localizer training objective, checkpoint selection, six-seed fold driver, and patch architecture |
| `drawings.py`, `study_drawings.py` | Complete-drawing generator/scorer and original optimization/selection loops, 24/18 epochs |
| `refinement.py`, `study_refinement.py` | 377-component input, bounded corrections, geometry loss and original 24-epoch refiner training/selection |
| `rotation.py`, `direct_angle.py` | Constrained rotation fit, scoring, direct angle-offset comparator |
| `books.py`, `center.py`, `study_center.py` | Codebook estimators, 64-pair classifier and original 32-epoch center fit |
| `shape.py`, `scale.py`, `calibration.py` | Standardized distribution, bounded quantile regression and exact offset search |
| `interval_policies.py`, `heatmap_sampling.py` | Lower-tail comparison, guarded interval, patient-level conformal and independent heatmap sampling |

See [implementation details](METHOD_DETAILS.md) for definitions, clinical seeds and chosen epochs. [Source provenance](SOURCES.md) identifies the archived author-written source files for the extracted functions.

### Full study schedules on supplied stage arrays

`python study_stages.py MODE stage_inputs.npz forecasts.npz --crossfit` runs both original seeds (17 and 43) with their original optimizers, epoch counts and selection rules for `drawings`, `refiner` or `center`. Use `python study_stages.py width width_inputs.npz adjusted.npz` for the seven-feature width stage. All inputs include `role[N]`, `patient[N]` and, for cross-fitting or width fitting, `fold[N]` with one held-out fold (0, 1 or 2) per fitting patient. Retain the same row order for every stage.

| Mode | Input arrays beyond roles, patient and fold | Returned forecasts |
| --- | --- | --- |
| `drawings` | `crop` uint8 [N,1,160,160], normalized `anchor` [N,5,2] and five-reader `points` [N,5,5,2], native `origin` [N,2], `span` [N]. For a native coordinate x, normalization is (x−origin)/span. | Reader-indexed mean of both seeds' native coordinates, averaged probabilities |
| `refiner` | `features` [N,5,377], `native` initial candidate poses and `points` five-reader targets both [N,5,5,2] in pixels | Refined native drawings after averaging both seeds' corrections |
| `center` | Candidate `features` [N,64,82], `candidate_alpha` [N,64], observed `alpha` [N,5], integer `target_code` [N,5] from `books.winner` | Both seeds' averaged 64 probabilities and weighted angle |
| `width` | `x` [N,7] in order log(base SD), center, log(common direction spread), log(relative direction spread), candidate mass below 60°, baseline contrast, roof contrast. Also `sigma` [N] base SD, `center` [N], `shape` [2], `alpha` [N,5] | Adjusted SD, selected strength and full regression configuration |

With `--crossfit`, a model refits on the other two fitting folds to predict the held fold, and a full-fitting model predicts the selection, calibration and late rows. Selection is confined to the selection group. For complete drawings, 24 generator epochs precede 18 frozen-generator scorer epochs per seed. The refiner includes epoch zero and trains for 24 epochs. The center scorer runs for 32 epochs with geometry inputs. The width estimator consumes existing out-of-fold base forecasts from the supplied fitting rows. Its input must also include out-of-fold learned features wherever applicable. A fold label cannot establish how caller-supplied forecasts were generated. For a fully nested analysis, upstream arrays for each training/replay context must respect that context's exclusions.

`python test_stage_training.py stage_example_output` exercises three patient-excluded folds plus the full fit, both seeds, all of the above training schedules, zero-or-positive selection of refiner checkpoints, and the width adapter with generated arrays. No clinical input is used. The complete historical training job also depended on the cohort-specific private intermediates and source/version locks described above.
