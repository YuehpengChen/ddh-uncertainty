# Alignment with the November 4 manuscript

This record accompanies *Propagating Landmark Covariance to Graf Angle Uncertainty in Infant Hip Ultrasound*, prepared for IEEE Transactions on Medical Imaging. The [machine-readable version record](../submission_20261104.json) contains the exact 10-page Word/PDF identifiers. Submission, acceptance and a DOI are not asserted.

| Current manuscript material | Public resource | Interpretation |
| --- | --- | --- |
| Section III-B, Figure 5 and Section IV-C paired interval scores | [Dated results](../results/submission_20261104/README.md) and [bootstrap implementation](../code/paired_interval_score_bootstrap.py) | Original fixed-coefficient CIs and added calibration-refitted CIs are both retained |
| Section II-A and III-A training/configuration description | [Configuration](../config.yaml), dated `author_reported_protocol` block | Current author-confirmed protocol is distinguished from retained historical evidence |
| Spatial heatmap comparator and recorded point/interval results | [Heatmap directory](../heatmap/README.md) | Existing implementation, run configuration and aggregate results remain unchanged |
| Coverage CIs, including 85.5% alpha and 91.8% beta assessment coverage | [Archived Table S17](../tables/table_S17.csv) | Coefficients remain fixed; refitted-score CIs do not replace coverage CIs |
| Detailed derivations, 17 supporting tables and earlier figures/references | [Research index](../README.md) | Frozen full-record sources retain their original numbering and provenance |

## Version boundaries

The current main has five figures, three tables and 36 references. The archived package derives from the October 30 full-record sources, retains 37 references and includes original main Figures 4/7 and supporting Figures S1-S4. Those labels identify the archived sources and are not a one-to-one numbering map for the compact main. The technical-note PDF and its native equations remain unchanged.

The November 4 ethics edit moved the existing IRB/consent-waiver paragraph verbatim into Methods II-A. This paragraph relocation does not alter model weights, saved predictions or the statistical results. Manuscript Word/PDF files and clinical inputs are not uploaded in this update.

## Evidence for settings

The current Token fitting/selection split and simplified selection criteria follow the author's November 1 clarification and current manuscript. A contemporaneous run/split/source binding has not been recovered during this update. Retained source selects Stage 1 using quantized mean-coordinate error with a coverage gate and Stage 2 using a weighted coordinate/angle score. These differences are explicitly recorded rather than silently replacing historical evidence.

Checkpoint configuration and retained source support the pretrained timm Swin-Tiny backbone and its Stage 1 updates. They do not identify the exact pretrained tag/initial-weight hash. Historical Token batch sizes remain inferred; the label-smoothing CLI value and executed-source binding for Smooth-L1 remain flagged for confirmation. The separately recorded heatmap run does not resolve these historical Token limits.

## Reproduction scope

The new code operates on saved raw interval endpoints and individual-rater angles. Calibration-image resampling and assessment-image resampling are independent, with shared draws across methods and angles. Each condition refits its own coefficient in each replicate. Raters stay with their image; calibration gives each image equal total weight and interval scores average raters within image. The observed point differences are unchanged. CIs are exploratory paired percentile intervals, without multiplicity adjustment or patient-clustering correction.

The [verification record](../code/verification_submission_20261104.json) separates synthetic tests, existing-test regression and aggregate reproduction using authorized saved inputs. No neural inference or model training is run. Private raw images, per-image endpoints/annotations, image names, split lists and resampling arrays are excluded from this public update. The browser site, model release and inference behavior are preserved.
