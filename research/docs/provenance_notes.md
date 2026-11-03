# Provenance and interpretation

- The 100/142 post-hoc calibration/assessment split is an internal rescaling analysis; no untouched external holdout or conformal-coverage guarantee is claimed.
- Table S1 batch sizes of 60/4 were inferred from optimizer counters under fixed-minibatch and optimizer-resumption assumptions. Label smoothing 0.15 is an overridable retained CLI default. Smooth-L1 beta 2 is hardcoded in the retained Stage 2 source, rather than a CLI parameter. The historical checkpoints do not bind the executed source file/version or record the label-smoothing argument, so both historical values still require author confirmation. The configuration labels these provenance limits explicitly.
- Physical pixel spacing was not retained in the exported 617×563 image files. Distances use the restored exported-image grid and are reported in pixels. This does not establish a calibrated physical x/y aspect ratio.
- Stage 1 averages target-annotation rows. Five-rater images therefore have 2.5 times the training-row weight of two-rater images. The edge penalty pools the four endpoint coordinate variances and adds 10^-6; this is heuristic weighting, not variance projected onto the segment direction.
- The Stage 2 loss weights use cosine progress c_e in [0,1]: (lambda_t, lambda_p, lambda_a) = (1 - 0.5c_e, 5(1+c_e), 2(1+c_e)). The complete source definition is in technical-note Eq. (S21).
- The nested 30-versus-50-pass comparison describes within-sequence sensitivity. Mean relative SD differences are 0.43%/0.38% for total alpha/beta uncertainty and 6.35%/6.92% for the dropout-only component; it is not a convergence proof.
- The four angle categories are geometric alpha-angle strata derived from annotations. They are not established final clinical Graf diagnoses. Observer experience, reading independence and original category-field provenance remain to be confirmed from study records.
- Dashes in baseline tables retain the source meaning of unavailable or uncomputed output metrics. They do not imply zero error.
- Aggregate tables and finished figure files preserve the source results, including findings that require further assessment. The code folder provides model-free saved-prediction analysis with synthetic tests. It excludes clinical inputs and full training checkpoints, and does not certify a rerun of the study.
- Source main Figures 4 and 7 and source supporting Figures S1–S4 retain their full-record numbering. The compact main manuscript may renumber its retained figures. All 37 full-record references are included in references.md.

- The separate spatial heatmap comparator has recorded run arguments, selection/refit logs and a completion/evaluation checkpoint digest. Its batch size 12 is explicitly recorded and is distinct from the inferred historical Token batches. See [heatmap provenance](../heatmap/provenance.json). The checkpoint digest is reported from those records; this export did not retrieve or rehash the remote binary.


## November 4 submission alignment

The current main manuscript is identified by [its dated record](../submission_20261104.json). Figure 5 and Section IV-C report paired interval-score CIs with calibration coefficients re-estimated during each replicate, alongside the original fixed-coefficient comparisons. The [dated results](../results/submission_20261104/README.md) preserve both; no original aggregate result was overwritten. Coverage CIs remain conditional on fixed coefficients.

The author clarification recorded on November 1 reports 1,962 fitting and 218 checkpoint-selection images within the 2,180-image training partition for both Token stages, excluding the 242 evaluation images. It reports minimum quantized reconstruction error and alpha/beta MAE as the Stage 1 and Stage 2 selection criteria. This is an author-confirmed protocol, not an independently recovered run/split/source binding. Retained source uses a Stage 1 coverage gate and a weighted Stage 2 error score; these differences remain recorded in the dated version record. The historical batch-size, label-smoothing and Smooth-L1 confirmation flags are retained.

Stage 1 checkpoint configuration and retained source support a pretrained timm Swin-Tiny backbone updated during Stage 1. The precise pretrained tag and initial-weight hash were not recorded. Historical files retain their source numbering and source-document hashes rather than being relabeled as a new execution.
