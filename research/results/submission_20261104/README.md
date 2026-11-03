# Paired interval-score differences at 90% target coverage

These results accompany Figure 5 and Section IV-C of *Propagating Landmark Covariance to Graf Angle Uncertainty in Infant Hip Ultrasound*. The analysis ran on October 31, 2026. This November 4 record aligns its aggregate results with the submission manuscript.

The point estimate is the difference in mean interval score on 142 assessment images, in degrees. Each condition and angle used its own scale fitted on 100 calibration images. A negative difference favors the first condition. For β, the full-minus-diagonal Gaussian difference was −0.131°. Its 95% CI excluded zero with fixed scales and included zero when the scales were refitted. All eight refitted intervals included zero.

| First condition − second condition | Angle | Point difference (°) | Fixed-scale 95% CI (°) | Refitted-scale 95% CI (°) |
| --- | --- | ---: | --- | --- |
| Full − Diagonal | alpha | 0.014 | [−0.077, 0.123] | [−0.124, 0.277] |
| Full − Diagonal | beta | −0.131 | [−0.247, −0.034] | [−0.232, 0.204] |
| Full − Block | alpha | 0.002 | [−0.094, 0.112] | [−0.130, 0.283] |
| Full − Block | beta | −0.112 | [−0.224, −0.018] | [−0.231, 0.206] |
| Block − Diagonal | alpha | 0.012 | [−0.007, 0.032] | [−0.072, 0.054] |
| Block − Diagonal | beta | −0.018 | [−0.052, 0.019] | [−0.045, 0.049] |
| Heatmap Gaussian − Token mixture | alpha | 2.463 | [−1.300, 8.106] | [−1.214, 8.330] |
| Heatmap Gaussian − Token mixture | beta | 4.629 | [−3.353, 18.649] | [−3.868, 19.191] |

The first six rows correspond to Figure 5, with alpha in panel (a) and beta in panel (b). Full, block and diagonal refer to the token Gaussian covariance conditions. Gray bars use fixed scales and black bars use refitted scales. The last two rows give the heatmap Gaussian versus token mixture comparison reported in Section IV-C.

Both intervals use 2,000 paired image bootstrap replicates. The fixed-scale calculation resamples the assessment images using scales fitted once on the original calibration set. The refitted-scale calculation independently resamples 100 calibration and 142 assessment images in each replicate, then refits the scale for each condition and angle. The same sampled images are used across conditions and angles. Calibration gives each image equal total weight, and assessment averages raters within each image before averaging across images. The CIs are exploratory percentile intervals with no adjustment for multiple comparisons.

The mixture coverage results in Figure 3(e–f) use fixed scales. The assessment coverage was 85.5% for alpha and 91.8% for beta. The [original aggregate table](../../tables/table_S17.csv) retains the corresponding coverage CIs.

The [paired-difference table](paired_interval_score_comparison.csv) gives all eight comparisons at full precision. Its bootstrap mean is provided separately from the observed point estimate. The [condition summary](condition_summary.csv) gives the fitted scale and assessment interval score for each of the five conditions and two angles. [Provenance](provenance.json) records the original algorithm, seed, artifact digests and independent numerical checks. The [public bootstrap implementation](../../code/paired_interval_score_bootstrap.py) uses a portable input format.
