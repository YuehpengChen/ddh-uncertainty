# Fitted multireader Graf inference weights

[Open the browser model](https://yuehpengchen.github.io/ddh-uncertainty/multireader-graf/). These ONNX files hold the fitted operators used for a new image. Each is downloaded directly by the browser. SHA256SUMS identifies the released files.

| File | Contents |
|---|---|
| locators.onnx | Six landmark localizers, paired within each training fold |
| patches.onnx | Three fold-specific patch corrections |
| drawings.onnx | Two drawing generators, scorers, and geometry refiners |
| center.onnx | Two networks that score the geometry and direction codebook combinations |
| constants.json | Geometry and direction codebooks, paired rotation, and width and calibration parameters |

[The inference pipeline](../graf-pipeline.mjs) fits the opaque input to a 617 × 563 grayscale frame, assembles model inputs, rotates the lines, computes the calibrated interval, and maps each landmark back to the input image. The interval uses the study calibration matched to the patch-corrected heatmap targets.

The three public examples are standard_0.png, standard_2.png, and standard_3.png from the [SPJ dataset](https://github.com/hidden-ops/NHBS-Net_SPJ_dataset/tree/de5fb68c9094c668205fde3ce1225d337c3e3200). The public release includes their [source license](../cases/LICENSE-SPJ.txt). They illustrate the measurements available in the interface.
