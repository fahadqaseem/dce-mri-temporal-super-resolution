# Methodology: temporal super-resolution for breast DCE-MRI

## Problem formulation

Dynamic contrast-enhanced MRI records the same anatomy repeatedly as contrast
agent concentration changes over time. Clinical protocols often trade temporal
resolution for spatial detail. The research task is therefore temporal image
synthesis: estimate missing time frames without changing the in-plane image
size or the physical slice thickness.

At a fixed anatomical slice location, five consecutive time frames are treated
as one training example. Frames 1 and 5 are the observed boundary conditions;
frames 2, 3, and 4 are withheld targets. A model predicts the three intermediate
frames, turning two temporally separated observations into a denser five-frame
sequence.

```mermaid
flowchart LR
    T1[Observed frame t1] --> M[Regularized Brownian-bridge diffusion model]
    T5[Observed frame t5] --> M
    M --> T2[Generated frame t2]
    M --> T3[Generated frame t3]
    M --> T4[Generated frame t4]
    T2 --> E[Compare with withheld ground truth]
    T3 --> E
    T4 --> E
```

## Model idea

The experimental framework uses a conditional Brownian-bridge diffusion path
for direct source-to-target translation. A reconstruction mapping, trained with
an adversarial objective, regularizes the generated sequence toward the source
condition. This was designed to reduce random variation while retaining the
structural and contrast-enhancement patterns of the ground-truth DCE-MRI frames.

All selected images are resized to 256 x 256 pixels and normalized to [-1, 1]
for model input. The public snapshot includes the DICOM loading transforms,
sequence grouping logic, a deterministic temporal interpolation baseline, and
historical evaluation notebooks. It does not include patient data, trained
weights, or all companion framework modules.

## Evaluation

Generated intermediate frames are paired with their withheld acquired frames.
The evaluation uses complementary full-reference image-quality metrics:

- **PSNR (Peak Signal-to-Noise Ratio):** pixel-level reconstruction fidelity;
  higher is better.
- **SSIM (Structural Similarity Index):** agreement in luminance, contrast, and
  local structure; higher is better.
- **LPIPS (Learned Perceptual Image Patch Similarity):** feature-space
  perceptual distance; lower is better.

The same metrics can be computed for the deterministic interpolation baseline
to distinguish learned temporal synthesis from a simple smooth transition
between boundary frames. Qualitative review places inputs, ground truth,
predictions, and absolute difference maps side by side with shared intensity
windows.

The preliminary research summary associated with this snapshot reported mean
test-set values of **LPIPS 0.0383**, **PSNR 35.4858 dB**, and **SSIM 0.9399**.
These values are included as historical project context and cannot be reproduced
from this public snapshot alone because the governed dataset and checkpoint are
not distributed.
