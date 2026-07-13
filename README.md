# Breast DCE-MRI Temporal Super-Resolution with Diffusion Models

Research code for **deep-learning-based temporal super-resolution of breast
dynamic contrast-enhanced MRI (DCE-MRI)** using a regularized Brownian-bridge
diffusion model. The project explores how generative AI can synthesize missing
intermediate MRI time frames, improve temporal sampling, and support future
quantitative DCE-MRI analysis.

This work was completed as part of a research collaboration with faculty at
**Wayne State University**. This repository is a curated, partial code snapshot:
it presents the model workflow, DICOM processing utilities, evaluation approach,
and research notebooks without publishing patient MRI data or model weights.

> **Research-use notice:** This is an experimental retrospective research
> project, not a clinical product or diagnostic tool.

## What “super-resolution” means here

This project performs **temporal super-resolution**, not spatial enlargement.
The generated outputs are additional time frames for the same anatomical MRI
slice—not thinner physical slices and not higher in-plane pixel resolution.

For a fixed slice location, five consecutive DCE-MRI frames form one sample:

```text
Observed t1  →  generated t2  →  generated t3  →  generated t4  →  Observed t5
    input             prediction / withheld ground truth                input
```

During training, the first and fifth frames condition the model while the three
real frames between them provide the ground truth. The regularized
Brownian-bridge diffusion model learns to reconstruct those intermediate
contrast-enhancement states. At inference time, it can generate the three
missing frames between two observed boundary frames, producing a temporally
denser DCE-MRI sequence.

## Why this matters

DCE-MRI repeatedly images tissue before, during, and after contrast-agent
arrival. Quantitative analysis benefits from closely spaced measurements, but
clinical acquisition must balance temporal resolution, spatial resolution,
coverage, and scan time. Generating faithful intermediate frames is a research
path toward recovering denser enhancement curves from more sparsely sampled
data.

## Method overview

```mermaid
flowchart LR
    A[DCE-MRI DICOM series] --> B[Select a fixed anatomical slice across time]
    B --> C[Resize to 256 x 256 and normalize to -1 to 1]
    C --> D[Use t1 and t5 as boundary conditions]
    D --> E[Regularized Brownian-bridge diffusion model]
    E --> F[Generate t2, t3, and t4]
    F --> G[Compare with acquired ground truth]
    G --> H[PSNR, SSIM, LPIPS, and difference maps]
```

The experimental approach combines conditional Brownian-bridge diffusion with
a reconstruction mapping and adversarial regularization. Unlike an
unconditional diffusion model that begins from unrelated random noise, the
bridge is constrained by observed DCE-MRI boundary frames for direct
image-to-image translation. See [the methodology note](docs/methodology.md) for
the detailed formulation and evaluation design.

## Evaluation

Each generated intermediate frame is evaluated against the corresponding real,
withheld DCE-MRI frame:

| Metric | What it measures | Preferred direction |
|---|---|---|
| PSNR | Pixel-level reconstruction fidelity | Higher |
| SSIM | Structural, luminance, and contrast similarity | Higher |
| LPIPS | Deep-feature perceptual distance | Lower |

A deterministic temporal interpolation module provides a simple baseline.
Evaluation notebooks also visualize the two observed inputs, generated frames,
ground truth, and absolute error maps under consistent intensity windows.

The associated preliminary research summary reported test-set averages of
**0.0383 LPIPS**, **35.4858 dB PSNR**, and **0.9399 SSIM**. These are historical
project results, not a benchmark reproduced by this public snapshot; governed
patient data and trained checkpoints are intentionally excluded.

## Repository structure

```text
.
├── src/dce_mri/
│   ├── baselines.py              # deterministic temporal interpolation
│   ├── data/                     # DICOM loading, grouping, and export utilities
│   └── research_snapshot/        # historical train/evaluation orchestration
├── scripts/
│   ├── train.py                  # historical training entry point
│   └── evaluate.py               # historical metric evaluation entry point
├── notebooks/
│   ├── explore_single_timepoint.ipynb
│   ├── evaluate_predictions.ipynb
│   └── evaluate_by_patient.ipynb
├── docs/methodology.md
└── data/                         # schema documentation only; no patient data
```

Notebook outputs and execution history have been removed to keep the repository
small and prevent accidental disclosure of patient-derived images or local file
paths in rendered results.

## Local setup

The reusable public utilities can be installed in a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
```

The historical training scripts are included to make the research workflow
inspectable, but this is **not a complete reproducibility release**. They also
reference companion `hifi_bbrg`, configuration, and metric modules from the
original research environment. Running end-to-end training or evaluation
requires those components, an authorized DCE-MRI dataset, and a compatible
checkpoint.

## Data privacy and availability

No patient DICOM files, clinical metadata, generated patient images, or model
checkpoints are distributed. The `.gitignore` excludes common medical-image
formats, the known local research folders, experiments, outputs, and weights.
The file at [data/metadata.example.csv](data/metadata.example.csv) is synthetic
and shows only the loader's expected schema.

Researchers seeking data access should follow the applicable institutional,
IRB, and data-use procedures. Never commit governed medical imaging data or
DICOM headers to a public repository.

## Research context and keywords

This repository covers breast DCE-MRI, medical image synthesis, temporal
super-resolution, diffusion models, Brownian bridge diffusion, deep learning,
generative AI, DICOM processing, PyTorch, MONAI, PSNR, SSIM, and LPIPS.

Suggested GitHub description:

> Diffusion-model research for temporal super-resolution of breast DCE-MRI,
> generating intermediate time frames and evaluating fidelity with PSNR, SSIM,
> and LPIPS.

Suggested GitHub topics: `dce-mri`, `medical-imaging`, `diffusion-models`,
`temporal-super-resolution`, `deep-learning`, `pytorch`, `monai`, `dicom`,
`generative-ai`, `breast-mri`.

## Selected background

- Li et al., “BBDM: Image-to-Image Translation with Brownian Bridge Diffusion
  Models,” CVPR 2023.
- Wang et al., “Image Quality Assessment: From Error Visibility to Structural
  Similarity,” IEEE Transactions on Image Processing, 2004.
- Zhang et al., “The Unreasonable Effectiveness of Deep Features as a Perceptual
  Metric,” CVPR 2018.

## Acknowledgment

This repository represents collaborative academic research conducted with a
professor and research team at Wayne State University. The original study
materials acknowledge support from NIH grants U01 CA154602 and R01 CA248192 and
an NVIDIA Academic Grant.
