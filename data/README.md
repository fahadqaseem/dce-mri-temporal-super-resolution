# Data is not included

This repository intentionally contains no patient scans, DICOM headers,
clinical metadata, model checkpoints, or generated patient images. The CSV in
this folder is synthetic and documents only the fields read by the dataset
loader.

For authorized local use, arrange de-identified DICOM files as follows:

```text
datasets/Breast DCE-MRI/
├── meta.csv
├── train/
│   ├── BC1_V1/
│   │   └── <DICOM files ordered by time frame and slice>
│   └── ...
└── test/
    └── ...
```

The metadata loader uses `Subject #`, `Visit #`, `No. of Slice`, and
`Time points`. Real research data must be obtained through the appropriate
institutional approvals and data-use process; do not commit it to Git.
