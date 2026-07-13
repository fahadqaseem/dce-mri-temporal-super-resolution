# Historical orchestration snapshot

`engine.py` preserves the training and evaluation flow used in the original
research environment. It is included for inspection, but it is not a standalone
runner: the original `hifi_bbrg`, `configs`, and `metrics` companion modules and
trained checkpoints are not part of this partial public repository.

The reusable code that is complete in this snapshot lives one level above in
`baselines.py` and `data/`. The root README describes the full experimental
workflow without implying that the governed experiment can be reproduced from
the public files alone.
