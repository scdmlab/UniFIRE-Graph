# UniFIRE-Graph model package

This folder holds the model source, the fixed validation selection and three independently trained checkpoints (seeds 42, 43, 45). It is the unpacked content of [`outputs/unified_wildfire_v6/V6_Space.zip`](../outputs/unified_wildfire_v6/V6_Space.zip). Internal name: V6 Space. A Chinese version of this note is in [README_zh.md](README_zh.md).

Load one seed at a time. The paper reports the mean of the three seeds' scores. Seed 42 is used in the examples; it is not the best seed. Training used PyTorch 2.6.0. Kubernetes and the original training folders are not needed.

| File | Contents |
| --- | --- |
| `universal_v6.py` | `Universal(kind)`: the full network; `kind="space"` is UniFIRE-Graph |
| `evidence_v6.py` | Task-specific thermal, spectral and terrain-gated neighborhood evidence |
| `graph_v2.py` | Shared encoder–decoder with gated residual blocks |
| `inference.py` | `load_model(seed, device)`: checks the SHA-256 and the run ID, then loads the weights strictly |
| `seed42.pt`, `seed43.pt`, `seed45.pt` | Checkpoints selected on the validation fires (epochs 40, 36, 34) |
| `selection.json` | Selection record and checksums |

## Example

Run from this folder (or add it to `sys.path`). `image` and `terrain` are float tensors preprocessed as described below.

```python
import torch
from inference import load_model

model = load_model(seed=42, device="cuda")
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    scores = model(image.cuda(), terrain.cuda())
    masks = scores >= 0
```

For CPU inference, call `load_model()` with the default device and pass CPU tensors under `torch.inference_mode()`. The reported results used BF16 mixed precision on A100 GPUs. Other hardware or precision can flip a few pixels near the threshold.

## Input and output conventions

- `image`: shape `[B, L, 8, 256, 256]`, days ordered from oldest to newest, `L` ∈ {1, 2, 3, 5, 8, 10}. Pass only the real observations. The model handles shorter histories internally, so do not pad missing days yourself.
- Use the centred 256 × 256 crop of the TS-SatFire daytime VIIRS raster. The first six channels are daytime bands 1–6 in their original order. The last two come from the co-registered nighttime file: bands 4 and 5 of a five-band file, or bands 1 and 2 of a two-band file. Do not pass `af`, `first` or future images.
- With zero-based channel numbers, divide channels 0, 1, 2 and 5 by 100, and map channels 3, 4, 6 and 7 by (x − 280)/60. Normalize first, then set missing values to 0 and clip to [−5, 5]. The original cache stores float16 and converts to float32 on loading.
- `terrain`: shape `[B, 3, 256, 256]`, nearest-neighbour co-registered `elevation`, `slope` and `LC_Type1`, divided by 3000, 90 and 17. Set missing values to 0 and clip to [−2, 2]. There is no weather input.
- Output: `[B, 7, 256, 256]` logits, in order: active fire on the latest day, cumulative burned area, and newly burned area on each of the next 1–5 days. Metrics are computed over pixels with valid observations.

Messages pass between spatially neighbouring nodes. Temporal information enters through the stacked daily images and the thermal-source statistics; a one-day history has no cross-day observation. Training uses all three tasks with BCE, Dice and the first-arrival constraint. These results come from fires used during development and from screened seeds, and have not been independently validated.
