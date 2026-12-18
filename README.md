# UniFIRE-Graph

Code, trained models and full experiment records for **From active fire to burned area to spread: Unified wildfire mapping with graph-based spatial reasoning on satellite image time series** (manuscript under review).

Author: Tang Sui, Department of Geography, University of Wisconsin–Madison.

UniFIRE-Graph is one network that maps three wildfire products from daily VIIRS satellite image time series plus static terrain and land cover:

- **AF**: active fire on the latest observed day;
- **BA**: cumulative burned area up to the latest observed day;
- **FFPM**: five daily maps of newly burned area for the next 1–5 days (called PRED in some tables).

A shared encoder–decoder maps a variable-length sequence of day and night VIIRS observations and static terrain attributes to all seven output maps. Pixels and 4 × 4 pixel blocks act as graph nodes on the image grid. Each task aggregates its own neighborhood evidence: thermal contrast for AF, spectral boundary contrast for BA, and terrain-modulated exchange of fire-source features for the five growth maps. The progression head receives the predicted AF and BA probabilities together with their neighborhood maxima. Because this path is differentiable, the progression loss also updates both current-state branches. One set of weights (324,007 parameters) accepts histories of 1, 2, 3, 5, 8 or 10 days.

## Model names used in the paper

The experiments were run under internal version names (V1–V35). Code, folders and the Chinese experiment notes use those names. The paper uses the following names:

| Name in the paper | Internal name | Code | Checkpoints |
| --- | --- | --- | --- |
| **UniFIRE-Graph** | V6 Space (`space`) | [`universal_v6.py`](data_tools/nrp/universal_v6.py), [`evidence_v6.py`](data_tools/nrp/evidence_v6.py), [`graph_v2.py`](data_tools/nrp/graph_v2.py) | [`unifire_graph/`](unifire_graph/) = [`outputs/unified_wildfire_v6/selected/`](outputs/unified_wildfire_v6/selected/) |
| UniFIRE-NoNeighbor | V6 Self (`self`) | `universal_v6.py` | `outputs/unified_wildfire_v6_review/weights/*_self.pt` |
| UniFIRE-Backbone | V6 Plain (`plain`) | `universal_v6.py` | `.../weights/*_plain.pt` |
| UniFIRE-EqualNeighbor | review control `pool` | [`controls_review.py`](data_tools/nrp/controls_review.py) | `.../weights/*_pool.pt` |
| UniFIRE-LearnedNeighbor | review control `conv` | `controls_review.py` | `.../weights/*_conv.pt` |
| UniFIRE-NoArrival | Space without the first-arrival term (`noarrival`) | `universal_v6.py` + [`worker_review.py`](data_tools/nrp/worker_review.py) | `.../weights/*_noarrival.pt` |
| Separate | three single-task networks (`af`, `ba`, `front`) | `worker_review.py` | `.../weights/*_{af,ba,front}.pt` |
| U-Net-2D, ConvLSTM, SwinUNETR-2D | `unet`, `convlstm`, `swinunetr` | [`baselines_review.py`](data_tools/nrp/baselines_review.py), V1 classes in the [Colab notebook](data_tools/colab/unified_wildfire_a100.ipynb) | `.../weights/*_{unet,convlstm,swinunetr}.pt` |
| U-Net-3D, Attention U-Net-3D, UNETR-3D, SwinUNETR-3D | `ts3d` baselines | [`baselines_ts3d.py`](data_tools/nrp/baselines_ts3d.py), [`worker_ts3d.py`](data_tools/nrp/worker_ts3d.py) | not stored in this repository |

The 3D baselines are adapted from TS-SatFire and retrained under this project's unified protocol. They are not reproductions of the published TS-SatFire models, and their scores are not comparable with the scores published for TS-SatFire. V7–V35 (for example V8 Message, V9 Focus, V11 Local, V27 Center) are later exploratory versions. They are kept here as experiment records and are not the paper's model.

## Repository layout

The files keep the original project layout. The scripts locate one another, and their results, through relative paths (`Path(__file__).parents[2] / "outputs"`), and the notes link to one another the same way.

| Path | Contents |
| --- | --- |
| [`unifire_graph/`](unifire_graph/) | Standalone UniFIRE-Graph package: model source, loader, and the three selected checkpoints (seeds 42, 43, 45) with SHA-256 checks |
| [`data_tools/colab/unified_wildfire_a100.ipynb`](data_tools/colab/unified_wildfire_a100.ipynb) | TS-SatFire event selection, fire-level split, preprocessing to per-event arrays, and the V1 models (outputs cleared) |
| [`data_tools/nrp/`](data_tools/nrp/) | All experiment code: models (`universal_v*.py`, `evidence_v6.py`, `graph_v2.py`, controls and baselines), training workers (`worker_*.py`), Kubernetes job generators (`launch_*.py`), collectors, report and statistics scripts, and run notes |
| [`outputs/V6_Space_Paper/`](outputs/V6_Space_Paper/) | Model description ([README 01](outputs/V6_Space_Paper/README_01_Models.md)), experiment protocol and all results ([README 02](outputs/V6_Space_Paper/README_02_Experiments_and_Results.md)), and the scripts, data and final files for every paper figure (`figures/`) |
| `outputs/unified_wildfire_v6/` | Main experiment: plan, per-run validation and test records, `scores.csv`, paired statistics, selected checkpoints, model package `V6_Space.zip` |
| `outputs/unified_wildfire_v6_review/` | Same-generation controls, joint vs. separate training, 2D baselines, regional analysis, cost profile, epoch-40 re-check, 34-fire five-day supplement (`short5/`); checkpoints in `weights/` and `last40/weights/` |
| `outputs/unified_wildfire_ts3d/` | Four 3D baselines: protocol, label checks, aggregation sensitivity, per-run records |
| `outputs/wildfire_five_20261215/` | Five-seed, 40-fire spatial cross-validation of 117 systems; joint vs. separate SwinUNETR-3D (`swin_pair/`) |
| `outputs/nrp_unified_wildfire_v1/` | V1 study: event and anchor manifest (`input/manifest.json`, the fixed split used by all later versions), run records, audits |
| `outputs/unified_wildfire_v2` … `v34`, `_windows`, `_v4_days`, `_42_43_45` | Records of the exploratory versions; each folder has its plan, per-run JSON records, score table and report |
| `outputs/wildfire_night_20261215/`, `outputs/wildfire_v27_confirm_20261216/` | Later diagnostic studies and the pre-registered V27 confirmation (not used for the paper's model) |
| [`outputs/training_summary_zh.md`](outputs/training_summary_zh.md), [`outputs/training_runs_zh.md`](outputs/training_runs_zh.md) | Index of all 606 training runs |

Most experiment notes (`*_zh.md`, README 01 and 02) are written in Chinese. File names, tables, JSON keys and code are in English.

## Installation

Python 3.10 or later. Install a PyTorch build for your hardware, then:

```bash
git clone https://github.com/scdmlab/UniFIRE-Graph.git
cd UniFIRE-Graph
python -m pip install -r requirements.txt
```

The experiments ran with PyTorch 2.6 on NVIDIA A100 GPUs (NRP Nautilus). The local checks and case-study figures used PyTorch 2.9 on an RTX 5070 Ti. MONAI 1.5.1 is needed only for the SwinUNETR and UNETR baselines, and rasterio only for preprocessing raw TS-SatFire GeoTIFFs.

## Using the trained model

```python
import sys, torch
sys.path.insert(0, "unifire_graph")              # inference.py imports its sibling modules directly
from inference import load_model

model = load_model(seed=42, device="cuda")       # seeds 42, 43, 45; checksum-verified
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    logits = model(image.cuda(), terrain.cuda())  # [B, 7, 256, 256]
    af, ba, daily_increment = logits.split((1, 1, 5), dim=1)
```

Input conventions are in [`unifire_graph/README.md`](unifire_graph/README.md). In brief:

- `image`: `[B, L, 8, 256, 256]`, oldest to newest, `L` ∈ {1, 2, 3, 5, 8, 10}. Channels are the six daytime VIIRS bands and two nighttime bands; channels 0, 1, 2, 5 are divided by 100 and channels 3, 4, 6, 7 are mapped by (x − 280)/60; NaN → 0; clipped to [−5, 5].
- `terrain`: `[B, 3, 256, 256]`, elevation/3000, slope/90, land cover (LC_Type1)/17; NaN → 0; clipped to [−2, 2].
- Output channels: AF, BA, then newly burned area for days 1–5 (logits; threshold at 0).

## Data

The study uses the TS-SatFire dataset, distributed by its authors under CC BY 4.0:

- Dataset: <https://www.kaggle.com/datasets/z789456sx/ts-satfire>
- Description: Zhao et al. (2025), <https://doi.org/10.1038/s41597-025-06271-3>
- Upstream code: <https://github.com/zhaoyutim/TS-SatFire>

Fifty-nine fires meet the eligibility rules. Forty train the models, seven are used for validation, and twelve 2021 fires in the western United States form the test set (613 prediction dates in total). Splits are made by fire. The fire IDs, anchor dates and file lists are in [`outputs/nrp_unified_wildfire_v1/input/manifest.json`](outputs/nrp_unified_wildfire_v1/input/manifest.json). Section 2 of README 02 gives the eligibility rules and preprocessing. The preprocessed per-event arrays (`image.npy`, `label.npy`, `static.npy`, `dates.npy`, `anchors.npy`) are derived from TS-SatFire and are not redistributed here. Regenerate them with the Colab notebook.

## Reproducing the experiments

Training and evaluation ran as Kubernetes Jobs on the National Research Platform (NRP Nautilus). A typical study has four kinds of script in `data_tools/nrp/`. `launch_<study>.py` writes the Job specifications and the run plan. `worker_<study>.py` trains and evaluates one run inside a pod. `collect_<study>.py` / `*_sync.py` copy the per-run JSON records back. `report_<study>.py` aggregates them into `scores.csv` and the report in `outputs/<study>/`.

The launchers refer to the lab's Kubernetes namespace, persistent volumes and S3 bucket. These are not publicly accessible. To run elsewhere, stage the preprocessed events and call the worker or model code directly. The per-run JSON records, score tables and checkpoints stored here are enough to re-derive every table and figure without retraining. README 02 §4 gives the scoring protocol: IoU per fire, then the equal-weight composite of AF, BA and the mean of D1–D5, with fire-level paired bootstrap intervals. README 02 §10.3 maps each result to its files.

Paper figures are made by the `make_figure*.py` scripts in [`outputs/V6_Space_Paper/figures/`](outputs/V6_Space_Paper/figures/). The case-study figures (4–6) use the stored predictions in `figures/case_study_analysis/pred/`.

## Not included

- Raw TS-SatFire data and the preprocessed per-event arrays (`*.npy`, `*.tar`, event `*.zip`; several GB): obtain TS-SatFire from its authors and regenerate.
- V1 checkpoints (`outputs/nrp_unified_wildfire_v1/**/*.pt`, 375 MB) and the 3D-baseline checkpoints.
- TIFF copies of the figures (PDF and PNG are included) and the manuscript text.

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff). Please also cite TS-SatFire when you use the dataset.

## License

The code, model weights, experiment records and documentation in this repository are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0; see [LICENSE](LICENSE)). Copyright (c) 2026 Tang Sui. Third-party data and code keep their own licences. The TS-SatFire dataset is distributed by its authors under CC BY 4.0. MONAI, used for the SwinUNETR and UNETR baselines, is licensed under [Apache-2.0](https://github.com/Project-MONAI/MONAI/blob/dev/LICENSE).
