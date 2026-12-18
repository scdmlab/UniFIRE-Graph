# Unified Graph follow-up experiments

Study ID `2f79f115b2d4edba` uses the existing TS-SatFire event split and archived input arrays. The restore verified the 59 event archives and 295 arrays against the original SHA-256 digests. The model sees only 10 days of 8-channel VIIRS imagery and 3 static terrain channels. There is no weather input or future imagery at inference.

## Lead-time routing

`hybrid/summary.json` uses the archived paired Graph systems. Unified supplies AF, BA and the first day of new growth. Separate supplies days 2–5 from the same observation cutoff. A pixel-level replay in `hybrid/replay.json` independently evaluates the reconstructed future burned area. The sensitivity analysis in `hybrid/front_only.json` keeps all Separate outputs except day 1. The latter requires four checkpoints, the former two. Neither passes day 1 as an input to the Separate model.

The switch was proposed after inspecting the test horizons. Its test gains over Separate did not replicate on validation. Keep this result exploratory. The three seeds 42, 43 and 45 are a previously selected subset of the original study and were fixed before this follow-up.

## New training

This study is capped at four single-A100 slots across training and holdout inference. A pending training request keeps its slot. Holdout evaluation reuses only released slots. Other projects are outside this allocation.

`plan.json` freezes 32 configurations with three seeds each. Each run uses batch 4, 40 epochs, AdamW, cosine decay and the original seeded window order. One GPU trains one configuration at a time. A shared file lock prevents two workers from simultaneously training the same run. Resume checkpoints are taken every four epochs. The best validation checkpoint is saved separately.

| Architecture | New configurations | Runs | Comparison |
|---|---:|---:|---|
| v2_graph | 9 | 27 | Multi-scale terrain graph, stacked VIIRS sequence, distinct AF, BA and daily growth heads |
| v2_coupled | 9 | 27 | Adds differentiable predicted AF and BA plus their local neighborhoods to the growth head |
| v2_rollout | 9 | 27 | Adds a learned correction on days 2–5 using the preceding predicted growth and cumulative burn state |
| v2_plain | 2 | 6 | New matched control using each patch's own features in place of neighboring messages |
| graph | 3 | 9 | Original Graph with previously untested loss and constraint combinations |

For each of the three main variants, six recipes cross BCE + Dice, positive-window balanced Dice + BCE and late-weighted Tversky + BCE with no constraint or first-arrival consistency. Three additional recipes use BCE + Dice with the original pair of constraints or synchronized square rotations and reflections with and without first-arrival consistency. The self-only control uses BCE + Dice with and without first-arrival consistency. Original Graph uses BCE + Dice with first-arrival consistency and positive-window balanced Dice + BCE with and without first-arrival consistency.

The new constraint adds first-arrival Dice, cumulative-state Dice and a soft repeated-growth penalty with coefficients 0.06, 0.06 and 0.04. These terms use valid observed prefixes and ramp up over epochs 3–6. They encode soft physical assumptions. Superiority over unconstrained models is an empirical question.

## Evaluation and files

The primary recipe maximizes mean validation IoU over the three seeds among the three proposed Graph variants. Each seed's checkpoint maximizes the equal-weight mean of AF, BA and five-day mean growth IoU on the seven validation fires. The threshold stays at 0.5. The additional comparisons are specified in `plan.json` and implemented in `data_tools/nrp/select_v2.py`. The test set has 12 fires and 121 windows. The main score gives IoU 1 when both masks are empty. Sensitivity analyses examine an empty score of 0 and days with nonempty ground truth.

- `status_train.json` tracks recent worker logs. `validation/` holds individual completed runs. A run with no validation JSON is not counted as finished.
- After all 96 runs, `all_validation.csv` summarizes all recipes and `selection.json` records the chosen IDs before testing.
- `records/` holds the selected runs' test counts. `report/primary.json` and `report/test_summary.csv` compare the chosen model with existing results in `outputs/unified_wildfire_42_43_45`. The original baseline models are not retrained.
- On NRP, the project PVC is `tang-unified-wildfire-v1`. Checkpoints are under `/workspace/study-v2/2f79f115b2d4edba/runs/<run_id>/best.pt`. The immutable training sources are embedded in `deploy/code.json`. The live source files are in `data_tools/nrp/`.
- The one-time local client `data_tools/nrp/finish_v2.py` collects results, freezes the selection and submits holdout inference. It can resume from existing records. Training continues independently on NRP if the client loses its connection.
