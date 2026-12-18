# Wildfire sensitivity analysis

Post hoc sensitivity analysis after observing degenerate predictions from separate progression models. Keep the original validation-selected recipes fixed and recompute all reported scores over the retained runs. Subset validation ranks can differ.

Training seeds in this analysis are 42, 43, 45. The data split and event bootstrap keep their original randomization.

- `main-holdout-v1/publication/` contains the 360 validation records and the 63 retained holdout checkpoints' results. The raw counts retain their source plan ID. The subset plan has a separate digest.
- `paired_test_summary.json` compares joint and independent Graph systems trained separately from the main matrix with BCE + Dice and no physics terms. Per-seed differences follow the order above. Positive differences favor joint training. The intervals resample test fires with the retained seeds fixed.
- `final-results/paired_test_counts.json` contains the paired event counts. The 12 training runs behind them include one joint model and three single-task models per seed.
- `input/inventory.csv` preserves the run numbers and status at the Colab handoff. The final validation results record the completing platform.
