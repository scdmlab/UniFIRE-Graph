# Wildfire holdout results

The frozen plan selected 130 trained checkpoints from 720 validation records. The shared validation-selected physics-informed recipe used `bce_dice` with `both`. The validation selection ranked recipes with at least one constraint. The fixed-loss ablations compare these against unconstrained supervision on holdout. All checkpoint comparisons use the same 12 fire events and five seeds (42 through 46).

## Tables

- `common_recipe_architectures.csv` compares the six architectures under the common recipe.
- `validation_selected_architectures.csv` reports each architecture under its own validation-selected recipe.
- `fixed_loss_physics_ablation.csv` crosses the shared base loss with all four physics settings for each architecture.
- `paired_effects.csv` reports Graph minus No-Graph and each physics setting minus no physics, at matched loss, event and seed. The unadjusted 95% percentile intervals use 10,000 event bootstrap samples, averaging the five fixed seeds within each event. Positive-seed counts cover five seeds.
- `scores_by_seed.csv` and `scores_by_event.csv` retain the disaggregated results. The validation CSVs, frozen plan, event manifest and per-row pixel areas document selection and inputs.

## Metrics

The probability threshold is 0.5. The seven channels are active fire, cumulative burned area, and new burned area on days 1 through 5. Each event contributes equally after pooling its valid-pixel counts across windows. The three-task IoU averages active-fire IoU, burned-area IoU and the mean of the five progression IoUs. An empty prediction and empty truth give IoU 1. An undefined precision or recall is excluded from its macro average. Burned-area error is predicted area minus reference area, computed per window on valid pixels and averaged within events. Absolute error is computed before averaging.

Boundary F1 uses interior foreground boundaries inferred from valid foreground/background neighbours and a tolerance of one pixel in Euclidean grid distance. Four orthogonal neighbours qualify. Absent crop neighbours and nodata do not create edges. If both event-level boundary counts are empty, F1 is 1. On the test grids, one grid step is approximately 245–307 m east–west or 374–375 m north–south. Burned-area and false-positive area are expressed in hectares using WGS84 geodesic areas for each raster row. False-positive area on no-growth days averages over valid event-window/horizon pairs with an empty observed growth mask. An event without such a window is omitted for that horizon.

## Raw data and verification

`holdout_raw_events.json.gz` contains the per-checkpoint, per-event counts. Each confusion-count row is ordered TP, FP, FN. Each progression boundary row is ordered matched predicted, total predicted, matched reference and total reference. The five reconstructed cumulative burned-area rows use the same TP/FP/FN ordering. Area and no-growth fields contain sums and window counts. The SHA-256 digest of the decompressed export is `063d41f7eba2fe18789d079d71000cdb438c480840faaa74033621ba04e5fd67`. File-level hashes are in `SHA256SUMS`.
