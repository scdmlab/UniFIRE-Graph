# Unified wildfire graph study

[中文验证结论与限制](validation_summary_zh.md)

[Results by task](report.md) and [paired estimates](paired.csv) are computed from saved event counts. Each round changes a specific message-passing rule. Compare graph variants with the self-only version of that round to isolate the effect of changing the edges. Do not attribute differences between rounds solely to edges.

## Study design

Each run uses the original 40 training fires, seven validation fires, 12 test fires and previously selected seeds 42, 43 and 45. Each observation contains 10 daily VIIRS images and three terrain layers. The model predicts current active fire, current burned area and five daily increments of burned area. These increments can be reconstructed into future cumulative area. No weather or future observations enter the model.

Each arm has the same 40-epoch optimization schedule, batch size four, window order, square symmetries, BCE plus Dice, and first-arrival regularization. The matched control still has the convolutional encoder and the complete image sequence. Its experimental graph operator uses self-loops.

| Round | Model source | Comparison with self-loops |
|---|---|---|
| r1 | [propagate_v3.py](../../data_tools/nrp/propagate_v3.py) | Heat-weighted time edges, with or without fixed spatial transport |
| r2 | [flux_v3.py](../../data_tools/nrp/flux_v3.py) | Learned pixel affinities within short or extended neighborhoods |
| r3 | [directed_v3.py](../../data_tools/nrp/directed_v3.py) | Heat, vegetation and recent surface observations, with or without two-hop directional messages for growth |
| r4 | [memory_v3.py](../../data_tools/nrp/memory_v3.py) | A daily feature encoder that prioritizes recent fire evidence or surface observations after a thermal peak |
| r5 | [refine_v3.py](../../data_tools/nrp/refine_v3.py) | Separate daily graphs for cool background and local heat, with 1, 9 or 31 pixel background window widths |
| r6 | [persistence_v3.py](../../data_tools/nrp/persistence_v3.py) | Spatial support for persistent heat, with single-pixel, 3×3 and 9×9 neighborhoods. The spatial readout feeds BA and growth only. |
| r7 | [scale_v3.py](../../data_tools/nrp/scale_v3.py) | Estimate adjustments to BA and daily growth logits from 16×16 pixel tiles connected to themselves, a 5×5 tile grid, or a shared scene node. |
| r8 | [advance_v3.py](../../data_tools/nrp/advance_v3.py) | Recurrent growth updates over 8×8 patches with terrain-weighted edges spanning zero, one or two patches in each direction. |
| r9 | [lag_v3.py](../../data_tools/nrp/lag_v3.py) | Directed temporal edges at each 4×4 patch, with self-loops, one prior day or a maximum over the preceding three days. |
| r10 | [routes_v3.py](../../data_tools/nrp/routes_v3.py) | Short temporal edges into AF and long temporal edges into BA, with or without a scene hub feeding only the growth head |
| r11 | [guard_v3.py](../../data_tools/nrp/guard_v3.py) | The same relations as r10 with gradient flow stopped at the AF and BA maps entering the growth head |
| r12 | [asymmetric_v3.py](../../data_tools/nrp/asymmetric_v3.py) | Keep AF feedback, and stop the extra BA conditioning gradient while retaining the first-arrival link to BA |

In r4, recent-activity weighting reduced BA precision on fire 24332939, while attention after the thermal peak reduced BA recall on 24332764. The r5 hypothesis is that the encoder needs two spatial references before any temporal pooling. Cool neighbors estimate the local background and hot neighbors support spatially coherent activity. All arms retain a per-pixel thermal history. Compare BA recall, precision and IoU across all seven fires and inspect both highlighted cases. The original selection criteria remain fixed.

In r5, near-neighbor BA IoU improved on five fires but AF declined for every seed. On the two fires with the smallest BA support, all rounds produced substantial false positives. The r6 spatial operator tests whether multi-day local heat clusters help separate isolated heat from persistent burning, keeping the AF prediction path free of direct spatial graph input. All arms use the same per-pixel spectral attention. The self-loop control measures the added effect of spatial support.

Across 419 training windows, consider observed pixels with the r1 heat proxy above 0.5 on at least one day. Count the days with at least four such pixels in a 9×9 neighborhood. For zero, one and multiple qualifying days, 495/2668, 79709/147382 and 923829/1075272 pixel-window pairs were labeled burned, respectively. These are descriptive training counts with overlapping observations. No labels enter the operator at inference.

The r6 local graph underpredicted five-day growth area on 24332939 (0.19 times actual) while overpredicting on 24461328 (2.18 times actual). The r7 hypothesis is that a scene-wide signal can calibrate the amount of growth. Across the 419 training windows the Pearson correlation between log(1 + newly hot pixels) and log(1 + five-day growth pixels) was 0.593, or 0.832 when averaging counts within each of 40 training fires before transforming. Newly hot means above 0.5 in either of the most recent two days and below or equal to 0.5 in the preceding eight. The model uses soft versions of the observed heat counts. It retains the same temporal pooling, parameters and local inputs in each arm. No future observations or event IDs enter the graph. Check the validation ratios and positive-only scores alongside the original screen.

The r7 hub left five-day growth at 0.16 times actual on 24332939 and raised it to 2.63 times actual on 24461328. Pooled D5 recall on validation was only 2.0% with the hub. In training, 60–63% of D2–D5 positive pixels were within eight pixels in each coordinate of the preceding day's actual increment, and 69–71.5% within 16 pixels. These counts use observed labels only for the training diagnostic. In r8 each day after D1 receives the preceding day's predicted growth from nearby patches. A soft cumulative burned state conditions the update without forcing predictions to remain within the neighborhood. The self-loop control keeps the recurrent pathway. Compare D2–D5 recall, false positives and positive-only IoU. Keep the same overall decision rule.

In r8, neither neighborhood improved mean growth IoU or pooled D5 recall. D5 area ratios on 24461328 rose from 2.52 to 4.99 or 3.39, indicating overprediction. In the training data, a 4×4 patch with repeated thermal activity was more indicative of subsequent growth than heat extrapolated toward neighboring patches. For each training fire, weight each patch by its latest peak heat multiplied by exp(4 × maximum heat over the previous three days). Divide weighted observed growth pixel counts by weighted pixel counts outside the current BA mask. This descriptive ratio exceeded the version using only current heat in 37/40 fires for D1 and 35/40 fires for D5. The r9 graph passes historical observations to the same location and does not feed predictions back into future steps. No training or validation targets enter the graph.

Design files describe candidates. A row counts as complete only when the corresponding JSON exists and passes verification. Training weights are on the NRP volume `tang-unified-wildfire-v1` under `/workspace/study-v3/<plan-id>/runs/<run-id>/best.pt`. The frozen training source for each deployed round is the first object in its `val-a100.json`. Checkpoint and protocol IDs must match before resuming.

### Why test different relations in each task head?

The three-day r9 graph improved AF by 0.344 percentage points but reduced BA by 0.118. Its positive-target growth gain reversed when fire 24332704 was omitted. A leave-one-fire-out sensitivity check on the existing validation counts found a positive gain in AF for r9 lag_three, BA for r1 prop_temporal and growth for r7 scale_hub under every single-fire omission. This check recalculates scores without refitting models. It is an exploratory observation from the same seven fires.

Round 10 tests whether restricting each relation to the corresponding task can avoid the losses seen when sharing them. The time arm uses the two temporal relations, the full arm also adds the scene hub. Every arm predicts AF and BA before growth, and the growth objective can update both earlier heads. No previous model checkpoint or ensemble is used. All selection criteria and seeds stay fixed. Additional permutations of these relations on the same validation fires would provide little independent evidence.

### Does gradient feedback erode the temporal gains?

In r10, the growth-only scene hub improved mean front IoU by 0.34 percentage points over the time arm, while AF and BA fell by 0.27 and 0.33 points. One possible explanation is interference during training. Round 11 holds the forward predictions identical at fixed weights and blocks only the return gradient through the two maps and their pooled versions. The encoder, first-arrival supervision and graph inputs remain shared. The self, time and full arms all receive this change. Check the within-round screen first, then compare full minus time in r11 versus r10 for all three tasks. Check absolute performance against r10 to distinguish a stronger model from a weaker matched control. Epoch selection and gradients through the shared encoder can also change the outcome.

### Separating two paths into BA

With both conditioning gradients blocked, r11 full relative to r10 full lost 0.192 percentage points on AF and gained 0.180 on BA. Its absolute positive-target score was almost unchanged at 0.45530 versus 0.45537. The large change in relative positive-target gain arose mainly from the control, and the original comparison also depends on two empty horizons in the r11 control. Blocking both paths did not produce a better model.

Only BA already receives forecast supervision directly through the arrival loss. Round 12 checks the hypothesis that keeping this path and the AF feedback, while suppressing the additional growth-to-BA conditioning gradient, may retain the gains of both. Compare the absolute AF and BA scores against r10 and r11, plus the unchanged within-round screen. Do not select using the test split or relax the threshold. The existing observations provide no independent basis for a wider search over gradient strength.

## Selection

The device field of an individual validation result records the finishing GPU. In r9, seed 42 of lag_three ran epochs 1–8 on an A10 and 9–40 on an A100. The [handoff record](r9/handoff.json) documents the complete history and selected epoch.

A candidate passes the validation screen when the mean gain is at least 0.010 IoU, at least two seeds improve, the gain stays positive with empty unions scored as zero, and gain on positive targets is at least 0.005. These are practical screening thresholds. They are separate from statistical significance. The validation choice is recorded even if no candidate passes. Check the `met` field before testing. Report both positive and negative experiments.

Each round's `val_comparison.json` holds per-seed, per-event and per-horizon differences. Validation guides adaptation. The test split has been examined in prior studies, so confirmatory evidence would require additional unseen fires.
