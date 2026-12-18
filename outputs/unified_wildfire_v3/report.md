# Wildfire graph comparison

Only complete sets of seeds 42, 43 and 45 enter the table. Each row is paired with the self-only version of its own model. All variants keep the temporal image stack and the convolutional network. Gains are in percentage points.

| Round | Split | Model | IoU | AF | BA | D1–5 | Gain (pp) | Positive-only gain (pp) | Seeds improved | Fires improved |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r1 | val | prop_self | 0.45472 | 0.68715 | 0.62057 | 0.05645 | — | — | — | — |
| r1 | val | prop_temporal | 0.45736 | 0.68784 | 0.62753 | 0.05672 | +0.264 | +0.264 | 3/3 | 6/7 |
| r1 | val | prop_spread | 0.45471 | 0.68604 | 0.62325 | 0.05485 | -0.001 | -0.008 | 2/3 | 4/7 |
| r2 | val | flux_self | 0.45220 | 0.67274 | 0.63051 | 0.05334 | — | — | — | — |
| r2 | val | flux_short | 0.45328 | 0.67455 | 0.63436 | 0.05092 | +0.108 | +0.094 | 2/3 | 4/7 |
| r2 | val | flux_wide | 0.45417 | 0.66824 | 0.63248 | 0.06179 | +0.198 | -0.130 | 2/3 | 4/7 |
| r3 | val | directed_self | 0.45421 | 0.67861 | 0.61455 | 0.06949 | — | — | — | — |
| r3 | val | directed_time | 0.46737 | 0.67554 | 0.61814 | 0.10844 | +1.316 | +0.046 | 2/3 | 5/7 |
| r3 | val | directed_space | 0.45637 | 0.68086 | 0.61561 | 0.07265 | +0.216 | +0.232 | 1/3 | 4/7 |
| r4 | val | memory_self | 0.44992 | 0.66147 | 0.63216 | 0.05613 | — | — | — | — |
| r4 | val | memory_recent | 0.44864 | 0.66327 | 0.62640 | 0.05623 | -0.128 | -0.122 | 1/3 | 3/7 |
| r4 | val | memory_after | 0.44900 | 0.66339 | 0.62672 | 0.05690 | -0.092 | -0.087 | 1/3 | 3/7 |
| r5 | val | refine_self | 0.45207 | 0.67887 | 0.61868 | 0.05866 | — | — | — | — |
| r5 | val | refine_near | 0.45332 | 0.67532 | 0.62765 | 0.05700 | +0.125 | +0.113 | 2/3 | 2/7 |
| r5 | val | refine_regional | 0.44978 | 0.67412 | 0.61829 | 0.05694 | -0.229 | -0.243 | 0/3 | 1/7 |
| r6 | val | persist_self | 0.46016 | 0.68635 | 0.62259 | 0.07155 | — | — | — | — |
| r6 | val | persist_local | 0.45978 | 0.68368 | 0.62531 | 0.07036 | -0.038 | -0.049 | 2/3 | 3/7 |
| r6 | val | persist_cluster | 0.45411 | 0.68555 | 0.60834 | 0.06846 | -0.605 | -0.624 | 1/3 | 2/7 |
| r7 | val | scale_self | 0.44833 | 0.66942 | 0.62646 | 0.04909 | — | — | — | — |
| r7 | val | scale_grid | 0.44849 | 0.67030 | 0.62747 | 0.04769 | +0.016 | +0.009 | 1/3 | 3/7 |
| r7 | val | scale_hub | 0.44841 | 0.67093 | 0.62082 | 0.05348 | +0.008 | +0.029 | 2/3 | 4/7 |
| r8 | val | advance_self | 0.45253 | 0.66925 | 0.63154 | 0.05679 | — | — | — | — |
| r8 | val | advance_near | 0.45219 | 0.66936 | 0.63298 | 0.05422 | -0.034 | -0.044 | 2/3 | 3/7 |
| r8 | val | advance_far | 0.45204 | 0.66748 | 0.63352 | 0.05511 | -0.049 | -0.051 | 1/3 | 2/7 |
| r9 | val | lag_self | 0.44919 | 0.67027 | 0.62644 | 0.05084 | — | — | — | — |
| r9 | val | lag_one | 0.44987 | 0.67309 | 0.62799 | 0.04853 | +0.068 | +0.058 | 2/3 | 5/7 |
| r9 | val | lag_three | 0.45065 | 0.67371 | 0.62527 | 0.05297 | +0.146 | +0.160 | 2/3 | 4/7 |
| r10 | val | routes_self | 0.44705 | 0.66739 | 0.62249 | 0.05126 | — | — | — | — |
| r10 | val | routes_time | 0.45473 | 0.67701 | 0.63737 | 0.04980 | +0.768 | +0.759 | 3/3 | 6/7 |
| r10 | val | routes_full | 0.45388 | 0.67435 | 0.63408 | 0.05320 | +0.683 | +0.693 | 3/3 | 6/7 |
| r11 | val | guard_self | 0.45160 | 0.67308 | 0.61887 | 0.06284 | — | — | — | — |
| r11 | val | guard_time | 0.45447 | 0.67452 | 0.63149 | 0.05740 | +0.288 | +0.624 | 3/3 | 5/7 |
| r11 | val | guard_full | 0.45380 | 0.67243 | 0.63588 | 0.05309 | +0.221 | +0.907 | 2/3 | 5/7 |
| r12 | val | asym_self | 0.45051 | 0.67192 | 0.62680 | 0.05281 | — | — | — | — |
| r12 | val | asym_time | 0.45367 | 0.67066 | 0.63832 | 0.05203 | +0.316 | +0.313 | 3/3 | 5/7 |
| r12 | val | asym_full | 0.45322 | 0.67310 | 0.63446 | 0.05211 | +0.271 | +0.276 | 3/3 | 5/7 |

## Verified records

- r1 val   9/9   [35479bd2ed913efd](r1/plan.json)
- r2 val   9/9   [0ade7c2fa11dbee2](r2/plan.json)
- r3 val   9/9   [84c4e088b7e79724](r3/plan.json)
- r4 val   9/9   [0fe5b1ef26138675](r4/plan.json)
- r5 val   9/9   [5a9db3d3802019b7](r5/plan.json)
- r6 val   9/9   [705e6994a333142a](r6/plan.json)
- r7 val   9/9   [a4334cbbfd84a0dc](r7/plan.json)
- r8 val   9/9   [3cc6b46cced77d04](r8/plan.json)
- r9 val   9/9   [1fd49dfb2881f017](r9/plan.json)
- r10 val   9/9   [97f429cb1d45b4b9](r10/plan.json)
- r11 val   9/9   [726dce97b820e900](r11/plan.json)
- r12 val   9/9   [7ca415e1b5127cec](r12/plan.json)

[Single-fire sensitivity](sensitivity.csv) recomputes validation gains on positive targets after omitting each fire in turn. Models are not refit. The CSV gives absolute IoU differences, with all fires included in rows marked 'none'.

The headline IoU weights the three tasks equally. Daily increments receive equal weight within the fire-front task. Empty unions score one. The positive-only check excludes fires with empty target support separately for each output.

This is an adaptive validation study. The seven validation fires guide model design. The three seeds were selected in earlier work. The 12 test fires were used in prior studies. Paired intervals in [paired.csv](paired.csv) resample fires and leave seeds fixed. They do not adjust for model selection.
