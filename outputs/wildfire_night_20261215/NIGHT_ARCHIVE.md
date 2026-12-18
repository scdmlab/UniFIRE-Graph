# 夜间实验的训练与存档核对

已完成 20 轮，正式统计 462 次拟合，2,772 份选模记录与 1,710 份折外记录，共 4,482 份。每次拟合的六种输入时长共用同一检查点。每个分折单独训练，每份记录包含同一输入时长下多个火场和全部七个输出。不能按时长或输出通道重复累计训练次数。

训练计时器相加约 10.81 小时。多个作业并行，且计时器不含全部排队、数据缓存和导出耗时。此值不能换算成实际墙钟时间、占卡时长或计费时间。每组按训练日志中的 elapsed 去重一次。

| 版本与分析 | 每次轮数 | 拟合 | 选模记录 | 折外记录 | 中位秒/拟合 | 累计分钟 | 计划 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [V15](../unified_wildfire_v15/analysis_zh.md) | 12 | 9 | 54 | 0 | 37.6 | 5.81 | [db30257fe7a29353](../unified_wildfire_v15/plan.json) |
| [V16](../unified_wildfire_v16/analysis_zh.md) | 12 | 15 | 90 | 0 | 46.0 | 11.37 | [d38931d762682231](../unified_wildfire_v16/plan.json) |
| [V17](../unified_wildfire_v17/analysis_zh.md) | 12 | 18 | 108 | 0 | 43.7 | 13.49 | [c1c93368fd8f070b](../unified_wildfire_v17/plan.json) |
| [V18](../unified_wildfire_v18/analysis_zh.md) | 12 | 18 | 108 | 0 | 47.3 | 13.65 | [37704b4b2b1199de](../unified_wildfire_v18_a100/plan.json) |
| [V19](../unified_wildfire_v19/analysis_zh.md) | 12 | 18 | 108 | 0 | 38.8 | 12.63 | [e2813e99a3d9b2a7](../unified_wildfire_v19/plan.json) |
| [V20](../unified_wildfire_v20/analysis_zh.md) | 12 | 21 | 126 | 0 | 61.7 | 20.95 | [f7f4ae7d661dfa80](../unified_wildfire_v20/plan.json) |
| [V21](../unified_wildfire_v21/analysis_zh.md) | 40 | 30 | 180 | 180 | 126.1 | 66.40 | [33fbbfbead008989](../unified_wildfire_v21/plan.json) |
| [V22](../unified_wildfire_v22/analysis_zh.md) | 12 | 60 | 360 | 360 | 47.5 | 48.81 | [ddf4933bb6cc1f64](../unified_wildfire_v22/plan.json) |
| [V23](../unified_wildfire_v23/analysis_zh.md) | 12 | 12 | 72 | 0 | 60.7 | 12.65 | [bd479ca999d7ed76](../unified_wildfire_v23/plan.json) |
| [V24](../unified_wildfire_v24/analysis_zh.md) | 40 | 9 | 54 | 0 | 140.0 | 21.34 | [71b90a978d49302e](../unified_wildfire_v24/plan.json) |
| [V25](../unified_wildfire_v25/analysis_zh.md) | 40 | 30 | 180 | 180 | 104.1 | 52.03 | [9806ccb86b2ca047](../unified_wildfire_v25/plan.json) |
| [V26](../unified_wildfire_v26/analysis_zh.md) | 12 | 60 | 360 | 360 | 41.8 | 42.75 | [b7417cc68b2a40b8](../unified_wildfire_v26/plan.json) |
| [V27](../unified_wildfire_v27/analysis_zh.md) | 40 | 9 | 54 | 0 | 148.4 | 22.90 | [a117ef4e6f03f05f](../unified_wildfire_v27/plan.json) |
| [V28](../unified_wildfire_v28/analysis_zh.md) | 12 | 15 | 90 | 0 | 37.8 | 10.47 | [965bcab5679947d2](../unified_wildfire_v28/plan.json) |
| [V29](../unified_wildfire_v29/analysis_zh.md) | 40 | 45 | 270 | 270 | 111.4 | 89.73 | [69b29a158dcdf6fd](../unified_wildfire_v29/plan.json) |
| [V30](../unified_wildfire_v30/analysis_zh.md) | 40 | 15 | 90 | 0 | 163.8 | 42.63 | [ec2304c0205b83c5](../unified_wildfire_v30/plan.json) |
| [V31](../unified_wildfire_v31/analysis_zh.md) | 40 | 30 | 180 | 180 | 97.2 | 51.32 | [ab675f7a143a43fe](../unified_wildfire_v31/plan.json) |
| [V32](../unified_wildfire_v32/analysis_zh.md) | 40 | 9 | 54 | 0 | 152.2 | 23.35 | [7d909efa8ec687ed](../unified_wildfire_v32/plan.json) |
| [V33](../unified_wildfire_v33/analysis_zh.md) | 40 | 9 | 54 | 0 | 153.9 | 23.35 | [41f888c23c97194d](../unified_wildfire_v33/plan.json) |
| [V34](../unified_wildfire_v34/analysis_zh.md) | 40 | 30 | 180 | 180 | 117.9 | 63.04 | [1a2e9abdb160f646](../unified_wildfire_v34/plan.json) |

## 口径

- 只统计本夜新训练且已分析完成的项目。历史参照、V11 的输出校准、CPU 干预和复用的 V6、V8 对照不计作新训练。
- V18 原混合设备结果中有 4 次 RTX 3090 拟合的冻结通道与 A100 不同。正式统计采用 14 份原 A100 结果加 4 份同协议 A100 重训。4 次被替代的拟合与 24 份原验证记录另行保留，不计入上表。详见 [设备核查](../unified_wildfire_v18_a100/device_audit.json)。
- 所列每次训练均核对了计划与提交标识、分组、种子、时长、检查点、设备与计时器。检查点文件摘要互异，部分模型在同一开发集给出完全相同的统计计数。见 [原七场总表](DEVELOPMENT_MATRIX.md)。不同权重文件和重复训练均不代表独立数据。
- 选模记录指用于选定模型的验证分组最终记录。分折中的选模与折外记录严格分开，不能将两者合在一起做排名。

[存档核对程序](../../data_tools/nrp/night_archive.py)
