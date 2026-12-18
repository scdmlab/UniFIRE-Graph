# 模型实现、验证记录与检查点位置

从 28 个本地作业包读取计划与源码，逐项重算 SHA-256，375 项代码或笔记本引用全部与各自计划一致，去重后有 63 份不同内容。其中 317 项在 data_tools/nrp 下有同名文件，统一换行后也与封包文本一致。多个版本会复用基础实现。有些入口脚本由提交程序即时生成，完整文本在作业包的 items[0].data 中。

[检查点清单](checkpoint_index.csv) 收录本夜 462 次正式拟合和 60 个历史参照检查点，另列 3 条共用 V9 Focus 权重的 V11 Local 校准记录。逐一核对六时长、选模和适用的折外记录共用的摘要与轮次。凡计划带 initial，按来源计划、种子和适用的折号追溯至原始记录，核对摘要及已登记的路径。

**路径依据归档程序推导。** worker_path 是 NRP 训练容器挂载卷内的位置，这些路径不在本地电脑上。摘要来自已导出的计数记录。此次没有重新读取集群上的权重二进制文件，不能保证当前仍可下载。

## 如何定位一行结果

1. 由下表进入版本计划和模型源码。入口链接指向当时的作业包，使用显示的键可找到对应脚本。
2. 在清单中按 version、arm、seed 过滤，分折研究还要指定 fold。例如 V23 的 fire、种子 42 对应 42_fire。V23 的结构继承 V20，V23 文件主要控制 AF 的更新时点。
3. 在 outputs 下的 output_dir 中按 val 或 oof 查找 run_id 加下划线和两位天数的 JSON 文件。例如 [42_fire 的十天开发结果](../unified_wildfire_v23/val/42_fire_10.json)。val 是选模事件，oof 是对应折中未参与训练或选模的事件。
4. 初始权重列可关联另一行 sha256。V18 仅收录正式 A100 结果，四条复跑路径有额外目录。V6 Review 仅列复用的 noarrival，V9 仅列 Focus，V11 仅列 Local。

| 版本计划 | 核心实现 | 封包中的入口 | 引用数 | 清单行数 |
| --- | --- | --- | --- | --- |
| [V6](../unified_wildfire_v6/plan.json) | [universal_v6.py](../../data_tools/nrp/universal_v6.py) | [worker_v6.py](../unified_wildfire_v6/a100.json) | 10 | 15 |
| [V6_review](../unified_wildfire_v6_review/plan.json) | [universal_v6.py](../../data_tools/nrp/universal_v6.py) | [worker_review.py](../unified_wildfire_v6_review/a100.json) | 12 | 3 |
| [V8](../unified_wildfire_v8/plan.json) | [universal_v8.py](../../data_tools/nrp/universal_v8.py) | [worker_v8.py](../unified_wildfire_v8/val.json) | 11 | 6 |
| [V9](../unified_wildfire_v9/plan.json) | [universal_v9.py](../../data_tools/nrp/universal_v9.py) | [worker_v9.py](../unified_wildfire_v9/val.json) | 13 | 3 |
| [V11](../unified_wildfire_v11/plan.json) | [support_v11.py](../../data_tools/nrp/support_v11.py) | [worker_v11.py](../unified_wildfire_v11/val.json) | 14 | 3 |
| [V12](../unified_wildfire_v12/plan.json) | [universal_v12.py](../../data_tools/nrp/universal_v12.py) | [worker_v12.py](../unified_wildfire_v12/val.json) | 12 | 15 |
| [V13](../unified_wildfire_v13/plan.json) | [universal_v13.py](../../data_tools/nrp/universal_v13.py) | [worker_v13.py](../unified_wildfire_v13/val.json) | 12 | 9 |
| [V14](../unified_wildfire_v14/plan.json) | [universal_v14.py](../../data_tools/nrp/universal_v14.py) | [worker_v14.py](../unified_wildfire_v14/val.json) | 13 | 9 |
| [V15](../unified_wildfire_v15/plan.json) | [universal_v15.py](../../data_tools/nrp/universal_v15.py) | [worker_v15.py](../unified_wildfire_v15/val.json) | 12 | 9 |
| [V16](../unified_wildfire_v16/plan.json) | [universal_v16.py](../../data_tools/nrp/universal_v16.py) | [worker_v16.py](../unified_wildfire_v16/val.json) | 13 | 15 |
| [V17](../unified_wildfire_v17/plan.json) | [universal_v17.py](../../data_tools/nrp/universal_v17.py) | [worker_v17.py](../unified_wildfire_v17/val.json) | 13 | 18 |
| [V18](../unified_wildfire_v18/plan.json) | [universal_v18.py](../../data_tools/nrp/universal_v18.py) | [worker_v18.py](../unified_wildfire_v18/val.json) | 12 | 18 |
| [V19](../unified_wildfire_v19/plan.json) | [universal_v19.py](../../data_tools/nrp/universal_v19.py) | [worker_v19.py](../unified_wildfire_v19/val.json) | 12 | 18 |
| [V20](../unified_wildfire_v20/plan.json) | [universal_v20.py](../../data_tools/nrp/universal_v20.py) | [worker_v20.py](../unified_wildfire_v20/val.json) | 17 | 21 |
| [V21](../unified_wildfire_v21/plan.json) | [universal_v8.py](../../data_tools/nrp/universal_v8.py) | [worker_v21.py](../unified_wildfire_v21/val.json) | 13 | 30 |
| [V22](../unified_wildfire_v22/plan.json) | [universal_v20.py](../../data_tools/nrp/universal_v20.py) | [worker_v22.py](../unified_wildfire_v22/val.json) | 19 | 60 |
| [V23](../unified_wildfire_v23/plan.json) | [universal_v23.py](../../data_tools/nrp/universal_v23.py) | [worker_v23.py](../unified_wildfire_v23/val.json) | 18 | 12 |
| [V24](../unified_wildfire_v24/plan.json) | [universal_v24.py](../../data_tools/nrp/universal_v24.py) | [worker_v24.py](../unified_wildfire_v24/val.json) | 12 | 9 |
| [V25](../unified_wildfire_v25/plan.json) | [universal_v8.py](../../data_tools/nrp/universal_v8.py) | [worker_v25.py](../unified_wildfire_v25/val.json) | 14 | 30 |
| [V26](../unified_wildfire_v26/plan.json) | [universal_v20.py](../../data_tools/nrp/universal_v20.py) | [worker_v26.py](../unified_wildfire_v26/val.json) | 20 | 60 |
| [V27](../unified_wildfire_v27/plan.json) | [universal_v27.py](../../data_tools/nrp/universal_v27.py) | [worker_v27.py](../unified_wildfire_v27/val.json) | 12 | 9 |
| [V28](../unified_wildfire_v28/plan.json) | [universal_v28.py](../../data_tools/nrp/universal_v28.py) | [worker_v28.py](../unified_wildfire_v28/val.json) | 12 | 15 |
| [V29](../unified_wildfire_v29/plan.json) | [universal_v27.py](../../data_tools/nrp/universal_v27.py) | [worker_v29.py](../unified_wildfire_v29/val.json) | 15 | 45 |
| [V30](../unified_wildfire_v30/plan.json) | [universal_v30.py](../../data_tools/nrp/universal_v30.py) | [worker_v30.py](../unified_wildfire_v30/val.json) | 12 | 15 |
| [V31](../unified_wildfire_v31/plan.json) | [universal_v6.py](../../data_tools/nrp/universal_v6.py) | [worker_v31.py](../unified_wildfire_v31/val.json) | 13 | 30 |
| [V32](../unified_wildfire_v32/plan.json) | [universal_v32.py](../../data_tools/nrp/universal_v32.py) | [worker_v32.py](../unified_wildfire_v32/val.json) | 12 | 9 |
| [V33](../unified_wildfire_v33/plan.json) | [universal_v33.py](../../data_tools/nrp/universal_v33.py) | [worker_v33.py](../unified_wildfire_v33/val.json) | 12 | 9 |
| [V34](../unified_wildfire_v34/plan.json) | [universal_v30.py](../../data_tools/nrp/universal_v30.py) | [worker_v34.py](../unified_wildfire_v34/val.json) | 15 | 30 |

[核查程序](../../data_tools/nrp/night_sources.py) · [正式训练计数](NIGHT_ARCHIVE.md)
