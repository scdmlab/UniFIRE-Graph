# 本轮实验运行记录

计划 `e9bbe2498c52ebbe` 由 [plan.json](plan.json) 和 [bundle.json](bundle.json) 固定。只读输入为原数据卷和经 SHA-256 验证的 34 场冻结数据。结果卷为 `tang-wf-v27-confirm-20261216`，结果在 `/results/e9bbe2498c52ebbe/`。不改动其他计划、原归档或论文。

八个单卡作业共用结果卷的互斥锁。2A 和 2B 共 34 个结果包齐备后进入 2C。2C 按 v35.center、v35.point、v35.uniform、v6.space 及其余配置排序。全部 480 次均收齐后再进入探索性诊断与拟合。不得用探索性结果改变选模。

## 进度与恢复

本机收集器每三分钟读取本轮结果，状态与日志分别见 [status.json](status.json)、[collector.log](collector.log) 和 [collector.err](collector.err)。在本机休眠、网络中断或收集器退出时，集群队列独立运行。每个训练作业有 24 小时时限。若作业失败或超时，先核对结果卷、原作业和实际配额，无需重提仍在排队的作业。

在项目根目录下查看本次作业和本地收集器。

```powershell
kubectl --context nautilus -n scdmlab get pods -l scdmlab/member=tang,study=e9bbe2498c52ebbe
Get-Process -Id (Get-Content outputs/wildfire_v27_confirm_20261216/collector.pid)
```

仅在收集器已退出且需要恢复时，运行 `python -B -X utf8 data_tools/nrp/confirm_sync.py --watch`。该命令不重交训练作业。它会收取计数和三个指定检查点，生成表格，全部原始包齐备且有空余配额时提交一次仅用于 E2 的单卡 A100 补充推理。补充推理已封存为 [e2_rescore.json](e2_rescore.json)。所有包、检查点和 E2 补充评估齐备后收集器自动退出。离线重算已有包使用 `--local`，不要同时运行多个收集器。

## 记录格式

- [fits.csv](fits.csv) 的 initial_sha256、final_sha256 和 evaluated_sha256 分别为初始化、第 40 轮和实际评估权重的哈希。按键名排序，依次写入键名、形状、数据类型组成的元组字符串和张量连续字节。checkpoint_sha256 为实际检查点文件的字节哈希。elapsed 以秒计。
- [checkpoints.csv](checkpoints.csv) 列出事先指定的三个文件。案例脚本可按原方式读取 model 字段，v35.center 应使用 universal_v35.Universal("center")，v6.space 使用 universal_v6.Universal("space")。原案例脚本未改动。
- [comparisons.csv](comparisons.csv) 的 P、M 项仅来自预注册的对应阶段。其余为描述性结果。7 groups 是 12 场的时空重叠敏感性分析，抽组后按火场等权。空白 Holm 值表示家族尚不完整或比较不属于该家族。
