# 2026 年 12 月 15 日夜间实验

用户准备睡约六小时，要求每个版本完成后自行分析并迭代，优先准确性。芝加哥当地时间 03:12 开始，08:47 后不再新开训练，09:12 左右完成收尾。当前聊天的设备端心跳任务 ID 为 7d82dbc1-fb5a-4e36-a248-b74712b51af2。到时检查现有作业，交付结果并暂停这一个心跳。用户另有安排时遵从最新请求。

## 接续工作

1. 从项目根目录查看当地时间、`outputs/wildfire_night_20261215/LOG.md` 和 `outputs/unified_wildfire_v{版本号}` 的 plan、submitted、status_val、decision、report_zh 和 analysis_zh。用数字排序版本号。只处理本项目。已开始的版本先查状态，已完成的版本跳过训练。工作交叠时依赖唯一版本号、固定哈希和 NRP 真实状态防重。主机休眠或登录中断后优先恢复采集。
2. 运行 `python -B data_tools/nrp/overnight.py collect 15`，将 15 换成当前版本。命令只读 NRP 日志，写本地结果。可加 `--watch` 等本轮完成，避免多个本地收集进程同时写文件。kubectl 需要网络和沙箱外执行权限，使用平台的正常权限流程。先查状态再处理失败。只在记录完整、训练集指纹匹配、每个种子六个时长共用一份权重且冻结通道的三项计数全部复核成功后出报告。重新计算已下载的结果可运行 `python -B data_tools/nrp/report_overnight.py 15`。
3. 按本轮假设解释逐任务、逐火场、逐种子、逐时长的结果。写入该版本输出目录 `analysis_zh.md`，并在夜间日志里逐轮追加时间、版本、训练数、变更、证据、结论、下一步和相对链接。保存失败结果和异常。若发现方法问题，修复后用新版本重跑受影响实验并注明原因。不要覆盖已提交的版本。
4. 根据已有证据独立决定下一步，只在有明确可检验的变化时训练。用 `data_tools/nrp/design_v15.json` 和 `universal_v15.py` 作为接口示例，为下一版本新增独立的 design_vN.json 与 universal_vN.py。先记录为什么做、预期现象、可否证条件及风险。设计与上一轮有实质差异的有向图、时空连接或针对性对照。优先解决真实增长命中率、空火场误报、短时长掉点或模型相对同参数对照无优势的问题。保持相同输入、种子和对照。不能靠只保留好看的种子、单独挑选每个时长的模型或重复试阈值提高分数。
5. `python -B data_tools/nrp/overnight.py prepare 16 --lanes 3` 在本地检查六时长、前向反向、冻结输出、参数量和初始一致性，并生成不可变的计划与作业。把 16 换成目标版本。通用脚本适用于 V8 冻结骨干和可训练 residual 接口。可在 design 的 extra_files 中声明额外的源文件。若新研究问题需要改动训练流程，另建启动脚本和相应验证，保持数据、目标、旧版及公平对照不变。为新图另做单元测试，如边界防绕回、时间因果、方向反转、守恒或空间对称性，核对参数之外的信息来源也相同。
6. 用 `python -B data_tools/nrp/overnight.py submit 16` 提交。每轮默认 3 个单卡作业，任务队列有互斥锁、按轮次恢复、有效期限和自动退出。提交前脚本检查当前配额及活跃任务。只允许 nautilus 上 scdmlab 命名空间、scdmlab/member=tang、night=wf-20261215 的本项目作业，使用 tang-unified-wildfire-v1 卷。每个版本独立的 /workspace/study-vN/计划指纹 目录。所有项目合计最多 8 张 GPU，不动别的项目和既有重训结果。无需为了用满额度额外开空作业。A100 暂无空位时检查队列，只能对尚未分配的本轮请求使用通用 GPU 替补，先确认旧请求已暂停且无活动 Pod，不能同时保留两个在排或运行的请求。必要时参考 backfill_v12.py 的方法，不能直接运行该旧版脚本。部分提交失败后核查实际作业，只恢复缺项。切勿重复训练或改写真实结果。

## 队列维护

V18 的 4 个 RTX 3090 任务均未通过冻结计数一致性检查，已按硬件整组在 A100 上复核。此后要求与 V8 逐项一致的实验保留 A100 排队，不再向尚未验证数值一致性的设备切换。不要中断运行中的作业。V18 请使用 `outputs/unified_wildfire_v18_a100` 的报告，原始混合硬件记录只供审计。重算 V18 用 `python -B data_tools/nrp/report_overnight.py 18 --root outputs/unified_wildfire_v18_a100`，不重新从原始目录汇总。

当某版本全部验证记录已经收齐并生成 decision.json 后，查看该版本的 status_val.json。若还有从未分配的 Pending 请求，执行 `python -B data_tools/nrp/overnight_queue.py release 16` 暂停多余排队请求，复查状态。对于有节点的 worker 等其自行结束，不需要删除任何作业、结果或配置。V16 已有一个请求转入通用队列，收尾时注意这一步。

## 科学判断

- 仅使用训练与验证数据。本夜没有按测试表现选择版本的步骤。三种子为 42、43、45，历史上经过筛选。7 场验证火灾被重复使用，所有结论均属探索性。训练集 40 场与验证集 7 场，同一历史窗口截止日，共 6 个长度，3 个任务，无气象输入。保留原有的 75% 六时长平均与 25% 十天综合分的检查点规则，并标明继续训练与从头训练之间的区别。
- 逐轮给出相对 V8 Message、V11 Local、同参数 node、uniform 的配对结果。检查正例 FFPM、D1–D5 与零增长火场误报。以六时长综合为主，同时核对 10 天、赢几个长度、种子方向、逐场剔除的敏感性和新增消息的贡献。对 V8 有微小提升但与 uniform 相近时，不作为图模块的明确突破。若主要改善单个任务，独立报告，不替换原稿模型。
- V12–V14 总结在 `outputs/graph_v12_v14_validation_zh.md`。V15 训练 3 组，每组 3 个种子，固定 AF、BA。通过观测期的热异常位移构造时间有向边。若有收益应区分方向、地形、传播距离与额外特征的各自作用。若预测几乎不变，先诊断分支是否有梯度、是否已经饱和、验证集最优轮次、图输入量级和任务损失，不要无依据地增加复杂度。若不存在有根据的下一轮训练，转做稳健性复核、成对分析和复现性检查。
- 总结保存在 `outputs/wildfire_night_20261215/SUMMARY.md`，列出所有完成及未完成的版本、主指标与对照差异、改进与退化、检查结果和推荐。收尾前用本轮标签检查实际集群状态，报告任何未退出的工作，停止创建新的 GPU 任务。既有论文和历史记录保持原样。

## V21 训练池内部的五折图对照

1. 先完成 V20 的验证与分析，检查所有在排名额。V21 针对 V8 Message 与 Point 之间的增量图边。仅改变训练集内部按事件划分的折，保留原验证集作为选模依据。按照同一折内的输入顺序与锚点拟合 32 场，另 8 场的折外预测仅在该折选定检查点后计算。不得把折外结果作为调参依据。未重新训练旧的常规基线。后续若需确认新版在这些折上的行为，应先固定要复核的版本及对照。
2. V21 与普通附加分支训练不同。用 `python -B data_tools/nrp/fold_study_overnight.py check` 在内存检查，用 `python -B data_tools/nrp/fold_study_overnight.py prepare --lanes 6` 生成计划。准备前确认名额，有需要可减少至 4 个请求。沿用 `python -B data_tools/nrp/overnight.py submit 21` 的配额检查、内含的 08:47 提交截止以及对重复作业的保护。30 次全量轮次的折内训练，单作业最长 90 分钟，队列完成自动提前退出。
3. V21 **采集**必须使用 `python -B data_tools/nrp/fold_study_overnight.py collect --version 21`，本地复查将 collect 换为 verify。不要使用普通的 overnight.py collect 或 report_overnight.py 汇总折外数据。应有 180 份 val 和 180 份 oof。前者是反复评估的原 7 场选模数据，后者共覆盖原训练池 40 场。收齐后执行 `python -B data_tools/nrp/fold_report_overnight.py 21`，自动生成 report_zh.md、event_scores.csv 和 decision.json。自行分析并写 analysis_zh.md 和总日志，再按前述规则用 `python -B data_tools/nrp/overnight_queue.py release 21` 释放未分配的本轮请求。如有仍在工作的已分配节点，待其自行退出。
4. V21 和 V22 复核方案已提前存入 `outputs/wildfire_night_20261215/FOLD_PROTOCOL.md`。V22 在同折同种子 V21 Message 检查点上复核 V20 的 node、uniform、fire、joint。必须与原定方案一致，不能根据折外成绩更改。准备时用 `python -B data_tools/nrp/fold_v22_overnight.py prepare --lanes 6`，已有模拟方案通过检查。只在核对配额、上一轮退出且尚有足够时间时用 `python -B data_tools/nrp/overnight.py submit 22`。60 次训练，各 12 轮，最长 90 分钟。采集用 `python -B data_tools/nrp/fold_study_overnight.py collect --version 22`，720 份记录收齐后用 `python -B data_tools/nrp/fold_report_overnight.py 22`。自动核对同折 V21 初始指纹、D1 和 1 天 BA。一并完成说明、队列检查与释放。原 V8 和 V11 的 40 场训练权重仅能在 7 场验证集作描述参照，不得在其见过的火灾上与未见过的折外预测混算。

## V23 回到原 40 场训练和 7 场验证

仅在 V22 完成后、时间充足时启动。[原定假设](../../outputs/wildfire_night_20261215/AF_SCHEDULE.md) 基于 V19 和 V20，未使用折外结果。先运行 `python -B data_tools/nrp/check_v23.py`，再用 `python -B data_tools/nrp/overnight.py prepare 23 --lanes 4`、`python -B data_tools/nrp/overnight.py submit 23` 及 `python -B data_tools/nrp/overnight.py collect 23`。应有 72 份验证记录，附 AF 第 2 和第 12 轮权重指纹。需另做 V23 对 V20 同名分支的配对差与第 1 天输入 BA 复核。不能把训练时间表的增益当成图边的效果。

收齐 V23 后运行 `python -B data_tools/nrp/compare_v23.py`，生成时间表对照及同轮图对照 schedule_zh.md。

## V24 首次到达约束消融

V23 完成、分析与名额回收后，如果有充足时间，按 [预定消融](../../outputs/wildfire_night_20261215/ARRIVAL_PROTOCOL.md) 执行。已确认 V6 Review 的 noarrival 正是原 V6 Space 关闭约束的三次训练。不重复做，只训练 V6 Self、V8 Point / Message 缺少的无 arrival 组，原始开启组也只复用验证记录。命令为 `python -B data_tools/nrp/arrival_overnight.py prepare --lanes 3`、`python -B data_tools/nrp/overnight.py submit 24`、`python -B data_tools/nrp/overnight.py collect 24`。收齐 54 份后自动调用 report_v24.py，同时核查 90 份原验证记录。复核只看验证，分析每代图与损失的交互、正例改善和误报，不将整项损失的效果解释成单纯的物理作用。

## V25 和 V26 按位置、地形关联分组的稳健性检查

05:35 的 [补充空间检查](../../outputs/wildfire_night_20261215/SPATIAL_LINKS.md) 新发现 2 对精确窄条、4 对跨年近似重合。在 V25、V26 正式训练前已更新分组，正式使用 26 对关系，24 个训练池连通分量。不再使用早期的 20 对、28 个分量。两版均已通过新分组检测。

1. 参见 [重合核验](../../outputs/wildfire_night_20261215/OVERLAP.md) 和 [预定复核](../../outputs/wildfire_night_20261215/GROUP_PROTOCOL.md)。两版代码均已通过 `python -B data_tools/nrp/group_study_overnight.py check 25` 或 `check 26` 与 `python -B data_tools/nrp/check_fold_report.py` 等本地测试。只有前一版收齐、分析完成且名额已释放才启动下一版。建议在时间和配额允许时用 6 个作业。脚本沿用 90 分钟上限，最晚 09:09 退出。
2. 用 `python -B data_tools/nrp/group_study_overnight.py prepare 25 --lanes 6` 生成计划。先确认未提交，再用 `python -B data_tools/nrp/overnight.py submit 25`。采集必须用 `python -B data_tools/nrp/fold_study_overnight.py collect --version 25`，齐 360 份时用 `python -B data_tools/nrp/fold_report_overnight.py 25` 汇总，再写分析、日志，按需用 overnight_queue.py release 25 处理从未分配的请求。
3. 其后把上一步所有命令中的 25 替换为 26，V26 为 720 份。V26 仅允许同折、同种子 V25 Message 初始化，绝不能回用 V21 等旧权重。仅比较预设各臂的增量，不能根据折外表现调整模型。原 7 场选模火灾只参与核对分组关系，训练、选模及评估在 40 场内的不同子集进行。原 V8 和 V11 不能作为 40 场对手。分折间训练量、选模火场不同，不能将与 V21、V22 的差异单独归因于局部重合。
4. 汇总后再做一次逐事件对齐，执行 `python -B data_tools/nrp/compare_protocols.py 25` 和后续的 `python -B data_tools/nrp/compare_protocols.py 26`。输出 split_consistency_zh.md，用同一事件在不同训练和选模分组下的差值方向复核。不得将两套评估算作 80 个独立事件。
5. V26 完整汇总后，执行 `python -B data_tools/nrp/fold_lineage.py 26`，与 [V22 对应分解](../../outputs/unified_wildfire_v22/lineage_zh.md) 并列。依次拆成 Message 对 Point、Node 对 Message、Uniform 对 Node、Joint 对 Uniform，区分额外训练预算与同预算下新增消息的作用。

## V27 当前任务的邻居状态怎样传给蔓延头

基于 [专项模型复查](../../outputs/wildfire_night_20261215/SPECIALISTS.md) 提出独立问题，预先写入 [状态消息方案](../../outputs/wildfire_night_20261215/STATE_PROTOCOL.md)。使用 V8 Message 的原始 40 轮训练与原验证集，沿用原始 both，只补三种开关。V26 分析完成且时间充足时再启动。用 `python -B data_tools/nrp/state_overnight.py check` 检查整体设计和源代码、`python -B data_tools/nrp/report_v27.py --self-test` 复核模拟数据。用 `python -B data_tools/nrp/state_overnight.py prepare --lanes 3`、`python -B data_tools/nrp/overnight.py submit 27` 以及 `python -B data_tools/nrp/overnight.py collect 27`，收齐 54 份新记录后调用 report_v27.py，并核对 V8 和 V11 的 36 份验证对照。若有新图设计，优先根据原验证集及训练信号形成独立的可证伪假设，保留同参数无新增边、等权等必要对照。

## V28 路径连通性实验

根据 [原训练集距离核查](../../outputs/wildfire_night_20261215/GROWTH_GEOMETRY.md) 与 V17 提出 [像素路径假设](../../outputs/wildfire_night_20261215/PATH_PROTOCOL.md)。V27 完成后，若仍有必要且时间足够，在原 40 场拟合、7 场选模的划分上检验。已通过 `python -B data_tools/nrp/check_v28.py` 的独立遍历、边界、绕行、D4、两轮梯度、初始一致性和冻结通道检查。用 `python -B data_tools/nrp/overnight.py prepare 28 --lanes 5`、`python -B data_tools/nrp/overnight.py submit 28`、`python -B data_tools/nrp/overnight.py collect 28`。15 次拟合，90 份验证记录齐全后再执行 `python -B data_tools/nrp/path_effect_overnight.py`。预设主分析是 path 减 terminal 的非空 D2–D5，而非挑任意最高分。若路径无效，按原计划保留结果，检查路径在实际输入上的触发范围或原模型训练/验证的稳定性，不在七场上连续调整半径。

## V29 邻域状态连接的空间分组复核

根据 [预定分组复核](../../outputs/wildfire_night_20261215/GROUP_STATE_PROTOCOL.md)，V25 正在进行、V27 仍未提交时已经固定方案。支撑代码与 V25 的训练程序相同，只有导入的模型变为 V27，三个新臂均从头训练，both 只复用 V25 Message。已通过 `python -B data_tools/nrp/group_state_overnight.py check --lanes 6` 和 `python -B data_tools/nrp/check_group_state.py`。V28 完成分析且有足够时间时，目标在 07:40 左右或之前启动。根据真实配额限制，执行 `python -B data_tools/nrp/group_state_overnight.py prepare --lanes 6`，`python -B data_tools/nrp/overnight.py submit 29`，用 `python -B data_tools/nrp/fold_study_overnight.py collect --version 29` 收齐 540 份。再运行 `python -B data_tools/nrp/group_state_overnight.py report`，检查含 V25 Message 的 180 份在内的完整协议。报告各主效应、交互、非空增长和误报，不据此改模型。核对任务释放并按需用 overnight_queue.py release 29 释放仍未分配的请求。

## V30 按活动火源和接收特征联合加权的双圈图

本轮依据 [错位干预](../../outputs/wildfire_night_20261215/STATE_ALIGNMENT.md) 与 [增长几何](../../outputs/wildfire_night_20261215/GROWTH_GEOMETRY.md) 预设 [双圈传播实验](../../outputs/wildfire_night_20261215/AFFINITY_PROTOCOL.md)。当前全部离线检查均通过。V29 完成并分析且有足够时间时运行 `python -B data_tools/nrp/affinity_overnight.py prepare --lanes 5`、`python -B data_tools/nrp/overnight.py submit 30`、`python -B data_tools/nrp/overnight.py collect 30`。5 臂 × 3 种子，每次 40 轮，从头训练，预计至少要留 30–45 分钟，实际视可用 GPU 而定。收齐 90 份新验证记录后自动与 V8 Message 和 V11 Local 共 36 份验证记录核查。主分析是 coupled 减 node 的非空五日 FFPM，再对 uniform、source、content 和原 V8 作对照。如晚于 08:47 禁止启动，留出时间完成总结，按未运行或未收齐记录。

## V31 原 V6 空间模块的分组复核

根据原七场 [交叠敏感性](../../outputs/wildfire_night_20261215/PIXEL_OVERLAP.md) 与 [预设协议](../../outputs/wildfire_night_20261215/GROUP_SPACE_PROTOCOL.md)，V30 完成分析后如剩余时间和配额足够，严格沿用 V25 的空间分组，复核 V6 Space 相对 Self 的作用。使用 V6 归档训练函数，仅把每轮批次数断言从 105 改成 63，不加载历史权重。30 个 40 轮训练，360 份记录。已通过 `python -B data_tools/nrp/group_space_overnight.py check --lanes 6` 和 `python -B data_tools/nrp/report_group_space.py --self-test`。实际提交用 `python -B data_tools/nrp/group_space_overnight.py prepare --lanes 6`、`python -B data_tools/nrp/overnight.py submit 31` 和 `python -B data_tools/nrp/fold_study_overnight.py collect --version 31`。收齐后用 `python -B data_tools/nrp/group_space_overnight.py report` 生成正式报告，再写 analysis_zh.md 和总日志。按需用 overnight_queue.py release 31 暂停尚未分配的空闲请求。视 A100 排队情况至少留 25–40 分钟，08:47 后禁止新训练。不用分组结果微调结构、阈值或选取种子。

## V32 保留状态前向信息，仅切换反向传播

本轮依据 [锁权梯度检查](../../outputs/wildfire_night_20261215/TASK_GRAD.md) 和 [预设假设](../../outputs/wildfire_night_20261215/GRAD_PROTOCOL.md)。仅在 V31 完成分析且有时间和足够资源时开展。建议至少留出 20–30 分钟，根据真实排队、运行和收尾速度判断。严格遵守 08:47 停止新增训练。先运行 `python -B data_tools/nrp/gradient_overnight.py check --lanes 3` 和 `python -B data_tools/nrp/report_v32.py --self-test`。正式计划用 `python -B data_tools/nrp/gradient_overnight.py prepare --lanes 3`，提交和收集用 `python -B data_tools/nrp/overnight.py submit 32` 与 `python -B data_tools/nrp/overnight.py collect 32`。九次新训练 54 份记录，原始 V8 Message 是两边梯度都开放的参照，另列 V11 Local，不重训。按三任务、非空 FFPM、事件、时长、种子及选模分析。与 V27 的前向替换分开说明。若未能启动或未收齐，在总结中如实记录。

## V33 每日边权与等权池化的直接比较

在 V29 未结束时完成 [V33 协议](../../outputs/wildfire_night_20261215/DAILY_PROTOCOL.md) 和 [训练输入检查](../../outputs/wildfire_night_20261215/DAILY_GEOMETRY.md)。仅在 V32 完成、仍能预留约 20–30 分钟且早于 08:47 时运行。原 V8 已有 Message 与 Point，沿用原七场开发方案，仅新训等权、仅热度、仅地形与地类三臂。已通过 `python -B data_tools/nrp/daily_overnight.py check --lanes 3` 和 `python -B data_tools/nrp/report_v33.py --self-test`。正式用 `python -B data_tools/nrp/daily_overnight.py prepare --lanes 3`、`python -B data_tools/nrp/overnight.py submit 33` 以及 `python -B data_tools/nrp/overnight.py collect 33`，收齐 54 份新增记录与 54 份历史参照。主对照 Message 减 uniform 的综合，另判别传播本身和两项权重各自的收益。不可因打分有方向而声称模型刻画了火线运动。本轮足以回答已提出的最后一项机制问题，完成后优先资料整理、复核与收尾。如无法启动据实说明。

## V34 仅在 V33 完整结束且 08:35 前时间充足时复核双圈图

V30 已完成后，其次要对照 source 对 uniform 在三种子、六时长的非空差都为正，AF 下降且误报增加。作为新增的事后复核，已写 [V34 分组方案](../../outputs/wildfire_night_20261215/GROUP_SOURCE_PROTOCOL.md)。只检查原 V30 两种权重方案在 V25 同样的地理分组中是否保持方向。两组都从头训练，完整 30 次拟合。所有观测、损失、种子、时长固定。V30 的主假设失败需要保留，不按折外结果再做调参。

本版额外时限为芝加哥当地 08:35 前，脚本会拒绝超过时限的准备和提交。先核实此前作业退出、可用配额和近期分配速度，留出收集分析时间。预检用 `python -B data_tools/nrp/group_source_overnight.py check --lanes 6` 和 `python -B data_tools/nrp/report_group_source.py --self-test`，正式用 `python -B data_tools/nrp/group_source_overnight.py prepare --lanes 6`、`python -B data_tools/nrp/overnight.py submit 34`、`python -B data_tools/nrp/fold_study_overnight.py collect --version 34`，360 份齐后运行 `python -B data_tools/nrp/group_source_overnight.py report`、night_groups.py 和 night_roles.py。按需用 overnight_queue.py release 34 只暂停从未分配且已无训练可做的请求。另列同一协议的 V25 Message 作为背景。写完 analysis_zh.md 和 LOG.md 后用 night_archive.py 更新总数。资源或时间不够则注明未启动，不要求用完全部额度，此后收尾。

## 原七场对照总表

收尾前运行 `python -B data_tools/nrp/night_matrix.py`，生成 [原开发集各模型与全部时长](../../outputs/wildfire_night_20261215/DEVELOPMENT_MATRIX.md) 和 development_matrix.csv。仅列已有 decision.json 的 V27、28、30 等，不用表内最高分替代已预设的各轮比较。V21、22、25、26、29、31 等不同分折训练的结果另列。注意使用 V18 A100 专用复核版，有记录的混合设备异常不可直接并入。

V27 分析后运行 `python -B data_tools/nrp/state_evidence.py`，V29 分析后再运行一次，把锁权干预、原七场端到端重训和空间分组的配对差分列到 STATE_EVIDENCE.md。只在同一阶段内作差。若运行中，等待相关版本的 decision.json 生成。

V29、V31 的分折正式报告生成后，各运行一次 `python -B data_tools/nrp/night_groups.py`。它复核相同空间分组的跨版本计数，生成 [空间分组总表](../../outputs/wildfire_night_20261215/GROUP_MATRIX.md) 及 group_sensitivity.csv，并逐一考察每折变更配对种子或剔除一个空间分量时的敏感性。只用于描述已完成的内部验证，不能用来选择网络或种子。

同时运行 `python -B data_tools/nrp/night_roles.py`，对选模与折外两套分组逐场复核原始缓存标签的正例数、像素上限和角色顺序，生成 [选模与折外差](../../outputs/wildfire_night_20261215/GROUP_ROLES.md)。同一火场更换角色的两套拟合只有 16 场重合，不能完整归因于选模。

所有已完成版本写完各自 analysis_zh.md 后运行 `python -B data_tools/nrp/night_archive.py` 更新 [实际训练次数与记录数](../../outputs/wildfire_night_20261215/NIGHT_ARCHIVE.md)。逐条核对计划、提交、来源、时长和检查点摘要，只计新训练，单列 V18 被替换的四次额外运行。中途某版未启动或未收齐须在总结另行指出，不算在已完成数内。

最后用 `python -B data_tools/nrp/night_contrasts.py` 更新 [各轮对照差值索引](../../outputs/wildfire_night_20261215/CONTRASTS.md)。该程序读取已汇总的 development_matrix.csv 及分折 decision.json，须先运行 night_matrix.py 并写完版本分析。三类数据分表，不能直接相加。收尾时重新核对本项目下夜间作业及 Pod 是否仍有运行或排队，不能用历史成功作业数代替当前在用资源。

运行 `python -B data_tools/nrp/night_sources.py`，把已完成版本纳入 [代码与权重索引](../../outputs/wildfire_night_20261215/SOURCES.md)。该程序校验原提交包的代码指纹和初始权重来源，生成 checkpoint_index.csv。其中 worker_path 是由训练程序推导的集群内部路径，未重新打开权重文件。使用 `python -B data_tools/nrp/night_history.py` 可从固定的 V6、V8、V25 和 V31 数据重新生成 [时长配对差](../../outputs/wildfire_night_20261215/HISTORY_DIFFERENCES.md)，不依赖 V33、V34 的结果。
