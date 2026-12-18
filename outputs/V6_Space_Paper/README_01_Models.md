# 01　V6 Space 主模型、比较基线与结构消融

**论文方法版 · TS-SatFire · 截止 V6**　｜　[02 实验设置与结果](README_02_Experiments_and_Results.md)

**新增三维对照。** U-Net-3D、Attention U-Net-3D、UNETR-3D 和 SwinUNETR-3D 在时间维上处理真实观测。日间与夜间共 8 通道，另有随时间重复的 3 层静态地表。使用最后一帧输出 AF、BA，对其余五通道各自沿输入时间维平均原始分数，得到未来逐日新增区。[三维骨干实现](../../data_tools/nrp/baselines_ts3d.py) · [网络配置及与原论文的差异](../unified_wildfire_ts3d/protocol_zh.md)

V6 Space 是一个使用多日卫星观测和静态地表信息的统一野火制图与预测模型。同一套权重接受不同长度的历史序列，同时给出当前活动火、累计烧毁区和之后五天的逐日新增烧毁区。空间关系通过局部网格上的消息传递实现。模型不接收风速、风向、降水、气温或其他气象变量。

本文档讲模型如何计算、不同任务如何交流，以及每个比较模型改变了什么。数据划分、超参数、损失公式、模型选择、结果与统计限制集中在第二份 README。后续模型单独存档，本文档中的 V6 始终指同一份实现。

## 1　论文中的模型定位

建议论文题目为 **A Unified Spatial Graph Model for Wildfire Mapping with Variable-Length Satellite Observations**。主线是用一套权重处理六种观测时长并提供三种产品。可将逐日新增烧毁区预测放在摘要的任务定义和结果部分，逐日报告精度。V6 是代码版本号。代码仅接受 1、2、3、5、8、10 天的连续历史，未检验不规则缺测或任意时长。

| 任务 | 英文与缩写 | 对应问题 | 输出 |
|---|---|---|---|
| 活动火检测 | Active Fire Detection，AF | 截止日 $t$ 的影像中哪里存在活动火信号？ | $z_A$，1 张 |
| 烧毁区制图 | Burnt Area Mapping，BA | 截止 $t$ 累计已有多大范围被标记为烧毁？ | $z_B$，1 张 |
| 火线推进预测 | Fire Front Progressive Modeling，FFPM | 从 $t+1$ 到 $t+5$，每天哪些像素新进入烧毁区？ | $z_{G,1},\ldots,z_{G,5}$，5 张 |

**两个时间轴需分开。** 观测长度 $L$ 决定模型收到多少天的历史影像。预测步长 $k$ 决定输出对应未来哪一天。无论用 1 天还是 10 天观测，输出始终为当日两张图和未来五张新增图。FFPM 在本项目中以每日新增烧毁栅格刻画推进范围，模型未直接回归矢量火线、火焰速度或精确到达时刻。

## 2　一次前向传播

设 $B$ 为批大小。输入包含 $X\in\mathbb{R}^{B\times L\times8\times256\times256}$ 和 $S\in\mathbb{R}^{B\times3\times256\times256}$。$X$ 的日期从早到晚排列，$L\in\{1,2,3,5,8,10\}$。每天 6 个 VIIRS 日间通道、2 个夜间通道，静态通道依次为高程、坡度、土地覆盖。$X_t$ 是最后一天，$M$ 和 $\bar X$ 分别是可见日期逐像素逐通道最大值和均值，$\Delta=X_t-\bar X$。

```text
VIIRS stack + peak + mean + terrain  →  encoder  →  skip decoder  →  F

F + thermal evidence, latest, delta  →  AF head  →  AF logits  ─┐
F + boundary evidence, peak, mean    →  BA head  →  BA logits  ─┴→ sigmoid → P

F, delta                             →  feature block            ─┐
P, 9×9 neighborhood maxima of P     →  state convolution        ─┼→ sum → FFPM head → D1–D5
terrain-modulated source evidence    →  source projection        ─┘
```

### 2.1　不同长度共用一个编码器

按相对日期将 $L$ 张八通道影像拼接。仅在堆叠张量左侧补 $8(10-L)$ 个零通道，保证最近日总是位于相同位置。主干输入为

$$
U=\operatorname{concat}\big[\operatorname{LeftPad}_{80}(\operatorname{Stack}(X)),\,S,\,M,\,\bar X\big].
$$

合计 $80+3+8+8=99$ 个通道。补零发生在统计量计算之后，峰值、均值和热源特征只读取真实提供的日期。模型无逐长度专用卷积核或逐长度输出头。$L=1$ 时 $M=\bar X=X_t$ 且 $\Delta=0$，空间图仍然存在，跨日期变化信息不可用。

### 2.2　共享主干与张量尺寸

基础卷积单元为无偏置的 $3\times3$ 卷积、4 组 GroupNorm、GELU。一个卷积块含两个这样的单元。下采样使用 $2\times2$ 平均池化。上采样用双线性插值，`align_corners=False`，再按通道拼接编码特征。表中省略批维。

| 代码模块 | 输入或融合方式 | 输出通道 × 高 × 宽 |
|---|---|---|
| `stem` | 99 通道输入，卷积块 | 24 × 256 × 256 |
| `half_scale` | 池化后卷积块 | 32 × 128 × 128 |
| `quarter`、`graph4` | 池化、卷积块、逐位置门控残差 | 48 × 64 × 64 |
| `eighth`、`graph8` | 池化、卷积块、逐位置门控残差 | 64 × 32 × 32 |
| `decode4` | 64 通道上采样与 48 通道跳接 | 48 × 64 × 64 |
| `decode2` | 48 通道上采样与 32 通道跳接 | 32 × 128 × 128 |
| `decode1` | 32 通道上采样与 24 通道跳接 | 24 × 256 × 256，共享特征 $F$ |

**实现细节会影响论文图。** V6 从 `GraphV2("v2_plain")` 构造主干。虽然沿用了 `graph4` 和 `graph8` 的变量名，两处 `use_graph=False`。位置 $i$ 产生 $m_i=V(x_i)\odot\sigma(G(x_i))$，随后用 $x_i+\operatorname{Mix}([x_i,m_i])$ 更新自身。V6 Space 的跨位置图作用在任务特征和预测状态的邻域读出中。把 V2 的四邻域地形图画到 V6 编码器里会与代码不符。

## 3　空间图如何构造

### 3.1　节点、邻域与算子

像素对应规则网格上的节点。$N_i$ 是以像素 $i$ 为中心、含自身的 $3\times3$ 有效位置集合，最多 9 个位置。令 $\mathcal M_i(x)=|N_i|^{-1}\sum_{j\in N_i}x_j$。边界只计影像内的节点。网络用池化和逐像素运算实现邻域消息，无需显式存储稀疏邻接矩阵。部分热源信息先汇总到不重叠的 $4\times4$ 块节点，再插值回原分辨率。AF、BA 的预测状态另有一个以像素为中心的 $9\times9$ 最大值聚合路径。

空间图的邻域位置固定，热源强度和地形影响聚合量。热阈值及邻域公式是预定义的，后面的投影、状态卷积和预测头参与端到端学习。应区分这些算子与显式学习任意两点拓扑的图注意力模型。

### 3.2　从日夜影像获得热源证据

对归一化后的每一天，用 $d,d_5,n,n_5$ 表示零基通道 3、4、6、7。$\sigma$ 表示 sigmoid。代码中的热源代理量为

$$
H_d=\sigma(14(d-0.78))\,\sigma(16(d-d_5-0.28)),\qquad
H_n=\sigma(19(n-0.25))\,\sigma(22(n-n_5-0.11)),
$$
$$
H=1-(1-H_d)(1-H_n).
$$

这些量来自观测光谱，不读取 AF 标签或外部火点产品。它们提供连续热异常提示，不具备校准后的着火概率含义。

令 $h_s$ 为日期 $s$ 的 $H_s$ 经 $4\times4$ 最大池化得到的块热源图。V6 Space 对该关系使用自环，$p_s=h_s$。定义

$$
r_s=h_s\exp(4(p_s-1)),\quad u_s=h_s(1-p_s),\quad v_s=p_s(1-h_s).
$$

取最近最多三日均值、全窗均值或最大值时只用现有日期。`_patch_time` 将统计图双线性上采样。**在 Space 中 $u_s=v_s$**，不能将这两个通道分别解释为已观测的点燃和熄灭过程。只有 Time、Joint 在有前序日期时将 $p_s$ 换成前至多三日的最大块热源，首日保留自环。

### 3.3　三个任务的专用证据

**AF 的局部热异常。** 令 $h=H_t$、$T=(d,n)$、$C=(d-d_5,n-n_5)$、$w=(1-h)^2$。热源支持和冷背景校正分别为

$$
S_A=\frac{\mathcal M(h^2)+0.05h}{\mathcal M(h)+0.05},\qquad
C_A=C+\frac{\mathcal M(w)T-\mathcal M(wT)}{\mathcal M(w)+0.1}.
$$

八个证据通道 $E_A$ 由当日 $H_d,H_n$，两通道 $C_A$，一通道 $S_A$，以及 $r_s$ 的当日值、最近三日均值和全窗最大值组成。邻域支持让分支区分孤立热像素和附近也有热信号的像素。

**BA 的边界对比。** Space 用最新一天的八通道光谱做有符号邻域差分，

$$
E_B=X_t+0.5\,[X_t-\mathcal M(X_t)].
$$

均匀区域的修正接近零，边界两侧保留不同方向的光谱变化。BA 头同时接收整段历史的峰值和均值。

**FFPM 的地形门控。** 将 $h_s$ 的当日值、最近三日均值、全窗均值、全窗最大值组成四通道状态 $R$。将 $u_t,v_t$ 及两者最近三日均值组成四通道源特征 $Q$。以归一化高程 $z$、坡度 $s$ 定义接收位置上的门控，

$$
g=0.5\exp\!\left(-8|z-\mathcal M(z)|-|s-\mathcal M(s)|\right),\qquad
E_G=[R,\,Q+g(\mathcal M(Q)-Q)].
$$

当地形与邻域均值相差较大时，邻域源特征的混合减弱。这里是节点处的混合门控。土地覆盖进入共享主干，未直接写入这个门控公式。

## 4　三个任务在哪里交互

### 路径一　共享表征和联合反向传播

三个预测分支使用同一个 $F$。AF 对热异常敏感，BA 需要更长历史中的烧痕线索，推进预测同时依赖火源位置和周边地表。联合训练使三个任务的梯度都能更新编码器和解码器。参数共享提供了交流渠道，实际效果需要通过对照实验判断。

### 路径二　当前状态直接进入未来推进分支

以 $P_A,P_B,P_G$ 表示三个无偏置 $1\times1$ 投影，分别把八通道证据映射到 24 通道。方括号表示通道拼接。AF 和 BA 先产生原始分数，

$$
z_A=f_A([F+P_A(E_A),\,X_t,\,\Delta]),\qquad
z_B=f_B([F+P_B(E_B),\,M,\,\bar X]).
$$

两个 40 通道输入分别经过 16 通道卷积块和 $1\times1$ 分类层。令 $P=[\sigma(z_A),\sigma(z_B)]$，使用同尺寸的 $9\times9$ 最大池化得到邻域状态。推进分支计算

$$
F_G=\operatorname{ConvUnit}([F,\Delta])+
W_{3\times3}\!\left([P,\operatorname{MaxPool}_9(P)]\right)+P_G(E_G),
\qquad z_{G,1:5}=f_G(F_G).
$$

首项将 32 通道映射到 24 通道。中间项是无偏置的 4→24 通道卷积。推进头再经过 24 通道卷积单元和五通道分类层。五个预测日并行输出，不将 D1 的预测逐日递归送入 D2–D5。

这里的两个当前状态来自模型自身。没有 `detach`，蔓延误差能经状态卷积回传到 AF、BA 分支。前向依赖为 AF、BA → FFPM，AF 与 BA 之间没有显式双向预测图交换。首次到达约束另在训练目标中连接当前 BA 和未来增量，公式在第二份 README。

**可用于英文 Methods 的简述**

> We use a shared encoder–decoder to map a variable-length sequence of day and night VIIRS observations and static terrain attributes to current active fire, cumulative burned area, and five daily increments in burned area. Task-specific spatial aggregation provides local thermal support, spectral boundary contrast, and terrain-modulated source features. The progression head receives the predicted active-fire and burned-area probabilities together with their neighborhood maxima. This differentiable connection allows the progression loss to update both current-state branches. All five forecast horizons are predicted in parallel using one set of weights across observation lengths.

## 5　V6 同代对照

| 代码名称 | 参数量 | 任务证据与额外连边 | 进入 FFPM 的当前状态 |
|---|---:|---|---|
| `plain` | 322,567 | 保留共享 U-Net 式主干和三个基础分支，移除四个附加投影 | 无直接 AF、BA 概率输入 |
| `self` | 324,007 | 保留热源统计与分支投影。热支持取自身，BA 用当日光谱，源特征取自身 | $[P,P]$，状态卷积仍有 $3\times3$ 感受野 |
| `time` | 324,007 | 引入前至多三日的块热源和按热度、相对时间加权的全窗光谱 | $[P,P]$ |
| **`space`** | **324,007** | 邻域热源支持、光谱差分、地形调节、预测概率邻域汇总 | $[P,\operatorname{MaxPool}_9(P)]$ |
| `joint` | 324,007 | 同时启用 Time 与 Space 的关系，对时间加权的光谱做空间差分 | $[P,\operatorname{MaxPool}_9(P)]$ |

Time 和 Joint 的 BA 时间权重为 $\mathrm{softmax}_s(6H_s+a_s)$，其中 $a_s$ 在可见日期上从 −1 到 0 等距变化。单日输入时关掉时间关系，同一组参数下 Time 的运算与 Self 一致，Joint 与 Space 一致。独立训练的模型权重仍可不同。V6 的 `joint` 特指时间与空间两类关系同时启用。早期任务共享实验中的 Joint 指三个任务一起训练。

**参数核算。** 三个证据投影各 $8\times24=192$ 个参数，状态卷积 $4\times24\times3\times3=864$ 个参数。合计增加 1,440 个。Self、Time、Space、Joint 的差别由特征构造及信息传递规则产生。Plain 与 Space 的差值同时包含分支容量、当前状态连接和空间证据的变化。Self 仍有卷积、块汇总和历史统计，适合作为匹配参数量的对照。固定已训练权重再切换为 Self 只检验网络对这些信息的依赖。

## 6　经典基线与早期统一模型

### 6.1　V1 五种骨干

这五种基线均使用完整的多日影像。时间维可以在输入通道中保留，也可以逐日递归编码。下表为项目中的实现，避免把名称相近的外部标准配置写入本文。

| 论文称呼 | 代码 | 参数量 | 架构与时间信息 |
|---|---|---:|---|
| U-Net | `unet` | 104,807 | 10 日影像堆为 80 通道，拼 3 个地表通道。二维卷积编码 16→32→48，两个跳接，32→16 解码。时序由通道位置编码 |
| ConvLSTM | `convlstm` | 248,999 | 每天 8+3 通道经共享卷积，最深 48 通道特征按时间送入卷积门控记忆单元，解码不使用浅层跳接 |
| SwinUNETR | `swinunetr` | 6,329,905 | MONAI 二维 SwinUNETR，`spatial_dims=2`、`feature_size=24`，83 个输入通道，7 个输出通道。时间帧按通道堆叠 |
| V1 No-Graph | `no_graph` | 260,519 | 与 V1 Graph 共用逐帧编码、ConvMemory 和最新日的两级跳接，省去深层地形图 |
| V1 Unified Graph | `graph` | 267,479 | 每帧在 1/8 尺度上先做四邻域地形图残差聚合，边权按 $\exp(-8\lvert z_i-z_j\rvert)$ 归一化，再由 ConvMemory 融合时间序列 |

除 SwinUNETR 外，V1 各骨干使用 16、32、48 通道编码特征，分辨率为原始、1/2、1/8。解码时逐级双线性上采样，最后用三个 $1\times1$ 头产生 1、1、5 个通道。V1 No-Graph 与 ConvLSTM 的跳接不同。V1 No-Graph、V2 Plain、V6 Plain 和 V6 Self 是四种不同的对照。

### 6.2　Unified 与 Separate 的专门比较

| 系统 | 每个种子的模型组成 | 信息是否共享 |
|---|---|---|
| 配对 Unified Graph | 一套 V1 Graph 主干和三个任务头 | 三个任务共同更新同一主干 |
| Separate Graph | 同一 V1 Graph 架构分别实例化三次，每个实例只保留一个任务头 | 独立参数，负责 AF、BA、未来五天新增图。五天共用第三个模型 |
| 混合 A | 配对 Unified 提供 AF、BA、D1，独立蔓延模型提供 D2–D5 | 两份权重，同一观测截止日 |
| 混合 B | 仅 D1 来自配对 Unified，其余输出均来自 Separate | 四份权重，同一观测截止日 |

Separate Graph 也是本项目的图模型。两个混合方案只是选取已有输出，D1 不参与 D2–D5 的前向计算。主矩阵里的 V1 Unified Graph 与独立配对里的 Unified Graph 是两组独立运行。V6 的同代独立任务模型见第 9 节，与此处的 V1 配对分别报告。

## 7　从 V2 到 V5 的其他基线和消融

### 7.1　V2 多尺度结构

V2 引入第 2 节的 99 通道输入组织和 24、32、48、64 通道主干。独立时长实验中的 `HistoryV2` 在截取可见观测后复用这个设计。

| 版本 | 参数量 | 特有计算 |
|---|---:|---|
| V2 Plain | 322,567 | 1/4、1/8 尺度都使用自身门控消息。AF 拼最新影像、变化量，BA 拼峰值、均值，FFPM 拼变化量 |
| V2 Graph | 322,567 | 两个尺度均接收上下左右四邻域的门控消息，依据高程、坡度和地类差异归一化 |
| V2 Coupled | 323,431 | 保留多尺度图，额外把 AF 和 BA 的概率与 $9\times9$ 邻域最大值经过状态卷积送入推进特征 |
| V2 Rollout | 323,807 | 在 Coupled 上保留 D1，依据前一日预测增量与滚动累计烧毁状态修正 D2–D5 |

V2 Graph 的边权与 $\exp(-8|z_i-z_j|-|s_i-s_j|-0.5\,\mathbf{1}[c_i\ne c_j])$ 成正比，$c$ 表示土地覆盖。V2 实验表内的 `graph` 仍指 V1 Graph，只有 `v2_graph` 对应此处的 V2 Graph。

### 7.2　V3 候选结构索引

每行的三个代码名依次为同轮自环、第一变体、第二变体。各轮使用自己的匹配对照。论文方法主体可聚焦第 2–5 节，本索引可用于补充材料。

| 轮次与实现 | 模型代码 | 改动 |
|---|---|---|
| [R1](../../data_tools/nrp/propagate_v3.py) | prop_self / prop_temporal / prop_spread | 时间热源与光谱证据，增加跨块空间传播 |
| [R2](../../data_tools/nrp/flux_v3.py) | flux_self / flux_short / flux_wide | 学习像素相似性，比较近邻和更宽的邻域 |
| [R3](../../data_tools/nrp/directed_v3.py) | directed_self / directed_time / directed_space | 热源、植被和近期地表参考，增加两跳有向传播 |
| [R4](../../data_tools/nrp/memory_v3.py) | memory_self / memory_recent / memory_after | 对逐日编码按近期活动或热峰过后的观测加权 |
| [R5](../../data_tools/nrp/refine_v3.py) | refine_self / refine_near / refine_regional | 用不同大小的邻域估计低温背景和热源支持 |
| [R6](../../data_tools/nrp/persistence_v3.py) | persist_self / persist_local / persist_cluster | 对持续热信号使用单像素、3×3 或 9×9 空间支持 |
| [R7](../../data_tools/nrp/scale_v3.py) | scale_self / scale_grid / scale_hub | 区块节点通过局部网格或场景节点调节 BA 与蔓延预测 |
| [R8](../../data_tools/nrp/advance_v3.py) | advance_self / advance_near / advance_far | 以 8×8 块为节点，利用前一日的预测状态递推 |
| [R9](../../data_tools/nrp/lag_v3.py) | lag_self / lag_one / lag_three | 同一 4×4 块接收前一日或前三日的热源信息 |
| [R10](../../data_tools/nrp/routes_v3.py) | routes_self / routes_time / routes_full | AF 使用短期热源，BA 使用较长时间光谱，完整版本给推进头场景信息 |
| [R11](../../data_tools/nrp/guard_v3.py) | guard_self / guard_time / guard_full | 阻断推进分支通过两张条件概率图回传的梯度 |
| [R12](../../data_tools/nrp/asymmetric_v3.py) | asym_self / asym_time / asym_full | 只阻断经 BA 条件概率图的回传，保留 AF 路径 |

### 7.3　V4 四类图关系

| 模型组 | 参数量 | 计算方式和匹配对照 |
|---|---:|---|
| [Edge](../../data_tools/nrp/edge_v4.py) | 322,567 | `edge_smooth` 促进相似邻域平滑，`edge_detail` 强化不相似邻域间的差异。用 V2 Plain 作为自身消息对照 |
| [Tele](../../data_tools/nrp/telegraph_v4.py) | 334,983 | 在瓶颈层的 16×16 区域网格上按特征相似度和地形选择最多八个参照节点。`tele_near` 取相邻区域，`tele_far` 取至少相隔三格的区域，`tele_self` 只取自身。远距联系表示相似区域参考 |
| [Task](../../data_tools/nrp/tasknet_v4.py) | 328,148 | 每个 4×4 块内设 AF、BA、D1–D5 七个节点。`task_pair` 连接 AF 与 BA，并向各预测日发送消息。`task_chain` 再加入前日到次日的边。一次同步更新，`task_self` 为自环 |
| [Match](../../data_tools/nrp/matchgraph_v4.py) | 327,751 | `match_lag` 匹配过去的同位置，`match_flow` 在 3×3 位置中结合光谱、热度、年龄和位移软匹配，`match_self` 为对照。1 天没有历史日期，省去两种跨日匹配。位移特征不能直接当作实测火速 |

### 7.4　V5 共享权重模型

V5 使用 V2 Plain 主干，短历史通过共享补偿模块调整首层特征。主干和 AF 头冻结，BA 和推进头可学习。10 天时补偿旁路关闭，短窗的 AF 可受补偿特征间接影响。修正模块只向 BA、D1–D5 的六个 logits 加残差。

| 名称 | 总参数 / 可训练参数 | 特点 |
|---|---:|---|
| V5 Plain | 330,495 / 28,390 | 短历史补偿和基础任务头 |
| V5 Self | 331,557 / 29,452 | 4×4 块节点与局部热信号，消息来自自身 |
| V5 Detail | 331,557 / 29,452 | 地形和 BA 边界上的有符号差分 |
| V5 Flow | 331,557 / 29,452 | 将前期热源信息传给邻域节点。1 天时关闭历史边 |
| V5 Relay | 331,557 / 29,452 | 同时使用 Detail 和 Flow 的关系，共享一次读出 |

## 8　源代码、权重和推理入口

所有相对链接以本文件所在目录为基准。完整输入预处理见 [README 02](README_02_Experiments_and_Results.md)。

| 需要定位的内容 | 项目入口 |
|---|---|
| V6 完整网络与各任务的依赖方向 | [universal_v6.py](../../data_tools/nrp/universal_v6.py) 的 `Universal.forward` |
| 热源统计、空间邻域与时序变体 | [evidence_v6.py](../../data_tools/nrp/evidence_v6.py) 的 `evidence` 与 `_patch_time` |
| 编解码器、门控残差及 V2 基线 | [graph_v2.py](../../data_tools/nrp/graph_v2.py)、[window_worker.py](../../data_tools/nrp/window_worker.py) |
| V1 经典基线、配对架构 | [原始 Notebook](../../data_tools/colab/unified_wildfire_a100.ipynb) 中的 `models`、[task_sharing.py](../../data_tools/nrp/task_sharing.py) |
| V4 多时长适配、V5 网络 | [heads_days_v4.py](../../data_tools/nrp/heads_days_v4.py)、[match_days_v4.py](../../data_tools/nrp/match_days_v4.py)、[universal_v5.py](../../data_tools/nrp/universal_v5.py)、[relay_v5.py](../../data_tools/nrp/relay_v5.py) |
| 可独立解压的模型包 | [V6_Space.zip](../unified_wildfire_v6/V6_Space.zip)，含源代码、加载器及三份权重 |
| 模型权重与来源 | [权重索引及校验值](../unified_wildfire_v6/selected/selection.json) · [42](../unified_wildfire_v6/selected/seed42.pt) · [43](../unified_wildfire_v6/selected/seed43.pt) · [45](../unified_wildfire_v6/selected/seed45.pt) |

在解压目录内运行下面的推理示例。`image` 与 `terrain` 是按第二份 README 预处理的张量。一次加载一个种子，模型内部处理缺失日期的占位。

```python
import torch
from inference import load_model

model = load_model(seed=42, device="cuda")
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    logits = model(image.cuda(), terrain.cuda())
    af, ba, daily_increment = logits.split((1, 1, 5), dim=1)
```

同一个 `model` 实例可以依次处理不同 $L$。文中的多种子汇总针对各模型独立得分，部署单个网络不需要加载另两套权重。

## 9　V6 同代对照的具体实现

### 9.1　空间图与普通卷积、池化的关系

V6 使用规则像素网格，邻域拓扑预先给定。均值算子等价于按有效邻居数归一化的方窗滤波，BA 的局部对比属于固定高通，当前状态邻域最大值就是最大池化。论文应明确这些等价关系。图表示提供了一个描述发送节点、接收节点、消息及聚合权重的方式，单凭使用图的术语无法证明算法优于卷积。

设邻域中有 $n_i$ 个有效节点。第 3.3 节的热源支持可以写成

$$
S_{A,i}=\frac{\sum_{j\in N_i}h_j h_j+0.05 n_i h_i}{\sum_{j\in N_i}h_j+0.05 n_i}.
$$

这表示每个发送节点提供自己的热异常值，并按自身热度加权，接收节点有额外的自身项。冷背景聚合则按 $(1-h_j)^2$ 加权。地形门控依赖接收节点相对周边的高程和坡度差异，同一接收节点使用一个混合强度。它没有给每一条边单独学习注意力。用卷积或池化配合逐元素非线性也能实现这些运算。检验对象是这些输入依赖的规则能否带来可重复收益。

| 模型 | 参数量 | 空间操作 |
|---|---:|---|
| V6 Self | 324,007 | 额外证据只用本地节点，状态卷积和块历史仍保留 |
| Pool | 324,007 | 15 个场包括两通道温度、热度、八通道光谱和四通道热源。用普通 3×3 均值替代热度与冷背景加权。地形门控改为固定 0.5，保留 BA 高通和 9×9 最大池化 |
| Conv | 324,142 | 在 Pool 的均值基础上叠加 15 个独立的可学习 3×3 卷积核，零初始化，无偏置，增加 135 个参数 |
| V6 Space | 324,007 | 使用本文件第 3 节的输入依赖权重及地形门控 |

Pool 和 Conv 控制了常规局部滤波和当前状态传递的作用。它们与 Space 的差异同时涉及 AF 和 FFPM 两条路径，不能单独识别其中某一项的因果效应。[对应模块](../../data_tools/nrp/controls_review.py)

### 9.2　独立模型与共享模型

V6 Separate 由三套独立参数组成。AF 与 BA 分别保留自己的分支，共享骨干的结构在各自模型中单独实例化。每个模型各有 302,297 个参数。FFPM 使用完整的 324,007 参数网络，仅用五个未来增量通道监督。两个内部状态通道没有 AF 或 BA 真值监督，也不读取其他模型的结果，因此只应称为中间状态。对外产生三种产品时，总计 928,601 个参数。

统一模型关闭 arrival 时，前向结构和参数量与 Space 完全相同。将这个版本与三个独立模型做比较，可以排除额外的未来累计 BA 监督。专用模型输出张量中仅为对齐接口而补的空通道不进入评估。

### 9.3　经典模型怎样适配六种输入

U-Net 与 SwinUNETR 在序列左侧补齐空缺日期，让最后一天与原有输入通道对齐。ConvLSTM 只对实际观测日更新记忆。三者均复用原骨干，并对外输出相同的七个通道。V6 自带的峰值、均值与任务专用热源信息仍属于架构差异。[适配代码](../../data_tools/nrp/baselines_review.py)

