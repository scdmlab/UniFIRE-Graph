# 图结构、状态传递与训练改动的配对差

每行用前者减后者，IoU 差以百分点表示。最后一列是空目标中发生误报的组数差，负值表示减少。零差按四位小数显示。每行配对相同种子、输入长度与火场。这是各轮主要问题和若干次要发现的索引，预设主比较、逐种子结果和异常均见各版本链接。

综合为 AF、BA、五日新增区域 FFPM 的算术平均，火场、三种子和六时长等权。非空列在每个预测日独立筛选有真实增长的火场，最后对预测日等权平均。原分数把空并集计为 1，正例日筛选改变了分母。只用同表内同一行判断一个因素的差异。

## 原七场开发比较

40 场拟合，7 场选模并计分。六时长共用一个检查点。V6、V8、V11 是历史参照，跨版本配方和预算可能不同。node 和 point 仅关闭特定模块的外部消息，其他空间运算仍保留。V18 只列 A100 复核结果，其中部分配置与 V17 计数相同。V24 的 off 表示仅关闭 arrival。

| 版本 | 比较内容 | 前者 − 后者 | 综合 | AF | BA | FFPM | 非空 FFPM | 非空 D2–D5 | 10 天综合 | 空组误报数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [V6](../unified_wildfire_v6/plan.json) | 四条空间路径一起开启 | V6 space − V6 self | +0.1459 | +0.0571 | +0.3702 | +0.0104 | +0.0216 | +0.0979 | -0.0743 | +0 |
| [V8](../unified_wildfire_v8/plan.json) | 每日图块交换 | V8 message − V8 point | +0.1579 | +0.1747 | +0.3245 | -0.0256 | -0.0207 | +0.0435 | +0.1136 | +0 |
| [V11](../unified_wildfire_v11/plan.json) | 历史参照，配方不同 | V11 local − V8 message | +0.0500 | +0.0280 | 0.0000 | +0.1221 | +0.1407 | +0.1631 | +0.0073 | +0 |
| [V15](../unified_wildfire_v15/analysis_zh.md) | 方向与地形相对等权 | V15 motion − V15 uniform | -0.0003 | 0.0000 | 0.0000 | -0.0009 | -0.0012 | -0.0021 | -0.0025 | +0 |
| [V16](../unified_wildfire_v16/analysis_zh.md) | 顺向与反向 | V16 motion − V16 reverse | +0.0011 | 0.0000 | 0.0000 | +0.0032 | +0.0041 | +0.0077 | -0.0082 | +0 |
| [V16](../unified_wildfire_v16/analysis_zh.md) | 推断位移与静止 | V16 motion − V16 static | -0.0034 | 0.0000 | 0.0000 | -0.0103 | -0.0130 | -0.0237 | -0.0106 | +0 |
| [V17](../unified_wildfire_v17/analysis_zh.md) | 在烧毁权重上加入地形 | V17 static − V17 burn | -0.0004 | 0.0000 | 0.0000 | -0.0011 | -0.0012 | -0.0015 | +0.0021 | +0 |
| [V17](../unified_wildfire_v17/analysis_zh.md) | 烧毁与距离加权 | V17 burn − V17 uniform | +0.0091 | 0.0000 | 0.0000 | +0.0273 | +0.0318 | +0.0398 | +0.0032 | +0 |
| [V18](../unified_wildfire_v18/analysis_zh.md) | 额外衰减 | V18 absorb − V18 burn | -0.0018 | 0.0000 | 0.0000 | -0.0053 | -0.0062 | -0.0077 | -0.0033 | +0 |
| [V18](../unified_wildfire_v18/analysis_zh.md) | 逐日状态更新 | V18 update − V18 burn | -0.0046 | 0.0000 | 0.0000 | -0.0139 | -0.0163 | -0.0203 | +0.0059 | +0 |
| [V19](../unified_wildfire_v19/analysis_zh.md) | 昼夜邻边打分 | V19 matched − V19 uniform | +0.0025 | +0.0074 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0020 | +0 |
| [V19](../unified_wildfire_v19/analysis_zh.md) | 昼夜顺序对照 | V19 matched − V19 swap | +0.0021 | +0.0063 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0009 | +0 |
| [V20](../unified_wildfire_v20/analysis_zh.md) | 联合修正头增加邻边 | V20 joint − V20 node | +0.0102 | +0.0025 | -0.0002 | +0.0283 | +0.0330 | +0.0412 | +0.0166 | +0 |
| [V20](../unified_wildfire_v20/analysis_zh.md) | 联合修正与历史参照 | V20 joint − V11 local | -0.0039 | -0.0377 | +0.0392 | -0.0132 | -0.0137 | -0.0044 | +0.0705 | +0 |
| [V23](../unified_wildfire_v23/analysis_zh.md) | 及早停止 AF 更新 | V23 joint − V20 joint | +0.0170 | +0.0694 | +0.0011 | -0.0194 | -0.0227 | -0.0283 | -0.0186 | +0 |
| [V23](../unified_wildfire_v23/analysis_zh.md) | 仅开火线修正图 | V23 fire − V23 node | +0.0078 | +0.0016 | +0.0005 | +0.0214 | +0.0249 | +0.0312 | +0.0163 | +0 |
| [V23](../unified_wildfire_v23/analysis_zh.md) | 火线图与等权 | V23 fire − V23 uniform | +0.0068 | -0.0036 | +0.0020 | +0.0220 | +0.0257 | +0.0321 | +0.0134 | +0 |
| [V23](../unified_wildfire_v23/analysis_zh.md) | 与历史参照比较 | V23 fire − V11 local | +0.0143 | +0.0344 | +0.0416 | -0.0331 | -0.0369 | -0.0333 | +0.0564 | +0 |
| [V24](../unified_wildfire_v24/analysis_zh.md) | V6 Space 开启 arrival | V6 space − V24 space (V6 off) | +0.0639 | +0.1882 | -0.0610 | +0.0644 | +0.0635 | -0.0079 | -0.2369 | +0 |
| [V24](../unified_wildfire_v24/analysis_zh.md) | V8 Message 开启 arrival | V8 message − V24 message (V8 off) | +0.1164 | +0.0821 | +0.3185 | -0.0514 | -0.0562 | -0.0425 | +0.0211 | +0 |
| [V27](../unified_wildfire_v27/analysis_zh.md) | 两张当前状态邻域图 | V8 message − V27 center | +0.3737 | -0.0558 | +0.8479 | +0.3292 | +0.3752 | +0.4026 | +0.5021 | +0 |
| [V27](../unified_wildfire_v27/analysis_zh.md) | 仅开启 AF 邻域图 | V27 active − V27 center | +0.2413 | -0.0529 | +0.4077 | +0.3693 | +0.4064 | +0.3253 | +0.3983 | +0 |
| [V27](../unified_wildfire_v27/analysis_zh.md) | 仅开启 BA 邻域图 | V27 burned − V27 center | +0.0545 | +0.0977 | +0.1196 | -0.0538 | -0.0676 | -0.1207 | +0.2349 | +0 |
| [V28](../unified_wildfire_v28/analysis_zh.md) | 沿途与仅终点容量限制 | V28 path − V28 terminal | +0.0015 | 0.0000 | 0.0000 | +0.0046 | +0.0054 | +0.0067 | +0.0029 | +0 |
| [V30](../unified_wildfire_v30/analysis_zh.md) | 联合加权与本点 | V30 coupled − V30 node | -0.0641 | -0.1073 | +0.0185 | -0.1035 | -0.1183 | -0.1299 | -0.1003 | +0 |
| [V30](../unified_wildfire_v30/analysis_zh.md) | 联合加权与等权 | V30 coupled − V30 uniform | -0.0650 | -0.2583 | +0.1487 | -0.0854 | -0.1059 | -0.1792 | -0.1322 | +0 |
| [V30](../unified_wildfire_v30/analysis_zh.md) | 仅按 AF 发送端加权 | V30 source − V30 uniform | +0.0569 | -0.2459 | +0.2221 | +0.1944 | +0.2141 | +0.1727 | -0.0216 | +0 |
| [V30](../unified_wildfire_v30/analysis_zh.md) | 与历史参照比较 | V30 source − V11 local | -0.0406 | -0.0589 | -0.0930 | +0.0301 | +0.0236 | -0.0570 | -0.0168 | +0 |
| [V32](../unified_wildfire_v32/analysis_zh.md) | 停止状态分支向 AF 回传 | V32 stop_af − V8 message | -0.4065 | -0.2578 | -1.0851 | +0.1235 | +0.1430 | +0.1703 | -0.2386 | +0 |
| [V32](../unified_wildfire_v32/analysis_zh.md) | 停止状态分支向 BA 回传 | V32 stop_ba − V8 message | -0.1819 | -0.2378 | -0.3793 | +0.0716 | +0.0741 | +0.0220 | -0.0316 | +0 |
| [V32](../unified_wildfire_v32/analysis_zh.md) | 两边状态回传都停止 | V32 stop_both − V8 message | -0.1474 | +0.0019 | -0.3527 | -0.0913 | -0.1066 | -0.1332 | -0.0707 | +0 |
| [V33](../unified_wildfire_v33/analysis_zh.md) | 自适应边权相对池化 | V8 message − V33 uniform | +0.1183 | +0.0028 | +0.3249 | +0.0271 | +0.0332 | +0.0537 | +0.0961 | +0 |
| [V33](../unified_wildfire_v33/analysis_zh.md) | 等权邻居相对本点 | V33 uniform − V8 point | +0.0396 | +0.1719 | -0.0004 | -0.0527 | -0.0539 | -0.0101 | +0.0174 | +0 |
| [V33](../unified_wildfire_v33/analysis_zh.md) | 仅加热度打分 | V33 thermal − V33 uniform | +0.0508 | +0.0237 | +0.0731 | +0.0554 | +0.0760 | +0.1805 | +0.1348 | +0 |
| [V33](../unified_wildfire_v33/analysis_zh.md) | 仅加地形与地类打分 | V33 terrain − V33 uniform | +0.1482 | +0.0540 | +0.2974 | +0.0930 | +0.1020 | +0.0792 | +0.1211 | +0 |

## 按事件分折

每折 32 场拟合，原七场选模，8 场评估。合并的是五个评估折的 40 场。

| 版本 | 比较内容 | 前者 − 后者 | 综合 | AF | BA | FFPM | 非空 FFPM | 非空 D2–D5 | 10 天综合 | 空组误报数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [V21](../unified_wildfire_v21/analysis_zh.md) | 每日图块交换 | message − point | -0.1451 | -0.0116 | +0.1346 | -0.5585 | -0.1742 | -0.1368 | -0.2566 | +14 |
| [V22](../unified_wildfire_v22/analysis_zh.md) | 新增两张修正图 | joint − node | +0.0137 | +0.0058 | +0.0036 | +0.0318 | +0.0327 | +0.0409 | +0.0151 | +0 |
| [V22](../unified_wildfire_v22/analysis_zh.md) | 相对等权 | joint − uniform | +0.0021 | +0.0092 | +0.0164 | -0.0195 | +0.0086 | +0.0107 | +0.0170 | +1 |
| [V22](../unified_wildfire_v22/analysis_zh.md) | 相对本折原骨干 | joint − message | +0.0305 | -0.1899 | +0.0932 | +0.1882 | +0.0222 | +0.0277 | +0.0568 | -6 |

## 按地理关联分量分折

每折 24 场拟合、8 场选模、8 场评估。与上一表是同一个 40 场事件池，不能相加成 80 场。两种分折的训练规模与选模事件都不同。V29 的 both 即同折 V25 Message。两套内部评估都不能视为独立外部测试。

| 版本 | 比较内容 | 前者 − 后者 | 综合 | AF | BA | FFPM | 非空 FFPM | 非空 D2–D5 | 10 天综合 | 空组误报数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [V25](../unified_wildfire_v25/analysis_zh.md) | 每日图块交换 | message − point | +0.0964 | -0.3054 | +0.5979 | -0.0033 | +0.0255 | -0.0349 | +0.0919 | +1 |
| [V26](../unified_wildfire_v26/analysis_zh.md) | 新增两张修正图 | joint − node | +0.0154 | +0.0115 | +0.0037 | +0.0309 | +0.0318 | +0.0397 | +0.0227 | +0 |
| [V26](../unified_wildfire_v26/analysis_zh.md) | 相对等权 | joint − uniform | +0.0105 | +0.0136 | +0.0055 | +0.0125 | +0.0128 | +0.0160 | +0.0151 | +0 |
| [V26](../unified_wildfire_v26/analysis_zh.md) | 相对本折原骨干 | joint − message | -0.0769 | -0.3014 | -0.0587 | +0.1293 | +0.0474 | +0.0593 | -0.1092 | -3 |
| [V29](../unified_wildfire_v29/analysis_zh.md) | 两张当前状态邻域图 | both − center | +0.1063 | -0.1215 | +0.5392 | -0.0990 | -0.0451 | -0.0822 | +0.1055 | +2 |
| [V29](../unified_wildfire_v29/analysis_zh.md) | 仅开启 AF 邻域图 | active − center | +0.3000 | +0.3393 | +0.4571 | +0.1035 | -0.0363 | -0.0015 | +0.4386 | -5 |
| [V29](../unified_wildfire_v29/analysis_zh.md) | 仅开启 BA 邻域图 | burned − center | +0.1964 | +0.2203 | +0.1954 | +0.1735 | +0.0350 | +0.0115 | +0.0226 | -5 |
| [V31](../unified_wildfire_v31/analysis_zh.md) | 四条空间路径一起开启 | space − self | +0.1403 | +0.0645 | +0.1741 | +0.1825 | +0.1885 | +0.2255 | -0.2710 | +0 |
| [V34](../unified_wildfire_v34/analysis_zh.md) | 仅按 AF 发送端加权 | source − uniform | -0.0734 | -0.0776 | -0.1999 | +0.0571 | +0.0310 | +0.0275 | -0.2332 | -1 |

[原七场绝对值](DEVELOPMENT_MATRIX.md) · [空间分组绝对值](GROUP_MATRIX.md) · [训练档案](NIGHT_ARCHIVE.md) · [生成程序](../../data_tools/nrp/night_contrasts.py)
