"""A reader's index of within-protocol graph comparisons. No model selection."""
import csv
import numpy as np
from night_matrix import ROOT,folder,read,table


# Version, first minus second, diagnostic question. Include the failed
# primary arms even when a different arm later attracted attention.
DEV=[
    (6,"V6 space","V6 self","四条空间路径一起开启"),
    (8,"V8 message","V8 point","每日图块交换"),
    (11,"V11 local","V8 message","历史参照，配方不同"),
    (15,"V15 motion","V15 uniform","方向与地形相对等权"),
    (16,"V16 motion","V16 reverse","顺向与反向"),
    (16,"V16 motion","V16 static","推断位移与静止"),
    (17,"V17 static","V17 burn","在烧毁权重上加入地形"),
    (17,"V17 burn","V17 uniform","烧毁与距离加权"),
    (18,"V18 absorb","V18 burn","额外衰减"),
    (18,"V18 update","V18 burn","逐日状态更新"),
    (19,"V19 matched","V19 uniform","昼夜邻边打分"),
    (19,"V19 matched","V19 swap","昼夜顺序对照"),
    (20,"V20 joint","V20 node","联合修正头增加邻边"),
    (20,"V20 joint","V11 local","联合修正与历史参照"),
    (23,"V23 joint","V20 joint","及早停止 AF 更新"),
    (23,"V23 fire","V23 node","仅开火线修正图"),
    (23,"V23 fire","V23 uniform","火线图与等权"),
    (23,"V23 fire","V11 local","与历史参照比较"),
    (24,"V6 space","V24 space (V6 off)","V6 Space 开启 arrival"),
    (24,"V8 message","V24 message (V8 off)","V8 Message 开启 arrival"),
    (27,"V8 message","V27 center","两张当前状态邻域图"),
    (27,"V27 active","V27 center","仅开启 AF 邻域图"),
    (27,"V27 burned","V27 center","仅开启 BA 邻域图"),
    (28,"V28 path","V28 terminal","沿途与仅终点容量限制"),
    (30,"V30 coupled","V30 node","联合加权与本点"),
    (30,"V30 coupled","V30 uniform","联合加权与等权"),
    (30,"V30 source","V30 uniform","仅按 AF 发送端加权"),
    (30,"V30 source","V11 local","与历史参照比较"),
    (32,"V32 stop_af","V8 message","停止状态分支向 AF 回传"),
    (32,"V32 stop_ba","V8 message","停止状态分支向 BA 回传"),
    (32,"V32 stop_both","V8 message","两边状态回传都停止"),
    (33,"V8 message","V33 uniform","自适应边权相对池化"),
    (33,"V33 uniform","V8 point","等权邻居相对本点"),
    (33,"V33 thermal","V33 uniform","仅加热度打分"),
    (33,"V33 terrain","V33 uniform","仅加地形与地类打分")]
FOLDS=[(21,"message","point","每日图块交换"),
       (22,"joint","node","新增两张修正图"),
       (22,"joint","uniform","相对等权"),
       (22,"joint","message","相对本折原骨干"),
       (25,"message","point","每日图块交换"),
       (26,"joint","node","新增两张修正图"),
       (26,"joint","uniform","相对等权"),
       (26,"joint","message","相对本折原骨干"),
       (29,"both","center","两张当前状态邻域图"),
       (29,"active","center","仅开启 AF 邻域图"),
       (29,"burned","center","仅开启 BA 邻域图"),
       (31,"space","self","四条空间路径一起开启"),
       (34,"source","uniform","仅按 AF 发送端加权")]
HEADER=["版本","比较内容","前者 − 后者","综合","AF","BA","FFPM","非空 FFPM","非空 D2–D5","10 天综合","空组误报数"]


def complete(v):
    return v<15 or (folder(v)/"analysis_zh.md").is_file()


def collect_dev():
    with (ROOT/"development_matrix.csv").open(encoding="utf-8-sig",newline="") as f:
        fields=("score","af","ba","ffpm","nonempty","nonempty_d2_5","history_10","empty_groups")
        return {z["model"]:np.array([float(z[k]) for k in fields]) for z in csv.DictReader(f)}


def grouped(d,k):
    r=d["oof"][k]
    z=r["macro"]
    return np.array([z["composite"],z["af"],z["ba"],z["ffpm"],r["positive_ffpm"],
                     np.mean([r["positive_iou"][f"D{j}"] for j in range(2,6)]),
                     r["by_days"]["10"]["composite"],r["empty_hits"]])


def item(v,a,b,label,diff):
    np.testing.assert_allclose(diff[0],diff[1:4].mean(),rtol=0,atol=1e-8)
    assert np.isfinite(diff).all() and int(diff[-1])==diff[-1]
    dest=f"../unified_wildfire_v{v}/"+("analysis_zh.md" if v>=15 else "plan.json")
    return [f"[V{v}]({dest})",label,f"{a} − {b}",
            *[f"{z:+.4f}" if abs(z)>=.00005 else "0.0000" for z in diff[:-1]],f"{int(diff[-1]):+d}"]


def main():
    dev=collect_dev()
    dev_rows=[item(v,a,b,q,dev[a]-dev[b]) for v,a,b,q in DEV if complete(v)]
    event,geo=[],[]
    for v,a,b,q in FOLDS:
        if not complete(v):
            continue
        d=read(folder(v)/"decision.json")
        assert d["id"]==read(folder(v)/"plan.json")["id"]
        diff=grouped(d,a)-grouped(d,b)
        name=f"{a} − {b}" if v==29 else f"{a} - {b}"
        e=d["effects"][name]
        np.testing.assert_allclose(diff[:4],[e["macro"][key] for key in ("composite","af","ba","ffpm")],
                                   rtol=0,atol=1.e-9)
        (event if v in (21,22) else geo).append(item(v,a,b,q,diff))
    lines=["# 图结构、状态传递与训练改动的配对差","",
           "每行用前者减后者，IoU 差以百分点表示。最后一列是空目标中发生误报的组数差，负值表示减少。"
           "零差按四位小数显示。每行配对相同种子、输入长度与火场。"
           "这是各轮主要问题和若干次要发现的索引，预设主比较、逐种子结果和异常均见各版本链接。","",
           "综合为 AF、BA、五日新增区域 FFPM 的算术平均，火场、三种子和六时长等权。"
           "非空列在每个预测日独立筛选有真实增长的火场，最后对预测日等权平均。"
           "原分数把空并集计为 1，正例日筛选改变了分母。只用同表内同一行判断一个因素的差异。","",
           "## 原七场开发比较","",
           "40 场拟合，7 场选模并计分。六时长共用一个检查点。V6、V8、V11 是历史参照，"
           "跨版本配方和预算可能不同。node 和 point 仅关闭特定模块的外部消息，其他空间运算仍保留。"
           "V18 只列 A100 复核结果，其中部分配置与 V17 计数相同。V24 的 off 表示仅关闭 arrival。",""]
    table(lines,HEADER,dev_rows)
    lines+=["## 按事件分折","",
            "每折 32 场拟合，原七场选模，8 场评估。合并的是五个评估折的 40 场。", ""]
    table(lines,HEADER,event)
    lines+=["## 按地理关联分量分折","",
           "每折 24 场拟合、8 场选模、8 场评估。与上一表是同一个 40 场事件池，不能相加成 80 场。"
           "两种分折的训练规模与选模事件都不同。V29 的 both 即同折 V25 Message。"
           "两套内部评估都不能视为独立外部测试。",""]
    table(lines,HEADER,geo)
    lines+=["[原七场绝对值](DEVELOPMENT_MATRIX.md) · [空间分组绝对值](GROUP_MATRIX.md) · "
            "[训练档案](NIGHT_ARCHIVE.md) · [生成程序](../../data_tools/nrp/night_contrasts.py)",""]
    (ROOT/"CONTRASTS.md").write_bytes("\n".join(lines).encode("utf8"))
    print("Paired index verified",len(dev_rows),len(event),len(geo))


if __name__=="__main__":
    main()
