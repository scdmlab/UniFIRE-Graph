"""Build Chinese training and seed tables using the retained TS-SatFire results."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean


OUT = Path(__file__).resolve().parents[2] / "outputs"
V1 = OUT / "unified_wildfire_42_43_45"
PUB = V1 / "main-holdout-v1/publication"
V2 = OUT / "unified_wildfire_v2"
V3 = OUT / "unified_wildfire_v3"
WINDOWS = OUT / "unified_wildfire_windows"
SEEDS = [42, 43, 45]
MODELS = {"graph":"Unified Graph", "no_graph":"No-Graph", "unet":"U-Net",
          "convlstm":"ConvLSTM", "swinunetr":"SwinUNETR", "v2_plain":"V2 Plain",
          "v2_coupled":"V2 Coupled", "v2_graph":"V2 Graph", "v2_rollout":"V2 Rollout"}
KEYS = ["three_task_iou", "af_iou", "ba_iou", "front_mean_iou"] + [f"front_iou_d{i}" for i in range(1,6)]
HYKEYS = ["three_task_mean", "af", "ba", "front_mean"] + [f"front_day_{i}" for i in range(1,6)]
HEAD = ["综合", "AF", "BA", "蔓延均值", "D1", "D2", "D3", "D4", "D5"]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pct(n):
    return f"{100*float(n):.3f}"


def check(a, b):
    if abs(float(a)-float(b)) > 1e-7:
        raise ValueError((a,b))


def metrics(r, keys=KEYS):
    a = [float(r[k]) for k in keys]
    check(a[0], mean(a[1:4]))
    check(a[3], mean(a[4:]))
    return a


def avg(values):
    assert sorted(values) == SEEDS
    return [mean(col) for col in zip(*(values[s] for s in SEEDS))]


def scores(frame):
    return [pct(v) for v in avg(frame)]


def table(buf, heads, data, ntext=1):
    def line(cells):
        assert len(cells)==len(heads), (heads, cells)
        buf.append("| "+" | ".join(map(str,cells))+" |")
    line(heads)
    line(["---"]*ntext+["---:"]*(len(heads)-ntext))
    for row in data:
        line(row)
    buf.append("")


def from_json(r):
    af,ba,*days = r["iou"]
    return metrics(dict(zip(KEYS,[r["score"],af,ba,mean(days),*days])))


def add(group, key, seed, record):
    assert int(seed) not in group[key]
    group[key][int(seed)] = record


def window_section(runs):
    """Include complete short-window pairs only. V2's ten days remain a reference."""
    if not (WINDOWS/"paired.json").exists():
        return []
    data, plan = read(WINDOWS/"paired.json"), read(WINDOWS/"plan.json")
    assert data["id"] == plan["id"] and data["reference_id"] == read(V2/"plan.json")["plan_id"]
    if any(data[s]["completed"] != len(plan["rows"]) for s in ("val", "test")):
        return []
    assert len(plan["rows"]) == 30
    for row in plan["rows"]:
        rid = row["run_id"]
        val = read(WINDOWS/"val"/(rid+".json"))
        test = read(WINDOWS/"test"/(rid+".json"))
        assert val["id"] == test["id"] == plan["id"] and val["epoch"] == test["epoch"]
        assert all(val[k] == test[k] == v for k,v in row.items())
        runs.append(["V2 短窗口",rid,row["seed"],"NRP","综合",pct(val["score"])])
    lines = ["## V2 输入时长对比", "",
             "保持 10 天实验的火场、预测日期、标签和五日预测期。各组均用 BCE + Dice、首次到达约束和原始影像。"
             "图增益为同一窗口 Graph 减去 Plain，单位为百分点。10 天结果复用下方 V2 的记录，不重复计数。"
             "这轮探索复用了已查看的测试集。[完整对比、逐日分数和空掩膜复核](unified_wildfire_windows/report_zh.md)", ""]
    for split, label in (("test","测试集"),("val","验证集")):
        records=[]
        for days in (10,8,5,3,2,1):
            d=data[split]["pairs"][str(days)]
            check(d["delta"], d["graph"] - d["control"])
            records.append([days, pct(d["control"]), pct(d["graph"]),
                            *[f"{100*v:+.3f}" for v in (d["delta"], *d["task_delta"], d["delta_positive"])],
                            f"{d['positive_seeds']}/3"])
        lines.extend(["### "+label, ""])
        table(lines, ["天数","Plain 综合","Graph 综合","图增益","AF 增益","BA 增益","蔓延增益",
                      "真值非空时综合增益","提升种子数"], records)
    return lines


def main():
    exp = rows(PUB/"validation_scores.csv")
    paired = rows(V1/"paired_training_runs.csv")
    v2 = [read(p) for p in (V2/"validation").glob("*.json")]
    plans = sorted(V3.glob("r*/plan.json"),key=lambda f:int(f.parent.name[1:]))
    runs = []
    one, two, three, tests, pair = (defaultdict(dict) for _ in range(5))
    for r in exp:
        k=(r["model"],r["loss"],r["physics"])
        add(one,k,r["seed"],[float(r["validation_score"])])
        runs.append(["V1",r["run_id"],r["seed"],r["source"],"综合",pct(r["validation_score"])])
    for r in paired:
        runs.append(["配对",r["run_id"],r["seed"],r["source"],r["validation_target"],pct(r["validation_score"])])
    for r in v2:
        k=(r["kind"],r["base"],r["physics"],r["aug"])
        add(two,k,r["seed"],from_json(r))
        runs.append(["V2",r["run_id"],r["seed"],"NRP","综合",pct(r["score"])])
    assert {x["run_id"] for x in read(V2/"plan.json")["rows"]} == {x["run_id"] for x in v2}
    for r in rows(V2/"all_validation.csv"):
        k=tuple(r[key] for key in ("kind","base","physics","aug"))
        check(avg(two[k])[0],r["validation_iou"])
    for f in plans:
        plan=read(f)
        files=list((f.parent/"val").glob("*.json"))
        assert {p.stem for p in files} == {row["run_id"] for row in plan["rows"]}
        assert not list((f.parent/"test").glob("*.json")), "Extend the report for new test records"
        for p in files:
            r=read(p)
            assert r["split"]=="val" and plan["id"]==r["id"] and len(r["event_counts"])==7
            add(three,(plan["round"],r["kind"]),r["seed"],from_json(r))
            runs.append(["V3 "+plan["round"],r["run_id"],r["seed"],"NRP","综合",pct(r["score"])])
    for r in rows(PUB/"scores_by_seed.csv"):
        key=("v1",r["model"],r["loss"],r["physics"])
        add(tests,key,r["seed"],metrics(r))
    for r in rows(V2/"report/test_by_seed.csv"):
        key=tuple(r["recipe"].split("/"))
        if key[0]=="v2":
            add(tests,key,r["seed"],metrics(r))
        elif key[0]=="v1":
            for a,b in zip(tests[key][int(r["seed"])],metrics(r)):
                check(a,b)
    for r in rows(V2/"hybrid/by_seed.csv"):
        add(pair,(r["split"],r["system"]),r["seed"],metrics(r,HYKEYS))
    for r in rows(V1/"paired_scores_by_seed.csv"):
        for a,b in zip(pair["test",r["system"]][int(r["seed"])],metrics(r)):
            check(a,b)
    front = read(V2/"hybrid/front_only.json")
    for split in ["val","test"]:
        for i,s in enumerate(SEEDS):
            values = {k:front[split][k]["front_only_by_seed"][i] for k in HYKEYS}
            add(pair,(split,"front_only"),s,metrics(values,HYKEYS))
    assert len(one)==120 and len(two)==32 and len(three)==36 and len(paired)==12
    assert len(tests)==45 and len(pair)==8
    assert len(runs)==len(set((r[0],r[1]) for r in runs))==576
    assert all(sum(int(t[2])==s for t in runs)==192 for s in SEEDS)
    windows = window_section(runs)
    new = len(runs) - 576
    assert len(set((r[0],r[1]) for r in runs)) == len(runs)
    assert all(sum(int(t[2])==s for t in runs)==len(runs)//3 for s in SEEDS)
    extra = f"，短窗口对比 {new} 次" if new else ""
    ntest = len(tests)+4+new//3
    buf=["# TS-SatFire 三任务训练总表", "",
         f"保留种子 **42、43、45**，共 **{len(runs)} 次训练**。其中 V1 主矩阵 360 次，独立配对 12 次，V2 新训练 96 次，V3 改图 108 次{extra}。两种混合方案仅复用权重。共 {147+new} 个已测试权重，按系统和配置汇总得到 {ntest} 行测试结果，包含两种混合方案。", "",
         "[逐次训练清单](training_runs_zh.md) · [V3 配对与空掩膜复核](unified_wildfire_v3/validation_summary_zh.md) · [V3 模型结构与权重位置](unified_wildfire_v3/README.md)", "",
         "IoU 以百分数表示，增益用百分点。AF 为活动火，BA 为当日累计烧毁面积，D1–D5 为未来每日新增烧毁区。先按火场等权，再对三种子取均值。综合分是 AF、BA、五日蔓延均值的算术平均，真值和预测均为空时该项计 1。验证集 7 场火，测试集 12 场火，两者分表。", "",
         "这三个种子来自早期观察结果后的筛选，属于事后子集。V3 使用相同子集进行探索，未在测试集上评估。表内保留原冻结配置，不能按测试分数重新指定论文主模型。", "",
         *windows, "## V3 最近 12 轮验证结果", "",
         "每轮三种结构各训练三次。self 保留十日影像输入和卷积网络，限制该轮研究的消息传递。增益相对同轮 self 计算，正目标增益只统计对应输出真值非空的火场。每组使用 BCE + Dice、首次到达约束和 D4 数据增强。", ""]
    cmp={(r["round"],r["model"]):r for r in rows(V3/"paired.csv") if r["split"]=="val"}
    summary=[]
    details=[]
    for f in plans:
        plan=read(f)
        for m in plan["models"]:
            k=(plan["round"],m)
            d=cmp[k]
            check(avg(three[k])[0],d["score"])
            delta=["—","—","—"] if m==plan["control"] else [
                f"{100*float(d[key]):+.3f}" for key in ("gain","gain_positive")]+[d["seeds_better"]+"/3"]
            summary.append([*k,*scores(three[k])[:4],*delta])
            details.append([*k,*scores(three[k])[4:],*[pct(three[k][s][0]) for s in SEEDS]])
    table(buf,["轮次","结构",*HEAD[:4],"综合增益","正目标增益","提升种子数"],summary,2)
    buf.extend(["## Unified 与 Separate 独立配对及混合预测", "",
                "均采用 BCE + Dice，无物理约束。Unified 为独立配对训练的一套模型，Separate 为每个种子分别训练 AF、BA、蔓延三个模型。混合 A 用 Unified 提供 AF、BA 和 D1，混合 B 只用 Unified 的 D1，其余输出取自 Separate。两种搭配均为查看测试表现后的探索，未将 D1 预测递归输入 Separate。", ""])
    systems={"joint":"Unified Graph","separate":"Separate Graph","hybrid":"混合 A","front_only":"混合 B"}
    for split,label in [("test","测试集"),("val","验证集")]:
        buf.extend(["### "+label,""])
        table(buf,["方案",*HEAD],[[name,*scores(pair[split,k])] for k,name in systems.items()])
    buf.extend(["## V2 测试集 · 24 组", "",
        "Plain 无邻居消息。Graph 使用多尺度地形图。Coupled 把预测的 AF 与 BA 送入蔓延分支。Rollout 还使用之前的预测逐日修正。raw 为原始输入，d4 为同步旋转翻转增强。星号标示原验证流程选定的主配置。", ""])
    primary=read(V2/"report/primary.json")["primary"]
    table(buf,["模型","损失","物理","增强",*HEAD],
          [[MODELS[k[1]]+(" ★" if "/".join(k)==primary else ""),*k[2:],*scores(tests[k])]
           for k in sorted(tests) if k[0]=="v2"],4)
    buf.extend(["## V1 测试集 · 21 组", "",
                "星号标示每个架构原验证流程选定的配置。V1 的 Graph 和独立配对中的 Unified Graph 分别训练，不能合并。none 为无物理约束，state 为状态约束，local 为局部约束，both 为两者同时使用，arrival 为后续新引入的首次到达约束。", ""])
    fixed={(r["model"],r["loss"],r["physics"]) for r in rows(PUB/"validation_selected_architectures.csv")}
    table(buf,["模型","损失","物理",*HEAD],
          [[MODELS[k[1]]+(" ★" if k[1:] in fixed else ""),*k[2:],*scores(tests[k])]
           for k in sorted(tests) if k[0]=="v1"],3)
    buf.extend(["## V1 验证集 · 120 组", "", "每个单元格对应一种模型、损失和物理设置的三种子平均综合 IoU。未选中测试的配置仅有验证成绩。",""])
    names=["graph","no_graph","unet","convlstm","swinunetr"]
    table(buf,["损失","物理",*[MODELS[n] for n in names]],
          [[loss,phys,*[pct(avg(one[m,loss,phys])[0]) for m in names]]
           for loss in sorted(set(k[1] for k in one)) for phys in ["none","state","local","both"]],2)
    buf.extend(["## V2 验证集 · 32 组", ""])
    table(buf,["模型","损失","物理","增强",*HEAD],
          [[MODELS[k[0]],*k[1:],*scores(two[k])] for k in sorted(two)],4)
    buf.extend(["## V3 逐日验证与各种子综合 IoU", ""])
    table(buf,["轮次","模型",*HEAD[4:],"种子 42","种子 43","种子 45"],details,2)
    buf.extend(["## 数据来源", "",
                "- [V1 主矩阵](unified_wildfire_42_43_45/main-holdout-v1/publication/README.md)及[独立配对说明](unified_wildfire_42_43_45/README.md)",
                "- [V2 实验说明](unified_wildfire_v2/README.md)、[混合 A](unified_wildfire_v2/hybrid/by_seed.csv)及[混合 B](unified_wildfire_v2/hybrid/front_only.json)",
                "- [V3 配对结果](unified_wildfire_v3/paired.csv)及[逐场敏感性分析](unified_wildfire_v3/sensitivity.csv)",""])
    ledger=[f"# {len(runs)} 次训练记录", "", "[返回总表](training_summary_zh.md)", "",
            "每行对应一次训练，分数为验证 IoU 百分数。Separate 的每次训练只报告其自身任务。来源指完成训练的平台。混合方案不新增训练。",""]
    for stage in dict.fromkeys(r[0] for r in runs):
        ledger.extend(["## "+stage,""])
        table(ledger,["训练编号","种子","来源","评分目标","验证 IoU"],
              [[f"`{r[1]}`",*r[2:]] for r in sorted(runs) if r[0]==stage],4)
    for f,lines in [("training_summary_zh.md",buf),("training_runs_zh.md",ledger)]:
        (OUT/f).write_text("\n".join(lines),encoding="utf-8")
    print("OK",len(runs),"training records,",ntest,"test summaries")


if __name__=="__main__":
    main()
