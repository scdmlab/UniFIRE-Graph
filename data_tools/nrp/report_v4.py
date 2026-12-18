"""V4: compare matched graph arms first, then check absolute scores against Plain."""
import csv
import hashlib
from pathlib import Path
import numpy as np

from launch_v4 import OUT, REFERENCE, read, save, SEEDS
from metrics_v3 import compare
from report_windows import per_seed


NAMES = {"edge_smooth":"地形与特征加权平滑","edge_detail":"边界对比增强",
         "tele_self":"区域自环","tele_near":"相似近邻区域","tele_far":"相似远距离区域",
         "task_self":"任务自环","task_pair":"跨任务连边","task_chain":"跨任务与相邻预测日连边",
         "match_self":"时序自环","match_lag":"同位置跨日匹配","match_flow":"允许位移的跨日匹配",
         "plain":"8 天 Plain","graph":"原 8 天 Graph"}


def pct(x):
    return f"{x*100:.3f}"


def gain(x):
    return f"{x*100:+.3f}"


def write_rows(path, rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group(rows, split, source, events, epochs, records):
    grouped = {}
    for row in rows:
        rid = row["run_id"]
        name = row["kind"].removeprefix("win08_")
        assert row["days"]==8 and row["kind"].startswith("win08_")
        assert (row["base"],row["aug"],row["physics"]) == ("bce_dice","raw","arrival")
        r = read(source/split/(rid+".json"))
        assert r["split"]==split and all(r[k]==v for k,v in row.items())
        assert r["id"]==read(source/"plan.json")["id"]
        assert epochs.setdefault(rid,r["epoch"])==r["epoch"]
        _,item = per_seed(split, 8, name, r, events, None)
        records.append(item)
        grouped.setdefault(name,[]).append(r)
    for arm in grouped.values():
        assert sorted(r["seed"] for r in arm)==SEEDS
    return grouped


def analyze(split, plan, events, epochs, records):
    ref = read(REFERENCE/"plan.json")
    assert ref["original"]==plan["original"] and ref["id"]==plan["reference"]
    base = group([r for r in ref["rows"] if r["days"]==8],split,REFERENCE,events,epochs,records)
    data = group(plan["rows"],split,OUT,events,epochs,records)
    t = plan["target"]
    comparisons, scores, rows = {}, {}, []
    for name, items in {**base,**data}.items():
        assert name in NAMES
        absolute = compare(items,base["plain"])
        scores[name] = dict(iou=absolute["graph"], tasks=absolute["graph_tasks"],
                            days=np.mean([r["iou"][2:] for r in items],0).tolist(),
                            delta_plain=absolute["delta"], positive_plain=absolute["delta_positive"])
        if name in base or name.endswith("_self"):
            continue
        family = name.split("_")[0]
        control = "plain" if family=="edge" else family+"_self"
        d = compare(items,base["plain"] if control=="plain" else data[control])
        ok = (d["delta"]>=t["three_task_gain"] and
              sum(x>0 for x in d["by_seed"])>=t["positive_seeds"] and
              d["delta_empty0"]>t["min_empty_zero_gain"] and
              d["delta_positive"]>=t["positive_truth_gain"] and
              absolute["delta"]>t["min_gain_over_plain"])
        comparisons[name] = dict(control=control,matched=d,plain=absolute,passed=ok)
        record = dict(split=split,arm=name,control=control,iou=d["graph"],control_iou=d["control"],
                      delta=d["delta"],ci_low=d["ci95"][0],ci_high=d["ci95"][1],
                      delta_empty0=d["delta_empty0"],delta_positive=d["delta_positive"],
                      delta_plain=absolute["delta"],plain_ci_low=absolute["ci95"][0],
                      plain_ci_high=absolute["ci95"][1],positive_plain=absolute["delta_positive"],
                      improved_fires=sum(x>0 for x in d["by_event"]),passed=ok)
        for seed,v in zip(SEEDS,d["by_seed"]):
            record[f"gain_{seed}"]=v
        for k,v,w in zip(["af","ba","growth"]+[f"d{i}" for i in range(1,6)],
                         d["graph_tasks"]+scores[name]["days"],d["task_delta"]+d["day_delta"]):
            record[k],record["gain_"+k]=v,w
        rows.append(record)
    assert len(comparisons)==8
    return dict(scores=scores,comparisons=comparisons),rows


def section(lines, title, result, pick):
    lines.extend(["## "+title,"",
                  "差值以百分点表示。自环对照保留分支及参数，只限制该组研究的连边。"
                  "边界组的自环计算与原 Plain 相同。星号标记按验证集规则排名第一的候选。","",
                  "| 图设计 | 匹配对照 | 综合 IoU % | 对照 IoU % | 图增益 | 95% 区间 | 正目标增益 | 对 Plain | 提升种子 | 提升火场 | 达标 |",
                  "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |"])
    for name,item in result["comparisons"].items():
        d = item["matched"]
        mark = " ★" if name==pick else ""
        cells = [NAMES[name]+mark,NAMES[item["control"]],pct(d["graph"]),pct(d["control"]),
                 gain(d["delta"])," 至 ".join(map(gain,d["ci95"])),gain(d["delta_positive"]),
                 gain(item["plain"]["delta"]),f"{sum(x>0 for x in d['by_seed'])}/3",
                 f"{sum(x>0 for x in d['by_event'])}/{len(d['events'])}","是" if item["passed"] else "否"]
        lines.append("| "+" | ".join(cells)+" |")
    lines.extend(["","### 分任务及逐日分数","",
                  "| 模型 | 综合 | AF | BA | 蔓延均值 | D1 | D2 | D3 | D4 | D5 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name,d in result["scores"].items():
        lines.append("| "+NAMES[name]+" | "+" | ".join(map(pct,[d["iou"],*d["tasks"],*d["days"]]))+" |")
    lines.extend(["","### 与匹配对照的逐种子及分任务差值","",
                  "| 图设计 | 42 | 43 | 45 | 空并集计 0 | AF | BA | 蔓延均值 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name,item in result["comparisons"].items():
        d = item["matched"]
        lines.append("| "+NAMES[name]+" | "+" | ".join(map(gain,[*d["by_seed"],d["delta_empty0"],*d["task_delta"]]))+" |")
    lines.append("")


def main():
    plan=read(OUT/"plan.json")
    manifest=read(REFERENCE.parent/"nrp_unified_wildfire_v1/input/manifest.json")
    protocol=dict(version=1,manifest=manifest,batch=4,epochs=40,window=10,horizon=5)
    import json
    assert hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()==plan["original"]
    keys={r["run_id"] for r in plan["rows"]}
    assert len(keys)==33 and keys==set(plan["test_ids"])
    epochs,records={},[]
    assert {f.stem for f in (OUT/"val").glob("*.json")}==keys
    val,vrows=analyze("val",plan,sorted(manifest["val"]),epochs,records)
    choice=max(vrows,key=lambda r:(r["passed"],r["iou"],r["delta_positive"],r["arm"]))
    pick=choice["arm"]
    decision=dict(id=plan["id"],selection=pick,passed=choice["passed"],rule=plan["selection"])
    dest=OUT/"selection.json"
    if dest.exists():
        assert read(dest)==decision
    else:
        save(dest,decision)
    assert {f.stem for f in (OUT/"test").glob("*.json")}==keys
    test,trows=analyze("test",plan,sorted(manifest["test"]),epochs,records)
    assert len(records)==78
    write_rows(OUT/"by_seed.csv", records)
    write_rows(OUT/"comparisons.csv", vrows+trows)
    save(OUT/"results.json",dict(id=plan["id"],selection=decision,val=val,test=test))
    lines=["# V4 图结构实验","",
           "四个方向，八个候选，三个新增自环对照，共 33 次新训练。保留历史 8 天 Plain 和 Graph 作参照。"
           "三个种子为前期筛选后保留的 42、43、45。前期已查看测试集，8 天也源自此前的比较，本轮属于探索性实验。","",
           "每次按七个验证火场的综合 IoU 选择最佳轮次。全部方案在开跑前即确定需要评估，"
           "候选排序仅使用验证集，优先满足预设增益条件，再比较绝对验证分和正目标增益。","",
           "达标要求相对自身对照至少提高 1 个百分点、至少两个种子改善、空并集计 0 时仍有提升、"
           "仅计各通道真值非空的火场时提高至少 0.5 个百分点，且绝对综合分超过同窗口 Plain。"
           "综合分等权平均 AF、累计 BA 和五日新增烧毁区均值，主指标把真值与预测均空计为 1。"
           "95% 区间按火场配对重采样 10,000 次，固定三个种子，未校正多重比较。","",
           f"验证集达标 {sum(r['passed'] for r in vrows)}/8，验证排名首位为 **{NAMES[pick]}**。"
           f"测试集有 {sum(r['delta']>0 for r in trows)}/8 个超过自身对照，"
           f"{sum(r['delta_plain']>0 for r in trows)}/8 个超过原 8 天 Plain，"
           f"{sum(r['passed'] for r in trows)}/8 个达到相同增益条件。","",
           "[结构与协议](README.md) · [配对结果](comparisons.csv) · [逐种子分数](by_seed.csv) · [逐场差值](results.json)",""]
    section(lines,"测试集 · 12 个火场",test,pick)
    section(lines,"验证集 · 7 个火场",val,pick)
    (OUT/"report_zh.md").write_text("\n".join(lines),encoding="utf8")
    print("Validation choice",pick,choice["passed"])
    for r in trows:
        print(r["arm"],pct(r["iou"]),gain(r["delta"]),gain(r["delta_plain"]),r["passed"])


if __name__=="__main__":
    main()
