"""Predefine supplementary cohorts, then run the same locked models without optimization."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
import torch
from export_review import TARGET,paths
from launch_review import OUT,V6,HERE,read,save
from unified_worker import colab_definitions
from report_windows import pct,table,signed
from report_v9 import scores,bootstrap
from universal_v6 import Universal as V6Model
from universal_v8 import Universal as V8Model
from universal_v9 import Universal as V9Model
from support_v11 import Universal as V11Model

D=OUT/"short5"
AZ=("US_2021_AZ3345510938920210616","US_2021_AZ3368910927620210616")
RISK=("20899721","24332760")
ARMS={"plain":"V6 Plain","self":"V6 Self","space":"V6 Space","message":"V8 Message",
      "focus":"V9 Focus","local":"V11 Local"}
SEEDS=[42,43,45]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    m=read(D/"manifest.json")
    past=read(OUT.parent/"nrp_unified_wildfire_v1/input/manifest.json")
    assert set(m).isdisjoint(set().union(*(set(past[sp]) for sp in ("train","val","test"))))
    assert len(m)==34 and set(AZ+RISK)<=set(m)
    locked=read(OUT.parent/"unified_wildfire_v11/selection.json")
    assert locked["kind"]=="local"
    p=dict(arms=ARMS,seeds=SEEDS,weights=paths(),v11=locked,
           manifest=digest(D/"manifest.json"),observations=5,forecast=5,threshold=.5,
           files={str(f.relative_to(D)):digest(f) for f in sorted((D/"events").glob("*/*.npy"))},
           grids="5-day original notebook pack, 5-day horizon. No externally supplied weather.",
           protocol="Evaluate every eligible previously excluded event. Do not refit. No selection or promotion. "
                    "Primary comparison Space minus Self. Other models are descriptive. "
                    "Report IoU with empty unions equal to one and per-channel truth-positive IoU. "
                    "Sensitivity A excludes all events overlapping old data in time and tile extent. "
                    "Sensitivity B also excludes both overlapping AZ events. Preserve original ordering.",
           exclude_a=list(RISK),exclude_b=list(RISK+AZ))
    assert len(p["files"])==170
    if (D/"protocol.json").exists():
        assert p==read(D/"protocol.json")
    else:
        save(D/"protocol.json",p)
    print("Frozen",len(m),list(ARMS),digest(D/"protocol.json"))
    return p


def evaluate():
    p=freeze()
    c=colab_definitions(HERE.parent/"colab/unified_wildfire_a100.ipynb")
    assert (c["T"],c["K"],c["BATCH"])==(10,5,4)
    c["T"]=5
    m=read(D/"manifest.json")
    win=c["Windows"](D/"events",m)
    assert len(win)==74
    dataset=c["GPUWindows"](win)
    x=next(iter(c["batch_loader"](dataset)))[0]
    assert x.shape==(4,5,8,256,256)
    pid=digest(D/"protocol.json")
    for kind in ARMS:
        for seed in SEEDS:
            rid=str(seed)+"_"+("focus" if kind=="local" else kind)
            name=rid+".pt"
            path=TARGET/name
            ref=p["weights"][name]
            assert digest(path)==ref["sha256"]
            dest=D/"records"/f"{seed}_{kind}.json"
            if dest.exists():
                assert read(dest)["protocol"]==pid and read(dest)["sha256"]==ref["sha256"]
                continue
            ck=torch.load(path,map_location="cpu",weights_only=True)
            assert (ck["protocol"],ck["run_id"],ck["epoch"])==(ref["id"],rid,ref["epoch"])
            model={"local":V11Model,"focus":V9Model,"message":V8Model}.get(kind,V6Model)(kind)
            model.load_state_dict(ck["model"],strict=True)
            model.cuda().eval()
            result=c["evaluate"](model,c["batch_loader"](dataset),torch.device("cuda"))
            assert set(result["event_counts"])==set(m)
            result.update(protocol=pid,kind=kind,seed=seed,sha256=ref["sha256"],gpu=torch.cuda.get_device_name())
            save(dest,result)
            print("Completed",kind,seed,flush=True)
            del model
    report()


def report():
    p=read(D/"protocol.json")
    all_ids=sorted(read(D/"manifest.json"))
    pid=digest(D/"protocol.json")
    counts={}
    for kind in ARMS:
        records=[read(D/"records"/f"{s}_{kind}.json") for s in SEEDS]
        assert all(r["protocol"]==pid and r["kind"]==kind and r["seed"]==s for s,r in zip(SEEDS,records))
        counts[kind]=np.array([[[r["event_counts"][e] for e in all_ids] for r in records]])
        assert np.array_equal(counts[kind][...,0]+counts[kind][...,2],counts["plain"][...,0]+counts["plain"][...,2])
    assert np.array_equal(counts["local"][...,:3,:],counts["focus"][...,:3,:])
    lines=["# 五天输入和五天预测的补充评估","",
           "原主实验要求每个时点都能回看十日。此处从原先未入组的 119 个事件重新按五日历史筛选，使用相同的中心裁剪、观测有效性、累计标签和未来五日目标。所有合格 ID 与原 59 个火场不同。新样本的观测日期与主表不同，不能拼接到主表或直接用来比较五天和十天。","",
           "首次推理前固定权重、阈值和排除规则。无新增训练或按本批结果选模。主比较为 V6 Space 减 V6 Self，其他模型作描述性补充。使用 42、43、45 三个早期筛选后保留的种子。按火场等权，原口径空并集计 1。非空 FFPM 逐日只统计真值非空火场。单位为 %，差值为百分点。","",
           "敏感性 A 排除与原训练或验证数据存在同期裁剪区相交的两个事件 20899721 和 24332760。敏感性 B 再同时排除两个相互重叠的亚利桑那州事件 "+ "、".join(AZ)+"。重叠按观测或预测日期交集和中心裁剪范围相交定义，仅表示可能相关。这是同源短历史补充评估，不能替代独立的跨地区或跨年份外部验证。","",
           "[冻结方案](protocol.json) · [资格清单](eligibility.json) · [事件记录](records/) · [汇总](scores.csv)",""]
    rows=[]
    m=read(D/"manifest.json")
    c=colab_definitions(HERE.parent/"colab/unified_wildfire_a100.ipynb")
    c["T"]=5
    for tag,excluded in (("全部",[]),("敏感性 A",p["exclude_a"]),("敏感性 B",p["exclude_b"])):
        idx=[i for i,e in enumerate(all_ids) if e not in excluded]
        n=len(c["Windows"](D/"events",{all_ids[i]:m[all_ids[i]] for i in idx}))
        per={}
        for k,a in counts.items():
            metrics,iou,present=scores(a[:,:,idx])
            per[k]=iou
            r=dict(group=tag,events=len(idx),anchors=n,model=ARMS[k])
            for key,val in metrics.items():
                r[key]=float(val.mean())
                for i,s in enumerate(SEEDS):
                    r[key+"_"+str(s)]=float(val[0,i])
            rows.append(r)
        lines.extend([f"## {tag} · {len(idx)} 场火 · {n} 个预测时点","",
                     "AF、BA、D1–D5 真值非空事件数依次为 "+"、".join(map(str,present.sum(0)))+"。",""])
        table(lines,["模型","综合","AF","BA","FFPM","非空 FFPM","D1","D2","D3","D4","D5"],
              [[r["model"]]+[pct(r[x]) for x in ("iou","af","ba","front","positive_front","d1","d2","d3","d4","d5")]
              for r in rows if r["group"]==tag])
        diff=(per["space"]-per["self"]).mean((0,1))
        draws=np.random.default_rng(731).integers(len(idx),size=(10000,len(idx)))
        bounds=bootstrap(diff,present,draws)
        gains=diff.mean(0)
        avg=(gains[0]+gains[1]+gains[2:].mean())/3
        lines.extend(["Space 对 Self 的平均综合差为 "+signed(avg)+"，火场配对 95% 区间为 ["+
                      ", ".join(signed(x) for x in bounds["iou"]) + "]。重复抽样固定种子，未校正多重比较。",""])
    with (D/"scores.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (D/"report_zh.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    {"freeze":freeze,"evaluate":evaluate,"report":report}[sys.argv[1]]()

