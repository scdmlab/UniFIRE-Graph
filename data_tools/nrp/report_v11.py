"""Validation gate and event diagnostics for fixed-checkpoint support adjustments."""
import csv
import numpy as np
from launch_v11 import OUT,V9,read,save
from launch_v9 import V8
from report_v9 import summarize,validate,table,pct,signed
from score_v9 import tasks


def panel(p,split):
    modes=p["modes"] if split=="val" else ["raw",read(OUT/"selection.json")["kind"]]
    events=sorted(read(OUT.parent/"nrp_unified_wildfire_v1/input/manifest.json")[split])
    data,epochs={},{}
    for k in ["message","focus",*modes]:
        root={"focus":V9,"message":V8}.get(k,OUT)
        a=[]
        epochs[k]={}
        for d in p["days"]:
            b=[]
            for s in p["seeds"]:
                rid=f"{s}_{k}"
                r=read(root/split/f"{rid}_{d:02d}.json")
                assert r["days"]==d and r["run_id"]==rid and r["split"]==split
                if k in modes:
                    assert r["id"]==p["id"]
                if k!="message":
                    assert r["checkpoint_sha256"]==p["initial"][str(s)]["sha256"]
                epochs[k][s]=r["epoch"]
                z=np.asarray([r["event_counts"][e] for e in events])
                support=data.get("message",None)
                base=support[0,0] if support is not None else z
                validate(r,events,base[...,0]+base[...,2])
                b.append(z)
            a.append(b)
        data[k]=np.array(a)
        if k in modes and k!="raw":
            assert np.array_equal(data[k][...,:3,:],data["raw"][...,:3,:])
    rows,_=summarize(split,data,epochs)
    for (k,d),r in rows.items():
        idx=slice(None) if d=="mean" else [p["days"].index(d)]
        a=data[k][idx][...,2:,:]
        fp=a[...,1]; zero=(a[...,0]+a[...,2])==0
        r["empty_fp"]=int(fp[zero].sum())
        r["empty_hits"]=int((fp[zero]>0).sum())
        r["empty_pairs"]=int(zero.sum())
        r["replay_changes"]=int(np.any(data["focus"][idx]!=data["raw"][idx],axis=-1).sum())
    return rows


def choose(p):
    rows=panel(p,"val")
    valid=[]
    ref=rows["raw","mean"]["empty_fp"]
    for k in p["modes"]:
        r=rows[k,"mean"]
        passed=(k!="raw" and min(r["delta_"+x] for x in ("af","front","positive_front"))>0
                and r["ba_changed_triplets"]==0 and rows[k,10]["delta_iou"]>0
                and r["empty_fp"]<=.9*ref)
        print(k,"val vs V8: AF, FF, nonempty FF, score10, fp vs raw",
              *(round(100*x,4) for x in [r["delta_af"],r["delta_front"],r["delta_positive_front"],
                                           rows[k,10]["delta_iou"],r["empty_fp"]/ref-1]),passed)
        if passed:
            valid.append(k)
    pick=max(valid,key=lambda k:rows[k,"mean"]["positive_front"],default=None)
    print("selected",pick)
    save(OUT/"validation_choice.json",dict(id=p["id"],eligible=valid,kind=pick))
    return dict(id=p["id"],kind=pick,initial=p["initial"]) if pick else None


def main():
    p=read(OUT/"plan.json")
    lock=choose(p)
    test=(OUT/"selection.json").exists()
    if test:
        assert lock==read(OUT/"selection.json")
    lines=["# V11 火线推进误报复核","",
           "沿用 V9 Focus 的三个检查点，不增加训练或推理次数。仅修正 D2–D5 的原始分数，修正强度随预测距离线性增加。AF、BA、D1 保持原输出。",
           "本轮由 V9 测试结果引发，设计和筛选都属于探索。验证集选择后只在同一批测试火场评估入选方案及原权重复现，未将新结果作为独立确认。种子 42、43、45 此前经过筛选。","",
           "[V10 验证](../unified_wildfire_v10/report_zh.md)显示按局部火点密度降低远期预测可减少误报，同时保留非空蔓延收益。V11 沿用其筛选条件。raw 为原样复现。第 k 天的 logit 减去 (k−1)/4 × [b + a × exp(−16 × S)]，S 为邻域 9×9 的当日 AF 概率均值。六个候选的 (b, a) 分别为 moderate (0.25, 1.5)、steady (0.5, 1.5)、strong (0.75, 1.5)、steep (0.25, 3)、wide (0.5, 3)、local (0, 4.5)。所有方案在 0.5 概率处二值化。","",
           "验证时要求六时长均值的 AF、FFPM、非空 FFPM 和 10 天综合分高于 V8 Message，BA 计数不变。零增长火场的累计误报像素相对 raw 至少减少 10%，通过后按非空 FFPM 最高者选择。全时长、全种子共用一条规则。","",
           "入选方案为 **"+lock["kind"]+"**。" if lock else "没有候选通过验证，不评估测试集。","",
           "百分数为 IoU。主分数按火场等权，空并集计 1。非空 FFPM 逐个预测日仅对真值非空火场取平均。误报统计限于该日真值全空的火场，累加所有时点、种子及所列输入长度，重复观测并非独立样本。","",
           "[V9 训练与配对结果](../unified_wildfire_v9/report_zh.md) · [实现](../../data_tools/nrp/support_v11.py) · [原始分数](scores.csv)",""]
    allrows=[]
    for split in (["val","test"] if test else ["val"]):
        rows=panel(p,split)
        allrows.extend(rows.values())
        arms=list(dict.fromkeys(k for k,d in rows))
        lines.extend(["## "+("验证集" if split=="val" else "测试集"),"",
            f"原权重重放与 V9 Focus 存档之间有 {rows['raw','mean']['replay_changes']} 组三元计数发生变化。",""])
        head=["方案","综合","AF","BA","FFPM","非空 FFPM","D1","D2","D3","D4","D5","空目标误报像素","有误报的空目标组数"]
        def fmt(k,d):
            r=rows[k,d]
            return [dict(message="V8 Message",focus="V9 Focus").get(k,k),
                    *[pct(r[x]) for x in ("iou","af","ba","front","positive_front","d1","d2","d3","d4","d5")],
                    str(r["empty_fp"]),str(r["empty_hits"])+"/"+str(r["empty_pairs"])]
        for d,title in (("mean","六时长等权"),(10,"10 天输入")):
            lines.extend(["### "+title+"（%）",""])
            table(lines,head,[fmt(k,d) for k in arms])
        if lock:
            k=lock["kind"]
            lines.extend(["### 入选方案逐时长（%）",""])
            table(lines,["天数"]+head[1:],[[str(d)]+fmt(k,d)[1:] for d in p["days"]])
            lines.extend(["### 相对 V8 Message 的增益及 95% 区间（百分点）","",
                          "按火场配对重采样 10,000 次，固定保留种子和输入长度，区间未校正模型筛选及多重比较。",""])
            table(lines,["历史长度","综合","AF","BA","FFPM","非空 FFPM"],
                [[str(d)]+[signed(r["delta_"+x])+" ["+signed(r["ci_low_"+x])+", "+signed(r["ci_high_"+x])+"]"
                          for x in ("iou","af","ba","front","positive_front")]
                 for d in ["mean",10] for r in [rows[k,d]]])
    with (OUT/"scores.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(allrows[0]))
        writer.writeheader()
        writer.writerows(allrows)
    (OUT/"report_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
