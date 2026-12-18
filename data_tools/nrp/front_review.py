"""Non-growth benchmark and daily-increment diagnostics. No fitted parameters."""
import numpy as np
import csv
from launch_review import OUT,V6,read
from report_windows import table,pct,signed


def load(part,version,arm):
    base=V6.parent/("unified_wildfire_v"+str(version)) if version!="review" else OUT
    short=OUT/"short5"
    files=[short/"records"/f"{s}_{arm}.json" for s in (42,43,45)] if part=="short" else [
        base/"test"/f"{s}_{arm}_{d:02d}.json" for d in (10,8,5,3,2,1) for s in (42,43,45)]
    if not all(f.is_file() for f in files):
        return None
    rows=[read(f)["event_counts"] for f in files]
    keys=sorted(read(short/"manifest.json") if part=="short" else read(OUT.parent/"nrp_unified_wildfire_v1/input/manifest.json")["test"])
    assert all(set(row)==set(keys) for row in rows)
    return np.array([[r[e][2:] for e in keys] for r in rows])


def evaluate(part,lines):
    models=[("V6 Plain",6,"plain"),("V6 Self",6,"self"),("V6 Space",6,"space"),
            ("V8 Message",8,"message"),("V9 Focus",9,"focus"),("V11 Local",11,"local")]
    if part!="short":
        models.extend((k,"review",a) for k,a in [("Pool","pool"),("Conv","conv"),("Space 无 arrival","noarrival"),
                      ("Separate","front"),("U-Net","unet"),("ConvLSTM","convlstm"),("SwinUNETR","swinunetr")])
    data={k:load(part,ver,arm) for k,ver,arm in models}
    ref=data["V6 Space"]
    support=ref[0,...,0]+ref[0,...,2]
    n=len(support)
    present=support>0
    assert present.any(0).all()
    # A forecast of an unchanged cumulative scar predicts zero future increments.
    empty=np.zeros_like(ref)
    empty[...,2]=support
    null=(~present).astype(float)
    draws=np.random.default_rng(731).integers(n,size=(10000,n))
    title="原测试集，12 场、六时长等权" if part=="main" else "补充数据，34 场、仅 5 天输入"
    lines.extend(["## "+title,"","D1–D5 各日真值非空的火场数依次为 "+"、".join(map(str,present.sum(0)))+"。",""])
    rows=[]
    for name,a in {"无新增":empty,**data}.items():
        if a is None:
            continue
        tp,fp,fn=np.moveaxis(a,-1,0)
        assert np.all(tp+fn==support)
        union=tp+fp+fn
        iou=np.divide(tp,union,out=np.ones_like(union,dtype=float),where=union>0).mean(0)
        positive=(iou*present).sum(0)/present.sum(0)
        diff=(iou-null).mean(1)
        lo,hi=np.quantile(diff[draws].mean(1),[.025,.975])
        row=dict(cohort=part,model=name,ffpm=iou.mean(),positive=positive.mean(),gain=diff.mean(),
                 low=lo,high=hi,positive_component=(iou*present).mean(),empty_component=(iou*(~present)).mean(),
                 false_alarm_rate=(fp[:,~present]>0).mean(),empty_fp=fp[:,~present].sum()/len(a))
        for j in range(5):
            for key,x in (("iou",iou[:,j].mean()),("positive",positive[j]),("nonempty_events",present[:,j].sum()),
                          ("recall",tp[:,:,j].sum()/max(1,(tp[:,:,j]+fn[:,:,j]).sum())),
                          ("precision",tp[:,:,j].sum()/max(1,(tp[:,:,j]+fp[:,:,j]).sum()))):
                row[f"d{j+1}_{key}"]=x
        rows.append(row)
    table(lines,["模型","FFPM","有新增贡献","无新增贡献","只计有新增","相对无新增","95% 区间","空目标误报率"],
          [[r["model"],*[pct(r[k]) for k in ("ffpm","positive_component","empty_component","positive")],
            signed(r["gain"]),f'[{signed(r["low"])}, {signed(r["high"])}]',pct(r["false_alarm_rate"])] for r in rows])
    for key,title in (("iou","全部火场 IoU"),("positive","仅真实有新增的火场 IoU"),("precision","像素精确率"),("recall","像素召回率")):
        lines.extend(["### "+title+"（%）",""])
        table(lines,["模型","D1","D2","D3","D4","D5"],[[r["model"]]+[pct(r[f"d{i}_{key}"]) for i in range(1,6)] for r in rows])
    return rows


def main():
    lines=["# 逐日新增预测与无新增参照","",
           "假设未来累计烧毁范围保持不变，则每天的新增图全为 0。该参照不需要知道当前真实烧毁区，且只用于 FFPM。"
           "按原评分规则，每个预测日对每个火场累计时点内的有效像素计数，预测和真值都为空时 IoU 计 1。有任何真实新增时，无新增参照的 IoU 为 0。","",
           "主分数可精确拆分为两部分。将所有有新增的火场日 IoU 之和除以完整火场日数，得到有新增贡献。无新增贡献来自没有新增且没有误报的项。"
           "只计有新增一列按各日有正例的火场数重新归一化，再平均五天。空目标误报率是空目标火场、预测日、输入长度和种子的组合中至少误报一个像素的比例。","",
           "IoU、召回率、精确率均以百分数显示，分差用百分点。像素诊断先汇总所有有效像素计数再计算，分母为零时取 0。"
           "95% 区间按火场对同一组种子与长度做 10,000 次配对重采样，未校正多重比较、模型筛选或火场间潜在重叠。"
           "主数据已在开发中使用。补充数据为同源的短序列，单列展示。仅纳入记录完整的模型。","",
           "[逐项计数与分差](front.csv) · [补充数据协议](short5/protocol.json)",""]
    rows=evaluate("main",lines)+evaluate("short",lines)
    with (OUT/"front.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT/"front_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

