"""Space-time overlap block sensitivity to correlation in the 12-fire benchmark."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
from region_review import overlaps
from report_review import OUT, BASE, NEW, LABEL, scores, table, read, design, load_split, signed


def main():
    manifest=read(OUT.parent/"nrp_unified_wildfire_v1/input/manifest.json")
    v6=OUT.parent/"unified_wildfire_v6"
    data=dict(version=1,manifest=manifest,batch=4,epochs=40,window=10,horizon=5)
    sha=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    plans={v6:design(v6,BASE,sha),OUT:design(OUT,NEW,sha)}
    stamps,params={},dict(BASE)
    for split in ("val","test"):
        events=sorted(manifest[split])
        cubes,_,missing=load_split(OUT,split,plans,events,stamps,params)
    edges,comp=overlaps(Path("D:/ts-satfire"),manifest["test"])
    assert len(comp)==7 and len(edges)==6 and len(events)==12
    incidence=np.array([[int(e in g) for e in events] for g in comp.values()])
    assert np.all(incidence.sum(0)==1)
    # Sample blocks as wholes and keep event weights equal within each resample.
    draws=np.random.default_rng(731).integers(len(comp),size=(10000,len(comp)))
    weights=incidence[draws].sum(1)
    weights=weights/weights.sum(1,keepdims=True)
    lines=["# 按时空重叠分组的敏感性分析","",
           "12 场测试火灾形成 7 个可能相关的组。每次有放回抽取 7 组，同一组中的火场一起进入样本，"
           "再对抽到的每个火场等权。保持种子、时长和模型配对不变。区间列为 10,000 次抽样中配对平均差值的 2.5 和 97.5 百分位数，单位为百分点。",
           "相邻裁剪区相交只提示可能相关，无法证明组间独立。仅有 7 组，区间仍有较大不确定性。"
           "这些是对原火场等权结果的敏感性分析，不改变主分数，也不用于选择架构。","",
           "[分组依据与成员](regions_zh.md) · [常规逐火场配对](report_zh.md) · [数值](blocked.csv)",""]
    if missing:
        lines+=["尚未收齐 "+ "、".join(missing)+"。",""]
    raw={k:scores(x)[1] for k,x in cubes.items()}
    rows=[]
    for length in ("mean",10):
        lines.extend(["## "+("六时长等权" if length=="mean" else "十天输入"),""])
        display=[]
        for k in raw:
            ref="noarrival" if k=="separate" else "space"
            if ref==k or ref not in raw:
                continue
            delta=(raw[ref]-raw[k])[:(6 if length=="mean" else 1)].mean((0,1))
            af,ba,front=delta[:,0],delta[:,1],delta[:,2:].mean(1)
            diff=np.stack(((af+ba+front)/3,af,ba,front),1)
            lo,hi=np.quantile(weights@diff,(.025,.975),axis=0)
            row=dict(days=length,reference=ref,kind=k)
            disp=[LABEL[ref]+" − "+LABEL[k]]
            for i,m in enumerate(("iou","af","ba","front")):
                val=diff[:,i].mean()
                row[m],row["low_"+m],row["high_"+m]=val,lo[i],hi[i]
                disp.append(f"{signed(val)} [{signed(lo[i])}, {signed(hi[i])}]")
            display.append(disp)
            rows.append(row)
        table(lines,["比较","综合","AF","BA","FFPM"],display)
    (OUT/"blocked_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    with (OUT/"blocked.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()

