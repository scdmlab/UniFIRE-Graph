"""Post hoc duration analysis on the original 12 paired fires."""
from report_ts3d import (protocol, collect_counts, per_event, reduce_events, OUT,
                          LENGTHS, label, table, pct, signed)
from region_review import overlaps
from pathlib import Path
import numpy as np
import csv

def freq(index):
    draws=np.random.default_rng(731).integers(len(index),size=(10000,len(index)))
    return index[draws].sum(1)

def main():
    m,seeds,kinds,plans=protocol(OUT)
    cubes,_,_,_=collect_counts(m,seeds,plans)
    cubes=cubes['test']
    events=sorted(m['test'])
    edges,groups=overlaps(Path('D:/ts-satfire'),m['test'])
    g=np.array([[int(e in group) for e in events] for group in groups.values()])
    assert (len(events),len(groups),len(edges))==(12,7,6) and (g.sum(0)==1).all()
    freq_event=freq(np.eye(len(events)))
    freq_group=freq(g)
    one=np.ones((1,len(events)))
    data={k:per_event(cube) for k,cube in cubes.items()}
    raw=cubes['space'][0,0]
    present=(raw[:,:,0]+raw[:,:,2])>0
    lines=["# 3D 对照按历史长度分组的敏感性分析","",
           "原始主指标对 10、8、5、3、2、1 天等权。看到短序列与长序列的差距后，另列 1、2 天与 3、5、8、10 天两个分组。"
           "每个分组仍使用同一套验证选点。此项事后分析不能替代原主指标。","",
           "差值单位为百分点，左侧模型减右侧。按 12 场火或 7 个时空重叠组配对重采样 10,000 次。"
           "两种区间都保留模型、时长和种子配对。组内火场仍各占一份权重。没有校正多重比较和事后筛选。","",
           "[主结果](report_zh.md) · [分组依据](../unified_wildfire_v6_review/regions_zh.md) · [分任务区间](sensitivity.csv)",""]
    rows=[]
    available=[k for k in kinds if k in data]
    if not available:
        raise ValueError("No complete matched models")
    sections=[("六时长",LENGTHS),("1、2 天",(1,2)),("3、5、8、10 天",(3,5,8,10)),("10 天",(10,))]
    for name,days in sections:
        idx=[LENGTHS.index(d) for d in days]
        values={k:v[idx].mean((0,1)) for k,v in data.items()}
        lines.extend([f"## {name}",""])
        disp=[]
        for ref in ("space","message"):
            for k in available:
                diff=values[ref]-values[k]
                means=reduce_events(diff,present,one)
                events_ci=reduce_events(diff,present,freq_event)
                groups_ci=reduce_events(diff,present,freq_group)
                row=dict(days=",".join(map(str,days)),reference=ref,kind=k)
                left=reduce_events(values[ref],present,one)["iou"][0]
                right=reduce_events(values[k],present,one)["iou"][0]
                row.update(left=left,right=right)
                for key in ('iou','af','ba','d1','front','positive_front'):
                    row[key]=means[key][0]
                    for unit,raw in [('event',events_ci),('group',groups_ci)]:
                        row[unit+"_low_"+key],row[unit+"_high_"+key]=np.nanquantile(raw[key],[.025,.975])
                rows.append(row)
                disp.append([label(ref)+" − "+label(k),pct(left),pct(right),signed(row["iou"]),
                             *["["+signed(row[t+"_low_iou"])+", "+signed(row[t+"_high_iou"])+"]" for t in ("event","group")]])
        table(lines,["比较","左侧综合 IoU (%)","右侧综合 IoU (%)","差值","逐场 95% 区间","逐组 95% 区间"],disp)
    with (OUT/'sensitivity.csv').open("w",encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT/'sensitivity_zh.md').write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(rows),"sensitivity rows")

if __name__=="__main__":
    main()
