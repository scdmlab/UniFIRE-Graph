"""Verify static and dynamic overlap suggested by exact patch matches."""
from collections import Counter
import itertools
import json
import zipfile
import numpy as np
from audit_overnight_inputs import DATA,OUT,patches,make_folds,validate_folds


def get(e,*names):
    with zipfile.ZipFile(DATA/"events"/(e+".zip")) as src:
        def load(name):
            with src.open(name+".npy") as f:
                return np.load(f,allow_pickle=False)
        return [load(n) for n in names]


def extent(shift):
    assert abs(shift)<256
    return slice(max(0,-shift),min(256,256-shift)),slice(max(0,shift),min(256,256+shift))


def audit_pair(e,f,offsets,tiles,all_days,used,anchors):
    (di,dj),votes=offsets.most_common(1)[0]
    assert len(offsets)==1 and votes>=1
    i,u=extent(di)
    j,v=extent(dj)
    A,B=(i,j),(u,v)
    same=np.all(tiles[e][:,i,j]==tiles[f][:,u,v],axis=0)
    assert same.sum()>=16**2
    inputs=sorted(used[e]&used[f])
    common=sorted(anchors[e]&anchors[f])
    rec=dict(events=[e,f],offset=[di,dj],votes=votes,static_pixels=int(same.sum()),
             input_days=len(inputs),same_day_pixels=0,same_cutoffs=len(common),
             full_history_pixels=0,active_both=0,burn_both=0,front_both=0,
             active_either=0,burn_either=0,front_either=0)
    if not inputs:
        return rec
    xa,ya=get(e,"image","label")
    xb,yb=get(f,"image","label")
    shared={}
    for day in inputs:
        x=xa[all_days[e][day],:,i,j]
        y=xb[all_days[f][day],:,u,v]
        mask=same&np.all(x==y,axis=0)&np.any(x!=0,axis=0)
        shared[day]=mask
        rec["same_day_pixels"]+=int(mask.sum())
    for d in common:
        keep=np.logical_and.reduce([shared[h] for h in range(d-9,d+1)])
        rec["full_history_pixels"]+=int(keep.sum())
        def targets(label,idx,coords):
            row,col=coords
            y=label[idx:idx+6,:,row,col].astype(bool)
            assert y[:,2].all()
            return dict(active=y[0,0],burn=y[0,1],front=y[1:,1]&~y[:-1,1])
        y1=targets(ya,all_days[e][d],A)
        y2=targets(yb,all_days[f][d],B)
        for key in y1:
            rec[key+"_both"]+=int((keep&y1[key]&y2[key]).sum())
            rec[key+"_either"]+=int((keep&(y1[key]|y2[key])).sum())
    return rec


def audit():
    manifest=json.loads((DATA/"manifest.json").read_text(encoding="utf8"))
    train,dev=manifest["train"],manifest["val"]
    folds=make_folds(train)
    validate_folds(train,dev,folds)
    fold={e:i for i,f in enumerate(folds) for e in f}
    for e in dev:
        fold[e]=-1
    tiles,all_days,used,anchors={},{},{},{}
    for e,rows in sorted({**train,**dev}.items()):
        t,dates,idx=get(e,"static","dates","anchors")
        assert rows==idx.tolist() and np.all(np.diff(dates)==1)
        tiles[e]=t
        all_days[e]={int(d):i for i,d in enumerate(dates)}
        anchors[e]={int(dates[i]) for i in rows}
        used[e]={d-j for d in anchors[e] for j in range(10)}
    overlaps=[]
    for (e,f),pairs in sorted(patches(tiles).items()):
        offsets=Counter((u-i,v-j) for i,j,u,v in pairs)
        entry=audit_pair(e,f,offsets,tiles,all_days,used,anchors)
        if -1 in (fold[e],fold[f]):
            category="训练与选模" if fold[e]!=fold[f] else "两者均选模"
        else:
            category="训练池跨折" if fold[e]!=fold[f] else "训练池同折"
        entry.update(group=category,folds=[fold[e],fold[f]])
        overlaps.append(entry)
    return overlaps


def report(pairs):
    lines=["# 跨事件的局部输入与标签重合检查","",
           "从 [完整输入与小块核对](INPUT_AUDIT.md) 检出的事件对出发，所有匹配小块在各自事件对内给出同一整数偏移。"
           "按此偏移对齐像素，只保留三通道静态值完全相同的位置。观测日期按缓存日期编号逐日匹配。"
           "同一天还要求八个影像通道逐值相同且并非全部为零。完整历史要求两边在同一截止日都有样本，"
           "每个位置连续十天均满足上述条件。检查的是像素，不能推断其周围的全部模型输入也相同。","",
           "| 关系 | 静态局部重合对 | 同日像素相同对 | 十日像素相同对 | 同日 AF 共同正例对 | 同日 BA 共同正例对 | 同步增长共同正例对 |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for k in sorted({a["group"] for a in pairs}):
        group=[a for a in pairs if a["group"]==k]
        n=[sum(a[t]>0 for a in group) for t in ("same_day_pixels","full_history_pixels",
                                                "active_both","burn_both","front_both")]
        lines.append("| "+" | ".join(map(str,[k,len(group),*n]))+" |")
    lines.extend(["","下表的三项共同正例只在十日像素相同的位置统计。分子是同一位置和日期双方均为正例的次数，"
                  "分母是至少一方为正例的次数。增长严格要求同一截止日与相同预测日。0/0 表示未观察到这类正例。"
                  "同一位置可能跨截止日或事件对重复计数，不宜解释成独立样本数。","",
                  "| 事件对 | 分组 | 静态一致像素 | 同日一致像素次数 | 共同截止日 | 十日一致像素次数 | AF | BA | 增长 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
    for item in pairs:
        row=[" / ".join(item["events"]),item["group"],item["static_pixels"],item["same_day_pixels"],
             item["same_cutoffs"],item["full_history_pixels"]]
        row.extend(f"{item[t+'_both']}/{item[t+'_either']}" for t in ("active","burn","front"))
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.extend(["","严格匹配只是对重合的保守筛查。没有地理边界和重投影审计，不能把未检出完全一致的区域视作独立。"
                  "检出局部重合也不等同于整幅样本重复或模型直接读取未来标签。"
                  "原始划分和全部观测保持不变。按火场编号划分的结果应注明局部重合，不能作为空间独立验证。",""])
    return "\n".join(lines)


if __name__=="__main__":
    data=audit()
    root=OUT/"wildfire_night_20261215"
    (root/"overlap_pairs.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    (root/"OVERLAP.md").write_text(report(data),encoding="utf8")
    print("Checked all static candidate pairs",len(data))
