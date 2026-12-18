"""Audit development-only event coordinates and static rasters before V25.

No original raster geotransform is assumed. A fitted location-to-offset
conversion is checked against every previously detected match. All candidate
intersections are grouped, even if their rasters are only approximately alike.
Label comparisons for the new exact strips take place after fixing the links.
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from collections import Counter
import numpy as np
from audit_overlap_overnight import get,DATA,OUT,extent,audit_pair

ROOT=OUT/"wildfire_night_20261215"
DEFAULT=OUT.parent.parent/"TS-SatFire-main"/"TS-SatFire-main"/"roi"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def locations(roi,events):
    positions={}
    for year in range(2017,2021):
        with (roi/f"us_fire_{year}_out_new.csv").open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                e=row["Id"]
                if e not in events:
                    continue
                assert e not in positions
                dates,indices=get(e,"dates","anchors")
                assert indices.tolist()==events[e]
                start,end=np.asarray([row["start_date"],row["end_date"]],dtype="datetime64[D]").astype(int)
                assert np.array_equal(dates,np.arange(start,end))
                positions[e]=np.array([float(row["lat"]),-float(row["lon"])])
    assert len(positions)==47 and positions.keys()==events.keys()
    return positions


def calibrate(positions,existing):
    pairs=list(itertools.combinations(sorted(positions),2))
    assert len(pairs)==1081 and len(existing)==20
    xy=np.array([positions[b]-positions[a] for a,b in pairs])
    history=np.array([pairs.index(pair) for pair in existing])
    offsets=np.array(list(existing.values()))
    scales=[]
    errors=[]
    for omit in [None,*range(len(history))]:
        use=np.arange(len(history))!=omit
        q=xy[history[use]].ravel()
        factor=float((q@offsets[use].ravel())/(q@q))
        scales.append(factor)
        if omit is not None:
            errors.append(float(np.max(abs(factor*xy[history[omit]]-offsets[omit]))))
    assert max(errors)<1.1
    check=np.abs(xy).max(1)
    selected=check*scales[0]<256
    assert all(np.array_equal(selected,check*factor<256) for factor in scales)
    found={p:xy[i]*scales[0] for i,p in enumerate(pairs) if selected[i]}
    assert existing.keys()<=found.keys()
    meta=dict(pixels_per_degree=scales[0],leave_one_out=[min(scales[1:]),max(scales[1:])],
              max_holdout_offset_error=max(errors),inside_max=float(check[selected].max()*scales[0]),
              outside_min=float(check[~selected].min()*scales[0]))
    return found,meta


def match(a,b,delta):
    # Terrain feature zero is elevation. The two other channels are checked
    # independently after alignment, without using label or model information.
    candidates=[]
    for i,j in itertools.product(range(-2,3),repeat=2):
        dy,dx=map(int,np.rint(delta).astype(int)+[i,j])
        if max(abs(dx),abs(dy))>=256:
            continue
        t,u=extent(dy)
        v,w=extent(dx)
        x,y=a[:,t,v],b[:,u,w]
        r=float(np.corrcoef(x[0].ravel(),y[0].ravel())[0,1])
        assert np.isfinite(r)
        candidates.append((r,dy,dx,x,y))
    r,dy,dx,x,y=max(candidates,key=lambda c:c[0])
    assert r>.97 and max(abs(delta-[dy,dx]))<1.1
    return dict(offset=[dy,dx],height=x.shape[1],width=x.shape[2],elevation_r=r,
                exact_static=int(np.all(x==y,axis=0).sum()),
                slope_r=float(np.corrcoef(x[1].ravel(),y[1].ravel())[0,1]))


def run(roi):
    manifest=read(DATA/"manifest.json")
    events=dict(manifest["train"],**manifest["val"])
    pos=locations(roi,events)
    initial=read(ROOT/"overlap_pairs.json")
    known={tuple(row["events"]):row["offset"] for row in initial}
    found,meta=calibrate(pos,known)
    static={e:get(e,"static")[0] for e in pos}
    links=[]
    for (a,b),delta in found.items():
        m=match(static[a],static[b],delta)
        if (a,b) in known:
            assert m["offset"]==known[a,b]
        category="patch" if (a,b) in known else "strip" if m["exact_static"]==m["height"]*m["width"] else "approx"
        dates_a,=get(a,"dates")
        dates_b,=get(b,"dates")
        n=len(set(dates_a)&set(dates_b))
        if category=="approx":
            assert not n and m["slope_r"]>.5
        links.append(dict(events=[a,b],category=category,shared_dates=n,**m))
    counts=Counter(x["category"] for x in links)
    assert counts=={"patch":20,"strip":2,"approx":4}
    pairs=[row["events"] for row in links]
    digest=hashlib.sha256(json.dumps(pairs,separators=(",",":")).encode()).hexdigest()
    # Commit only event IDs as inputs for the split. No outcomes in the file.
    split_file=ROOT/"spatial_links.json"
    if split_file.exists():
        assert read(split_file)==pairs
    else:
        split_file.write_text(json.dumps(pairs,indent=2)+"\n",encoding="utf8")
    # Check the two newly discovered narrow matches separately, using all
    # ten input dates, then report their label overlap without altering links.
    by_day,used,anchors={},{},{}
    for e,indices in events.items():
        dates,=get(e,"dates")
        by_day[e]={int(d):j for j,d in enumerate(dates)}
        anchors[e]={int(dates[j]) for j in indices}
        used[e]={d-j for d in anchors[e] for j in range(10)}
    strips=[]
    for row in links:
        if row["category"]=="strip":
            a,b=row["events"]
            item=audit_pair(a,b,Counter([tuple(row["offset"])]),static,by_day,used,anchors)
            del item["votes"]
            assert item["static_pixels"]==row["exact_static"]
            strips.append(item)
    write_report(meta,links,digest,strips,manifest["val"])


def write_report(meta,links,digest,strips,dev):
    public=dict(calibration=meta,edges_sha256=digest,links=links,strip_audit=strips)
    (ROOT/"spatial_audit.json").write_text(json.dumps(public,indent=2,allow_nan=False)+"\n",encoding="utf8")
    lines=["# 原始事件坐标与静态栅格复核","",
           "原 [16×16 小块筛查](INPUT_AUDIT.md) 对窄条和重采样后的相似地形不敏感。"
           "在 V25、V26 提交前，另查本地 TS-SatFire 源码目录 roi 下 2017–2020 年的 us_fire_年份_out_new.csv。"
           "只匹配原训练与选模的 47 个 ID。每个 ID 唯一，归档逐日日期与 CSV 的起日到末日（不含末日）完全相同。"
           "没有使用测试事件或模型得分。","",
           "## 从位置差估计图像偏移","",
           f"用 20 对已有静态小块的精确行列偏移，将纬度差与反向经度差拟合成同一个过原点的比例，得到每度约 {meta['pixels_per_degree']:.3f} 像素。"
           f"留出其中任意一对再拟合，留出对的两轴最大绝对误差为 {meta['max_holdout_offset_error']:.3f} 像素。"
           "在 1,081 对事件中，只要预测的两轴平移绝对值均小于 256 像素，就保守地归为候选重合。"
           f"最大的入选偏移为 {meta['inside_max']:.2f}，最接近入选的排除值为 {meta['outside_min']:.2f}。"
           "逐一留出重拟合时，入选名单未改变。","",
           "26 对全部纳入连通分量约束。核查时在各自估计偏移四舍五入后上下左右各 2 像素内，选择高程相关系数最高的整数位移。"
           "最初 20 对全部复现原整数偏移。其余 6 对如下。相关性用于核查，不用于挑选边。","",
           "| 事件对 | 类型 | 交叠高×宽 | 高程相关 | 坡度相关 | 静态三通道完全相同像素 | 共同归档日 |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in links:
        if r["category"]=="patch":
            continue
        kind="精确窄条" if r["category"]=="strip" else "跨年近似"
        lines.append(f"| {' / '.join(r['events'])} | {kind} | {r['height']}×{r['width']} | {r['elevation_r']:.4f} | {r['slope_r']:.4f} | {r['exact_static']} | {r['shared_dates']} |")
    lines+=["","## 另外两对精确窄条","",
            "先锁定 [26 对清单](spatial_links.json)，再用[原先的十日准则](OVERLAP.md)核查窄条。"
            "共同正例是同一截止日、同一像素且标签均为正的次数，增长还须同一预测日。","",
            "| 事件对 | 分组 | 共同截止日 | 相同的十日像素次数 | AF 共同正例 | BA 共同正例 | 增长共同正例 |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for s in strips:
        split="训练与选模" if any(e in dev for e in s["events"]) else "两者均训练"
        lines.append(f"| {' / '.join(s['events'])} | {split} | {s['same_cutoffs']} | {s['full_history_pixels']} | {s['active_both']} | {s['burn_both']} | {s['front_both']} |")
    lines+=["","## 使用范围","",
            "四对跨年近似重合的高程相关性很高，但没有共同日期，不能称为同一天的重复训练样本。"
            "两对精确窄条的宽或高小于 16，解释了原始小块核查的漏检。原 20 对仍保留。"
            "地理换算使用经验拟合，没有原始影像仿射变换和实际足迹边界。"
            "上述操作降低了已发现的跨折重合风险，不能证明不同折完全空间独立。","",
            f"连边清单 SHA256 为 `{digest}`。原始指标见 [空间核查数据](spatial_audit.json)。",""]
    (ROOT/"SPATIAL_LINKS.md").write_text("\n".join(lines),encoding="utf8")
    print(meta, digest,len(links))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--roi",type=Path,default=DEFAULT)
    run(cli.parse_args().roi)
