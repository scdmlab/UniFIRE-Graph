"""Training-only spatial offsets. No classifier or model predictions are read."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy import ndimage


ROOT=Path(__file__).resolve().parents[2]/"outputs"
DATA=ROOT/"nrp_unified_wildfire_v1"/"input"
OUT=ROOT/"wildfire_night_20261215"
RANGES=["0","1","2–4","5–15","16+","无来源"]
TYPES=["af","ba","either"]
NO_SOURCE=1000


def distance(src):
    if not np.any(src):
        return np.full(src.shape,NO_SOURCE,dtype=np.int32)
    return ndimage.distance_transform_cdt(~src,metric="chessboard")


def band(d):
    return np.searchsorted([0,1,4,15,255],d)


def verify():
    p=np.zeros((27,31),bool)
    assert (distance(p)==NO_SOURCE).all()
    p[0,1]=p[16,12]=p[-1,-1]=True
    x,y=np.indices(p.shape)
    truth=np.min([np.maximum(abs(x-i),abs(y-j)) for i,j in np.argwhere(p)],axis=0)
    np.testing.assert_array_equal(distance(p),truth)
    np.testing.assert_array_equal(band(np.array([0,1,2,4,5,15,16,255,1000])),
                                  [0,1,2,2,3,3,4,4,5])


def event(e,anchors):
    with zipfile.ZipFile(DATA/"events"/f"{e}.zip") as src:
        def array(k):
            with src.open(k+".npy") as f:
                return np.load(f,allow_pickle=False)
        assert array("anchors").tolist()==anchors
        y=array("label")
        assert y.min()==0 and y.max()==1 and np.all(np.diff(array("dates"))==1)
    y=y.astype(bool)
    af,ba,valid=y.transpose(1,0,2,3)
    n=np.zeros((3,5,6),np.int64)
    exposed=np.zeros((3,6),np.int64)
    count=Counter()
    for a in anchors:
        assert a>=9 and a+5<len(y) and valid[a:a+6].all()
        assert not (ba[a:a+5]&~ba[a+1:a+6]).any()
        g=ba[a+1:a+6]&~ba[a:a+5]
        assert np.array_equal(g.sum(0).astype(bool),ba[a+5]&~ba[a])
        assert g.sum()==(ba[a+5]&~ba[a]).sum()
        count["windows"]+=1
        count["empty_af"]+=int(not af[a].any())
        count["empty_ba"]+=int(not ba[a].any())
        count["empty_both"]+=int(not af[a].any() and not ba[a].any())
        count["no_growth"]+=int(not g.any())
        count["no_growth_leads"]+=int((g.sum((1,2))==0).sum())
        count["growth"]=count["growth"]+int(g.sum())
        count["unburned"]+=int((~ba[a]).sum())
        da,db=distance(af[a]),distance(ba[a])
        for j,d in enumerate([da,db,np.minimum(da,db)]):
            ix=band(d)
            # Exposure counts every as-yet unburned location at the cutoff,
            # once per cutoff, for each of the five possible forecast days.
            exposed[j]+=np.bincount(ix[~ba[a]],minlength=6)
            for k in range(5):
                n[j,k]+=np.bincount(ix[g[k]],minlength=6)
            if a==anchors[0]:
                src=[af[a],ba[a],af[a]|ba[a]][j]
                for radius in [1,4,15]:
                    dilated=ndimage.maximum_filter(src,size=2*radius+1,mode="constant",cval=0)
                    assert (dilated==(d<=radius)).all()
    assert (n.sum(2)==n[0].sum(1)).all() and n[0].sum()==count["growth"]
    assert (exposed.sum(1)==count["unburned"]).all()
    assert (n.sum(1)<=exposed).all() and not n[1,:,0].any()
    return count,n,exposed


def table(lines,columns,rows):
    for row in [columns,["---"]*len(columns),*rows]:
        assert len(row)==len(columns)
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")


def main():
    verify()
    train=json.loads((DATA/"manifest.json").read_text(encoding="utf8"))["train"]
    assert len(train)==40 and sum(map(len,train.values()))==419
    observations={e:event(e,train[e]) for e in sorted(train)}
    counts=sum((r[0] for r in observations.values()),Counter())
    y=np.stack([r[1] for r in observations.values()])
    risk=np.stack([r[2] for r in observations.values()])
    valid=y[:,0].sum(-1)>0
    assert valid.sum(0).tolist()==[39,39,39,39,38]
    daily=y.sum(0)
    headers=["中心来源","预测日","非空火场","增长像素次数",*RANGES]
    labels=["当前 AF","当前 BA","两者并集"]
    rows=[]
    for j,k in enumerate(labels):
        for lead in range(5):
            a=y[valid[:,lead],j,lead].astype(float)
            b=a/a.sum(1,keepdims=True)
            assert abs(b.mean(0).sum()-1)<1.e-12
            rows.append([k,f"D{lead+1}",len(a),int(a.sum()),*[f"{100*v:.2f}" for v in b.mean(0)]])
    lines=["# 未来每日新增区域离当前火场有多远","",
           "仅用原训练池 40 场火的归档标签，按 419 个相同截止日计数。"
           "这里把当日 AF、BA 真值当作已知的参考位置，用来解释几何关系。实际模型推理只可用自身预测和观测。"
           "本表不衡量模型精度，也没有将标签图加入模型输入。","",
           f"在 419 个截止日中，{counts['empty_af']} 个没有活动火标注，{counts['empty_ba']} 个没有已烧标注，"
           f"{counts['empty_both']} 个两者都没有。{counts['no_growth']} 个未来五天均无新增，"
           f"单独看每天则有 {counts['no_growth_leads']}/2,095 个窗口与预测日组合没有新增。"
           f"共计 {counts['growth']:,} 个新增像素次数，同一地面位置可在不同截止日重复出现。","",
           "## 每场先算比例，再对有新增的火场等权平均（%）","",
           "对 D1 至 D5 的每日新增，取距截止日最近参考像素的切比雪夫距离，即行差与列差绝对值的较大值。"
           "当日参考为空的窗口单列。0 表示正好重合，0 至 4 覆盖模型直接接收的 9×9 最大池化范围，"
           "0 至 15 对应 31×31 窗口。模型另有卷积、多尺度和时序信息，不能将这些半径视为整个模型的感受野。",""]
    table(lines,headers,rows)
    lines+=["## 按像素次数合并后的覆盖率与区域内新增比例","",
            "每个截止日先排除当日已经烧过的位置。候选区占比为该半径内未烧像素次数占全部未烧像素次数的百分比。"
            "各日覆盖率表示当日所有新增中有多少落在候选区。各日区内新增比例表示候选区中有多少在这一天首次烧毁。"
            "分母保持为截止日未烧候选区，含未来更早预测日已发生增长的位置。所有数值为百分比，较大火场权重更高。",""]
    rows=[]
    for j,k in enumerate(labels):
        for n,r in [(2,1),(3,4),(4,15)]:
            candidates=int(risk[:,j,:n].sum())
            found=daily[j,:,:n].sum(-1)
            covered=100*found/daily[j].sum(1)
            frequency=100*found/candidates
            rows.append([k,r,f"{100*candidates/counts['unburned']:.2f}",
                         *[f"{v:.2f}" for v in covered],*[f"{v:.3f}" for v in frequency]])
    table(lines,["参考","半径","占比",*[f"D{i} 覆盖" for i in range(1,6)],
                 *[f"D{i} 区内" for i in range(1,6)]],rows)
    lines+=["## 解释范围","",
            "增长只计相邻两天 BA 由 0 变为 1 的像素。所有截止日及未来 5 天掩码均有效，"
            "BA 在这些窗口中没有回退，逐日新增之和等于最终 BA 与当前 BA 的差。"
            "距离图的边界行为另用显式距离和最大滤波核对。"
            "范围更大通常覆盖更多正例，同时也包含更多未发生增长的位置。这里没有选择分类阈值、估计真实蔓延速度或判断点火来源。","",
            "[逐事件计数](growth_geometry.json) · [复现脚本](../../data_tools/nrp/growth_geometry_overnight.py)",""]
    raw=dict(split="train",anchors_sha256=hashlib.sha256(json.dumps(train,sort_keys=True).encode()).hexdigest(),
             axes=["source","lead","distance"],sources=TYPES,ranges=RANGES,totals=counts,
             per_event={e:dict(counts=c,positive=n.tolist(),unburned_by_distance=x.tolist())
                        for e,(c,n,x) in observations.items()})
    (OUT/"growth_geometry.json").write_text(json.dumps(raw,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
    (OUT/"GROWTH_GEOMETRY.md").write_text("\n".join(lines),encoding="utf8")
    print(counts)


if __name__=="__main__":
    main()
