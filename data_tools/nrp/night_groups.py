"""Paired sensitivity for completed spatial studies, using held-fold counts only.

V25/26 have already been observed. This is a descriptive audit with fixed
checkpoints, not an estimate of out-of-sample uncertainty or a selection rule.
"""
from itertools import product
import csv
import io
import numpy as np
import fold_report_overnight as f
from report_v27 import EFFECTS
from component_diagnostics import _indices


ROOT=f.output(25).parent/"wildfire_night_20261215"
LABELS=["综合","AF","BA","五日 FFPM","非空 FFPM"]
SEED_GRID=np.array(list(product(range(3),repeat=5)))


def omitted(p,ids):
    blocks=_indices(p,ids)
    folds=[[x for x in blocks if x[0]//8==i] for i in range(5)]
    assert [len(x) for x in folds]==[3,4,5,6,6]
    masks=np.ones((2160,40),bool)
    for i,parts in enumerate(product(*folds)):
        masks[i,np.concatenate(parts)]=False
    assert len(np.unique(masks,axis=0))==2160
    assert (masks.reshape(-1,5,8).sum(-1)>0).all()
    return masks


def read_panels(v,ref,old):
    if v in (25,26):
        return f.load(v)
    p,records=f.collect(v,local=True)
    if v==29:
        from group_state_overnight import assemble
        ids,panels=assemble(p,ref,records,old)
    else:
        if v==31:
            from group_space_overnight import assemble
        else:
            assert v==34
            from group_source_overnight import assemble
        ids,panels=assemble(p,records)
    return p,ids,panels


def five(y,support):
    # y is (event,channel), possibly with leading axes. Support is boolean.
    return np.concatenate((f.scores(y.mean(-2))[...,:4],
                           f.positive_only(y,support)[...,2:].mean(-1,keepdims=True)),axis=-1)


def vary(y,support,masks):
    # y is a paired contrast after averaging lengths. Never break a matched pair.
    assert y.shape==(3,40,7) and support.shape==(40,7)
    single=y[SEED_GRID.repeat(8,axis=1),np.arange(40)]
    a=five(single,support)
    z=y.mean(0)
    totals=masks@z
    positives=masks@support.astype(int)
    assert (positives>0).all()
    values=f.scores(totals/masks.sum(1,keepdims=True))[:,:4]
    b=np.column_stack((values,((masks@(z*support))/positives)[:,2:].mean(1)))
    full=five(z,support)
    np.testing.assert_allclose(a.mean(0),full,atol=1e-10,rtol=0)
    for j in (0,len(masks)//2,len(masks)-1):
        pick=masks[j]
        np.testing.assert_allclose(b[j],five(z[pick],support[pick]),atol=1e-10,rtol=0)
    for j in (0,37,121,242):
        v=np.concatenate([y[k,i*8:i*8+8] for i,k in enumerate(SEED_GRID[j])])
        np.testing.assert_allclose(a[j],five(v,support),atol=1e-10,rtol=0)
    return full,a,b


def verify(vals,d):
    expected=[d["macro"][k] for k in f.KEYS[:4]]+[d["positive_ffpm"]]
    np.testing.assert_allclose(vals,expected,atol=1e-8,rtol=0)


def stats(x):
    assert np.isfinite(x).all()
    return [x.min(),x.max(),int((x>1e-10).sum()),int((x< -1e-10).sum()),len(x)]


def main():
    ref,old=f.collect(25,local=True)
    ids=sum(ref["folds"],[])
    masks=omitted(ref,ids)
    support=None
    source=None
    models,contrasts,scenarios,links=[],[],[],[]
    buf=io.StringIO()
    writer=csv.writer(buf)
    writer.writerow(["version","contrast","metric","full"]+
                    [a+"_"+b for a in ("seed","omit") for b in ("min","max","plus","minus","total")])
    for v in (25,26,29,31,34):
        path=f.output(v)/"decision.json"
        if not path.exists():
            continue
        p,names,panels=read_panels(v,ref,old)
        d=f.read(path)
        assert p["id"]==d["id"] and p["version"]==v and names==ids
        assert all(p[k]==ref[k] for k in ("seeds","days","folds","components","ordered_groups"))
        links.append(f"[V{v}](../unified_wildfire_v{v}/report_zh.md)")
        values={}
        for k,x in panels["oof"].items():
            assert x.shape==(6,3,40,7,3)
            if support is None:
                support=x[0,0,...,0]+x[0,0,...,2]
            assert (support==x[...,0]+x[...,2]).all()
            y=f.iou(x)
            values[k]=y.mean(0)
            avg=five(values[k].mean(0),support>0)
            verify(avg,d["oof"][k])
            if k in ("both","message"):
                if source is None:
                    assert v==25
                    source=x
                else:
                    np.testing.assert_array_equal(source,x)
                    continue
            byday=f.scores(y.mean((1,2)))[:,0]
            models.append([f"V{v} {k}",*f.plain(avg),*f.plain(byday)])
        for key,raw in d["effects"].items():
            if v==29:
                weights=EFFECTS[key]
            else:
                l,r=key.split(" - ")
                weights={l:1,r:-1}
            assert sum(weights.values())==0
            y=sum(values[k]*w for k,w in weights.items())
            full,seed,omit=vary(y,support>0,masks)
            verify(full,raw)
            name=f"V{v} {key}"
            contrasts.append([name,*f.signed(full)])
            for i,m in enumerate(LABELS):
                a,b=stats(seed[:,i]),stats(omit[:,i])
                writer.writerow([v,key,m,full[i],*a,*b])
                if key==d["primary"] or (v==29 and key in list(EFFECTS)[1:3]) or (
                    v==26 and key in ("joint - uniform","joint - message")):
                    scenarios.append([name,m,f"{full[i]:+.4f}",f.interval(seed[:,i]),
                                      f"{a[2]}/{a[3]}",f.interval(omit[:,i]),f"{b[2]}/{b[3]}"])
    lo,hi=masks.sum(1).min(),masks.sum(1).max()
    lines=["# 空间分组的折外对照与敏感性","",
        " · ".join(links),"",
        "原训练池 40 场按 24 个地理关联分量分成五折，每次用 24 场拟合、8 场选模、8 场评估。"
        "每场只计它处于评估折的一次预测，每个种子和时长均配对。原七场不计分。"
        "同一模型的三种子和六时长均值见前五列，后六列是各历史长度的综合 IoU。单位为百分数。"
        "非空 FFPM 逐预测日剔除无真实新增的火场再平均，其余指标保留空并集计 1。","",
        "V25 的 Message 对应 V8 Message 在各折重训的模型，V26 的 message 和 V29 的 both 均引用同一组预测。"
        "已核对逐场计数且只列一次。V26 使用额外的修正头训练，不能将全部差异归因于图边。"
        "原 V8 和 V11 使用过这些火场，不能作为这里的折外对照。",""]
    f.table(lines,["模型",*LABELS,*[str(x)+" 天" for x in f.DAYS]],models)
    lines+=["## 同一评估火场的配对差，单位为百分点","",
            "V25 检查每日图块连接，V26 检查附加修正头。V29 检查 AF 与 BA 的邻域输入，V31 检查 V6 空间图。"
            "V34 如完成则检查双圈图的 AF 发送端权重。"
            "仅计已有完整决定文件并且核对通过的版本。各版详细定义按上方链接查阅。",""]
    f.table(lines,["对照",*LABELS],contrasts)
    lines+=["## 两项事后敏感性检查","",
        "- 种子变化。每折只用一个种子，同折所有模型、火场和时长取相同种子。遍历 3⁵ = 243 种组合。"
        "这些组合的均值必须还原原始配对差。保留全部预测，并未从中挑选特定种子。", 
        f"- 评估地区变化。保留所有种子，每折各去掉一个完整空间分量。五折分别有 3、4、5、6、6 个分量，"
        f"共 2,160 种组合，每种保留 {lo} 至 {hi} 场，继续按剩余火场等权计分。"
        "分量大小不同，不能把组合均值当作原始配对差。","",
        "区间为全部组合的最小值与最大值。正/负为变化方向对应的组合数量，其余为持平。"
        "这些组合共享大量数据，且没有重新训练或选模。计数不能解释成成功概率或独立重复，范围也不是置信区间。"
        "这两项检查分别改变一个因素。原研究的主比较不变。",""]
    f.table(lines,["对照","指标","原差","种子范围","正/负","剔除范围","正/负"],scenarios)
    lines+=["[全部对照的敏感性](group_sensitivity.csv) · [复算程序](../../data_tools/nrp/night_groups.py)",""]
    (ROOT/"GROUP_MATRIX.md").write_bytes("\n".join(lines).encode("utf8"))
    (ROOT/"group_sensitivity.csv").write_bytes(buf.getvalue().encode("utf-8-sig"))
    print(len(models),"distinct models,",len(contrasts),"paired contrasts,",len(scenarios),"sensitivity rows.")


if __name__=="__main__":
    main()
