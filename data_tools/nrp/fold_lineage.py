"""Decompose a final OOF difference via locked adjacent contrasts, V22 and V26."""
import argparse
import numpy as np
from fold_report_overnight import load,output,read,table,iou,scores,positive_only,DAYS,SEEDS


def check(v):
    p,ids,a=load(v-1)
    q,jds,b=load(v)
    assert v in (22,26) and p["id"]==q["reference"] and ids==jds
    for plan in (p,q):
        assert read(output(plan["version"])/"decision.json")["id"]==plan["id"]
    for k in ("days","seeds","folds","ordered_groups","original","schedule"):
        assert p[k]==q[k]
    assert np.array_equal(a["oof"]["message"],b["oof"]["message"])
    counts=dict(a["oof"],**{k:d for k,d in b["oof"].items() if k!="message"})
    mask=counts["point"][0,0,:,:,0]+counts["point"][0,0,:,:,2]>0
    assert mask.shape==(40,7)
    return counts,mask


def lines_for(data,mask):
    models=["point","message","node","uniform","joint"]
    y={k:iou(data[k]) for k in models}
    combined={k:scores(z)[...,:4] for k,z in y.items()}
    pos={k:scores(positive_only(z,mask))[...,:4] for k,z in y.items()}
    pooled={k:scores(iou(data[k].sum((0,1,2))))[:4] for k in models}
    pairs=[("message","point"),("node","message"),("uniform","node"),("joint","uniform"),
           ("joint","node"),("joint","message"),("joint","point")]
    def diff(arr,i):
        a,b=pairs[i]
        return arr[a]-arr[b]
    for arr in (combined,pos,pooled):
        for index in (4,5,6):
            np.testing.assert_allclose(sum(diff(arr,k) for k in range(6-index,4)),diff(arr,index),
                                       rtol=0,atol=1e-10)
    out=[]
    def fmt(z):
        return [f"{d:+.4f}" for d in z]
    allrows=[]
    bygroup=[]
    for i,(a,b) in enumerate(pairs):
        row=f"{a} − {b}"
        m=diff(combined,i)
        mean=m.mean((0,1,2))
        support=diff(pos,i).mean((0,1))
        evt=m.mean((0,1))[:,0]
        allrows.append([row,*fmt(mean),*fmt([support[0],support[3],diff(pooled,i)[0]]),
                       f"{(evt>1.e-10).sum()}/{(abs(evt)<=1.e-10).sum()}/{(evt< -1.e-10).sum()}"])
        bygroup.append([row,*fmt(m.mean((0,2))[:,0]),*fmt(m.mean((1,2))[:,0])])
    table(out,["差值","综合","AF","BA","FFPM","有正例综合","有正例 FFPM","合并综合","综合胜/平/负"],allrows)
    table(out,["综合差",*SEEDS,*[str(d)+" 天" for d in DAYS]],bygroup)
    return out


def main(v):
    lines=[f"# 从 V{v-1} Point 到 V{v} Joint 的分步差值","",
           "以下各行在相同 40 场的折外预测上配对，单位为百分点。前四行相加得到最后一行。"
           "已在未舍入的逐场、逐种子、逐时长、正例和像素合并数组中核对这一等式。","",
           "1. Message 与 Point 均有原来的 V6 空间证据，只切换每日分支中的相邻图块消息。两者各训练 40 轮。",
           "2. Node 在相同折和种子的 Message 上增加不交换跨节点消息的修正头，并额外训练 12 轮。这一项混合了新参数、额外优化与选模。",
           "3. Uniform 和 Node 同参数、同样额外训练，前者加入等权邻域。",
           "4. Joint 对 Uniform 衡量两处加权传播相对等权聚合的增量，但可能同时改变检查点。","",
           "有正例综合先在每个通道按有正例的火场重算均值，再按 AF、BA、五日平均 FFPM 等权汇总。"
           "原综合保留所有事件，包括空并集计 1。合并综合在每个通道先合并所有像素次数，再算 IoU。",""]
    lines+=lines_for(*check(v))
    lines+=["Joint 对 Point 可以描述一整套模型与训练预算的差异。"
            "其中只有同条件的相邻对照可用于讨论特定模块，不能把最终差值全部归功于图。"
            "比较复用了同一批火场，不能当作多个独立数据集。",""]
    dest=output(v)/"lineage_zh.md"
    dest.write_bytes("\n".join(lines).encode("utf8"))
    print(dest)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("version",type=int,choices=(22,26))
    main(cli.parse_args().version)
