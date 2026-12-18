"""Check V24 event influence and aggregate pixel counts without moving checkpoints."""
import numpy as np
import report_v24 as r
from val_fragility import overlap,measure


def score(x):
    y=100*r.iou(x)
    return np.stack((r.composite(y),y[...,0],y[...,1],y[...,2:].mean(-1)),-1)


def main():
    root=r.folder(24)
    plans,records=r.original()
    plans[24]=r.read(root/"plan.json")
    records.update(r.source(24))
    data,_,mask=r.validate(plans,records)
    ref,src=measure(11,"local")
    assert src==plans[24]["original"]
    data["V11 Local"]=ref
    base=r.read(root/"decision.json")
    assert base["id"]==plans[24]["id"]
    _,full,_=overlap()
    assert len(data)==9 and not full[2:5].any() and full.sum()==4
    pos=mask[:,2:]
    reference=data["V8 message arrival"]
    panel={}
    rows=[]
    for k,x in data.items():
        assert np.array_equal(x[...,0]+x[...,2],reference[...,0]+reference[...,2])
        z=panel[k]=score(x)
        empty=x[...,2:,1][...,~pos]
        row=score(x.sum((0,1,2)))
        rows.append([k,f"{z[...,0].mean():.4f}",*[f"{v:.4f}" for v in row],
                     f"{(empty>0).sum()}/{empty.size}",int(empty.sum())])
    lines=["# V24 合并像素与固定检查点的敏感性","",
           "主表综合分先按火场计分，各场等权。合并列先对全部火场、时长与种子求 TP、FP、FN 总和，"
           "再按通道算 IoU，较大火场影响更大，单位为百分比。V11 Local 单列作为开发集参照，"
           "使用了另一次训练与校准。空目标组全部来自 21890502 的 D2 至 D5。",""]
    r.table(lines,["模型","主表综合","合并综合","合并 AF","合并 BA","合并 FFPM","空组误报","误报像素次数"],rows)
    lines+=["## 综合差在不同事件权重下的变化（百分点）","",
            "所有模型均在这七场上选过检查点。只改变汇总权重，无法消除开发过程中已形成的偏差。"
            "最后一列仅保留 [未检出十日局部重合](../wildfire_night_20261215/VAL_FRAGILITY.md) 的 22141596、24332704、24332764。",""]
    rows=[]
    for key,weights in r.contrasts().items():
        event=sum(panel[k][...,0]*v for k,v in weights.items()).mean((0,1))
        assert abs(base["effects"][key]["overall"]["composite"]-event.mean())<1.e-9
        keep=np.array([x not in ("20899673","24332939") for x in r.FIRES])
        vals=[event.mean(),event[np.array(r.FIRES)!="24332939"].mean(),event[keep].mean(),event[~full].mean()]
        rows.append([key,*[f"{v:+.4f}" for v in vals]])
    r.table(lines,["对照","全 7 场","去掉 24332939","再去掉 20899673","未检出十日重合 3 场"],rows)
    (root/"sensitivity_zh.md").write_bytes("\n".join(lines).encode("utf8"))
    print("V24 verified nine panels, raw supports, ten paired differences and three sensitivity summaries.")


if __name__=="__main__":
    main()
