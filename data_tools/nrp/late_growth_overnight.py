"""Supplement the overnight report with lead 2–5 paired diagnostics. Validation only."""
from pathlib import Path
import argparse
import numpy as np
from report_v12 import DAYS, SEEDS, table, read
from report_overnight import analyze


def summarize(v):
    root=Path(__file__).resolve().parents[2]/"outputs"/f"unified_wildfire_v{v}"
    if v==18:
        root=root.parent/"unified_wildfire_v18_a100"
    rows,audit=analyze(v,root)
    ids=sorted(read(root/"val/42_node_10.json")["event_counts"])
    folders={"message":8,"local":11,**{k:v for k in audit["arms"]}}
    counts={}
    for arm,version in folders.items():
        directory=(root if version==v else root.parent/f"unified_wildfire_v{version}")/"val"
        def panel(seed,d):
            evt=read(directory/f"{seed}_{arm}_{d:02d}.json")["event_counts"]
            return [evt[e][3:7] for e in ids]
        counts[arm]=np.asarray([[panel(seed,d) for seed in SEEDS] for d in DAYS])
    y=counts["message"][0,0]
    positive=(y[...,0]+y[...,2])>0
    assert (positive==positive[:,:1]).all()
    mask=positive[:,0]
    events=np.asarray(ids)[mask]
    def metric(x):
        tp,fp,fn=np.moveaxis(x,-1,0)
        assert ((tp+fn)>0).all()
        return np.stack([100*tp/(tp+fp+fn),100*tp/np.maximum(1,tp+fp),100*tp/(tp+fn)],-1)
    data={k:metric(x[:,:,mask]) for k,x in counts.items()}
    labels={"message":"V8 Message","local":"V11 Local"}
    lines=[f"# V{v} 验证集 D2–D5 敏感性分析","",
           f"只纳入 D2–D5 均有新增的 {len(events)} 场火。按火场、时长、种子及预测日等权。"
           "无预测时精确率按零计算。像素合并列先将这些正例场次的 TP、FP、FN 全部加总。"
           "同一像素可能在多个截止日期与历史长度下被反复预测。空目标另见主表。",""]
    values=[]
    for k,x in data.items():
        pooled=metric(counts[k][:,:,mask].sum((0,1,2,3)))
        means=x.mean((0,1,2,3))
        by_lead=x[...,0].mean((0,1,2))
        assert np.allclose(by_lead,[100*rows[k,"mean"][f"positive_d{i}"] for i in range(2,6)])
        values.append([labels.get(k,k),*[f"{n:.4f}" for n in (*means,*by_lead,*pooled)]])
    table(lines,["模型","IoU (%)","精确率","召回率","D2","D3","D4","D5","合并 IoU","合并精确率","合并召回率"],values)
    pairs={}
    if v==18:
        b,u,g,j=[data[k] for k in ("burn","update","absorb","both")]
        pairs={"更新主效应":(u-b+j-g)*.5,"吸收主效应":(g-b+j-u)*.5,
               "交互":j-u-g+b,"更新减静态":u-b,"吸收减静态":g-b,
               "同时启用减仅更新":j-u,"同时启用减仅吸收":j-g}
        lines.extend(["主效应为另一因素开启和关闭时的两项配对变化的均值。交互比较吸收开启和关闭时更新的收益差。"
                      "各臂独立选模，差值包含训练与检查点选择影响。",""])
    for k in audit["arms"][2:]:
        for ref in ["message","local","node","uniform","distance","burn"]:
            if ref in data and k!=ref:
                pairs[f"{k} − {labels.get(ref,ref)}"]=data[k]-data[ref]
    lines.extend(["下表为配对差，单位为百分点。短历史为 1、2、3 天，长历史为 5、8、10 天。分组仅用于诊断。",""])
    results=[]
    for label,x in pairs.items():
        means=x.mean((0,1,2,3))
        z=x[...,0]
        fire=z.mean((0,1,3))
        loo=(fire.sum()-fire)/(len(fire)-1)
        results.append([label,*[f"{n:+.4f}" for n in (*means,z[3:].mean(),z[:3].mean(),*z.mean((0,2,3)))],
                        f"{(fire>0).sum()}/{len(fire)}",f"[{loo.min():+.4f}, {loo.max():+.4f}]"])
    table(lines,["差值","IoU","精确率","召回率","短历史","长历史",*SEEDS,"火场胜数","剔除一场"],results)
    for names,axes in ((events,(0,1,3)),([f"D{i}" for i in range(2,6)],(0,1,2))):
        table(lines,["IoU 差",*names],[[k,*[f"{n:+.4f}" for n in x[...,0].mean(axes)]] for k,x in pairs.items()])
    (root/"late_growth_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("Verified independent positive growth metrics:",len(data),"arms",len(pairs),"comparisons.")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("version",type=int)
    summarize(ap.parse_args().version)
