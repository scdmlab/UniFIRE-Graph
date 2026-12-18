"""Separate the inference intervention, end-to-end fitting, and grouped evidence."""
import argparse
from pathlib import Path
import numpy as np
import report_v27 as experiment
from report_fixed_state import panel,ARMS,ROOT
from report_v24 import read,folder,FIRES,SEEDS,DAYS,table,iou,composite


NAMES=list(ARMS[:4])
EFFECTS=experiment.EFFECTS
MAIN=experiment.PRIMARY


def fixed():
    x,_=panel(read(ROOT/"fixed_state_cpu.json"))
    return dict(zip(NAMES,x[:4])),x[4]


def trained(reference):
    p={v:read(folder(v)/"plan.json") for v in (8,11,27)}
    records={}
    for v,k in experiment.models(p).values():
        records.update(experiment.source(v,k))
    data,_,_=experiment.validate(p,records)
    np.testing.assert_array_equal(data["both"],reference)
    return {k:data[k] for k in NAMES}


def grouped():
    from group_state_overnight import collect,assemble
    p,new=collect(29,local=True)
    ref,old=collect(25,local=True)
    ids,panels=assemble(p,ref,new,old)
    assert len(ids)==40
    return {k:x.swapaxes(0,1) for k,x in panels["oof"].items()}


def summarize(data):
    assert set(data)==set(NAMES)
    ref=data["both"]
    n=ref.shape[2]
    support=ref[0,0,...,0]+ref[0,0,...,2]
    has=support[:,2:]>0
    assert has.any(0).all()
    y={}
    for k,x in data.items():
        assert x.shape==(3,6,n,7,3) and x.dtype.kind in "iu" and (x>=0).all()
        assert (x[...,0]+x[...,2]==support).all()
        y[k]=100*iou(x)
    out={}
    for k,w in EFFECTS.items():
        z=sum(weight*y[m] for m,weight in w.items())
        assert sum(w.values())==0
        led=z[...,2:]
        nz=((led*has).sum(2)/has.sum(0))
        all7=z.mean((0,1,2))
        score=all7[2:].mean()
        fp=sum(weight*((data[m][...,2:,1]>0)&~has).sum() for m,weight in w.items())
        empty=(led*~has).mean()
        np.testing.assert_allclose([score,empty],[(led*has).mean()+empty,-100*fp/led.size],atol=1e-10,rtol=0)
        per_fire=led.mean((0,1,3))
        out[k]=dict(ffpm=score,positive=nz.mean(),empty=empty,first=nz[...,0].mean(),
                    later=nz[...,1:].mean(),days=nz.mean((0,2)),seeds=nz.mean((1,2)),
                    af=all7[0],ba=all7[1],composite=composite(all7),
                    wins=int((per_fire>1e-10).sum()),n=n)
    # Main effects sum to both minus center for any linear metric.
    for k in ("ffpm","positive","empty","first","later","days","seeds","af","ba","composite"):
        np.testing.assert_allclose(out[MAIN][k],out["AF 邻域主效应"][k]+out["BA 邻域主效应"][k],atol=1e-10)
    return out


def compare_summary(z,v):
    dec=read(folder(v)/"decision.json")
    assert dec["id"]==read(folder(v)/"plan.json")["id"] and dec["primary"]==MAIN
    for name,a in z.items():
        r=dec["effects"][name]
        m=r["overall" if v==27 else "macro"]
        np.testing.assert_allclose([a[x] for x in ("ffpm","af","ba","composite","positive","empty")],
            [m["ffpm"],m["af"],m["ba"],m["composite"],(m if v==27 else r)["positive_ffpm"],
             (m if v==27 else r["growth_parts"])["empty_contribution"]],atol=1e-8,rtol=0)


def decompose(data,results):
    """Symmetric exact product differences on each positive event, not pooled IoU."""
    def compare(left,right):
        a,b=[data[key][...,2:,:].astype(float) for key in (left,right)]
        support=a[...,0]+a[...,2]
        np.testing.assert_array_equal(support,b[...,0]+b[...,2])
        ok=support>0
        ta,tb=a[...,0],b[...,0]
        ra=100/np.where(ok,support+a[...,1],1)
        rb=100/np.where(ok,support+b[...,1],1)
        tp=(ta-tb)*(ra+rb)/2
        fp=(ta+tb)*(ra-rb)/2
        np.testing.assert_allclose(tp+fp,ta*ra-tb*rb,atol=1e-10,rtol=0)
        return np.stack([((x*ok).sum(2)/ok.sum(2)).mean((0,1)) for x in (tp,fp)])
    effects={MAIN:compare("both","center"),
             "AF 邻域主效应":(compare("active","center")+compare("both","burned"))/2,
             "BA 邻域主效应":(compare("burned","center")+compare("both","active"))/2}
    for key,(tp,fp) in effects.items():
        z=results[key]
        np.testing.assert_allclose([(tp+fp).mean(),(tp+fp)[0],(tp+fp)[1:].mean()],
                                   [z["positive"],z["first"],z["later"]],atol=1e-10,rtol=0)
    return effects


def main():
    fixed_data,ref=fixed()
    panels={"锁权干预":fixed_data,"V27 重训":trained(ref)}
    stages={k:summarize(x) for k,x in panels.items()}
    compare_summary(stages["V27 重训"],27)
    if (folder(29)/"decision.json").exists():
        panels["V29 分组"]=grouped()
        stages["V29 分组"]=summarize(panels["V29 分组"])
        compare_summary(stages["V29 分组"],29)
    lines=["# 当前火情的邻域信息是否改善火线预测","",
       "同一处状态卷积接收当前 AF 和 BA 预测概率，另有两个通道可提供各自的 9×9 邻域最大值。"
       "关闭某项时重复其中心值，保留原有中央通道与其他图模块。both 同时启用两项，center 两项都关，"
       "active 仅启用 AF，burned 仅启用 BA。以下各行只在同阶段内配对，单位为百分点。","",
       "- [锁权干预](FIXED_STATE.md) 观察已训练 V8 在输入被替换时有多依赖这些通道。仅在 CPU float32 内比较，"
       "另外的 [空间错位](STATE_ALIGNMENT.md) 检查相对位置是否重要。",
       "- [V27 重训](../unified_wildfire_v27/analysis_zh.md) 在原 40 场拟合、7 场选模上比较保留和移除连接的训练结果。"
       "删去信息的模型有机会通过其他路径补偿，模型权重和选中轮次也会改变。"]
    if len(stages)>2:
        lines+=["- [V29 分组](../unified_wildfire_v29/analysis_zh.md) 使用空间分组，每折按 24 场拟合、8 场选模、8 场评估。"
                "仅列 40 场的折外结果。这批事件此前已用于开发。"]
    lines+=["","五日 FFPM 保留空并集计 1。空组贡献按原总分母计算，只有空目标的有无误报状态变化才会改变这一项。"
           "非空 FFPM 逐日剔除没有真值的火场再平均，分母不同。胜场指原 FFPM 的配对差为正。"
           "AF 或 BA 主效应分别在另一项开启和关闭时计算两次增量并等权平均，二者之和等于同时开启的增量。"
           "交互为 both − active − burned + center。",""]
    def fmt(vals):
        return [f"{v:+.4f}" for v in vals]
    table(lines,["对照","阶段","FFPM","空组贡献","非空 FFPM","非空 D1","非空 D2–D5","胜场"],
          [[k,tag,*fmt([r[k][f] for f in ("ffpm","empty","positive","first","later")]),
            f"{r[k]['wins']}/{r[k]['n']}"] for k in EFFECTS for tag,r in stages.items()])
    lines+=["## 非空增长的稳定性",""]
    table(lines,["对照","阶段",*SEEDS,*[f"{d} 天" for d in DAYS]],
          [[k,tag,*fmt([*r[k]["seeds"],*r[k]["days"]])] for k in list(EFFECTS)[:4] for tag,r in stages.items()])
    parts={tag:decompose(x,stages[tag]) for tag,x in panels.items()}
    lines+=["## 非空增长的变化来自多找到真值，还是少报错位置","",
            "在有实际增长的火场，IoU 等于命中数 TP 除以真值像素数 G 与误报数 FP 之和。"
            "配对模型的 G 完全相同。令 R = 100 / (G + FP)，则百分点差恰等于 TP 之差乘两组 R 均值，"
            "加上 R 之差乘两组 TP 均值。前者是命中项，后者是误报项，误报减少时后者非负。"
            "逐场、逐日、逐时长、逐种子先分解再按原非空口径平均。主效应分别对两对开关做分解，"
            "再平均。此为事后算术拆分，不能证明独立因果路径。",""]
    table(lines,["对照","阶段","命中项","误报项","D1 命中","D1 误报","D2–D5 命中","D2–D5 误报"],
          [[k,tag,*fmt([*p[k].mean(1),*p[k][:,0],*p[k][:,1:].mean(1)])]
           for k in list(EFFECTS)[:3] for tag,p in parts.items()])
    lines+=["## 当前任务和综合的变化",""]
    table(lines,["对照","阶段","AF","BA","综合"],
          [[k,tag,*fmt([r[k][f] for f in ("af","ba","composite")])]
           for k in list(EFFECTS)[:4] for tag,r in stages.items()])
    lines+=["推理干预不改变 AF 与 BA。重训后的两个当前任务可能因共享骨干、状态通道梯度和选模而改变。"
            "不能把不同阶段的差相减后归因于单一路径，更不能将锁权时的分数损失直接写成重训收益。"
            "这些实验均不包含天气输入，不能单凭此处的局部最大值通道证明复杂图比卷积或池化更好。",""]
    (ROOT/"STATE_EVIDENCE.md").write_bytes("\n".join(lines).encode("utf8"))
    print("Verified",len(stages),"stages with",len(EFFECTS),"effects each.")


def check():
    # Main effect, directional empty errors, and day-specific denominators.
    x=np.zeros((3,6,7,7,3),dtype=int)
    x[...,2]=100
    x[:,:,1,3:,2]=0
    y=x.copy()
    y[:,:,0,2,0]=50
    y[:,:,0,2,2]=50
    y[:,:,1,4,1]=2
    z=summarize(dict(both=y,center=x,active=y,burned=x))
    np.testing.assert_allclose([z[MAIN][k] for k in ("ffpm","positive","empty","first","later")],
                               [-50/35,50/35,-100/35,50/7,0])
    assert abs(z["交互"]["ffpm"])<1e-10 and abs(z["BA 邻域主效应"]["ffpm"])<1e-10
    y[:,:,0,2,1]=100
    data=dict(both=y,center=x,active=y,burned=x)
    terms=decompose(data,summarize(data))
    np.testing.assert_allclose(terms[MAIN][:,0],[37.5/7,-12.5/7])
    np.testing.assert_allclose(terms["BA 邻域主效应"],0)
    print("State summary passed synthetic positive, empty, and conditional-effect checks.")


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--self-test",action="store_true")
    args=arg.parse_args()
    check()
    if not args.self_test:
        main()
