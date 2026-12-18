"""V28 paired contrasts on D2-D5 nonempty targets and empty-target errors."""
import argparse
from pathlib import Path
import numpy as np
from report_overnight import paired, analyze, count_panel, SEEDS, DAYS, table

REFS=("terminal","pool","uniform","node","message","local")
NAMES={"message":"V8 Message","local":"V11 Local"}


def positive(x,keep):
    c=x[:,:,keep,3:]
    tp,fp,fn=np.moveaxis(c,-1,0)
    assert (tp+fn>0).all()
    def score(a,b,d):
        return np.stack((100*a/(a+b+d),100*a/np.maximum(a+b,1),100*a/(a+d)),-1)
    return score(tp,fp,fn),score(*(q.sum((0,1,2)) for q in (tp,fp,fn)))


def effects(counts,ids,mask):
    keep=mask[:,1]
    assert keep.sum()==6 and mask[:,0].all() and (mask[:,1:]==keep[:,None]).all()
    active=np.asarray(ids)[keep].tolist()
    by_event,pooled={},{}
    for k in ("path",*REFS):
        by_event[k],pooled[k]=positive(counts[k],keep)
    lines=["# V28 火线增长的路径对照","",
           "每一行是 path 减去对应参照，单位为百分点。主比较是第一行 path 减 terminal 的非空 D2–D5 IoU。"
           "四天均有增长的六场先分火场、预测日、时长与种子取值，再等权平均。各通道先合并同场截止日计数。"
           "精确率在无预测时记为零。合并列先合并所有正例场的原始计数、再对四天等权平均。"
           "零增长误报是 "+np.asarray(ids)[~keep][0]+" 的 D2–D5 误报像素次数之差，有重复观测。","",
           "[预设路径对照](../wildfire_night_20261215/PATH_PROTOCOL.md) · [三任务及六时长总表](report_zh.md)",""]
    rows,detail,by_length,by_fire=[],[],[],[]
    deltas={}
    for k in REFS:
        z=by_event["path"]-by_event[k]
        avg=z.mean((0,1,2,3))
        diff=z[...,0].mean(-1)
        pooled_delta=(pooled["path"]-pooled[k]).mean(0)
        fire=diff.mean((0,1))
        omit=(fire.sum()-fire)/5
        name=NAMES.get(k,k)
        fp=int((counts["path"]-counts[k])[:,:,~keep,3:,1].sum())
        rows.append([name,*[f"{v:+.4f}" for v in [*avg,*pooled_delta]],f"{fp:+d}"])
        detail.append([name,*[f"{v:+.4f}" for v in z[...,0].mean((0,1,2))],
                       f"{(fire>0).sum()}/6",f"[{omit.min():+.4f}, {omit.max():+.4f}]"])
        by_length.append([name,*[f"{v:+.4f}" for v in [*diff.mean((0,2)),*diff.mean((1,2))]]])
        by_fire.append([name,*[f"{v:+.4f}" for v in fire]])
        deltas[k]=avg[0]
    table(lines,["参照","IoU","精确率","召回率","合并 IoU","合并精确率","合并召回率","零增长误报"],rows)
    table(lines,["参照","D2","D3","D4","D5","胜场","逐一剔除一场"],detail)
    table(lines,["参照",*SEEDS,*[f"{d} 天" for d in DAYS]],by_length)
    table(lines,["参照",*active],by_fire)
    lines.append("剔除范围仅作固定权重的描述性诊断。各组独立选模，差值包含训练路径变化。"
                 "原 7 场验证反复参与开发，且与训练集存在局部交叠，不能推断在新区域的收益。")
    return "\n".join(lines)+"\n",deltas


def self_test():
    x=np.zeros((6,3,7,7,3),dtype=np.int64)
    x[...,0]=1
    x[...,2]=1
    x[:,:,1,3:]=0
    mask=x[0,0,:,2:,0]>0
    counts={k:x.copy() for k in ("path",*REFS)}
    counts["path"][:,:,0,3]=[2,0,0]
    counts["path"][:,:,1,4,1]=5
    text,deltas=effects(counts,list(map(str,range(7))),mask)
    assert "+90" in text
    np.testing.assert_allclose(list(deltas.values()),50/24)
    print("Synthetic V28 positive event weights, lead and empty FP signs passed.")


def main():
    root=Path(__file__).resolve().parents[2]/"outputs/unified_wildfire_v28"
    rows,summary=analyze(28,root)
    plan=paired.read(root/"plan.json")
    assert summary["id"]==plan["id"] and plan["frozen_channels"]==[0,1,2]
    stamps={}
    _,mask=paired.load(root,plan,"val",plan["arms"],stamps)
    counts=count_panel(root,plan,stamps,mask)
    events=sorted(paired.read(root/"val/42_path_10.json")["event_counts"])
    text,e=effects(counts,events,mask)
    for k,v in e.items():
        ref=lambda a:np.mean([rows[a,"mean"][f"positive_d{i}"] for i in range(2,6)])
        np.testing.assert_allclose(v,100*(ref("path")-ref(k)),rtol=0,atol=1.e-9)
    (root/"path_zh.md").write_bytes(text.encode("utf8"))
    print("V28 path contrasts verified. Positive D2-D5 vs terminal in points",e["terminal"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--self-test",action="store_true")
    self_test() if cli.parse_args().self_test else main()
