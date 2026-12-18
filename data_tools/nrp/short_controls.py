"""All matched V6 controls, supplementary five-day windows, no fitting."""
from importlib.metadata import version
import csv,sys
import torch
import numpy as np
from short_review import D,digest,SEEDS,read,save,OUT,TARGET
from launch_review import ARMS,HERE
from unified_worker import colab_definitions
from worker_review import make_model
from report_review import SINGLE, LABEL, checked_counts
from report_v9 import scores,bootstrap,METRICS
from report_windows import pct,table,signed


def freeze():
    p=read(OUT/"plan.json")
    assert p["id"]=="54a173fa5fa91499" and p["seeds"]==SEEDS
    orig=read(D/"protocol.json")
    assert digest(D/"manifest.json")==orig["manifest"]
    protocol=dict(base=digest(D/"protocol.json"),training_id=p["id"],arms=list(ARMS),
                  conditions="All 9 controls, 3 fixed seeds, best validation checkpoints. No fitting, promotion "
                     "or test selection. Only the supervised channels of the three specialists form Separate. "
                     "Compare Space to Pool, Conv, each classic baseline and Space without arrival. Compare "
                     "unified without arrival to the independent system. Same 34/32/30 cohorts as the preceding "
                     "short evaluation. Its results were known before this extension. Exploratory.",
                  monai=version("monai"),einops=version("einops"),torch=str(torch.__version__))
    dest=D/"controls_protocol.json"
    if dest.exists():
        assert protocol==read(dest)
    else:
        save(dest,protocol)
    print("Additional five-day evaluation",len(ARMS)*3,digest(dest))
    return digest(dest)


def run(last=False):
    protocol=freeze()
    root=OUT/"last40"/"weights" if last else TARGET
    ref=read(root/("index.json" if last else "review_controls.json"))
    arms=("noarrival",*SINGLE) if last else ARMS
    if last:
        manifest=D/"last40_protocol.json"
        protocol40=dict(base=protocol,arms=list(arms),seeds=SEEDS,epoch=40,
                        purpose="Post hoc matched epoch sensitivity. No selection or fitting.",
                        sha256={f:ref[f]["sha256"] for f in sorted(ref)})
        assert set(ref)=={f"{seed}_{arm}.pt" for seed in SEEDS for arm in arms}
        if manifest.exists():
            assert read(manifest)==protocol40
        else:
            save(manifest,protocol40)
        protocol=digest(manifest)
    c=colab_definitions(HERE.parent/"colab/unified_wildfire_a100.ipynb")
    # Define the 5-day dataset in a distinct namespace; the baseline networks
    # themselves need the original T=10 for their channel dimensions.
    short=colab_definitions(HERE.parent/"colab/unified_wildfire_a100.ipynb")
    short["T"]=5
    windows=short["Windows"](D/"events",read(D/"manifest.json"))
    ds=short["GPUWindows"](windows)
    assert c["T"]==10 and len(windows)==74
    plan=read(OUT/"plan.json")
    for k in ("baselines_review.py","controls_review.py","worker_review.py","universal_v6.py","evidence_v6.py"):
        assert digest(HERE/k)==plan["files"][k]
    for seed in SEEDS:
        for arm in arms:
            rid=f"{seed}_{arm}"
            f=rid+".pt"
            file=root/f
            if not file.exists():
                if last:
                    raise FileNotFoundError(file)
                continue
            r=(dict(epoch=40,checkpoint_sha256=ref[f]["sha256"]) if last
               else read(OUT/"val"/f"{rid}_05.json"))
            assert digest(file)==r["checkpoint_sha256"]==ref[f]["sha256"]
            dest=D/("last40" if last else "controls")/(rid+".json")
            if dest.exists():
                assert read(dest)["protocol"]==protocol and read(dest)["sha256"]==r["checkpoint_sha256"]
                continue
            ck=torch.load(file,map_location="cpu",weights_only=True)
            assert (ck["protocol"],ck["run_id"],ck["epoch"])==(plan["id"],rid,r["epoch"])
            model=make_model(arm,c)
            model.load_state_dict(ck["model"],strict=True)
            model.cuda().eval()
            result=short["evaluate"](model,short["batch_loader"](ds),torch.device("cuda"))
            result.update(kind=arm,seed=seed,protocol=protocol,sha256=r["checkpoint_sha256"],
                          run_id=rid,epoch=r["epoch"],gpu=torch.cuda.get_device_name())
            save(dest,result)
            del model,ck
            print("Verified and evaluated",rid,flush=True)
    report(last)


def report(last=False):
    p=read(D/"protocol.json")
    tagfile="last40" if last else "controls"
    pid=digest(D/(tagfile+"_protocol.json"))
    m=read(D/"manifest.json")
    events=sorted(m)
    counts={}
    arms=("noarrival",*SINGLE) if last else ("space","plain","self",*ARMS)
    for arm in arms:
        paths=[D/(tagfile if arm in ARMS else "records")/f"{seed}_{arm}.json" for seed in SEEDS]
        if not all(x.exists() for x in paths):
            if last:
                raise FileNotFoundError(paths)
            continue
        batch=[]
        for seed,path in zip(SEEDS,paths):
            r=read(path)
            assert (r["kind"],r["seed"])==(arm,seed)
            assert r["protocol"]==(pid if arm in ARMS else digest(D/"protocol.json"))
            a=np.array([r["event_counts"][e] for e in events])
            if arm==arms[0] and seed==SEEDS[0]:
                support=a[...,0]+a[...,2]
            assert np.array_equal(a[...,0]+a[...,2],support)
            if last:
                assert r["epoch"]==40
                best=read(D/"controls"/path.name)
                b=np.array([best["event_counts"][e] for e in events])
                assert np.array_equal(b[...,0]+b[...,2],support) and r["gpu"]==best["gpu"]
            batch.append(a[:,SINGLE.get(arm,slice(None))])
        counts[arm]=np.array([batch])
    if set(SINGLE)<=set(counts):
        counts["separate"]=np.concatenate([counts[k] for k in SINGLE],axis=3)
    lines=["# 五天输入补充火场的同条件对照","",
           "模型依照主验证集选择，补充评估没有更新权重。使用与原补充评估完全相同的 34、32 和 30 场集合。"
           "确定本次扩展时已看过先前的补充结果。以下属于同源短序列上的探索性证据。"
           "输入与主数据不同，仅在本表内部比较。三种子均按火场等权，空并集计 1。非空 FFPM 逐日仅计真实有新增的火场。","",
           "三模型独立系统与无 arrival 的统一模型比较，其他对照与 Space 比较。差值为参照减本行，以百分点表示。区间按火场配对重采样 10,000 次得到，不含选模不确定性。"
           "NRP 训练采用 MONAI 1.5.1 和 einops 0.8.1。本地复核采用 MONAI "+version("monai")+" 和 einops "+version("einops")+"，严格加载模型参数。","",
           "[扩展协议](controls_protocol.json) · [模型训练报告](../report_zh.md) · [原始补充评估](report_zh.md) · [各项分数](controls.csv)",""]
    if last:
        lines=["# 五天补充火场的固定第 40 轮复核","",
               "联合模型与三个独立模型都只用 BCE + Dice。固定第 40 轮，在同一设备评估，与原验证选点使用相同火场和输入。"
               "此项分析在发现独立 FFPM 早期选点后追加，不替代原结果。"
               "分数均为 IoU 百分数，空并集计 1，非空 FFPM 每个预测日只计真实有新增的火场。"
               "差值为联合减独立，95% 区间按火场配对重采样 10,000 次。","",
               "[选点结果](controls_zh.md) · [固定轮次协议](last40_protocol.json) · [各项分数](last40.csv)",""]
    rows=[]
    for tag,remove in (("全部",[]),("敏感性 A",p["exclude_a"]),("敏感性 B",p["exclude_b"])):
        ids=[i for i,e in enumerate(events) if e not in remove]
        by={a:scores(x[:,:,ids]) for a,x in counts.items() if a not in SINGLE}
        draws=np.random.default_rng(731).integers(len(ids),size=(10000,len(ids)))
        lines.extend([f"## {tag} · {len(ids)} 场火",""])
        display=[]
        for a,(metrics,iou,support) in by.items():
            ref="noarrival" if last or a=="separate" else "space"
            if ref not in by:
                continue
            diff=(by[ref][1]-iou).mean((0,1))
            bounds=bootstrap(diff,support,draws)
            row=dict(cohort=tag,kind=a,ref=ref)
            for k,v in metrics.items():
                row[k]=v.mean()
                row["delta_"+k]=by[ref][0][k].mean()-v.mean()
                for j,seed in enumerate(SEEDS):
                    row[k+"_"+str(seed)]=v[0,j]
            for key,(lo,hi) in bounds.items():
                row["ci_low_"+key]=lo
                row["ci_high_"+key]=hi
            rows.append(row)
            display.append([LABEL[a],*[pct(row[k]) for k in METRICS],LABEL[ref] if a!=ref else "—",
                            (signed(row["delta_iou"])+" ["+", ".join(signed(v) for v in bounds["iou"])+"]") if a!=ref else "—"])
        table(lines,["模型","综合","AF","BA","FFPM","非空 FFPM","参照","综合分差及 95% 区间"],display)
    with (D/(tagfile+".csv")).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (D/(tagfile+"_zh.md")).write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(rows),"rows")


if __name__=="__main__":
    {"freeze":freeze,"run":run,"report":report,"last40":lambda:run(True)}[sys.argv[1]]()

