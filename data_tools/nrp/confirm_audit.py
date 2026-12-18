"""Reconcile frozen plans, validation selection, labels and checkpoint lineage per baseline."""
import numpy as np
import re
import csv
from confirm_stage import OUT,O,SHORT,OLD,sha,guard
from five_common import read,identity,digest,DAYS,write

MAN=read(O/"nrp_unified_wildfire_v1/input/manifest.json")
TEST=sorted(MAN["test"])
SHORTIDS=sorted(read(SHORT/"manifest.json"))
GROUPS=[x.split("、") for x in re.findall(r"^\| C[1-7] \| ([^|]+?) \|", (SHORT.parent/"regions_zh.md").read_text(encoding="utf8"),re.M)]
assert len(GROUPS)==7 and sorted(sum(GROUPS,[]))==TEST
SEED_A=[42,43,45]
SINGLE={"af":slice(0,1),"ba":slice(1,2),"front":slice(2,7)}
def save(name,rows,keys=()):
    f=OUT/name
    tmp=f.with_suffix(".part")
    with tmp.open("w",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(f)

def audit():
    guard()
    p=read(OUT/"plan.json")
    orig=dict(version=1,manifest=MAN,batch=4,epochs=40,window=10,horizon=5)
    import json
    assert digest(json.dumps(orig,sort_keys=True))==p["original"]
    assert [(len(MAN[g]),sum(map(len,MAN[g].values()))) for g in ("train","val","test")]==[(40,419),(7,73),(12,121)]
    short=read(SHORT/"protocol.json")
    assert sha(SHORT/"protocol.json")==p["short_protocol"]
    assert all(sha(SHORT/n)==h for n,h in p["short_files"].items())
    result,rows,support,short_res={},{},{},{}
    for name,kinds in [("v6","space self plain"),("v6_review","unet convlstm swinunetr af ba front noarrival pool conv"),
                       ("ts3d","unet3d attunet3d unetr3d swin3d")]:
        folder=O/("unified_wildfire_"+name)
        ref=read(folder/"plan.json")
        src=read(folder/"a100.json")["items"][0]["data"]
        for k in kinds.split():
            key=name+"."+k
            r=rows[key]=dict(model=key,plan=ref["id"],status="excluded",failure="",test_records=0,val_records=0,gpus="",short_gpu="")
            try:
                assert identity(ref)==ref["id"] and ref["seeds"]==SEED_A
                assert all(ref[n]==p[n] for n in ("original","days","schedule","epochs","lr","validate_every"))
                assert json.loads(src["plan.json"])==ref
                assert all(digest(src[n])==h for n,h in ref["files"].items())
                assert all(p["files"][n]==ref["files"][n] for n in ("unified_wildfire_a100.ipynb","loss_v2.py","train_v2.py","window_worker.py","queue_v2.py"))
                assert ".75 * sum(scores.values()) / len(scores) + .25 * scores[10]" in src["worker_"+("review" if name=="v6_review" else name)+".py"]
                values=[]
                gpus=set()
                for seed in SEED_A:
                    rid=f"{seed}_{k}"
                    stamps=set()
                    scores=[]
                    test=[]
                    for sp in ("val","test"):
                        for day in DAYS:
                            x=read(folder/sp/f"{rid}_{day:02}.json")
                            assert (x["id"],x["split"],x["seed"],x["kind"],x["days"])==(ref["id"],sp,seed,k,day)
                            assert x["base"]=="bce_dice" and x["aug"]=="d4"
                            assert x["physics"]==("none" if k in SINGLE or k=="noarrival" else "arrival")
                            assert x.get("train_microbatch",4)==4 and x["epoch"] in [1,*range(2,41,2)]
                            assert set(x["event_counts"])==set(MAN[sp])
                            a=np.array([x["event_counts"][e] for e in sorted(MAN[sp])])
                            truth=a[...,0]+a[...,2]
                            assert np.array_equal(support.setdefault(sp,truth),truth)
                            u=a.sum(-1)
                            iou=np.divide(a[...,0],u,out=np.ones_like(u,dtype=float),where=u>0).mean(0)
                            composite=(iou[0]+iou[1]+iou[2:].mean())/3
                            assert abs(composite-x["score"])<1e-12
                            stamps.add((x["checkpoint_sha256"],x["epoch"],x["selection_score"]))
                            gpus.add(x["gpu"])
                            r[sp+"_records"]+=1
                            if sp=="val": scores.append(iou[SINGLE[k]].mean() if k in SINGLE else composite)
                            else: test.append(a)
                    assert len(stamps)==1 and abs(.75*np.mean(scores)+.25*scores[0]-x["selection_score"])<1e-12
                    values.append(test)
                    if name=="v6":
                        rec=read(SHORT/"records"/(rid+".json"))
                        assert rec["protocol"]==p["short_protocol"] and rec["sha256"]==x["checkpoint_sha256"]==short["weights"][rid+".pt"]["sha256"]
                        r["short_gpu"]=rec["gpu"]
                        short_res.setdefault(key,[]).append([[rec["event_counts"][e] for e in SHORTIDS]])
                r.update(status="verified",gpus=" / ".join(sorted(gpus)))
                result[key]=np.array(values)
            except (AssertionError,KeyError,ValueError,OSError) as exc:
                import traceback
                r["failure"]=str(exc)+" "+str(traceback.extract_tb(exc.__traceback__)[-1].line)
    save("baseline_audit.csv",list(rows.values()))
    write(OUT/"overlap_groups.json",GROUPS)
    for k,r in rows.items():
        if r["failure"]: print(k,r["failure"])
    if all("v6_review."+k in result for k in SINGLE):
        result["Separate-V6"]=np.concatenate([result.pop("v6_review."+k)[...,sl,:] for k,sl in SINGLE.items()],-2)
    return result,{k:np.array(v) for k,v in short_res.items() if k in result}

if __name__=="__main__":
    a,b=audit()
    print("verified systems",list(a),"short",list(b))
