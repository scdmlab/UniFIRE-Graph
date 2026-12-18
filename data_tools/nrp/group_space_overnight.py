"""From-scratch archived V6 Self and Space under V25's grouped partition."""
import argparse
import json
from itertools import product
import numpy as np
from arrival_overnight import source
from state_overnight import bundle_for
from group_state_overnight import COMMON,REFERENCE,local_inputs,split,design,hashes
from group_study_overnight import replace
from fold_study_overnight import collect
from fold_report_overnight import panel
from overnight import HERE,read,sha,immutable,load_plan,output
from report_v24 import identity


V6_ID="e808e98cf344cbd2"
ARMS=["self","space"]


def verify_plan(p,ref,base):
    assert p["template"]==ref["id"]==REFERENCE and p["version"]==31
    assert p["implementation"]==base["id"]==identity(base)==V6_ID
    assert "initial" not in p and p["arms"]==ARMS
    assert all(p[k]==ref[k] for k in COMMON)
    assert all(p[k]==base[k] for k in COMMON[:7])
    pool,dev,edges=local_inputs()
    assert edges==p["edges"] and design(pool,dev,edges)==(p["components"],p["folds"])
    for i in range(5):
        assert hashes(split(pool,p["folds"],i))==p["ordered_groups"][i]
    assert len(p["rows"])==30
    expected={(i,s,k) for i,s,k in product(range(5),p["seeds"],ARMS)}
    for r in p["rows"]:
        i,s,k=r["fold"],r["seed"],r["kind"]
        expected.remove((i,s,k))
        row,=[q for q in base["rows"] if q["run_id"]==f"{s}_{k}"]
        assert row==dict(seed=s,kind=k,base="bce_dice",aug="d4",physics="arrival",run_id=f"{s}_{k}")
        assert r==dict(row,run_id=f"f{i}_{s}_{k}",fold=i)
    assert not expected and p["params"]==p["trainable"]>0
    assert set(p["files"])=={k.replace("worker_v25.py","worker_v31.py")
                             for k in ref["files"] if k!="universal_v8.py"}
    for k,h in p["files"].items():
        if k!="fold_train.py":
            assert ref["files"][k.replace("worker_v31.py","worker_v25.py")]==h
    for k,h in base["files"].items():
        if k!="worker_v6.py":
            assert p["files"][k]==h
    assert p["id"]==identity(p)==p["plan_id"]


def build(lanes):
    from universal_v6 import Universal
    assert __debug__ and 1<=lanes<=8
    base,original=source(6,"a100.json")
    ref,data=source(25,"val.json")
    assert ref==load_plan(25) and ref["id"]==REFERENCE and base["id"]==V6_ID
    data["worker_v31.py"]=data.pop("worker_v25.py")
    del data["universal_v8.py"]
    worker=data["worker_v31.py"]
    assert 'root=ROOT/f"study-v{plan[\'version\']}"/plan["id"]' in worker
    assert 'from fold_train import Universal' in worker
    assert 'plan["initial"]' not in worker and 'model=Universal(row["kind"])' in worker
    assert 'os.environ["PHASE"]=="val" and "A100"' in worker
    # Only the batch count assertion changes in the pinned V6 train routine.
    pre=original["worker_v6.py"].split("def worker(",1)[0]
    train=replace(pre,"== 105","== 63")
    check=replace(data["fold_train.py"],"from universal_v8 import Universal\nfrom pathlib import Path",
                  "from universal_v6 import Universal")
    assert train==check and 'model = Universal(row["kind"]).cuda()' in train
    data["fold_train.py"]=train
    for k,code in data.items():
        if k.endswith(".py"):
            compile(code,k,"exec")
        if k.startswith(("universal_","evidence_","graph_v","loss_v","group_folds_")):
            assert code==(HERE/k).read_bytes().decode("utf8")
    size,={sum(z.numel() for z in Universal(k).parameters()) for k in ARMS}
    rows=[dict(r,kind=k,run_id=f"f{r['fold']}_{r['seed']}_{k}") for r in ref["rows"]
          if r["kind"]=="message" for k in ARMS]
    p={k:ref[k] for k in COMMON}
    p.update(version=31,lanes=lanes,arms=ARMS,template=REFERENCE,implementation=base["id"],
             params=size,trainable=size,rows=rows,files={k:sha(t) for k,t in data.items()},
             train="Full V6 Self and Space, from scratch, on the 24/8/8 component split and ordering used by V25. No old weights. No original development predictions.",
             hypothesis="Does the original parameter-matched V6 spatial evidence and state pathway improve performance with spatial grouping at fit, selection and assessment?",
             target="Primary: Space minus Self on event-macro composite IoU over 40 held-fold events. Show positive and empty targets, component, seed, fold, duration and pooled sensitivity. No tuning.")
    p["id"]=p["plan_id"]=identity(p)
    verify_plan(p,ref,base)
    bundle=bundle_for(p,data)
    old=read(output(25)/"val.json")["items"][1]["spec"]["template"]["spec"]["containers"][0]
    for job in bundle["items"][1:]:
        job["spec"]["activeDeadlineSeconds"]=5400
        c,=job["spec"]["template"]["spec"]["containers"]
        assert c["command"][-1]=="/study/worker_v31.py"
        assert c["image"]==old["image"] and c["resources"]==old["resources"]
    return p,bundle


def assemble(p,records):
    assert len(records)==360
    ids=sum(p["folds"],[])
    panels={s:{k:panel(records,k,s,p["folds"],None,grouped=True) for k in ARMS}
            for s in ("oof","val")}
    truth=None
    for s,arms in panels.items():
        for k,x in arms.items():
            assert x.shape==(6,3,40,7,3) and x.dtype.kind in "iu" and (x>=0).all()
            support=x[...,0]+x[...,2]
            if s=="val":
                support=np.roll(support,8,axis=2)
            if truth is None:
                truth=support[0,0]
            assert (support==truth).all()
    return ids,panels


def prepare(lanes,write):
    from check_group_space import check
    p,bundle=build(lanes)
    check(p)
    if write:
        for v in (25,30):
            assert read(output(v)/"decision.json")["id"]==load_plan(v)["id"]
            assert (output(v)/"analysis_zh.md").read_text(encoding="utf8").strip()
        assert not (output(31)/"submitted.json").exists()
        immutable(output(31)/"plan.json",p)
        immutable(output(31)/"val.json",bundle)
    print("V31",p["id"],p["params"],"parameters per arm. 30 fits.",lanes,
          "A100 jobs.","Sealed." if write else "In memory only.")


def report():
    from report_group_space import render
    p,records=collect(31,local=True)
    assert build(p["lanes"])[0]==p
    ids,panels=assemble(p,records)
    dec,md,csv=render(p,ids,panels)
    assert dec["id"]==p["id"] and dec["records"]==360 and dec["primary"]=="space - self"
    json.dumps(dec,allow_nan=False)
    for name,body in (("event_scores.csv",csv),("report_zh.md",md)):
        dest=output(31)/name
        tmp=dest.with_suffix(dest.suffix+".tmp")
        tmp.write_bytes(body.encode("utf8"))
        tmp.replace(dest)
    immutable(output(31)/"decision.json",dec)
    print("V31 verified 360 selection and held-fold records.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("check","prepare","report"))
    parser.add_argument("--lanes",type=int,default=6)
    args=parser.parse_args()
    if args.action=="report":
        report()
    else:
        prepare(args.lanes,args.action=="prepare")
