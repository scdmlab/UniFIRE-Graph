"""V34: held-component replication of the V30 source vs uniform contrast."""
import argparse
from datetime import datetime,timezone
from itertools import product
import json
import numpy as np
from arrival_overnight import source
from state_overnight import bundle_for
from group_state_overnight import COMMON,REFERENCE,local_inputs,split,design,hashes
from group_study_overnight import replace
from fold_study_overnight import collect
from fold_report_overnight import panel
from overnight import END,read,sha,immutable,load_plan,output
from report_v24 import identity


ARMS=["uniform","source"]
V30_ID="ec2304c0205b83c5"


def build(lanes):
    from universal_v30 import Universal
    assert __debug__ and 1<=lanes<=8
    base,original=source(30,"val.json")
    ref,data=source(25,"val.json")
    assert base["id"]==identity(base)==V30_ID and ref["id"]==identity(ref)==REFERENCE
    assert all(base[k]==ref[k] for k in COMMON[:7])
    pool,dev,edges=local_inputs()
    assert edges==ref["edges"] and design(pool,dev,edges)==(ref["components"],ref["folds"])
    for i in range(5):
        assert hashes(split(pool,ref["folds"],i))==ref["ordered_groups"][i]
    worker=data["worker_v34.py"]=data.pop("worker_v25.py")
    assert 'root=ROOT/f"study-v{plan[\'version\']}"/plan["id"]' in worker
    assert 'from fold_train import Universal' in worker and 'plan["initial"]' not in worker
    assert 'os.environ["PHASE"]=="val" and "A100"' in worker
    data["fold_train.py"]=replace(data["fold_train.py"],"from universal_v8 import Universal",
                                 "from universal_v30 import Universal")
    assert 'model = Universal(row["kind"]).cuda()' in data["fold_train.py"]
    data["universal_v30.py"]=original["universal_v30.py"]
    for name,s in original.items():
        if name!="worker_v30.py":
            assert data[name]==s
    for name,s in data.items():
        if name.endswith(".py"):
            compile(s,name,"exec")
    size,={sum(x.numel() for x in Universal(k).parameters() if x.requires_grad) for k in ARMS}
    assert size==base["params"]==base["trainable"]==330491
    rows=[]
    for i,s,k in product(range(5),ref["seeds"],ARMS):
        src,=[x for x in base["rows"] if x["run_id"]==f"{s}_{k}"]
        template,=[x for x in ref["rows"] if x["run_id"]==f"f{i}_{s}_message"]
        row=dict(src,fold=i,run_id=f"f{i}_{s}_{k}")
        assert row==dict(template,run_id=row["run_id"],kind=k)
        rows.append(row)
    assert len(rows)==30
    p={k:ref[k] for k in COMMON}
    p.update(version=34,template=REFERENCE,implementation=V30_ID,arms=ARMS,lanes=lanes,rows=rows,
             params=size,trainable=size,files={k:sha(t) for k,t in data.items()},
             train="Fit the original V30 uniform and source variants from scratch on V25 spatial groups. Full 40 epochs, 24 fit, 8 selection, 8 assessment. No old weights.",
             hypothesis="Does the secondary V30 positive-growth contrast for explicit predicted AF source weighting transfer to held components?",
             target="Primary: source minus uniform on positive-event FFPM averaged over five leads. Show original scores, empty errors, AF, BA, component, fold, seed, history, pixel pooling and event influence. No model or threshold selection on held folds.")
    p["id"]=p["plan_id"]=identity(p)
    bundle=bundle_for(p,data)
    old=read(output(25)/"val.json")["items"][1]["spec"]["template"]["spec"]["containers"][0]
    for job in bundle["items"][1:]:
        job["spec"]["activeDeadlineSeconds"]=5400
        c,=job["spec"]["template"]["spec"]["containers"]
        assert c["command"][-1]=="/study/worker_v34.py" and c["resources"]==old["resources"] and c["image"]==old["image"]
    return p,bundle


def assemble(p,records):
    assert p["version"]==34 and p["arms"]==ARMS and len(records)==360
    ids=sum(p["folds"],[])
    panels={s:{k:panel(records,k,s,p["folds"],None,grouped=True) for k in ARMS}
            for s in ("oof","val")}
    ref=panels["oof"]["uniform"][0,0]
    for sp,data in panels.items():
        for x in data.values():
            assert x.shape==(6,3,40,7,3) and x.dtype.kind in "iu" and (x>=0).all()
            support=x[...,0]+x[...,2]
            if sp=="val":
                support=np.roll(support,8,axis=2)
            assert (support==ref[...,0]+ref[...,2]).all()
    return ids,panels


def prepare(lanes,write):
    from check_v30 import check
    from check_group_space import mock
    from report_group_source import render
    p,bundle=build(lanes)
    check()
    # Mock uses a non-existent Space arm as its high-score flag. Both
    # mock V34 arms are therefore identical but the event rotation differs.
    ids,panels=assemble(p,mock(p))
    dec,md,csv=render(p,ids,panels)
    assert dec["records"]==360 and dec["primary"]=="source - uniform" and md and csv
    assert abs(dec["effects"][dec["primary"]]["positive_ffpm"])<1.e-9
    json.dumps(dec,allow_nan=False)
    if write:
        assert (END-datetime.now(timezone.utc)).total_seconds()>37*60
        for v in (25,30,31,32,33):
            assert read(output(v)/"decision.json")["id"]==load_plan(v)["id"]
            assert (output(v)/"analysis_zh.md").read_text(encoding="utf8").strip()
        assert not (output(34)/"submitted.json").exists()
        immutable(output(34)/"plan.json",p)
        immutable(output(34)/"val.json",bundle)
    print("V34",p["id"],"30 fits,",lanes,"A100 jobs.","Sealed." if write else "In memory only.")


def report():
    from report_group_source import render
    p,records=collect(34,local=True)
    assert build(p["lanes"])[0]==p
    ids,panels=assemble(p,records)
    dec,md,csv=render(p,ids,panels)
    assert dec["id"]==p["id"] and dec["records"]==360 and dec["primary"]=="source - uniform"
    json.dumps(dec,allow_nan=False)
    for name,body in (("event_scores.csv",csv),("report_zh.md",md)):
        dest=output(34)/name
        tmp=dest.with_suffix(dest.suffix+".tmp")
        tmp.write_bytes(body.encode("utf8"))
        tmp.replace(dest)
    immutable(output(34)/"decision.json",dec)
    print("V34 verified 360 selection and held-fold records.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("check","prepare","report"))
    cli.add_argument("--lanes",type=int,default=6)
    args=cli.parse_args()
    if args.action=="report":
        report()
    else:
        prepare(args.lanes,args.action=="prepare")
