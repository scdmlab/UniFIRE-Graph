"""V29 paired V27 state interventions under the V25 grouped event split.

The only change to V25 training is to import the state intervention class.
Do not load any prior weights. Reuse the V25 Message records as 'both'.
"""
import argparse
import json
from itertools import product
import numpy as np
from group_folds_overnight import local_inputs,design,split
from group_study_overnight import replace
from fold_study_overnight import collect,hashes
from fold_report_overnight import panel
from overnight import HERE,output,load_plan,read,immutable,sha
from state_overnight import bundle_for


REFERENCE="9806ccb86b2ca047"
ARMS=["center","active","burned"]
COMMON=("original","days","seeds","schedule","epochs","lr","validate_every",
        "edges","components","folds","ordered_groups")


def verify_plan(p,ref):
    assert p["reference"]==ref["id"]==REFERENCE and p["version"]==29
    assert "initial" not in p and all(p[k]==ref[k] for k in COMMON)
    assert p["arms"]==ARMS and p["implementation"]==ref["implementation"]
    expected={(i,s,k) for i,s,k in product(range(5),p["seeds"],ARMS)}
    assert len(expected)==len(p["rows"])==45
    rows={r["run_id"]:r for r in ref["rows"]}
    for r in p["rows"]:
        i,s,k=r["fold"],r["seed"],r["kind"]
        expected.remove((i,s,k))
        assert r==dict(rows[f"f{i}_{s}_message"],kind=k,run_id=f"f{i}_{s}_{k}")
    assert not expected
    train,dev,edges=local_inputs()
    assert edges==p["edges"] and design(train,dev,edges)==(p["components"],p["folds"])
    for i in range(5):
        assert hashes(split(train,p["folds"],i))==p["ordered_groups"][i]
    for k,h in ref["files"].items():
        if k!="fold_train.py":
            assert p["files"][k.replace("worker_v25.py","worker_v29.py")]==h
    assert len(p["files"])==len(ref["files"])+1


def build(lanes):
    assert __debug__ and 1<=lanes<=8
    ref=load_plan(25)
    assert ref["id"]==REFERENCE
    old=read(output(25)/"val.json")
    cm=old["items"][0]
    data=cm["data"]
    assert cm["immutable"] and json.loads(data.pop("plan.json"))==ref
    assert {k:sha(t) for k,t in data.items()}==ref["files"]
    data["worker_v29.py"]=data.pop("worker_v25.py")
    code=data["worker_v29.py"]
    assert 'root=ROOT/f"study-v{plan[\'version\']}"/plan["id"]' in code
    assert 'from fold_train import Universal' in code
    data["fold_train.py"]=replace(data["fold_train.py"],"from universal_v8 import Universal",
                                 "from universal_v27 import Universal")
    assert 'model = Universal(row["kind"]).cuda()' in data["fold_train.py"]
    data["universal_v27.py"]=(HERE/"universal_v27.py").read_bytes().decode("utf8")
    for k,code in data.items():
        if k.endswith(".py"):
            compile(code,k,"exec")
        if k.startswith(("universal_","evidence_","graph_v","loss_v","group_folds_")):
            assert (HERE/k).read_bytes().decode("utf8")==code
    p={k:ref[k] for k in (*COMMON,"implementation")}
    rows=[dict(r,kind=k,run_id=f"f{r['fold']}_{r['seed']}_{k}") for r in ref["rows"]
          if r["kind"]=="message" for k in ARMS]
    p.update(version=29,lanes=lanes,reference=REFERENCE,arms=ARMS,rows=rows,
             train="Train three V27 mechanism controls from scratch in each V25 component fold. The V25 Message arm supplies the both counts. No old weights are loaded. Preserve V25 loss, schedule, inner selection and event order.",
             hypothesis="Does transfer of neighboring AF and BA probabilities into the growth head help held-component events after end-to-end re-training?",
             target="Primary paired difference: both minus center on the event-macro five-day FFPM. Always report positive-target scores, empty alarms, AF, BA, composite, factorial interaction, component and pixel sensitivity. No tuning.",
             files={k:sha(code) for k,code in data.items()})
    p["id"]=p["plan_id"]=sha(json.dumps(p,sort_keys=True))[:16]
    verify_plan(p,ref)
    bundle=bundle_for(p,data)
    for j in bundle["items"][1:]:
        j["spec"]["activeDeadlineSeconds"]=5400
        pod=j["spec"]["template"]["spec"]
        original=old["items"][1]["spec"]["template"]["spec"]
        c,=pod["containers"]
        prev,=original["containers"]
        assert c["image"]==prev["image"] and c["resources"]==prev["resources"]
    return p,bundle


def prepare(lanes,write):
    from check_v27 import check
    check()
    p,bundle=build(lanes)
    if write:
        for v in (25,27,28):
            assert read(output(v)/"decision.json")["id"]==load_plan(v)["id"]
            assert (output(v)/"analysis_zh.md").read_text(encoding="utf8").strip()
        assert load_plan(27)["files"]["universal_v27.py"]==p["files"]["universal_v27.py"]
        assert not (output(29)/"submitted.json").exists()
        immutable(output(29)/"plan.json",p)
        immutable(output(29)/"val.json",bundle)
    print("V29",p["id"],"45 new fits.",lanes,"A100 job(s).","Sealed." if write else "In memory only.")


def assemble(p,ref,new,old):
    verify_plan(p,ref)
    assert len(new)==540 and len(old)==360
    # Score only the matched predictions, never mix the development folds.
    ids=sum(p["folds"],[])
    panels={}
    for sp in ("val","oof"):
        def extract(source,k):
            return panel(source,k,sp,p["folds"],None,grouped=True)
        x={"both":extract(old,"message"),**{k:extract(new,k) for k in ARMS}}
        for y in x.values():
            assert y.shape==(6,3,40,7,3)
            np.testing.assert_array_equal(y[...,0]+y[...,2],x["both"][...,0]+x["both"][...,2])
        panels[sp]=x
    # Inner event order begins with fold 1. Restore outer order only to
    # compare support, never to pretend both predictions are interchangeable.
    for k,z in panels["val"].items():
        o=panels["oof"][k]
        np.testing.assert_array_equal(np.roll(z[...,0]+z[...,2],8,axis=2),o[...,0]+o[...,2])
    return ids,panels


def report():
    from report_group_state import render
    p,new=collect(29,local=True)
    ref,old=collect(25,local=True)
    assert build(p["lanes"])[0]==p
    ids,panels=assemble(p,ref,new,old)
    decision,text,events=render(p,ids,panels)
    assert decision["id"]==p["id"] and decision["records"]==540 and decision["historical_records"]==180
    json.dumps(decision,allow_nan=False)
    for k,source in [("report_zh.md",text),("event_scores.csv",events)]:
        dest=output(29)/k
        tmp=dest.with_suffix(dest.suffix+".tmp")
        tmp.write_bytes(source.encode("utf8"))
        tmp.replace(dest)
    immutable(output(29)/"decision.json",decision)
    print("V29 verified 540 new and 180 V25 Message records on disjoint groups.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("check","prepare","report"))
    cli.add_argument("--lanes",type=int,default=6)
    args=cli.parse_args()
    if args.action=="report":
        report()
    else:
        prepare(args.lanes,args.action=="prepare")
