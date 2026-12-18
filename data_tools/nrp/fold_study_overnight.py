"""Five-fold graph mechanism check, using training and development fires only.

Use 'check' before 'prepare'. Submit the sealed plan with overnight.py submit.
Use this module's 'collect' to distinguish inner validation from held folds.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import math
import re
import numpy as np
from folds_overnight import make_folds,validate_folds
from overnight import (HERE,ROOT,NS,load_plan,output,immutable,query,read,save,scan,sha)


def groups():
    src=read(ROOT/"nrp_unified_wildfire_v1/input/manifest.json")
    return tuple(dict(sorted(src[k].items())) for k in ("train","val"))


def split(train,dev,fold):
    return {"fit":{k:v for k,v in train.items() if k not in fold},"val":dev,
            "oof":{k:v for k,v in train.items() if k in fold}}


def hashes(parts):
    return {k:sha(json.dumps(list(g.items()),separators=(",",":"))) for k,g in parts.items()}


def build(lanes):
    assert 1<=lanes<=8
    pool,dev=groups()
    folds=make_folds(pool)
    validate_folds(pool,dev,folds)
    v=21
    src=read(output(8)/"plan.json")
    data=read(output(8)/"val.json")["items"][0]["data"]
    assert json.loads(data.pop("plan.json"))==src
    assert {k:sha(t) for k,t in data.items()}==src["files"]
    # Keep exactly the old training implementation, updating only the new
    # number of batches. Discard its original outer loop and evaluation code.
    trainer=data.pop("worker_v8.py").split("def worker(c, plan, manifest):")[0]
    assert trainer.count("== 105")==1 and "def train(" in trainer
    data["fold_train.py"]=trainer.replace("== 105","== 84")
    for srcname,dst in (("fold_worker_overnight.py","worker_v21.py"),
                        ("folds_overnight.py","folds_overnight.py")):
        data[dst]=(HERE/srcname).read_bytes().decode("utf8")
    for name,value in data.items():
        if name.endswith(".py"):
            compile(value,name,"exec")
    assert src["epochs"]==40 and src["schedule"]==[10,10,8,5,3,2,1]
    rows=[]
    for idx in range(len(folds)):
        for item in src["rows"]:
            row=dict(item,fold=idx,run_id=f"f{idx}_" + item["run_id"])
            assert (row["physics"],row["base"],row["aug"])==("arrival","bce_dice","d4")
            rows.append(row)
    assert len(rows)==30 and len({r["run_id"] for r in rows})==30
    p={k:src[k] for k in ("original","days","seeds","schedule","epochs","lr","validate_every")}
    p.update(version=v,arms=["point","message"],rows=rows,lanes=lanes,folds=folds,
             ordered_groups=[hashes(split(pool,dev,f)) for f in folds],implementation=src["id"],
             files={k:sha(t) for k,t in data.items()},
             train="Five fresh event folds on the original training pool. In each fold, fit on 32 fires, select on the same original seven validation fires and only then evaluate the eight held training fires. No original model weights. One checkpoint across six durations. Separate raw val and oof records.",
             hypothesis="V8 message beat point at all six validation durations and five of seven fires. Does the additional directed patch exchange help away from those seven repeatedly used development fires? Both arms retain V6 Space. This is a robustness check for an existing contrast, not a new search for coefficients.",
             target="Compare mean per-fire out-of-fold composite message minus point on the 40 original training fires. Inspect ten days and all histories, seeds, folds, individual tasks, positive-only growth and pooled sensitivity. Report all outcomes. Do not use outer scores to tune or rank further variants. Not an independent test.")
    p["plan_id"]=p["id"]=sha(json.dumps(p,sort_keys=True))[:16]
    template=read(output(20)/"val.json")
    cm,*jobs=template["items"]
    assert cm["immutable"] and len(jobs)==4
    labels={"scdmlab/member":"tang","night":"wf-20261215","study":p["id"],
            "phase":"val","app.kubernetes.io/part-of":"tang-wildfire-v21"}
    name="tang-wfv21-"+p["id"][:10]+"-val"
    cm["metadata"]=dict(namespace=NS,name=name,labels=labels)
    cm["data"]=dict(data,**{"plan.json":json.dumps(p)})
    template["items"]=[cm]
    for i in range(lanes):
        j=deepcopy(jobs[i%len(jobs)])
        # A fold study contains thirty full 40-epoch fits. Workers exit
        # immediately when the shared queue is empty, including idle lanes.
        j["spec"]["activeDeadlineSeconds"]=5400
        meta=dict(labels,lane=str(i),pool="a100")
        j["metadata"]=dict(namespace=NS,name=f"{name}-{i}",labels=meta)
        t=j["spec"]["template"]
        t["metadata"]["labels"]=meta
        pod=t["spec"]
        assert pod["volumes"][0]["persistentVolumeClaim"]["claimName"]=="tang-unified-wildfire-v1"
        pod["volumes"][1]["configMap"]["name"]=name
        c,=pod["containers"]
        for e in c["env"]:
            if e["name"]=="LANE":
                e["value"]=str(i)
        env={e["name"]:e.get("value") for e in c["env"]}
        assert env["LANE"]==str(i) and env["PHASE"]=="val"
        assert all(a["nvidia.com/a100"]=="1" for a in c["resources"].values())
        c["command"]=["python","-u","-B","/study/worker_v21.py"]
        template["items"].append(j)
    return p,template


def prepare(lanes,write):
    p,bundle=build(lanes)
    from universal_v8 import Universal
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    a=Universal("point")
    b=Universal("message")
    b.load_state_dict(a.state_dict(),strict=True)
    assert (HERE/"universal_v8.py").read_bytes().decode()==bundle["items"][0]["data"]["universal_v8.py"]
    for d in p["days"]:
        x=torch.rand(2,d,8,32,40)
        terrain=torch.rand(2,3,32,40)
        for model in (a,b):
            model.zero_grad(set_to_none=True)
            y=model(x,terrain)
            assert y.shape==(2,7,32,40) and torch.isfinite(y).all()
            y.square().mean().backward()
            assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
    if write:
        assert (output(20)/"analysis_zh.md").is_file() and (output(20)/"decision.json").is_file()
        immutable(output(21)/"plan.json",p)
        immutable(output(21)/"val.json",bundle)
    print("Fold training plan",p["id"],"sealed" if write else "checked in memory",len(p["rows"]),"fits",lanes,"lanes")


def verify_record(record,p,expected,parts,stamps,truth):
    r=record
    rid,d,sp=r["run_id"],r["days"],r["split"]
    row=expected[rid]
    assert r["id"]==p["id"] and sp in ("val","oof") and d in p["days"]
    assert all(r[k]==x for k,x in row.items()) and "A100" in r["gpu"]
    assert r["ordered_groups"]==p["ordered_groups"][row["fold"]]
    assert r["ordered_groups"]==hashes(parts[row["fold"]])
    assert re.fullmatch("[0-9a-f]{64}",r["checkpoint_sha256"]) and 1<=r["epoch"]<=p["epochs"]
    assert type(r["epoch"]) is int and (r["epoch"] == 1 or r["epoch"] % p["validate_every"] == 0)
    stamp=(r["checkpoint_sha256"],r["epoch"],r["selection_score"])
    assert stamp==stamps.setdefault(rid,stamp)
    events=sorted(parts[row["fold"]][sp])
    assert sorted(r["event_counts"])==events
    counts=np.asarray([r["event_counts"][e] for e in events])
    assert counts.shape==(len(events),7,3) and counts.dtype.kind in "iu" and (counts>=0).all()
    for event,y in zip(events,counts[...,0]+counts[...,2]):
        assert np.array_equal(truth.setdefault(event,y),y)
    union=counts.sum(-1)
    avg=np.divide(counts[...,0],union,out=np.ones_like(union,dtype=float),where=union>0).mean(0)
    score=(avg[0]+avg[1]+avg[2:].mean())/3
    np.testing.assert_allclose([score,*avg],[r["score"],*r["iou"]],rtol=0,atol=1e-7)
    return sp,rid,d


def collect(v=21,local=False):
    p=load_plan(v)
    out=output(v)
    pool,dev=groups()
    grouped=v in (25,26,29,31,34)
    if grouped:
        from group_folds_overnight import design, split as split_group, local_inputs
        components,folds=design(pool,dev,p["edges"])
        assert (components,folds)==(p["components"],p["folds"])
        assert p["edges"]==local_inputs()[2]
        parts=[split_group(pool,folds,i) for i in range(5)]
    else:
        validate_folds(pool,dev,p["folds"])
        parts=[split(pool,dev,f) for f in p["folds"]]
    expected={r["run_id"]:r for r in p["rows"]}
    truth,stamps,records={},{},{}
    if grouped:
        # The original seven development fires must not appear in either
        # partition. Verify against recorded training labels, not V8 logits.
        from audit_overnight_labels import audit_event
        from collections import defaultdict
        for e,anchors in pool.items():
            truth[e]=audit_event(e,anchors,defaultdict(list),defaultdict(list))["supports"]
    else:
        anchor=read(output(8)/"val/42_message_10.json")["event_counts"]
        for e in dev:
            x=np.array(anchor[e])
            truth[e]=x[:,0]+x[:,2]
    def accept(r,path=None):
        key=verify_record(r,p,expected,parts,stamps,truth)
        sp,rid,d=key
        dest=out/sp/f"{rid}_{d:02d}.json"
        assert path is None or path==dest
        assert records.setdefault(key,r)==r
        if path is None:
            immutable(dest,r)
    for sp in ("val","oof"):
        for f in (out/sp).glob("*.json"):
            accept(read(f),f)
    if not local:
        selector=f"scdmlab/member=tang,night=wf-20261215,study={p['id']},phase=val"
        pods=json.loads(query("get","pods","-l",selector,"-o","json"))["items"]
        states=[]
        with ThreadPoolExecutor(4) as workers:
            for state,results in workers.map(scan,pods):
                for r in results:
                    accept(r)
                states.append(state)
                print(state["pod"],state["phase"],state.get("latest",""),flush=True)
        save(out/"status_val.json",states)
    for rid,stamp in stamps.items():
        values=[records["val",rid,d]["score"] for d in p["days"] if ("val",rid,d) in records]
        if len(values)==6:
            assert math.isclose(.75*sum(values)/6+.25*values[0],stamp[2],abs_tol=1e-7)
    target=len(expected)*12
    print(f"{len(records)}/{target} records, each fit has six development and six held-fold records.")
    if len(records)==target:
        assert len(truth)==(40 if grouped else 47) and len(stamps)==len(expected)
        assert len(set(a[0] for a in stamps.values()))==len(expected)
        return p,records
    if not local and not any(s["phase"] in ("Running","Pending") for s in states):
        raise RuntimeError("No active workers. Inspect only missing fold jobs.")
    return None


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["check","prepare","collect","verify"])
    cli.add_argument("--version",type=int,choices=(21,22,25,26,29,31,34),default=21)
    cli.add_argument("--lanes",type=int,default=6)
    args=cli.parse_args()
    if args.action in ("check","prepare"):
        if args.version!=21:
            cli.error("Prepare via fold_v22_overnight.py (22), group_study_overnight.py (25/26), group_state_overnight.py (29), group_space_overnight.py (31) or group_source_overnight.py (34).")
        prepare(args.lanes,args.action=="prepare")
    else:
        collect(args.version,local=args.action=="verify")
