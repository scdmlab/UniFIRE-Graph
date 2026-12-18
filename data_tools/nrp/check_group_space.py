"""V31 end-to-end synthetic checks without accessing any saved model results."""
from copy import deepcopy
import json
import numpy as np
import torch
from check_group_state import reject
from fold_study_overnight import verify_record
from group_space_overnight import (assemble,verify_plan,load_plan,source,local_inputs,split,
                                  sha,ARMS,identity,build)
from universal_v6 import Universal
from report_v24 import iou,composite


def model_test(p):
    threads=torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        for s in p["seeds"]:
            models=[]
            for k in ARMS:
                torch.manual_seed(s)
                m=Universal(k)
                assert all(z.requires_grad for z in m.parameters())
                assert sum(z.numel() for z in m.parameters())==p["params"]==324007
                models.append(m)
            assert list(models[0].state_dict())==list(models[1].state_dict())
            assert all(torch.equal(a,b) for a,b in zip(*(m.parameters() for m in models),strict=True))
            for d in p["days"]:
                x=torch.rand(2,d,8,32,40)
                t=torch.rand(2,3,32,40)
                out=[]
                for m in models:
                    m.zero_grad(set_to_none=True)
                    y=m(x,t)
                    assert y.shape==(2,7,32,40) and torch.isfinite(y).all()
                    y.square().mean().backward()
                    assert all(z.grad is not None and torch.isfinite(z.grad).all() for z in m.parameters())
                    out.append(y.detach())
                assert all(not torch.equal(a,b) for a,b in zip(*out,strict=True))
    finally:
        torch.set_num_threads(threads)


def mock(p):
    pool,_,_=local_inputs()
    events=sum(p["folds"],[])
    parts=[split(pool,p["folds"],i) for i in range(5)]
    expected={r["run_id"]:r for r in p["rows"]}
    out,stamp,truth={},{},{}
    for rid,row in expected.items():
        for s in ("oof","val"):
            high=(row["kind"]=="space")==(s=="oof")
            n=3 if high else 1
            for d in p["days"]:
                counts={}
                for e in parts[row["fold"]][s]:
                    i=events.index(e)+1
                    counts[e]=[[n*i,0,(4-n)*i] for _ in range(7)]
                avg=iou(np.asarray(list(counts.values()))).mean(0)
                rec=dict(row,days=d,split=s,epoch=4,id=p["id"],gpu="synthetic A100",
                         event_counts=counts,ordered_groups=p["ordered_groups"][row["fold"]],
                         iou=avg.tolist(),score=float(composite(avg)),selection_score=.25 if row["kind"]=="space" else .75,
                         checkpoint_sha256=sha("test:"+rid))
                index=verify_record(rec,p,expected,parts,stamp,truth)
                assert index not in out
                out[index]=rec
    return out


def check(p):
    assert __debug__
    model_test(p)
    ref=load_plan(25)
    base,_=source(6,"a100.json")
    verify_plan(p,ref,base)
    for key in ("arm","initial","order","source"):
        bad=deepcopy(p)
        if key=="arm":
            bad["rows"][0]["kind"]="message"
        elif key=="initial":
            bad["initial"]={}
        elif key=="order":
            bad["ordered_groups"][0]["fit"]=bad["ordered_groups"][0]["val"]
        else:
            bad["files"]["universal_v6.py"]="1"*64
        bad["plan_id"]=bad["id"]=identity(bad)
        reject(lambda:verify_plan(bad,ref,base))
    records=mock(p)
    ids,panels=assemble(p,records)
    for sp,sign in (("oof",1),("val",-1)):
        gap=iou(panels[sp]["space"])-iou(panels[sp]["self"])
        assert (gap==sign*.5).all()
    key="oof","f0_42_self",10
    bad=dict(records)
    bad[key]=records["val","f0_42_self",10]
    reject(lambda:assemble(p,bad))
    bad=deepcopy(records)
    bad[key]["event_counts"][ids[0]][0][2]+=1
    reject(lambda:assemble(p,bad))
    from report_group_space import render
    res,md,csv=render(p,ids,panels)
    json.dumps(res,allow_nan=False)
    assert res["records"]==360 and res["primary"]=="space - self"
    assert len(csv.splitlines())==1441 and md.strip()
    assert abs(res["effects"][res["primary"]]["macro"]["composite"]-50)<1e-9
    print("V31 passed V6 matched initializations, 36 forward/backward checks, 360 mock records, "
          "held and selection reversal, six expected failures and numeric summary checks.")


if __name__=="__main__":
    check(build(6)[0])
