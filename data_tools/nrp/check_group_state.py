"""In-memory V29 schema and fold-pairing tests on synthetic counts only."""
from copy import deepcopy
import json
import numpy as np
from group_state_overnight import build,assemble,load_plan,verify_plan,local_inputs,split,sha
from fold_study_overnight import verify_record
from report_v24 import iou,composite


def simulate(p):
    events=sum(p["folds"],[])
    pool,_,_=local_inputs()
    parts=[split(pool,p["folds"],i) for i in range(5)]
    expected={r["run_id"]:r for r in p["rows"]}
    out,stamps,truth={},{},{}
    for row in p["rows"]:
        rid=row["run_id"]
        for sp in ("val","oof"):
            # Distinct inner and outer effects. Event support encodes the ID.
            for d in p["days"]:
                counts={}
                for e in parts[row["fold"]][sp]:
                    j=events.index(e)
                    support=120*(j+1)
                    af=ba=[support//2,0,support//2]
                    if sp=="val":
                        n=30 if row["kind"]=="message" else 90
                    else:
                        n={"message":90,"center":30,"burned":40,"active":80,"point":10}[row["kind"]]
                    ff=[[0,0,0] if j==lead else [n*(j+1),0,(120-n)*(j+1)] for lead in range(5)]
                    counts[e]=[af,ba,*ff]
                avg=iou(np.asarray(list(counts.values()))).mean(0)
                rec=dict(row,id=p["id"],days=d,split=sp,ordered_groups=p["ordered_groups"][row["fold"]],
                         event_counts=counts,gpu="mock A100",epoch=4,selection_score=.5,
                         checkpoint_sha256=sha("simulation:"+rid),score=float(composite(avg)),iou=avg.tolist())
                key=verify_record(rec,p,expected,parts,stamps,truth)
                assert key not in out
                out[key]=rec
    assert len(out)==12*len(expected)
    return out


def reject(fn):
    try:
        fn()
    except (ValueError,AssertionError,KeyError):
        return
    raise RuntimeError("Invalid support, roles or ablation assignment was accepted.")


def main():
    p,bundle=build(6)
    ref=load_plan(25)
    assert len(bundle["items"])==7
    newer,older=simulate(p),simulate(ref)
    ids,panels=assemble(p,ref,newer,older)
    for sp,sign in [("oof",1),("val",-1)]:
        y=panels[sp]
        delta=iou(y["both"])[...,2:]-iou(y["center"])[...,2:]
        np.testing.assert_allclose(delta.mean(),sign*.5*39/40)
    for change in ["kind","order","source"]:
        bad=deepcopy(p)
        if change=="kind":
            bad["rows"][0]["kind"]="message"
        elif change=="order":
            bad["ordered_groups"][1]["fit"]=bad["ordered_groups"][1]["val"]
        else:
            bad["initial"]={}
        reject(lambda:verify_plan(bad,ref))
    bad=dict(newer)
    bad["oof","f0_42_center",10]=newer["val","f0_42_center",10]
    reject(lambda:assemble(p,ref,bad,older))
    bad=deepcopy(newer)
    bad["oof","f0_42_center",10]["event_counts"][ids[0]][0][2]+=1
    reject(lambda:assemble(p,ref,bad,older))
    from report_group_state import render
    decision,md,csv=render(p,ids,panels)
    json.dumps(decision,allow_nan=False)
    assert decision["records"]==540 and decision["historical_records"]==180
    assert len(csv.splitlines())==1+4*6*3*40 and "48.7500" in md
    print("V29 synthetic integration passed: 900 paired records, rotated selection folds, 5 bad inputs rejected.")


if __name__=="__main__":
    main()
