"""Controlled daily edge weight comparison on the original V8 development split."""
import argparse
import json
from arrival_overnight import source
from state_overnight import bundle_for,restrict_worker
from overnight import read,load_plan,immutable,output,HERE,sha


def build(lanes):
    assert __debug__ and 1<=lanes<=8
    ref,data=source(8,"val.json")
    assert ref["id"]=="364a5abc868afca6"
    arms=["uniform","thermal","terrain"]
    p={k:ref[k] for k in ("original","days","seeds","schedule","epochs","lr","validate_every")}
    rows=[]
    for s in p["seeds"]:
        row,=[r for r in ref["rows"] if r["run_id"]==f"{s}_message"]
        assert row==dict(run_id=f"{s}_message",seed=s,kind="message",
                         base="bce_dice",physics="arrival",aug="d4")
        for k in arms:
            rows.append(dict(row,kind=k,run_id=f"{s}_{k}"))
    assert len(rows)==9
    data["worker_v33.py"]=restrict_worker(data.pop("worker_v8.py"),33,arms)
    data["universal_v33.py"]=(HERE/"universal_v33.py").read_bytes().decode("utf8")
    for k,v in data.items():
        if k.endswith(".py"):
            compile(v,k,"exec")
    p.update(version=33,reference=ref["id"],arms=arms,lanes=lanes,rows=rows,
             train="V8 training from scratch with only the daily patch edge logits changed. Uniform valid neighbors, temperature proxy only, terrain and land only. Reuse the original V8 Message and Point fits.",
             hypothesis="Do adaptive edge weights improve on a valid-window mean of the exact same patch messages?",
             target="Primary: V8 Message minus uniform on the original development composite. Include thermal and terrain main effects, interaction, Point, V11, seeds, lengths, event and pooled sensitivity, nonempty growth and false alarms. No tuning on held folds.",
             files={k:sha(v) for k,v in data.items()})
    p["id"]=p["plan_id"]=sha(json.dumps(p,sort_keys=True))[:16]
    return p,bundle_for(p,data)


def prepare(lanes,write):
    from check_v33 import check
    from report_v33 import validate_plans
    p,bundle=build(lanes)
    validate_plans({8:read(output(8)/"plan.json"),11:read(output(11)/"plan.json"),33:p})
    check()
    if write:
        for v in (30,31,32):
            assert (output(v)/"analysis_zh.md").read_text(encoding="utf8").strip()
            assert read(output(v)/"decision.json")["id"]==load_plan(v)["id"]
        assert not (output(33)/"submitted.json").exists()
        immutable(output(33)/"plan.json",p)
        immutable(output(33)/"val.json",bundle)
    print("V33",p["id"],"9 fits",lanes,"lanes.","Sealed locally." if write else "In memory only.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("prepare","check"))
    cli.add_argument("--lanes",type=int,default=3)
    args=cli.parse_args()
    prepare(args.lanes,args.action=="prepare")
