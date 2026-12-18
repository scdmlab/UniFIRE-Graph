"""V32 training protocol: retain the V8 state input, vary its backward routes."""
import argparse
import json
from arrival_overnight import source
from state_overnight import bundle_for,restrict_worker
from overnight import read,load_plan,immutable,output,HERE,sha


def build(lanes):
    assert __debug__ and 1<=lanes<=8
    ref,data=source(8,"val.json")
    assert ref["id"]=="364a5abc868afca6"
    arms=["stop_af","stop_ba","stop_both"]
    p={k:ref[k] for k in ("original","days","seeds","schedule","epochs","lr","validate_every")}
    rows=[]
    for s in p["seeds"]:
        row,=[r for r in ref["rows"] if r["run_id"]==f"{s}_message"]
        assert row==dict(run_id=f"{s}_message",seed=s,kind="message",
                         base="bce_dice",physics="arrival",aug="d4")
        for k in arms:
            rows.append(dict(row,kind=k,run_id=f"{s}_{k}"))
    assert len(rows)==9
    data["worker_v32.py"]=restrict_worker(data.pop("worker_v8.py"),32,arms)
    data["universal_v32.py"]=(HERE/"universal_v32.py").read_bytes().decode("utf8")
    for k,v in data.items():
        if k.endswith(".py"):
            compile(v,k,"exec")
    p.update(version=32,reference=ref["id"],arms=arms,lanes=lanes,rows=rows,
             train="Train V8 Message from scratch, changing only the backward routes from state into the current AF and BA logits. Keep center and 9x9 probabilities in every forward. Reuse the archived linked condition.",
             hypothesis="Can reading current fire probabilities without backpropagating through the AF state input protect AF while maintaining growth skill?",
             target="Primary: stop_af minus V8 Message AF on the original development split. Report BA, FFPM, positive growth, empty alarms, composite, AF and BA stop effects, interaction, V11, seed, history, per-event and pooled checks. Never tune on held folds.",
             files={k:sha(v) for k,v in data.items()})
    p["id"]=p["plan_id"]=sha(json.dumps(p,sort_keys=True))[:16]
    return p,bundle_for(p,data)


def prepare(lanes,write):
    from check_v32 import check
    from report_v32 import validate_plans
    p,bundle=build(lanes)
    validate_plans({8:read(output(8)/"plan.json"),11:read(output(11)/"plan.json"),32:p})
    check()
    if write:
        for v in (27,31):
            assert (output(v)/"analysis_zh.md").read_text(encoding="utf8").strip()
            assert read(output(v)/"decision.json")["id"]==load_plan(v)["id"]
        assert not (output(32)/"submitted.json").exists()
        immutable(output(32)/"plan.json",p)
        immutable(output(32)/"val.json",bundle)
    print("V32",p["id"],"9 fits",lanes,"lanes.","Sealed locally." if write else "In memory only.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("prepare","check"))
    cli.add_argument("--lanes",type=int,default=3)
    args=cli.parse_args()
    prepare(args.lanes,args.action=="prepare")
