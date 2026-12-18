"""V30, rerun identically initialized controls under the V8 validation protocol."""
import argparse
import json
from arrival_overnight import source
from overnight import HERE,output,read,sha,load_plan,immutable
from state_overnight import restrict_worker,bundle_for
from universal_v30 import Universal,ARMS,V8


def build(lanes):
    assert __debug__ and 1<=lanes<=8
    base,data=source(8,"val.json")
    assert base["id"]=="364a5abc868afca6"
    p={k:base[k] for k in ("original","days","seeds","schedule","epochs","lr","validate_every")}
    rows=[]
    for seed in p["seeds"]:
        ref,=[r for r in base["rows"] if r["kind"]=="message" and r["seed"]==seed]
        assert ref==dict(seed=seed,run_id=f"{seed}_message",base="bce_dice",
                         aug="d4",physics="arrival",kind="message")
        for k in ARMS:
            rows.append(dict(ref,kind=k,run_id=f"{seed}_{k}"))
    assert len(rows)==15
    data["worker_v30.py"]=restrict_worker(data.pop("worker_v8.py"),30,ARMS)
    data["universal_v30.py"]=(HERE/"universal_v30.py").read_bytes().decode("utf8")
    for k,code in data.items():
        if k.endswith(".py"):
            compile(code,k,"exec")
        if k.startswith(("universal_","evidence_","graph_v","loss_v")):
            assert code==(HERE/k).read_bytes().decode("utf8")
    def size(m):
        assert all(p.requires_grad for p in m.parameters())
        return sum(p.numel() for p in m.parameters())
    n,={size(Universal(kind)) for kind in ARMS}
    assert n==size(V8("message"))+2520
    p.update(version=30,reference=base["id"],arms=ARMS,lanes=lanes,rows=rows,
             params=n,trainable=n,files={k:sha(code) for k,code in data.items()},
             train="Fifteen full fits from scratch. Original V8 Message 40-epoch recipe, arrival, D4, six histories, same original train and development events. Shared zero-start residual and matched parameter counts. No external weights.",
             hypothesis="Does coupling predicted active-fire sources to receiver-specific relevance on near and far rings improve growth forecasts beyond the same local pathway?",
             target="Primary paired difference: coupled minus node on macro positive-target FFPM across five days. Compare uniform, source, content, V8 Message and V11 Local. Report complete event, duration, lead, seed, false-alarm, composite, AF and BA sensitivity. Development only.")
    p["id"]=p["plan_id"]=sha(json.dumps(p,sort_keys=True))[:16]
    return p,bundle_for(p,data)


def prepare(lanes,write):
    from check_v30 import check
    from report_v30 import validate_plans
    check()
    p,bundle=build(lanes)
    validate_plans({8:read(output(8)/"plan.json"),11:read(output(11)/"plan.json"),30:p})
    if write:
        for v in (27,28,29):
            assert (output(v)/"analysis_zh.md").read_text(encoding="utf8").strip()
            assert read(output(v)/"decision.json")["id"]==load_plan(v)["id"]
        assert not (output(30)/"submitted.json").exists()
        immutable(output(30)/"plan.json",p)
        immutable(output(30)/"val.json",bundle)
    print("V30",p["id"],len(p["rows"]),"fits,",p["params"],"parameters,",p["lanes"],
          "lanes.","Sealed locally." if write else "In-memory only.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["check","prepare"])
    cli.add_argument("--lanes",type=int,default=5)
    args=cli.parse_args()
    prepare(args.lanes,args.action=="prepare")
