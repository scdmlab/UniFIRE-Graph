"""Build the prespecified static-overlap grouped V25/V26 validation studies.

Both derive their architecture from the event-fold controls. No checkpoints
are inherited from those controls. Use fold_study_overnight.py for collection.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from group_folds_overnight import local_inputs,design,split
from fold_study_overnight import hashes,verify_record
from overnight import HERE,NS,output,read,load_plan,immutable,sha
from report_v12 import DAYS, SEEDS
from fold_report_overnight import check_model_set,verify_sources


PINS={21:"33fbbfbead008989",22:"ddf4933bb6cc1f64"}


def source(v):
    p=load_plan(v)
    assert p["id"]==PINS[v]
    bundle=read(output(v)/"val.json")
    cm=bundle["items"][0]
    assert cm["immutable"]
    data=cm["data"]
    assert json.loads(data.pop("plan.json"))==p
    assert {k:sha(t) for k,t in data.items()}==p["files"]
    return p,bundle,data


def replace(text,a,b):
    assert text.count(a)==1,a
    return text.replace(a,b)


def worker_code(text):
    # Preserve the original fit, lock, evaluation and checkpoint contracts.
    head,tail=text.split("def partition(",1)
    code=head+"def fingerprint("+tail.split("def fingerprint(",1)[1]
    code=replace(code,"from folds_overnight import make_folds, validate_folds",
                 "from group_folds_overnight import design, split as group_split")
    code=replace(code,"    assert make_folds(pool)==folds\n    validate_folds(pool,dev,folds)",
                 "    assert design(pool,dev,plan['edges'])==(plan['components'],folds)\n    del dev")
    code=replace(code,"            fit,out=partition(pool,folds,idx)",
                 """            groups=group_split(pool,folds,idx)
            fit,dev,out=groups['fit'],groups['val'],groups['oof']""")
    code=replace(code,"""            if dev_cache is None:
                dev_cache=data(dev)
            if previous!=idx:
                fit_cache=out_cache=None
                fit_cache=data(fit)""",
                 """            if previous!=idx:
                fit_cache=dev_cache=out_cache=None
                fit_cache=data(fit)
                dev_cache=data(dev)
                assert len(fit_cache) in (251,252) and len(dev_cache) in (83,84)""")
    code=replace(code,"Selection uses only the existing seven development fires.",
                 "The next component fold selects this checkpoint. No outer labels are used.")
    assert "partition(" not in code and "data(dev)" in code
    return code


def initial_weights(prior,parts,simulate):
    expected={r["run_id"]:r for r in prior["rows"] if r["kind"]=="message"}
    if not simulate:
        assert read(output(25)/"decision.json")["id"]==prior["id"]
        assert (output(25)/"analysis_zh.md").read_text(encoding="utf8").strip()
    starts={}
    records={}
    truth,stamps={},{}
    for rid,row in expected.items():
        if simulate:
            digest,epoch=sha("mock:"+rid),2
            records["val",rid,10]=dict(checkpoint_sha256=digest,epoch=epoch)
        else:
            scores=[]
            for d in DAYS:
                r=read(output(25)/"val"/f"{rid}_{d:02d}.json")
                key=verify_record(r,prior,expected,parts,stamps,truth)
                assert key==("val",rid,d)
                records[key]=r
                scores.append(r["score"])
            digest,epoch,metric=stamps[rid]
            assert abs(.75*sum(scores)/6+.25*scores[0]-metric)<1.e-7
        starts[rid]=dict(run_id=rid,sha256=digest,epoch=epoch,
                         path=f"/workspace/study-v25/{prior['id']}/runs/{rid}/best.pt")
    assert len(starts)==len({s["sha256"] for s in starts.values()})==15
    return starts,records


def build(v,lanes,simulate):
    assert __debug__ and v in (25,26) and 1<=lanes<=8
    model=v-4
    old,bundle,data=source(model)
    pool,dev,edges=local_inputs()
    components,folds=design(pool,dev,edges)
    parts=[split(pool,folds,i) for i in range(5)]
    spec={k:old[k] for k in ("original","days","seeds","schedule","epochs","lr","validate_every",
                              "rows","arms","implementation")}
    spec.update(version=v,lanes=lanes,edges=edges,components=components,folds=folds,
                ordered_groups=[hashes(x) for x in parts],template=old["id"],
                train="Fit on 24 of the 40 original training fires, select on 8 (next fold), and evaluate the other 8. Keep components linked by 26 candidate spatial intersections together, including 22 matches of static rasters and 4 cross-year approximations. The seven original development IDs are used for split-integrity checks and linkage only. No data or weights from the original seven enter training or evaluation.",
                hypothesis="Assess the prespecified incremental graph effect under component-disjoint fitting, selection and held-fold assessment. No model choices or weights taken from event-fold results.",
                target=("Message minus Point" if v==25 else "Joint minus node")+
                       " on forty held-fold fires, with individual task, duration, seed, fold and component sensitivity. Internal validation only.")
    trainer=replace(data["fold_train.py"],"== 84","== 63")
    if v==26:
        prior=build(25,lanes,True)[0] if simulate else load_plan(25)
        assert prior["template"]==PINS[21] and prior["ordered_groups"]==spec["ordered_groups"]
        assert prior["components"]==components and prior["folds"]==folds
        initial,records=initial_weights(prior,parts,simulate)
        spec.update(initial=initial,reference=prior["id"],params=old["params"],
                    trainable=old["trainable"],frozen_channels=old["frozen_channels"])
        trainer=replace(trainer,"/workspace/study-v21/","/workspace/study-v25/")
        assert "study-v21" not in trainer and 'assert digest(source) == start["sha256"]' in trainer
        verify_sources(spec,prior,records)
    else:
        assert "initial" not in spec and 'model = Universal(row["kind"]).cuda()' in trainer
    check_model_set(spec)
    data["fold_train.py"]=trainer
    data["group_folds_overnight.py"]=(HERE/"group_folds_overnight.py").read_bytes().decode("utf8")
    data[f"worker_v{v}.py"]=worker_code(data.pop(f"worker_v{model}.py"))
    for k,t in data.items():
        if k.endswith(".py"):
            compile(t,k,"exec")
        if k.startswith(("universal_","evidence_","graph_v","loss_v","folds_")):
            assert (HERE/k).read_bytes().decode()==t
    spec["files"]={k:sha(t) for k,t in data.items()}
    spec["id"]=spec["plan_id"]=sha(json.dumps(spec,sort_keys=True))[:16]
    cm,*jobs=bundle["items"]
    name=f"tang-wfv{v}-{spec['id'][:10]}-val"
    labels={"scdmlab/member":"tang","night":"wf-20261215","study":spec["id"],
            "phase":"val","app.kubernetes.io/part-of":f"tang-wildfire-v{v}"}
    cm["metadata"]=dict(namespace=NS,name=name,labels=labels)
    cm["data"]={**data,"plan.json":json.dumps(spec)}
    bundle["items"]=[cm]
    for i in range(lanes):
        j=deepcopy(jobs[i%len(jobs)])
        meta=dict(labels,lane=str(i),pool="a100")
        j["metadata"]=dict(namespace=NS,name=f"{name}-{i}",labels=meta)
        j["spec"]["activeDeadlineSeconds"]=5400
        t=j["spec"]["template"]
        t["metadata"]["labels"]=meta
        pod=t["spec"]
        assert pod["volumes"][0]["persistentVolumeClaim"]["claimName"]=="tang-unified-wildfire-v1"
        pod["volumes"][1]["configMap"]["name"]=name
        c,=pod["containers"]
        assert c["command"]==["python","-u","-B",f"/study/worker_v{model}.py"]
        c["command"][-1]=f"/study/worker_v{v}.py"
        for e in c["env"]:
            if e["name"]=="LANE":
                e["value"]=str(i)
        env={e["name"]:e.get("value") for e in c["env"]}
        assert env["LANE"]==str(i) and env["PHASE"]=="val"
        for key in ("limits","requests"):
            assert {k:n for k,n in c["resources"][key].items() if k.startswith("nvidia.com/")}=={"nvidia.com/a100":"1"}
        bundle["items"].append(j)
    return spec,bundle


def prepare(v,lanes,write):
    if write:
        assert (output(v-1)/"analysis_zh.md").read_text(encoding="utf8").strip()
        assert read(output(v-1)/"decision.json")["id"]==load_plan(v-1)["id"]
    spec,bundle=build(v,lanes,not write)
    if v==25:
        from fold_study_overnight import prepare as check_v8
        check_v8(lanes,False)
    else:
        from fold_v22_overnight import verify_models
        verify_models(spec)
    if write:
        immutable(output(v)/"plan.json",spec)
        immutable(output(v)/"val.json",bundle)
    print("V",v,spec["id"] if write else "in-memory only",len(spec["rows"]),"fits",lanes,"lanes.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("check","prepare"))
    cli.add_argument("version",type=int,choices=(25,26))
    cli.add_argument("--lanes",type=int,default=6)
    args=cli.parse_args()
    prepare(args.version,args.lanes,args.action=="prepare")
