"""Ablate the complete arrival term in the two original graph comparisons."""
import argparse
from copy import deepcopy
import json
from overnight import HERE,NS,read,output,sha,immutable


def source(v,name):
    p=read(output(v)/"plan.json")
    data=read(output(v)/name)["items"][0]["data"]
    assert json.loads(data.pop("plan.json"))==p
    assert {k:sha(x) for k,x in data.items()}==p["files"]
    for k,x in data.items():
        if k.startswith(("universal_","loss_v","graph_v","evidence_v")):
            assert (HERE/k).read_bytes().decode("utf8")==x
    return p,data


def make_plan(lanes):
    assert 1<=lanes<=8 and __debug__
    six,a=source(6,"a100.json")
    eight,b=source(8,"val.json")
    review,r=source("6_review","a100.json")
    assert (six["id"],eight["id"])==("e808e98cf344cbd2","364a5abc868afca6")
    assert review["id"]=="54a173fa5fa91499" and review["reference"]==six["id"]
    keys=("original","days","seeds","schedule","epochs","lr","validate_every")
    assert all(six[k]==eight[k]==review[k] for k in keys)
    assert all(a[k]==b[k] for k in set(a)&set(b))
    assert all(r[k]==a[k] for k in a if k!="worker_v6.py")
    # Cross-check the pinned training functions byte for byte. Only the
    # class selected by the dispatcher and the 'physics' field will change.
    def train(source):
        return source.split("def train(",1)[1].split("def worker(",1)[0]
    worker=b.pop("worker_v8.py")
    assert train(a["worker_v6.py"])==train(worker)
    # The earlier review already trained the exact V6 Space ablation.
    # Resolve its model, loss and validation wrappers before diffing the loop.
    rw=r["worker_review.py"]
    assert 'if kind=="noarrival":\n        return Universal("space")' in rw
    assert 'SINGLE = dict(af=slice(0,1), ba=slice(1,2), front=slice(2,7))' in rw
    assert 'if part is None:\n        return objective(logits,y,v,future,valid,None,row["base"],row["physics"],epoch)' in rw
    assert 'if ix is None:\n        return r["score"]' in rw
    loop=train(rw).replace('make_model(row["kind"],c)','Universal(row["kind"])')
    loop=loop.replace('train_loss(row,logits,y,v,y_future,v_future,epoch)',
                      'objective(logits, y, v, y_future, v_future, None, row["base"], row["physics"], epoch)')
    assert loop.replace('selection(row,v)','v["score"]')==train(worker)
    assert worker.count("study-v8")==worker.count("universal_v8")==1
    worker=worker.replace("study-v8","study-v24").replace("universal_v8","universal_v24")
    assert worker.count('assert phase in ("val","test")')==1
    worker=worker.replace('assert phase in ("val","test")',
                          '''assert phase=="val" and "A100" in torch.cuda.get_device_name()
    assert all(r["physics"]=="none" for r in plan["rows"])''')
    assert train(a["worker_v6.py"])==train(worker)
    b["worker_v24.py"]=worker
    b["universal_v24.py"]=(HERE/"universal_v24.py").read_bytes().decode("utf8")
    for name,code in b.items():
        if name.endswith(".py"):
            compile(code,name,"exec")
    arms=["self","point","message"]
    rows=[]
    for seed in eight["seeds"]:
        for kind in arms:
            rid=f"{seed}_{kind}"
            p=six if kind=="self" else eight
            ref,=[r for r in p["rows"] if r["run_id"]==rid]
            assert ref==dict(kind=kind,seed=seed,run_id=rid,base="bce_dice",physics="arrival",aug="d4")
            rows.append(dict(ref,physics="none"))
    plan={k:eight[k] for k in keys}
    plan.update(version=24,arms=arms,rows=rows,lanes=lanes,files={k:sha(x) for k,x in b.items()},
                references={"6":six["id"],"8":eight["id"],"6_review":review["id"]},
                train="From scratch, 40 epochs. Keep original code, training and development fires, temporal suffixes, three seeds, initialization, schedule, BCE-Dice, augmentation, threshold and checkpoint rule. Train only Self, Point and Message without arrival. Reuse the exact historical V6 review noarrival (Space) runs and all matched original arrival-on validation records.",
                hypothesis="How much does the full arrival objective affect the V6 spatial and V8 early message models? Does the incremental graph contrast depend on that objective?",
                target="Original seven development fires only. Primary contrasts are arrival-on minus off for V6 Space and V8 Message. Also report V6 Self and V8 Point, all within-family graph effects with and without arrival and their interactions. Check per-task, positive growth, empty FP, length, seed and event stability. The ablation bundles cumulative future BA supervision and consistency penalties. It is not a test of physical laws in isolation.")
    plan["id"]=plan["plan_id"]=sha(json.dumps(plan,sort_keys=True))[:16]
    bundle=read(output(20)/"val.json")
    cm,*jobs=bundle["items"]
    assert cm["immutable"] and jobs
    name=f"tang-wfv24-{plan['id'][:10]}-val"
    labels={"scdmlab/member":"tang","night":"wf-20261215","study":plan["id"],
            "phase":"val","app.kubernetes.io/part-of":"tang-wildfire-v24"}
    cm["metadata"]=dict(namespace=NS,name=name,labels=labels)
    cm["data"]={**b,"plan.json":json.dumps(plan)}
    bundle["items"]=[cm]
    for i in range(lanes):
        job=deepcopy(jobs[i%len(jobs)])
        meta=dict(labels,lane=str(i),pool="a100")
        job["metadata"]=dict(namespace=NS,name=f"{name}-{i}",labels=meta)
        t=job["spec"]["template"]
        t["metadata"]["labels"]=meta
        pod=t["spec"]
        assert pod["volumes"][0]["persistentVolumeClaim"]["claimName"]=="tang-unified-wildfire-v1"
        pod["volumes"][1]["configMap"]["name"]=name
        c,=pod["containers"]
        c["command"]=["python","-u","-B","/study/worker_v24.py"]
        for e in c["env"]:
            if e["name"]=="LANE":
                e["value"]=str(i)
        env={e["name"]:e.get("value") for e in c["env"]}
        assert env["LANE"]==str(i) and env["PHASE"]=="val"
        for r in ("requests","limits"):
            assert {k:n for k,n in c["resources"][r].items() if k.startswith("nvidia.com/")}=={"nvidia.com/a100":"1"}
        bundle["items"].append(job)
    return plan,bundle


def simulate(p):
    import torch
    from universal_v6 import Universal as V6
    from universal_v8 import Universal as V8
    from universal_v24 import Universal
    from loss_v2 import _arrival,objective
    torch.set_num_threads(2)
    for row in p["rows"]:
        k=row["kind"]
        torch.manual_seed(row["seed"])
        base=(V6 if k in ("self","space") else V8)(k)
        torch.manual_seed(row["seed"])
        model=Universal(k)
        assert type(model)==type(base)
        assert list(base.state_dict())==list(model.state_dict())
        assert all(torch.equal(a,b) for a,b in zip(base.parameters(),model.parameters()))
        if row["seed"]!=42:
            continue
        for d in p["days"]:
            image=torch.rand(2,d,8,32,40)
            terrain=torch.rand(2,3,32,40)
            with torch.no_grad():
                y=base(image,terrain)
            z=model(image,terrain)
            assert torch.equal(y,z) and z.shape==(2,7,32,40)
            target=(torch.rand_like(z)<.1).float()
            valid=torch.ones_like(z)
            def loss(mode,ep,future):
                return objective(z,target,valid,future,valid[:,2:],None,"bce_dice",mode,ep)
            f=target[:,2:]
            off=loss("none",2,f)
            assert torch.equal(off,loss("arrival",2,f))
            assert torch.equal(off,loss("none",40,1-f))
            on=loss("arrival",3,f)
            assert on>off
            # Isolate the penalty before differentiating. Subtracting two
            # separately backpropagated supervised losses has rounding noise.
            component=_arrival(z.float().sigmoid(),target,valid,f,valid[:,2:])*.25
            torch.testing.assert_close(on,off+component,rtol=0,atol=0)
            grad=torch.autograd.grad(component,z,retain_graph=True)[0]
            total=torch.autograd.grad(on-off,z,retain_graph=True)[0]
            torch.testing.assert_close(total,grad,atol=1e-9,rtol=1e-5)
            assert torch.isfinite(grad).all() and grad[:,0].abs().max()==0
            assert grad[:,1].abs().max()>0 and grad[:,2:].abs().max()>0
            model.zero_grad(set_to_none=True)
            off.backward()
            assert all(a.grad is not None and torch.isfinite(a.grad).all() for a in model.parameters())
    from report_v24 import original,validate_plans
    plans,records=original()
    validate_plans({**plans,24:p})
    assert len(records)==90
    print("V24 matched original code, 9 new initializations, six lengths, objectives, gradients and 90 historical records.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["check","prepare"])
    cli.add_argument("--lanes",type=int,default=4)
    args=cli.parse_args()
    p,bundle=make_plan(args.lanes)
    simulate(p)
    if args.action=="prepare":
        assert (output(23)/"analysis_zh.md").is_file() and (output(23)/"decision.json").is_file()
        immutable(output(24)/"plan.json",p)
        immutable(output(24)/"val.json",bundle)
        print("Sealed V24",p["id"])
