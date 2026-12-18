"""Locked development checkpoints. Count outcomes inside and outside train footprints.

Evaluate the original input without masking. Coordinates are applied after the
forward pass. No optimization, threshold selection or test set is involved.
"""
import hashlib
import json
import time
import numpy as np
import torch
from fixed_state_cpu import read, HERE, DEST, WEIGHTS, count, DATA, get
from report_v24 import identity,folder,SEEDS,DAYS,FIRES
from universal_v6 import Universal as V6
from universal_v8 import Universal as V8
from support_v11 import Universal as Local


MODELS={"plain":(6,V6),"self":(6,V6),"space":(6,V6),"message":(8,V8),"local":(11,Local)}
PINS={6:"e808e98cf344cbd2",8:"364a5abc868afca6",9:"6dcc8fc803f87543",11:"11fe8fea1271cb4b"}
SAVE=DEST/"overlap_cpu_counts.json"


def source(kind,seed):
    v,cls=MODELS[kind]
    p=read(folder(v)/"plan.json")
    assert identity(p)==p["id"]==p["plan_id"]==PINS[v]
    for name,value in p["files"].items():
        if name.startswith(("universal_","graph_","support_","evidence_","loss_v")):
            assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==value
    k="focus" if v==11 else kind
    path=WEIGHTS/f"{seed}_{k}.pt"
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if v==11:
        assert p["initial"][str(seed)]==dict(run_id=f"{seed}_focus",sha256=digest)
        assert p["reference"]==PINS[9]
    state=torch.load(path,map_location="cpu",weights_only=True)
    assert state["protocol"]==PINS[9 if v==11 else v] and state["run_id"]==f"{seed}_{k}"
    model=cls(kind).cpu().eval()
    model.load_state_dict(state["model"],strict=True)
    ref={}
    for d in DAYS:
        r=read(folder(v)/"val"/f"{seed}_{kind}_{d:02d}.json")
        assert r["id"]==p["id"] and r["split"]=="val" and r["seed"]==seed and r["kind"]==kind
        assert r["checkpoint_sha256"]==digest and r["days"]==d and r["epoch"]==state["epoch"]
        if v==11:
            r0=read(folder(9)/"val"/f"{seed}_focus_{d:02d}.json")
            assert r0["id"]==PINS[9] and r0["checkpoint_sha256"]==digest
            assert r0["event_counts"]==state["val"][d]["event_counts"]
        else:
            assert r["event_counts"]==state["val"][d]["event_counts"]
        ref[d]=r["event_counts"]
        assert sorted(ref[d])==FIRES
    return model,ref,digest


def partition(z,y,exact,footprint):
    # masks index a single event/batch and broadcast to seven channels
    assert exact.shape==footprint.shape==y[:,:1].shape and (footprint|~exact).all()
    yh=z>=0
    cases=torch.stack((yh&y,yh&~y,~yh&y),-1)
    def inside(mask):
        return (cases&mask.unsqueeze(-1)).sum((0,2,3))
    whole=count(z,y)
    result=torch.stack((inside(exact),inside(footprint&~exact),inside(~footprint)))
    assert torch.equal(whole,result.sum(0))
    return result


@torch.inference_mode()
def run():
    from val_overlap_masks import build
    assert __debug__
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    val=read(DATA/"manifest.json")["val"]
    assert sorted(val)==FIRES and sum(map(len,val.values()))==73
    masks=build()
    assert sorted(masks)==FIRES
    base={(r["event"],r["seed"],r["days"]):r["counts"]["both"]
          for r in read(DEST/"fixed_state_cpu.json")}
    assert len(base)==126
    engines={(k,s):source(k,s) for k in MODELS for s in SEEDS}
    tic=time.monotonic()
    records=[]
    support={}
    for event in FIRES:
        anchors,image,terrain,label=map(torch.from_numpy,get(event,"anchors","image","static","label"))
        assert anchors.tolist()==val[event]
        a=anchors.long()
        for mask in masks[event].values():
            assert mask.dtype==np.bool_ and mask.shape==(len(a),256,256)
        ex,fp=[torch.from_numpy(masks[event][k]).unsqueeze(1) for k in ("exact","footprint")]
        assert (ex<=fp).all()
        areas=[int(m.sum()) for m in (ex,fp&~ex,~fp)]
        assert sum(areas)==len(a)*256**2
        for d in DAYS:
            total={key:torch.zeros((3,7,3),dtype=torch.int64) for key in engines}
            for j in range(0,len(a),4):
                batch=a[j:j+4]
                x=image[batch[:,None]+torch.arange(1-d,1)].float().contiguous()
                t=terrain.unsqueeze(0).expand(len(batch),-1,-1,-1).contiguous()
                y0=label[batch[:,None]+torch.arange(6)].bool()
                assert y0[:,:,2].all()
                y=torch.cat((y0[:,0,:2],y0[:,1:,1]&~y0[:,:-1,1]),1)
                for key,(model,_,_) in engines.items():
                    output=model(x,t)
                    total[key]+=partition(output,y,ex[j:j+4],fp[j:j+4])
            for (k,s),value in total.items():
                _,ref,digest=engines[k,s]
                positive=value[...,0]+value[...,2]
                assert support.setdefault(event,positive.tolist())==positive.tolist()
                r=torch.tensor(ref[d][event])
                assert torch.equal(positive.sum(0),r[:,0]+r[:,2])
                if k=="message":
                    assert value.sum(0).tolist()==base[event,s,d]
                records.append(dict(event=event,kind=k,days=d,seed=s,checkpoint_sha256=digest,
                                    areas=areas,counts=value.tolist(),nrp=r.tolist()))
        print("CPU",event,"areas",areas,len(records),"/630",round(time.monotonic()-tic,1),"s",flush=True)
    assert len(records)==len({(r["event"],r["days"],r["kind"],r["seed"]) for r in records})==630
    if SAVE.exists():
        assert records==read(SAVE)
    else:
        tmp=SAVE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(records,allow_nan=False),encoding="utf8")
        tmp.replace(SAVE)


if __name__=="__main__":
    run()
