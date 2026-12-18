"""Local FP32 diagnostic of V8 checkpoints. No optimizer or test-set path."""
import hashlib
import json
from pathlib import Path
import time
import torch

from audit_overlap_overnight import get,DATA,OUT
from report_v24 import FIRES,SEEDS,DAYS
from universal_v27 import V8,Universal,MODES,select_state
from universal_v28 import aggregate


HERE=Path(__file__).resolve().parent
DEST=OUT/"wildfire_night_20261215"
V8_DIR=OUT/"unified_wildfire_v8"
WEIGHTS=OUT/"unified_wildfire_v6_review"/"weights"


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def load(seed):
    plan=read(V8_DIR/"plan.json")
    assert plan["id"]=="364a5abc868afca6"
    for name in ("universal_v8.py","universal_v6.py","evidence_v6.py","graph_v2.py"):
        assert plan["files"][name]==hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    path=WEIGHTS/f"{seed}_message.pt"
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    records={d:read(V8_DIR/"val"/f"{seed}_message_{d:02d}.json") for d in DAYS}
    assert all(r["checkpoint_sha256"]==digest and r["id"]==plan["id"] and r["split"]=="val"
               and r["seed"]==seed and r["days"]==d and "A100" in r["gpu"] for d,r in records.items())
    ckpt=torch.load(path,map_location="cpu",weights_only=True)
    assert ckpt["protocol"]==plan["id"] and ckpt["run_id"]==f"{seed}_message"
    for d,r in records.items():
        assert ckpt["epoch"]==r["epoch"] and ckpt["val"][d]["event_counts"]==r["event_counts"]
    model=V8("message").cpu().eval()
    model.load_state_dict(ckpt["model"],strict=True)
    return model,records,digest


def predict(model,x,t,check=False):
    saved={}
    def hook(name):
        def store(m,args,result):
            assert name not in saved
            saved[name]=args[0] if name=="state" else result
        return store
    handles=[getattr(model,key).register_forward_hook(hook(key))
             for key in ("state","route","front_features")]
    try:
        original=model(x,t)
    finally:
        for h in handles:
            h.remove()
    y={"both":original}
    src=saved["state"][:,:2]
    # The original AF/BA concatenation is contiguous before the sigmoid.
    # A strided slice of the seven outputs selects a different CPU kernel.
    assert torch.equal(src,original[:,:2].contiguous().sigmoid())
    for kind in MODES:
        p=select_state(saved["state"],kind)
        g=model.front(saved["front_features"]+model.state(p)+saved["route"])
        if kind=="both":
            assert torch.equal(original[:,2:],g)
        else:
            y[kind]=torch.cat((original[:,:2],g),1)
        if check:
            alternate=Universal(kind).cpu().eval()
            alternate.load_state_dict(model.state_dict(),strict=True)
            assert torch.equal(alternate(x,t),y[kind])
    return y,src


def path_changes(p):
    cap=1-p[:,1:2]
    end=aggregate(p,cap,"terminal")
    route=aggregate(p,cap,"path")
    assert torch.equal(end[:,:2],route[:,:2])
    assert (end>=route).all() and torch.isfinite(end-route).all()
    return end-route


def measure(diff,mask):
    # Rows alternate AF, BA at each of radii 1,4,15. Totals use fp64.
    return torch.stack([mask.sum(dtype=torch.float64).expand(6),
                        ((diff>0)&mask).sum((0,2,3)),((diff>=.05)&mask).sum((0,2,3)),
                        (diff*mask).sum((0,2,3),dtype=torch.float64)],1)


def count(z,y):
    assert torch.isfinite(z).all()
    b=z>=0
    return torch.stack([(b&y).sum((0,2,3)),(b&~y).sum((0,2,3)),(~b&y).sum((0,2,3))],1)


@torch.inference_mode()
def main():
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    group=read(DATA/"manifest.json")["val"]
    assert sorted(group)==FIRES and sum(map(len,group.values()))==73 and __debug__
    models={seed:load(seed) for seed in SEEDS}
    start=time.monotonic()
    values=[]
    for e in FIRES:
        a,x,t,y=map(torch.from_numpy,get(e,"anchors","image","static","label"))
        assert a.tolist()==group[e] and t.dtype==torch.float32
        a=a.long()
        for seed,(model,records,digest) in models.items():
            for d in DAYS:
                truth=records[d]["event_counts"][e]
                accum={k:torch.zeros(7,3,dtype=torch.int64) for k in MODES}
                locations=torch.zeros((5,6,4),dtype=torch.float64)
                for j,batch in enumerate(torch.split(a,4)):
                    image=x[batch[:,None]+torch.arange(1-d,1)].float().contiguous()
                    terrain=t.unsqueeze(0).expand(len(batch),-1,-1,-1).contiguous()
                    outputs,src=predict(model,image,terrain,check=e==FIRES[0] and j==0 and seed==42)
                    diff=path_changes(src)
                    # Only after inference obtain current and future labels.
                    labels=y[batch[:,None]+torch.arange(6)].bool()
                    assert labels[:,:,2].all()
                    growth=labels[:,1:,1]&~labels[:,:-1,1]
                    target=torch.cat([labels[:,0,:2],growth],1)
                    for k,z in outputs.items():
                        accum[k]+=count(z,target)
                    for i,mask in enumerate([torch.ones_like(growth[:,:1]),*growth[:,1:].split(1,1)]):
                        locations[i]+=measure(diff,mask)
                ref=torch.tensor(truth)
                for z in accum.values():
                    assert torch.equal(z[:,0]+z[:,2],ref[:,0]+ref[:,2])
                    assert torch.equal(z[:2],accum["both"][:2])
                assert locations[0,0,0]==len(a)*256*256
                assert torch.equal(locations[1:,0,0],ref[3:,0]+ref[3:,2])
                values.append(dict(event=e,seed=seed,days=d,checkpoint_sha256=digest,
                                   counts={**{k:z.tolist() for k,z in accum.items()},"nrp":truth},
                                   terminal_minus_path=locations.tolist()))
        print("Completed",e,len(values),"/126 CPU records",round(time.monotonic()-start,1),"s",flush=True)
    assert len({(r["event"],r["seed"],r["days"]) for r in values})==len(values)==126
    path=DEST/"fixed_state_cpu.json"
    if path.exists():
        assert read(path)==values
    else:
        tmp=path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(values,allow_nan=False,indent=2)+"\n",encoding="utf8")
        tmp.replace(path)


if __name__=="__main__":
    main()
