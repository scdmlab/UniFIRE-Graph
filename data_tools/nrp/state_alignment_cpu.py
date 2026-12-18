"""An exploratory spatial alignment stress test, fixed V8 Message weights on CPU."""
import json
import time
import torch
from fixed_state_cpu import FIRES,SEEDS,DAYS,DATA,DEST,load,get,read,count


ARMS=("both","rotate","af_only","ba_only","floor")


def evaluate(model,image,terrain):
    saved={}
    def capture(name):
        def hook(m,args,out):
            assert name not in saved
            saved[name]=args[0] if name=="state" else out
        return hook
    handles=[getattr(model,k).register_forward_hook(capture(k)) for k in ("state","front_features","route")]
    try:
        z=model(image,terrain)
    finally:
        for h in handles:
            h.remove()
    own,near=saved["state"].split(2,1)
    moved=near.flip((2,3))
    assert torch.equal(moved.flip((2,3)),near)
    assert (near>=own).all()
    variants=dict(rotate=moved,
                  af_only=torch.cat((moved[:,:1],near[:,1:]),1),
                  ba_only=torch.cat((near[:,:1],moved[:,1:]),1),
                  floor=torch.maximum(moved,own))
    out={"both":z}
    for k,m in variants.items():
        state=model.state(torch.cat((own,m),1))
        g=model.front(saved["front_features"]+state+saved["route"])
        out[k]=torch.cat((z[:,:2],g),1)
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    t0=time.monotonic()
    group=read(DATA/"manifest.json")["val"]
    assert sorted(group)==FIRES and sum(map(len,group.values()))==73 and __debug__
    orig={(r["event"],r["seed"],r["days"]):r for r in read(DEST/"fixed_state_cpu.json")}
    models={seed:load(seed) for seed in SEEDS}
    rows=[]
    for e in FIRES:
        a,x,t,y=map(torch.from_numpy,get(e,"anchors","image","static","label"))
        assert a.tolist()==group[e] and t.dtype==torch.float32
        for seed,(model,_,digest) in models.items():
            for d in DAYS:
                ref=orig[e,seed,d]
                assert ref["checkpoint_sha256"]==digest
                counts={k:torch.zeros(7,3,dtype=torch.int64) for k in ARMS}
                for b in torch.split(a.long(),4):
                    values=evaluate(model,x[b[:,None]+torch.arange(1-d,1)].float().contiguous(),
                                    t.unsqueeze(0).expand(len(b),-1,-1,-1).contiguous())
                    label=y[b[:,None]+torch.arange(6)].bool()
                    assert label[:,:,2].all()
                    target=torch.cat((label[:,0,:2],label[:,1:,1]&~label[:,:-1,1]),1)
                    for key,logit in values.items():
                        counts[key]+=count(logit,target)
                assert counts["both"].tolist()==ref["counts"]["both"]
                rows.append(dict(seed=seed,event=e,days=d,checkpoint_sha256=digest,
                                 counts={k:x.tolist() for k,x in counts.items()}))
        print("Checked",e,len(rows),"/126",round(time.monotonic()-t0,1),"seconds",flush=True)
    assert len(rows)==126
    f=DEST/"state_alignment_cpu.json"
    if f.exists():
        assert read(f)==rows
    else:
        tmp=f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rows,allow_nan=False,indent=2)+"\n",encoding="utf8")
        tmp.replace(f)


if __name__=="__main__":
    main()
