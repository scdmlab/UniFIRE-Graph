"""Factorial interventions at a fixed V6 Space checkpoint on validation only."""
import argparse
import json
import time
import torch
from torch.nn import functional as F
from evidence_v6 import evidence
from overlap_cpu import V6,source,SAVE,DATA,read,DEST,get,FIRES,DAYS,SEEDS,count


def variants(model,x,t):
    # The encoder and latent change in none of the four interventions.
    assert model.mode=="space" and not model.training
    cache={}
    def save(name):
        def capture(module,inputs,output):
            assert name not in cache
            cache[name]=output
        return capture
    handles=[getattr(model,k).register_forward_hook(save(k)) for k in ("decode1","front_features")]
    try:
        ref=model(x,t)
    finally:
        for h in handles:
            h.remove()
    latent,shared=cache["front_features"],cache["decode1"]
    latest,peak,mean=x[:,-1],x.amax(1),x.mean(1)
    af,ba,route=[],[],[]
    for mode in ("self","space"):
        a,b,f=evidence(x,t,mode)
        af.append(model.af(torch.cat((shared+model.heat(a),latest,latest-mean),1)))
        ba.append(model.ba(torch.cat((shared+model.scar(b),peak,mean),1)))
        route.append(model.route(f))
    for i in range(4):
        current=torch.cat((af[i&1],ba[i>>1]),1)
        p=current.float().sigmoid()
        near=F.max_pool2d(p,9,1,4)
        for j in (0,1):
            state=latent+model.state(torch.cat((p,near if j else p),1))
            for k in (0,1):
                mask=i+8*j+4*k
                y=torch.cat((current,model.front(state+route[k])),1)
                if mask==15:
                    assert torch.equal(ref,y)
                yield mask,y


def direct(x,t,model,mask):
    # Independent inline interventions in the unmodified Space forward.
    a,b,f=evidence(x,t,"self")
    def replace(value):
        def hook(module,inputs):
            return (value,)
        return hook
    handles=[]
    for bit,key,field in ((1,"heat",a),(2,"scar",b),(4,"route",f)):
        if not (bit&mask):
            handles.append(getattr(model,key).register_forward_pre_hook(replace(field)))
    if not (mask&8):
        def swap(module,inputs):
            p=inputs[0][:,:2]
            return (torch.cat((p,p),1),)
        handles.append(model.state.register_forward_pre_hook(swap))
    try:
        return model(x,t)
    finally:
        for h in handles:
            h.remove()


def check():
    torch.manual_seed(1506)
    m=V6("space").eval()
    other=V6("self").eval()
    other.load_state_dict(m.state_dict(),strict=True)
    assert not m.graph4.use_graph and not m.graph8.use_graph
    for d in DAYS:
        x,t=torch.rand(2,d,8,32,40),torch.rand(2,3,32,40)
        out=dict(variants(m,x,t))
        assert set(out)==set(range(16)) and torch.equal(out[0],other(x,t))
        for i,y in out.items():
            assert torch.equal(y,direct(x,t,m,i))
            assert torch.equal(y[:,0],out[i&1][:,0]) and torch.equal(y[:,1],out[i&2][:,1])
    print("96 switch checks passed on the original V6 forward.",flush=True)


def run():
    file=DEST/"space_paths_cpu.json"
    assert not file.exists()
    refs={(r["event"],r["seed"],r["days"]):r for r in read(SAVE) if r["kind"]=="space"}
    val=read(DATA/"manifest.json")["val"]
    assert sorted(val)==FIRES and sum(map(len,val.values()))==73 and len(refs)==126
    engines={s:source("space",s) for s in SEEDS}
    start=time.monotonic()
    rows=[]
    for e in FIRES:
        anchors,image,terrain,label=map(torch.from_numpy,get(e,"anchors","image","static","label"))
        assert anchors.tolist()==val[e]
        for d in DAYS:
            for seed,(model,_,digest) in engines.items():
                total=torch.zeros(16,7,3,dtype=torch.int64)
                for batch in torch.split(anchors.long(),4):
                    x=image[batch[:,None]+torch.arange(1-d,1)].float().contiguous()
                    t=terrain.unsqueeze(0).expand(len(batch),-1,-1,-1).contiguous()
                    labels=label[batch[:,None]+torch.arange(6)].bool()
                    assert labels[:,:,2].all()
                    y=torch.cat((labels[:,0,:2],labels[:,1:,1]&~labels[:,:-1,1]),1)
                    for i,z in variants(model,x,t):
                        total[i]+=count(z,y)
                r=refs[e,seed,d]
                assert digest==r["checkpoint_sha256"]
                assert torch.equal(total[15],torch.tensor(r["counts"]).sum(0))
                truth=torch.tensor(r["nrp"])
                assert (total[...,0]+total[...,2]==truth[:,0]+truth[:,2]).all()
                for i in range(16):
                    assert torch.equal(total[i,0],total[i&1,0]) and torch.equal(total[i,1],total[i&2,1])
                rows.append(dict(event=e,seed=seed,days=d,checkpoint_sha256=digest,counts=total.tolist()))
        print(e,len(rows),"/126 validation groups",round(time.monotonic()-start,1),"s",flush=True)
    assert len(set((r["event"],r["seed"],r["days"]) for r in rows))==len(rows)==126
    tmp=file.with_suffix(".json.tmp")
    tmp.write_bytes(json.dumps(rows,allow_nan=False).encode("utf8"))
    tmp.replace(file)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--self-test",action="store_true")
    args=cli.parse_args()
    assert __debug__
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        check()
        if not args.self_test:
            run()
