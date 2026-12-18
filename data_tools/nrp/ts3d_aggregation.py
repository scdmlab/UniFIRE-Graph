"""Change aggregation alone while retaining our masks, target, predictions and sampling."""
import json,csv
from collections import defaultdict
import numpy as np
from ts_satfire_length_check import (torch, DEST, build, protocol, NOTEBOOK, read, digest,
                                     EVENTS, SEEDS, recent, DAYS, OUT, colab_definitions, paper_lengths)

ROOT = OUT.parent / "unified_wildfire_ts3d"


def score(a):
    den=a.sum(-1)
    return np.divide(a[...,0],den,where=den>0,out=np.ones_like(den,dtype=float))


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    _,manifest,_=protocol()
    c=colab_definitions(NOTEBOOK)
    cache=c["GPUWindows"](c["Windows"](EVENTS,manifest["test"]))
    rows=[]
    with paper_lengths():
        for kind in ("space","message","local"):
            for d in DAYS:
                pooled,images,credits=[],[],[]
                for seed in SEEDS:
                    key=f"{seed}_{kind}_{d:02d}"
                    r=read(DEST/"records"/(key+".json"))
                    path=OUT/"weights"/f"{seed}_{'focus' if kind=='local' else kind}.pt"
                    assert digest(path)==r["checkpoint_sha256"]
                    model=build(kind,c)
                    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
                    model.cuda().eval()
                    counts=defaultdict(list)
                    for x,s,y,v,_,__,names in c["batch_loader"](recent(cache,d)):
                        with torch.autocast("cuda",dtype=torch.bfloat16):
                            z=model(x,s)
                        values=c["counts"](z,y,v).cpu().numpy()
                        for name,a in zip(names,values):
                            counts[name].append(a.tolist())
                    del model
                    assert set(counts)==set(manifest["test"])
                    for e,items in counts.items():
                        a=np.array(items)
                        assert len(items)==len(manifest["test"][e])
                        np.testing.assert_array_equal(a.sum(0),r["event_counts"][e])
                        pooled.append(score(a.sum(0)))
                        images.append(score(a).mean(0))
                        credits.append((a.sum(-1)==0).mean(0))
                    path=ROOT/"aggregation"/(key+".json")
                    path.parent.mkdir(exist_ok=True,parents=True)
                    path.write_text(json.dumps(counts))
                for j,name in enumerate(["AF","BA","D1"]):
                    p,m,q=[np.mean(a,axis=0)[j]*100 for a in (pooled,images,credits)]
                    rows.append(dict(kind=kind,days=d,task=name,pooled=p,per_image=m,delta=m-p,empty_credit=q))
                    print(kind,d,name,*(round(z,3) for z in [p,m,m-p,q]),flush=True)
    with (ROOT/"aggregation.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__=="__main__":
    run()

