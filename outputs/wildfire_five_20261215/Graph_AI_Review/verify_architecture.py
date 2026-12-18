"""CPU audit for the graph study. Only synthetic inputs and random weights.
Run from any directory with Python 3.10+ and PyTorch installed. No data or cluster required.
"""
from pathlib import Path
import csv
import json
import sys
from collections import Counter

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from five_models import build, recipe, parent, begin_epoch, calibrate, ARMS
from universal_v8 import Universal as V8
from universal_v27 import Universal as V27
from universal_v32 import Universal as V32
from universal_v33 import Universal as V33

DAY = [10,8,5,3,2,1]
EXTERNAL = {"unet","convlstm","swinunetr"}
def parameter_counts(model):
    return (sum(q.numel() for q in model.parameters()),
            sum(q.numel() for q in model.parameters() if q.requires_grad))

def run():
    assert __debug__, "Run without -O"
    torch.set_num_threads(2)
    torch.manual_seed(720)
    xx = torch.rand(1,10,8,48,64)
    ss = torch.rand(1,3,48,64)
    entries = json.loads((HERE/"checks/arms.json").read_text(encoding="utf8"))
    assert len(entries) == 113
    assert Counter((z["version"],z["kind"]) for z in entries)==Counter(
        (v,k) for v,arms in ARMS.items() for k in arms
        if v!="ts3d" and not (v=="6_review" and k in EXTERNAL))
    states = {}
    cached = {}
    counts = {}
    n = 0
    for z in entries:
        v,k,key = z["version"],z["kind"],z["key"]
        policy = recipe(v,k)
        pk = parent(v,k)
        init = states.get(pk)
        assert (pk is None)==(z["parent"] is None)
        if pk is not None:
            assert z["parent"]==f"v{pk[0]}.{pk[1]}" and init is not None
        for field in ["lr","lr_new","base","physics","aug"]:
            assert policy[field]==z[field]
        assert policy["epochs"]==(0 if z["calibration"] else z["epochs"])
        torch.manual_seed(1001)
        model = build(v,k,state=init)
        if (v,k) in [(2,"v2_plain"),(6,"space"),(8,"message"),(9,"focus")]:
            states[v,k] = model.state_dict()
        if not z["calibration"]:
            begin_epoch(v,k,model,1)
        total,first = parameter_counts(model)
        if not z["calibration"]:
            begin_epoch(v,k,model,z["epochs"])
        last = parameter_counts(model)[1]
        counts[key] = (total,first,last)
        model.eval()
        with torch.no_grad():
            for length in (DAY if v!=2 else [10]):
                y = model(xx[:,-length:],ss)
                assert y.shape==(1,7,48,64) and torch.isfinite(y).all(), (key,length)
                if key=="v9.focus":
                    cached[length]=y
                if z["calibration"]:
                    expected = calibrate(v,k,cached[length].clone())
                    torch.testing.assert_close(y,expected)
                    assert torch.equal(y[:,:3],cached[length][:,:3])
                if v!=2:
                    n += 1
    assert n==672 and counts["v27.center"][0]==327971 and counts["v6.space"][0]==324007
    print("Inputs: 112 configurations x six lengths =",n,"output shape and finiteness checks. V2 initialization checked separately.")
    print("13 calibrations reproduce the direct transform of V9 Focus. AF, BA, D1 unchanged.")
    torch.manual_seed(61)
    m=V8("message")
    point=V8("point")
    point.load_state_dict(m.state_dict())
    with torch.no_grad():
        assert torch.equal(m(xx,ss),point(xx,ss))
        # The projection starts at zero. Make the graph observable without fitting any weights.
        torch.nn.init.normal_(m.daily.output[-1].weight,std=.04)
        point.load_state_dict(m.state_dict())
        assert not torch.equal(m(xx,ss),point(xx,ss))
    print("V8 Point and Message agree with zero projection and diverge for a common nonzero projection.")
    both,center = V27("both"),V27("center")
    for q in (both,center): q.load_state_dict(m.state_dict())
    assert center.daily.send and not center.graph4.use_graph and not center.graph8.use_graph
    full = V33("message")
    full.load_state_dict(m.state_dict())
    for length in DAY:
        x=xx[:,-length:]
        with torch.no_grad():
            ref=m(x,ss)
            torch.testing.assert_close(full(x,ss),ref)
            assert torch.equal(ref,both(x,ss))
        z=center(x,ss)
        torch.testing.assert_close(z[:,:2],ref[:,:2])
        assert not torch.equal(z[:,2:],ref[:,2:])
        center.zero_grad(set_to_none=True)
        z[:,2:].square().mean().backward()
        for head in (center.af,center.ba):
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in head.parameters())
        grad=center.state.weight.grad
        torch.testing.assert_close(grad[:,0],grad[:,2])
        torch.testing.assert_close(grad[:,1],grad[:,3])
    print("V27 Both and V33 Message reproduce V8 Message for shared weights. Center keeps AF/BA outputs at fixed weights.")
    print("Center growth-only gradient reaches both current heads. Repeated state inputs yield paired equal kernel gradients.")
    for mode,expected in [("stop_af",(False,True)),("stop_ba",(True,False)),("stop_both",(False,False))]:
        obj=V32(mode)
        obj.load_state_dict(m.state_dict())
        y=obj(xx,ss)
        torch.testing.assert_close(y,m(xx,ss))
        y[:,2:].square().mean().backward()
        seen=tuple(any(q.grad is not None and q.grad.abs().sum().item()>0 for q in h.parameters()) for h in (obj.af,obj.ba))
        assert seen==expected,(mode,seen)
    print("V32 affects the intended AF/BA head paths with a growth-only probe. This does not test full arrival gradients.")
    if (HERE/"02_Configuration_Index.csv").exists():
        with (HERE/"02_Configuration_Index.csv").open(encoding="utf-8-sig",newline="") as f:
            saved={r["id"]:tuple(int(r[k]) for k in ("total","trainable_first","trainable_last")) for r in csv.DictReader(f)}
        assert counts == saved
        print("All published parameter counts agree.")
    print("PASS on CPU with torch",torch.__version__)
    return counts

if __name__=="__main__":
    run()
