"""CPU-only checks of the five-seed model factory, using synthetic tensors.

Reads original source bundles and plans only. Never opens datasets, predictions
or training checkpoints. The optional MONAI checks use a one-day smoke input.
"""
import argparse
import gc
import hashlib
from importlib import import_module, metadata
import json
from pathlib import Path

import torch

import five_models as fm
from loss_v2 import objective


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/"outputs"
DAYS = (10, 8, 5, 3, 2, 1)
SEED = 739131
NOTE = "2cee3a86912b589db1d66c91723e042209d21572c6e55dcbb833078e2d941852"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def archive(v):
    name = "ts3d" if v == "ts3d" else f"v{v}"
    path = OUT / ("unified_wildfire_" + name)
    p = read(path/"plan.json")
    if v == 2:
        for key in ("graph_v2.py", "train_v2.py", "loss_v2.py"):
            assert sha((HERE/key).read_text("utf8")) == p["files"][key]
        return p, None
    body = {k:a for k,a in p.items() if k not in ("plan_id","id")}
    assert p["id"] == p["plan_id"] == sha(json.dumps(body,sort_keys=True))[:16]
    file = "a100.json" if v in (5,6,"6_review","ts3d") else "val.json"
    data = read(path/file)["items"][0]["data"]
    assert json.loads(data["plan.json"]) == p
    assert p["files"] == {n:sha(value) for n,value in data.items() if n != "plan.json"}
    for n, digest in p["files"].items():
        if n.endswith(".py") and not n.startswith("worker_v"):
            assert (HERE/n).is_file() and sha((HERE/n).read_text("utf8")) == digest, (v,n)
    assert p["days"] == list(DAYS)
    if v in (10,11):
        assert tuple(p["modes"]) == fm.ARMS[v]
    else:
        assert p["schedule"] == [10,10,8,5,3,2,1]
        assert set(fm.ARMS[v]) == {r["kind"] for r in p["rows"]}
    return p, data


def namespace(data):
    nb = data["unified_wildfire_a100.ipynb"]
    assert sha(nb) == NOTE
    code, = ["".join(r["source"]) for r in json.loads(nb)["cells"] if r.get("id") == "models"]
    ns = dict(nn=torch.nn, torch=torch, F=torch.nn.functional, T=10, K=5,
              MODELS=["unet","convlstm","swinunetr"])
    exec(compile(code,"<pinned notebook model definitions>","exec"), ns)
    return ns


def check_plan(v, k, p):
    spec = fm.recipe(v,k)
    if v in (10,11):
        assert fm.parent(v,k) == (9,"focus") and spec["epochs"] == 0
        return
    rows = [r for r in p["rows"] if r["kind"] == k]
    if v == 2:
        rows = [r for r in rows if r["run_id"].endswith("_v2_plain_bce_dice_arrival_raw")]
    assert len(rows) == 3 and all(all(r[t]==spec[t] for t in ("base","physics","aug")) for r in rows)
    assert spec["epochs"] == p.get("epochs",40)
    assert spec["lr"] == p.get("lr",p.get("lr_heads",.0006))
    assert spec["lr_new"] == p.get("lr_new")
    parent = fm.parent(v,k)
    if p.get("initial"):
        assert parent and all(r["run_id"].split("_",1)[1] ==
                              (parent[1] if v!=5 else "v2_plain_bce_dice_arrival_raw")
                              for r in p["initial"].values())
        assert parent[0] == {5:2, 7:6}.get(v,8)
    else:
        assert parent is None


def reference(v,k,c,state):
    """Original worker dispatch without reading its parent checkpoint."""
    if v == 2:
        from train_v2 import make_model
        return make_model(c,k)
    if v in ("6_review","ts3d"):
        worker = import_module("worker_review" if v == "6_review" else "worker_ts3d")
        return worker.make_model(k,c)
    cls = import_module(f"universal_v{v}").Universal
    return cls(k,state) if state is not None else cls(k)


def expected_loss(v,k,z,truth,mask,future,fmask,e,short):
    if v=="6_review":
        from worker_review import train_loss
        physics = "none" if k in ("af","ba","front","noarrival") else "arrival"
        return train_loss(dict(kind=k,base="bce_dice",physics=physics),z,truth,mask,future,fmask,e)
    if v in (7,9,13,14,15,16,17,18,19,20,23,28):
        e += 40
    loss = objective(z,truth,mask,future,fmask,None,"bce_dice","none" if v==24 else "arrival",e)
    if v==7 and short is not None:
        from universal_v7 import background_agreement
        loss += .045*background_agreement(z,short,truth,mask)
    if v==9 and k=="focus":
        from universal_v9 import focus_loss
        loss += focus_loss(z,truth,mask)
    return loss


def check_groups(v,k,model,plan):
    opt = fm.optimizer(v,k,model)
    assert isinstance(opt,torch.optim.AdamW)
    all_p = dict(model.named_parameters())
    named = {id(q):n for n,q in all_p.items()}
    groups = [[named[id(q)] for q in g["params"]] for g in opt.param_groups]
    rates = [g["lr"] for g in opt.param_groups]
    assert all(g["weight_decay"] == .01 for g in opt.param_groups)
    trainable = [n for n,q in all_p.items() if q.requires_grad]
    assert sum(map(len,groups)) == len(set(sum(groups,[]))) == len(trainable)
    if v in (5,7,9):
        newer = {5:("edge.","missing."), 7:("refine.",), 9:("detail.","reach.")}[v]
        a = [n for n in trainable if not n.startswith(newer)]
        b = [n for n in trainable if n.startswith(newer)]
        assert groups == ([a,b] if b else [a])
        assert rates == [plan.get("lr",plan.get("lr_heads"))] + ([plan["lr_new"]] if b else [])
    else:
        assert groups == [trainable]
        assert rates == [plan.get("lr",.0006)]
    if "trainable" in plan:
        assert sum(q.numel() for q in all_p.values()) == plan["params"]
        assert sum(all_p[n].numel() for n in trainable) == plan["trainable"]
    return opt


def same(x,y):
    torch.testing.assert_close(x,y,atol=0,rtol=0)


def synthetic_state(v,k,c):
    torch.manual_seed(SEED+271)
    ref = reference(v,k,c,None if v!=9 else synthetic_state(8,"message",c))
    with torch.no_grad():
        for q in ref.parameters():
            q.add_(.00001)
    return ref.state_dict()


def synthetic(n=32,b=1):
    g = torch.Generator().manual_seed(SEED+18)
    def r(c):
        return torch.rand(b,c,n,n,generator=g)
    y = (r(7) > .89).float()
    v = (r(7) > .13).float()
    return (r(80).view(b,10,8,n,n), r(3), y, v, (r(5)>.81).float(), (r(5)>.03).float())


def calibration(v,k,c,state):
    model = fm.build(v,k,c,state)
    assert not any(q.requires_grad for q in model.parameters())
    from universal_v9 import Universal
    raw = Universal("focus")
    raw.load_state_dict(state,strict=True)
    x,s,*_ = synthetic()
    with torch.no_grad():
        for d in DAYS:
            z = raw.eval()(x[:,-d:],s)
            adjusted = fm.calibrate(v,k,z)
            same(adjusted,model(x[:,-d:],s))
            same(adjusted[:,:3],z[:,:3])
    try:
        fm.optimizer(v,k,model)
    except ValueError:
        return
    raise AssertionError("Calibration cannot be trained")


def exercise(v,k,p,c,state,large):
    if v in (10,11):
        return calibration(v,k,c,state)
    torch.manual_seed(SEED)
    model = fm.build(v,k,c,state)
    torch.manual_seed(SEED)
    ref = reference(v,k,c,state)
    assert type(model) == type(ref)
    assert model.state_dict().keys() == ref.state_dict().keys()
    for n,q in ref.state_dict().items():
        same(q,model.state_dict()[n])
    assert [(n,q.requires_grad) for n,q in ref.named_parameters()] == [
        (n,q.requires_grad) for n,q in model.named_parameters()]
    if state is not None:
        dst = model.core if v in (5,7) else (model if v==9 else model.base)
        current = dst.state_dict()
        for n,q in state.items():
            same(current[n],q)
    opt = check_groups(v,k,model,p)
    x,s,y,m,f,fmasks = synthetic(n=256 if k=="unetr3d" else (64 if large else 32))
    model.eval()
    ref.eval()
    with torch.no_grad():
        for d in ((1,) if large else ((10,) if v==2 else DAYS)):
            xx = x[:,-d:].contiguous()
            out = model(xx,s)
            assert out.shape == y.shape and torch.isfinite(out).all()
            same(out,ref(xx,s))
    del ref
    if large:
        return
    fm.begin_epoch(v,k,model,1)
    assert model.training
    z = model(x,s)
    short = fm.short_reference(v,k,model,x,s)
    assert fm.short_reference(v,k,model,x[:,-8:],s) is None
    assert (short is not None) == (v==7 and k!="extend")
    if short is not None:
        assert not short.requires_grad
        same(short,model(x[:,-8:],s))
    for e in (1,6):
        loss = fm.train_loss(v,k,z,y,m,f,fmasks,e,short)
        compare = expected_loss(v,k,z,y,m,f,fmasks,e,short)
        same(loss,compare)
        if k in fm.SINGLE and v=="6_review":
            ix = fm.SINGLE[k]
            same(loss,fm.train_loss(v,k,z[:,ix],y,m,f,fmasks,e,short))
        exact, = torch.autograd.grad(compare,z,retain_graph=True)
        actual, = torch.autograd.grad(loss,z,retain_graph=True)
        same(actual,exact)
    loss.backward()
    assert all(q.grad is None for q in model.parameters() if not q.requires_grad)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    if v==23:
        fm.begin_epoch(v,k,model,2)
        assert all(q.requires_grad for q in model.residual.active.parameters())
        saved = model.active_digest()
        fm.begin_epoch(v,k,model,3)
        assert all(not q.requires_grad and q.grad is None for q in model.residual.active.parameters())
        opt.zero_grad(set_to_none=True)
        fm.train_loss(v,k,model(x,s),y,m,f,fmasks,3).backward()
        opt.step()
        assert saved == model.active_digest()


def main(large):
    assert __debug__
    torch.set_num_threads(2)
    _,origin = archive("6_review")
    c = namespace(origin)
    q = torch.rand(2,7,32,32)
    same(fm.combine_specialists(q,q,q),q)
    same(fm.combine_specialists(q[:,:1],q[:,1:2],q[:,2:]),q)
    states = {(v,k):synthetic_state(v,k,c) for v,k in
              [(2,"v2_plain"),(6,"space"),(8,"message"),(9,"focus")]}
    if large:
        print("CPU smoke versions:",metadata.version("monai"),metadata.version("einops"))
        import monai.networks.nets
    verified = executed = 0
    for v,arms in fm.ARMS.items():
        p, _ = archive(v)
        for k in arms:
            check_plan(v,k,p)
            verified += 1
            heavy = v=="ts3d" or k=="swinunetr"
            if heavy and not large:
                continue
            src = fm.parent(v,k)
            try:
                fm.build(v,k,c,None if src else states[8,"message"])
            except ValueError:
                pass
            else:
                raise AssertionError("Missing or extraneous parent accepted")
            exercise(v,k,p,c,states[src] if src else None,heavy)
            executed += 1
            if heavy:
                gc.collect()
        print("OK",v,flush=True)
    print("Verified recipes:",verified,"synthetic model checks:",executed)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large",action="store_true",help="include MONAI one-day smoke forwards")
    main(parser.parse_args().large)
