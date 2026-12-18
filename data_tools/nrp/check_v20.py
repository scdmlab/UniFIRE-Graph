"""Synthetic intervention and gradient checks for the integrated graph."""
import hashlib
import json
from pathlib import Path
import torch
from universal_v20 import Universal, ARMS
from loss_v2 import objective


def compare_sources():
    here=Path(__file__).resolve().parent
    for v in (12,14,15,17,19):
        name=f"universal_v{v}.py"
        doc=here.parents[1]/"outputs"/f"unified_wildfire_v{v}"/"plan.json"
        digest=json.loads(doc.read_text(encoding="utf8"))["files"][name]
        assert hashlib.sha256((here/name).read_bytes()).hexdigest()==digest


def main():
    torch.set_num_threads(2)
    compare_sources()
    torch.manual_seed(43)
    image=torch.rand(2,5,8,32,40)
    terrain=torch.rand(2,3,32,40)
    groups={}
    for k in ARMS:
        torch.manual_seed(45)
        groups[k]=Universal(k)
    common=groups["joint"].state_dict()
    for mod in groups.values():
        assert all(torch.equal(t,common[key]) for key,t in mod.state_dict().items())
    # The production residuals start at zero. Exercise all paths away from
    # that point to distinguish a deliberately frozen path from a zero gate.
    with torch.no_grad():
        r=groups["joint"].residual
        for head in (r.active.mix,r.scar.read,r.late.mix):
            head[-1].weight.normal_(0,.15)
        for mod in groups.values():
            mod.load_state_dict(common,strict=True)
        base=groups["joint"].base(image,terrain)
        short=groups["joint"].base(image[:,-1:],terrain)
        results={k:m(image,terrain) for k,m in groups.items()}
        for k,y in results.items():
            assert torch.equal(y[:,2],base[:,2]) and torch.isfinite(y).all()
            assert torch.equal(groups[k](image[:,-1:],terrain)[:,1:3],short[:,1:3])
            assert torch.equal(y[:,0],results["joint"][:,0])
            assert not torch.equal(y[:,1],base[:,1])
        assert torch.equal(results["joint"],results["detach"])
        assert torch.equal(results["joint"][:,:3],results["fixed"][:,:3])
        assert not torch.equal(results["joint"][:,3:],results["fixed"][:,3:])
        for k,l in (("node","fire"),("scar","joint")):
            assert torch.equal(results[k][:,:3],results[l][:,:3])
            assert not torch.equal(results[k][:,3:],results[l][:,3:])
        assert not torch.equal(results["scar"][:,1],results["node"][:,1])
        assert not torch.equal(results["scar"][:,3:],results["node"][:,3:])
    for k,mod in groups.items():
        out=mod(image,terrain)
        assert not mod.base.af._forward_pre_hooks and not mod.base.front._forward_pre_hooks
        r=mod.residual
        grad=torch.autograd.grad(out[:,3:].square().mean(),
              [r.active.mix[-1].weight,r.scar.read[-1].weight,r.late.mix[-1].weight],
              retain_graph=True,allow_unused=True)
        active=[g is not None and bool(g.abs().max()>0) for g in grad]
        linked=k not in ("detach","fixed")
        assert active==[linked,linked,True],(k,active)
        y=(torch.rand_like(out)<.1).float()
        v=torch.ones_like(y)
        loss=objective(out,y,v,y[:,2:],v[:,2:],None,"bce_dice","arrival",41)
        loss.backward()
        assert all(w.grad is None for w in mod.base.parameters())
        assert all(w.grad is not None and torch.isfinite(w.grad).all()
                   and w.grad.abs().max()>0 for w in r.parameters())
    print("Verified module digests, common initialization, D1 and T1 BA, graph interventions, state links and gradient isolation.")


if __name__=="__main__":
    main()
