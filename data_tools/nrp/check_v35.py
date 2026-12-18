"""Run strictly on CPU before submitting the study."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import hashlib
import json
from pathlib import Path
import torch
import five_models as fm
import loss_v2
from universal_v35 import Universal, state_input


def fingerprint(sd):
    h = hashlib.sha256()
    for key, x in sorted(sd.items()):
        h.update(str((key, tuple(x.shape), x.dtype)).encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def seeded(factory, *args, **kw):
    torch.manual_seed(1001)
    return factory(*args, **kw).eval()


def main():
    assert __debug__
    torch.set_num_threads(3)
    base = seeded(fm.build, 27, "center")
    sha = fingerprint(base.state_dict())
    counts = {}
    for k in fm.ARMS[35]:
        m = seeded(fm.build, 35, k)
        counts[k] = sum(p.numel() for p in m.parameters())
        if k not in fm.SINGLE:
            assert counts[k] == 327971 and fingerprint(m.state_dict()) == sha
            assert list(m.state_dict()) == list(base.state_dict())
            for key, x in m.state_dict().items():
                assert torch.equal(x, base.state_dict()[key])
        assert fm.recipe(35, k) == dict(fm.recipe(27, "center"),
             physics="none" if k in fm.SINGLE or k == "noarrival" else "arrival")
    lens = [10, 8, 5, 3, 2, 1]
    torch.manual_seed(20261216)
    data = [(torch.rand(1, d, 8, 64, 64), torch.rand(1, 3, 64, 64)) for d in lens]
    with torch.no_grad():
        for v, k, mode, edge in [(27, "center", "center", "message"),
                                (8, "message", "both", "message"),
                                (8, "point", "both", "point"),
                                (33, "uniform", "both", "uniform")]:
            ref = seeded(fm.build, v, k)
            m = seeded(Universal, state=mode, edge=edge)
            for activate in [False, True]:
                if activate:
                    ref.daily.output[-1].weight.normal_()
                    m.load_state_dict(ref.state_dict())
                for x, s in data:
                    assert torch.equal(ref(x,s), m(x,s)), (v,k,x.shape,activate)
        x,s = data[-1]
        for k in ("noarrival", "stop_ba", *fm.SINGLE):
            z = seeded(fm.build,35,k)(x,s)
            ix = fm.SINGLE.get(k, slice(None))
            assert torch.equal(base(x,s)[:,ix], z[:,ix])
    for mode in ("both","center"):
        p = torch.rand(2,2,25,25,requires_grad=True)
        u, v = [state_input(p,mode,b) for b in (False,True)]
        assert torch.equal(u,v)
        for i in range(4):
            a,b = [torch.autograd.grad(t[:,i].sum(),p,retain_graph=True)[0] for t in (u,v)]
            assert a.abs().sum() > 0 and torch.equal(b, a if i%2==0 else torch.zeros_like(a))
        m = seeded(Universal, state=mode,stop_ba=True)
        z = m(x,s)
        g = torch.autograd.grad(z[:,2:].sum(), [m.af[-1].weight,m.ba[-1].weight],retain_graph=True)
        assert g[0].abs().sum() > 0 and not g[1].any()
        assert torch.autograd.grad(z[:,1].sum(),m.ba[-1].weight)[0].abs().sum()>0
    z = torch.randn(2,7,16,16,requires_grad=True)
    y = torch.rand_like(z).round()
    args = (y,torch.ones_like(y),torch.rand_like(y[:,2:]).round(),torch.ones_like(y[:,2:]))
    for ep in (1, 3, 40):
        a, b = [fm.train_loss(35, k, z, *args, ep) for k in ("center", "noarrival")]
        ga, gb = [torch.autograd.grad(t, z, retain_graph=True)[0] for t in (a, b)]
        # noarrival 只含监督项：数值和梯度都必须严格相等
        sup = loss_v2._supervised(z, z.sigmoid(), *args[:2], "bce_dice")
        assert torch.equal(b, sup)
        assert torch.equal(gb, torch.autograd.grad(sup, z, retain_graph=True)[0])
        # center 的参照与 loss_v2.objective 一样，监督项和 arrival 共用同一个 sigmoid 节点
        p = z.float().sigmoid()
        expected = loss_v2._supervised(z.float(), p, *args[:2], "bce_dice")
        if ep > 2:
            expected = expected + min(1., (ep - 2) / 4) * loss_v2._arrival(p, *args)
        assert torch.equal(a, expected)
        assert torch.equal(ga, torch.autograd.grad(expected, z, retain_graph=True)[0])
        # arrival 生效前两者相同，生效后必须不同
        assert torch.equal(ga, gb) if ep <= 2 else not torch.equal(ga, gb)
    for k,ix in fm.SINGLE.items():
        g = torch.autograd.grad(fm.train_loss(35,k,z,*args,40),z)[0]
        assert g[:,ix].abs().sum()>0
        g[:,ix]=0
        assert not g.any()
    record=dict(seed=1001,sha256=sha,counts=counts,separate=sum(counts[k] for k in fm.SINGLE),
                torch=torch.__version__,days=lens,checks="PASS",device="cpu")
    print(record)
    out=Path(__file__).resolve().parents[2]/"outputs/wildfire_v27_confirm_20261216"
    (out/"cpu_checks.json").write_text(json.dumps(record,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
