"""Verify parity, observation cutoffs, and the single-day temporal null."""
import torch
from window_worker import HistoryV2
from worker_v4 import create as frozen
from worker_days_v4 import create
from launch_days_v4 import GROUPS, OUT, read


def main():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    plan=read(OUT/"plan.json")
    counts={d:0 for d in (10,8,5,3,2,1)}
    for row in plan["rows"]:
        if row["days"]==1:
            assert row["kind"] not in ("win01_match_lag","win01_match_flow")
        counts[row["days"]]+=1
    assert list(counts.values())==[33,0,33,33,33,27]
    for d in counts:
        n=64 if d!=10 else 128
        image=torch.randn(2,d,8,n,n,device=device)
        terrain=torch.randn(2,3,n,n,device=device)
        for family,variants in GROUPS.items():
            control=None
            for mode in (["self"] if family=="edge" else []) + variants:
                kind=f"win{d:02d}_{family}_{mode}"
                torch.manual_seed(42)
                model=create(None,kind).to(device)
                with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=="cuda"):
                    z=model(image,terrain)
                    assert z.shape==(2,7,n,n) and torch.isfinite(z).all()
                    if control is None:
                        control=z.detach()
                    elif family=="match" and d==1:
                        assert torch.equal(z,control)
                    else:
                        assert not torch.equal(z,control)
                    if d==8 or (family=="edge" and mode=="self"):
                        with torch.no_grad():
                            torch.manual_seed(42)
                            ref=HistoryV2(d,"plain") if (family=="edge" and mode=="self") else frozen(None,kind)
                            assert torch.equal(z,ref.to(device)(image,terrain)),kind
                z.float().square().mean().backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        print(device, d, "days OK", flush=True)


if __name__=="__main__":
    main()
