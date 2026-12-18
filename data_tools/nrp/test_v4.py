"""Check matched parameter initialization, gradients, shapes and exclusion of stale frames."""
import torch
from launch_v4 import GROUPS
from worker_v4 import EightDays, create
from window_worker import HistoryV2
from loss_v2 import objective


def main():
    device = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    control = HistoryV2(8, "plain").to(device)
    x = torch.randn(2,8,8,256,256,device=device)
    terrain = torch.randn(2,3,256,256,device=device)
    y = (torch.rand(2,7,256,256,device=device) > .97).float()
    target = y[:, 2:].cummax(1).values
    for family, modes in GROUPS.items():
        initial, outputs = None, []
        for mode in (["self"] if family=="edge" else []) + modes:
            torch.manual_seed(42)
            net = create(None, "win08_"+family+"_"+mode).to(device)
            params = {k:v for k,v in net.named_parameters()}
            if initial is None:
                initial = params
            assert params.keys() == initial.keys() and all(torch.equal(v,initial[k]) for k,v in params.items())
            core = net.model if isinstance(net, EightDays) else net
            assert all(torch.equal(core.state_dict()[k],v) for k,v in control.state_dict().items())
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=="cuda"):
                z = net(x,terrain)
                with torch.no_grad():
                    if isinstance(net,EightDays):
                        full = torch.cat((torch.full_like(x[:, :2], float("nan")),x),1)
                        assert torch.equal(z,net.model(full,terrain))
                    if family=="edge" and mode=="self":
                        assert torch.equal(z,control(x,terrain))
            assert z.shape==y.shape and torch.isfinite(z).all()
            assert all(not torch.equal(z,p) for p in outputs)
            outputs.append(z.detach())
            loss = objective(z, y, torch.ones_like(y), target, torch.ones_like(target),
                             None, "bce_dice", "arrival", 10)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
            print(device, family,mode,sum(p.numel() for p in params.values()),round(loss.item(),6))


if __name__=="__main__":
    main()
