"""Secondary inference-only check. No fitting, thresholds, or checkpoint changes."""
import hashlib
import json
import os
from pathlib import Path
import torch
from torch import nn
from train_v2 import _d4
from queue_v2 import init, ROOT, WORK
from window_worker import recent
from universal_v6 import Universal


def undo(x, code):
    axes = tuple(axis for axis, bit in ((-2, 2), (-1, 1)) if code & bit)
    if axes:
        x = x.flip(axes)
    return x.transpose(-2,-1) if code & 4 else x


class Orbit(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image, terrain):
        total = 0.
        for code in range(8):
            obs, static = _d4([image, terrain], code)
            raw = self.net(obs.contiguous(), static.contiguous())
            total = total + undo(raw.float().sigmoid(), code)
        # Sign matches the original >=0 criterion at probability 0.5.
        return total / 8 - .5


@torch.inference_mode()
def main():
    c,plan,manifest = init()
    spec = json.loads(Path("/study/inference.json").read_text())
    assert spec["id"] == plan["id"]
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == spec["source"]
    seed = plan["seeds"][int(os.environ["LANE"])]
    cache = {}
    for kind in (spec["kind"], "self", "plain"):
        rid = f"{seed}_{kind}"
        row = next(r for r in plan["rows"] if r["run_id"] == rid)
        print("BEGIN",rid,flush=True)
        path = ROOT / "study-v6" / plan["id"] / "runs" / rid / "best.pt"
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha == spec["checkpoints"][rid]
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert (state["run_id"],state["protocol"]) == (rid,plan["id"])
        model = Universal(kind)
        model.load_state_dict(state["model"])
        net = Orbit(model.cuda()).eval()
        for split in ("val","test"):
            if split not in cache:
                windows = c["Windows"](WORK/"events",manifest[split])
                assert len(windows)==dict(val=73,test=121)[split]
                cache[split] = c["GPUWindows"](windows)
            for days in plan["days"]:
                loader = c["batch_loader"](recent(cache[split], days))
                result = c["evaluate"](net, loader, torch.device("cuda"))
                result.update(row, split=split, days=days, epoch=state["epoch"], inference="d4",
                              checkpoint_sha256=sha, id=plan["id"], gpu=torch.cuda.get_device_name())
                print("SAVED "+json.dumps(result,allow_nan=False,separators=(",",":")),flush=True)
    print("FINISHED",seed,flush=True)


if __name__ == "__main__":
    main()
