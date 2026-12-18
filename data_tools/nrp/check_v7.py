"""Check the portable model and the value of a second, shorter view on validation only."""
import hashlib
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from launch_v7 import V6, OUT, HERE, read, save
from metrics_v3 import compare
from unified_worker import colab_definitions
from window_worker import recent


class TwoViews(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, terrain):
        full = self.model(image, terrain).float()
        days = image.shape[1]
        if days == 1:
            return full
        k = {10:8, 8:5, 5:3, 3:2, 2:1}[days]
        short = self.model(image[:, -k:].contiguous(), terrain).float()
        return (2*full + short)/3


def dataset():
    archive = V6.parent / "nrp_unified_wildfire_v1"
    hashes = read(archive/"upload.sha256.json")
    config = HERE.parent / "colab/unified_wildfire_a100.ipynb"
    assert hashlib.sha256(config.read_bytes()).hexdigest() == read(OUT/"plan.json")["files"][config.name]
    c = colab_definitions(config)
    source = archive/"input"
    assert hashlib.sha256((source/"manifest.json").read_bytes()).hexdigest() == hashes["manifest.json"]
    val = read(source/"manifest.json")["val"]

    class Events(c["Windows"]):
        def arrays(self, name):
            if name not in self.cache:
                path = f"events/{name}.zip"
                assert hashlib.sha256((source/path).read_bytes()).hexdigest() == hashes[path]
                with np.load(source/path,allow_pickle=False) as z:
                    self.cache[name] = [z[k] for k in ("image","label","static")]
            return self.cache[name]

    windows = Events(source,val)
    assert len(val)==7 and len(windows)==73
    return c,c["GPUWindows"](windows)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    m = read(OUT/"selected/selection.json")
    z = OUT / ("V7_"+m["kind"].title()+".zip")
    c,cache = dataset()
    rows, diff = {}, {}
    with tempfile.TemporaryDirectory() as temp:
        with ZipFile(z) as f:
            assert f.testzip() is None and all("/" not in n and chr(92) not in n for n in f.namelist())
            f.extractall(temp)
        sys.path.insert(0,temp)
        from inference import load_model
        import universal_v7
        assert str(universal_v7.__file__).startswith(temp)
        for seed in m["seeds"]:
            model = load_model(seed, "cuda")
            for d in m["days"]:
                ref = read(OUT/"val"/f"{seed}_{m['kind']}_{d:02d}.json")
                assert ref["checkpoint_sha256"] == m["files"][str(seed)]["sha256"]
                rows.setdefault((d,"nrp"),[]).append(ref)
                for key,net in (("raw",model),("two",TwoViews(model))):
                    ev = c["evaluate"](net, c["batch_loader"](recent(cache,d)), torch.device("cuda"))
                    ev.update(seed=seed,split="val",view=key,days=d)
                    rows.setdefault((d,key),[]).append(ev)
                    save(OUT/"check"/f"{seed}_{d:02d}_{key}.json",ev)
            print("Replayed",seed,flush=True)
    for d in m["days"]:
        dev = compare(rows[d,"raw"],rows[d,"nrp"])
        two = compare(rows[d,"two"],rows[d,"raw"])
        diff[d] = dict(device_delta=dev["delta"],two_view_delta=two["delta"])
    assert diff[1]["two_view_delta"] == 0
    save(OUT/"check"/"validation.json",diff)
    print("Largest device difference (pp)",100*max(abs(x["device_delta"]) for x in diff.values()))
    print("Two-view validation (pp)", {d:round(100*x["two_view_delta"],4) for d,x in diff.items()})


if __name__ == "__main__":
    main()
