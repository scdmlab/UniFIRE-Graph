"""Frozen local inference for the 2/4/6-day comparison to TS-SatFire Table 5.
The events, masks, metrics and sampling remain those of our 12-fire test.
No optimization, calibration, or changes to the training implementations.
"""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import csv
import inspect
import textwrap
import numpy as np
import torch
import evidence_v6, universal_v6, universal_v8, universal_v9, baselines_review
from support_v11 import Universal as Local
from check_last_review import (OUT, EVENTS, NOTEBOOK, SEEDS, read, digest, protocol,
                               checked_counts, save_record)
from unified_worker import colab_definitions
from window_worker import recent

DEST = OUT / "paper_lengths"
MODELS = {"space":"6", "message":"8", "local":"11", "unet":"6_review", "swinunetr":"6_review"}
DAYS = (2, 4, 6)


def extended(fn, guard):
    # Compile only a copy of this known local function. Keep the real shape,
    # sensor and terrain checks. The only difference is the allowed day list.
    src = textwrap.dedent(inspect.getsource(fn))
    if src.count(guard) != 1:
        raise RuntimeError(f"Unexpected length check for {fn}")
    code = src.replace(guard, "in (1, 2, 3, 4, 5, 6, 8, 10)")
    scope = {}
    exec(compile(code, "<paper lengths>", "exec"), fn.__globals__, scope)
    return scope[fn.__name__]


@contextmanager
def paper_lengths():
    asc = "in (1, 2, 3, 5, 8, 10)"
    observation = extended(evidence_v6.evidence, asc)
    with ExitStack() as stack:
        for mod, guard in [(universal_v6, "in (10, 8, 5, 3, 2, 1)"),
                           (universal_v8, "in (1,2,3,5,8,10)"), (universal_v9, asc)]:
            stack.enter_context(patch.object(mod, "evidence", observation))
            cls = mod.Universal
            stack.enter_context(patch.object(cls, "forward", extended(cls.forward, guard)))
        cls = baselines_review._ObservedHistory
        stack.enter_context(patch.object(cls, "forward", extended(cls.forward, asc)))
        yield


def build(kind, c):
    if kind in ("unet", "swinunetr"):
        return baselines_review.build(kind, c)
    return {"space":universal_v6.Universal, "message":universal_v8.Universal, "local":Local}[kind](kind)


def metrics(counts):
    tp, fp, fn = counts[..., :3, :].astype(float).transpose(3, 0, 1, 2)
    def ratio(x, y):
        return np.divide(x, y, out=np.ones_like(x), where=y>0).mean((0,1))
    return np.concatenate([ratio(tp, tp+fp+fn), ratio(2*tp, 2*tp+fp+fn)])


def main():
    plan, manifest, _ = protocol()
    torch.set_num_threads(2)
    c = colab_definitions(NOTEBOOK)
    events = sorted(manifest["test"])
    cache = c["GPUWindows"](c["Windows"](EVENTS,manifest["test"]))
    assert len(events)==12 and len(cache.rows)==121 and torch.cuda.is_bf16_supported()
    rows, truth = [], None
    with paper_lengths(), torch.no_grad():
        for kind, version in MODELS.items():
            counts = {d:[] for d in DAYS}
            replay = []
            for seed in SEEDS:
                rid = f"{seed}_{kind}"
                original = read(OUT.parent/f"unified_wildfire_v{version}"/"test"/f"{rid}_02.json")
                ck_id = f"{seed}_focus" if kind=="local" else rid
                path = OUT/"weights"/(ck_id+".pt")
                sha = digest(path)
                ck = torch.load(path,map_location="cpu",weights_only=True)
                assert (sha, ck["run_id"], ck["epoch"]) == (original["checkpoint_sha256"],ck_id,original["epoch"])
                model = build(kind,c)
                model.load_state_dict(ck["model"],strict=True)
                model.cuda().eval()
                if truth is None:
                    raw = np.asarray([original["event_counts"][e] for e in events])
                    truth = raw[...,0] + raw[...,2]
                replay.append(checked_counts(original,events,truth)[0])
                for d in DAYS:
                    dest = DEST/"records"/f"{rid}_{d:02d}.json"
                    meta = dict(kind=kind,seed=seed,days=d,run_id=rid,checkpoint_sha256=sha,
                                manifest=plan["original"],gpu=torch.cuda.get_device_name(),
                                torch_version=str(torch.__version__),trained_length=d==2)
                    if not dest.exists():
                        result = c["evaluate"](model,c["batch_loader"](recent(cache,d)),torch.device("cuda"))
                        save_record(dest,dict(meta,**result))
                    record = read(dest)
                    assert all(record[k]==v for k,v in meta.items())
                    counts[d].append(checked_counts(record,events,truth)[0])
                print("Done",rid,flush=True)
                del model
            for d, batch in counts.items():
                values = metrics(np.asarray(batch))
                if d==2:
                    drift = np.max(np.abs(values-metrics(np.asarray(replay))))*100
                    print("2d maximum absolute difference from NRP (pp)",drift,flush=True)
                    assert drift < .2
                rows.append(dict(model=kind,days=d,trained_length=d==2,
                                 **dict(zip(("AF_IoU","BA_IoU","D1_IoU","AF_F1","BA_F1","D1_F1"),values*100))))
    with (DEST/"scores.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row["model"],row["days"],*(round(v,3) for v in list(row.values())[3:]))


if __name__=="__main__":
    main()
