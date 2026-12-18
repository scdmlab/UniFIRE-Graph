"""Paired Graph ablation for joint versus independent wildfire supervision."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from paired_metrics import SEEDS, iou, summarize
from unified_worker import colab_definitions


TASKS = {"af": slice(0, 1), "ba": slice(1, 2), "front": slice(2, 7)}


def task_model(graph, task):
    model = graph("graph")
    if task in TASKS:
        head = model.heads[list(TASKS).index(task)]
        model.heads = torch.nn.ModuleList([head])
    return model


def task_loss(z, y, valid):
    z = z.float()
    p = z.sigmoid()
    dims = (0, 2, 3)
    ce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    bce = (ce * valid).sum(dims) / valid.sum(dims).clamp_min(1)
    dice = 1 - (2 * (p*y*valid).sum(dims) + 1) / (((p+y)*valid).sum(dims) + 1)
    return ((bce + dice) / 2).mean()


@torch.inference_mode()
def validation(c, task, model, loader, device):
    model.eval()
    by_event = {}
    for x, s, y, v, _, _, events in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, s)
        sl = TASKS[task]
        counts = c["counts"](logits, y[:, sl], v[:, sl]).cpu().numpy()
        for event, row in zip(events, counts):
            by_event[event] = by_event.get(event, 0) + row
    scores = iou(np.stack(list(by_event.values()))).mean(0)
    return dict(score=float(scores.mean()), iou=scores.tolist(),
                event_counts={k:v.tolist() for k,v in by_event.items()})


def load_best(graph, folder, task, protocol):
    state = torch.load(folder/"best.pt", map_location="cpu", weights_only=True)
    if state["protocol"] != protocol:
        raise ValueError(f"Checkpoint protocol mismatch in {folder}")
    model = task_model(graph, task)
    model.load_state_dict(state["model"])
    return model.cuda().eval()


@torch.inference_mode()
def test_system(c, models, loader):
    counts = {}
    for x, s, y, valid, future, future_valid, events in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = torch.cat([model(x, s) for model in models], dim=1)
        outputs = c["counts"](logits, y, valid)
        p = logits.float().sigmoid()
        cumulative = 1 - (1-p[:, 1:2]) * (1-p[:, 2:]).cumprod(1)
        reconstructed = c["counts"](cumulative-0.5, future, future_valid)
        combined = torch.cat([outputs, reconstructed], dim=1).cpu().numpy()
        for event, row in zip(events, combined):
            counts[event] = counts.get(event, 0) + row
    return {k:v.tolist() for k,v in counts.items()}


def main():
    import fcntl

    root = Path("/workspace")
    # The paired training signature includes the notebook digest and seed list.
    out = root / ("task-sharing-v1-" + "-".join(map(str, SEEDS)))
    out.mkdir(exist_ok=True)
    lock = (out/"worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    notebook = Path(__file__).with_name("unified_wildfire_a100.ipynb")
    c = colab_definitions(notebook)
    if tuple(c["SEEDS"]) != SEEDS:
        raise ValueError("Paired and main training seeds differ")
    graph, original_loss, original_eval = c["Unified"], c["objective"], c["evaluate"]
    manifest = json.loads((root/"inbox/manifest.json").read_text())
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert (root/"READY").is_file()
    train, val, test = [c["GPUWindows"](c["Windows"](root/"events", manifest[k]))
                        for k in ("train","val","test")]
    val, test = c["batch_loader"](val), c["batch_loader"](test)
    signature = dict(study="task-sharing-v1", backbone="graph", loss="bce_dice", physics="none",
                     seeds=SEEDS, batch=c["BATCH"], epochs=c["EPOCHS"], manifest=manifest,
                     notebook=hashlib.sha256(notebook.read_bytes()).hexdigest())
    protocol = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    with (out/"hardware.jsonl").open("a") as stream:
        print(json.dumps(dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                              pod=os.environ.get("HOSTNAME"), protocol=protocol)),file=stream)
    for seed in SEEDS:
        for task in ("joint", *TASKS):
            print(f"seed={seed} task={task}",flush=True)
            c["Unified"] = lambda kind: task_model(graph, task)
            c["objective"] = original_loss if task=="joint" else (
                lambda z,y,v,*args: task_loss(z,y[:,TASKS[task]],v[:,TASKS[task]]))
            c["evaluate"] = original_eval if task=="joint" else (
                lambda model,loader,device: validation(c,task,model,loader,device))
            c["run_one"]("graph","bce_dice","none",seed,train,val,torch.device("cuda"),
                         None,out/task,protocol)
    # The test split is scored only after all four configurations have been fixed and trained.
    paired = []
    for seed in SEEDS:
        for system, tasks in (("joint",["joint"]),("separate",list(TASKS))):
            models = [load_best(graph,out/task/f"{seed}_graph_bce_dice_none",task,protocol) for task in tasks]
            paired.append(dict(seed=seed,system=system,counts=test_system(c,models,test)))
            del models
    report = summarize(paired, manifest["test"])
    c["atomic_text"](out/"paired_test_counts.json",json.dumps(paired))
    c["atomic_text"](out/"paired_test_summary.json",json.dumps(report,indent=2))
    print("COMPLETE task sharing",flush=True)


if __name__ == "__main__":
    main()
