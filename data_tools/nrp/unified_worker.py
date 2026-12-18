"""Run one of four disjoint shards of the Colab wildfire experiment on Nautilus."""
import ast
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


def colab_definitions(notebook_path):
    cells = {
        cell["id"]: "".join(cell["source"])
        for cell in json.loads(notebook_path.read_text())["cells"]
        if cell["cell_type"] == "code"
    }
    # Data has already been packed by Colab. Exclude only its raster packaging
    # functions/imports so workers can use the original dataset without GDAL.
    tree = ast.parse(cells["data"])
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and node.module.startswith("rasterio"))
        and not (isinstance(node, ast.Import) and node.names[0].name == "rasterio")
        and not (isinstance(node, ast.FunctionDef) and node.name in {"file_for", "prepare", "pack_event"})
    ]
    namespace = {}
    exec(compile(tree, str(notebook_path), "exec"), namespace)
    for key in ("models", "training"):
        exec(compile(cells[key], str(notebook_path), "exec"), namespace)
    return namespace


def pending_runs(inventory, expected):
    """Preserve Colab ordering and require exactly the active model and seed matrix."""
    seen, pending = set(), []
    with inventory.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            rid = row["run_id"]
            if (rid in seen or rid not in expected or
                    rid != f"{row['seed']}_{row['model']}_{row['loss']}_{row['physics']}"):
                raise ValueError(f"Unexpected or duplicate run in inventory: {rid}")
            seen.add(rid)
            if row["status"] in ("partial", "not_started"):
                pending.append(row)
            elif row["status"] != "completed":
                raise ValueError(f"Unexpected run status for {rid}")
    if seen != expected:
        raise ValueError(f"Training inventory is missing {len(expected - seen)} runs")
    return pending


def main():
    import fcntl

    root = Path("/workspace")
    entry = root / "inbox"
    slot = int(os.environ["WILDFIRE_SLOT"])
    if slot not in range(4) or not (root / "READY").is_file():
        raise RuntimeError("Invalid worker slot or data staging is incomplete")
    # Serialise retries and GPU handoffs for the same shard on the shared PVC.
    lock = (root / f"worker-{slot}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected device does not support the study's BF16 training")
    c = colab_definitions(Path(__file__).with_name("unified_wildfire_a100.ipynb"))
    m = json.loads((entry / "manifest.json").read_text())
    protocol = dict(version=1, manifest=m, batch=c["BATCH"], epochs=c["EPOCHS"],
                    window=c["T"], horizon=c["K"])
    identity = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if identity != json.loads((entry / "gpu_cache_benchmark.json").read_text())["protocol"]:
        raise ValueError("Colab protocol fingerprint mismatch")
    output = root / "runs"
    expected = c["check_run_directory"](output)
    pending = pending_runs(entry / "inventory.csv", expected)
    rows = pending[slot::4]
    print(f"Slot {slot}: {len(rows)} runs on {torch.cuda.get_device_name()}; protocol {identity}", flush=True)
    if not rows:
        return
    source = c["Windows"](root / "events", m["train"])
    validation = c["Windows"](root / "events", m["val"])
    positive = np.zeros(2 + c["K"])
    total = np.zeros_like(positive)
    for event, i in source.rows:
        y, v, _, _ = source.target(event, i)
        positive += (y * v).sum((1, 2))
        total += v.sum((1, 2))
    if np.any(positive == 0):
        raise ValueError("Missing positive training targets")
    device = torch.device("cuda")
    weights = torch.tensor((total - positive) / positive, device=device, dtype=torch.float32)
    train = c["GPUWindows"](source)
    val = c["batch_loader"](c["GPUWindows"](validation))
    for row in rows:
        folder = output / row["run_id"]
        done = folder / "complete.json"
        if done.exists():
            if json.loads(done.read_text())["protocol"] != identity:
                raise ValueError(f"Protocol mismatch in {folder}")
            continue
        if (root / f"drain-{slot}").exists():
            print(f"Slot {slot} drained at configuration boundary", flush=True)
            return
        folder.mkdir(parents=True, exist_ok=True)
        if row["status"] == "partial" and not all((folder / p).exists() for p in ("best.pt", "last.pt")):
            raise RuntimeError(f"Missing original checkpoint for {row['run_id']}")
        record = dict(node=os.environ.get("NODE_NAME"), gpu=torch.cuda.get_device_name(),
                      torch=str(torch.__version__), cuda=torch.version.cuda, protocol=identity)
        with (folder / "hardware.jsonl").open("a") as stream:
            print(json.dumps(record), file=stream)
        c["run_one"](row["model"], row["loss"], row["physics"], int(row["seed"]),
                     train, val, device, weights, output, identity)
    print(f"COMPLETE slot {slot}: {len(rows)} configurations", flush=True)


if __name__ == "__main__":
    main()
