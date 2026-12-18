"""Read-only snapshot of the inputs, sampler, and completed NRP experiments."""
import ast
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

remote = len(sys.argv) > 1 and sys.argv[1] == "nrp"
root = Path("/workspace") if remote else Path(__file__).resolve().parent
entry = root / ("inbox" if remote else "input")
notebook = Path("/study/unified_wildfire_a100.ipynb") if remote else root / "audit-drive-notebook.ipynb"
cells = {c["id"]: "".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"]}
manifest = json.loads((entry / "manifest.json" if remote else root / "audit-drive-manifest.json").read_text())
sha = lambda buf: hashlib.sha256(buf).hexdigest()
digest, fields = hashlib.sha256(), {}
events = sorted(e for split in manifest.values() for e in split)
assert len(events) == len(set(events))
for event in events:
    path = root / "events" / event
    archive = None if remote else zipfile.ZipFile(entry / "events" / (event + ".zip"))
    names = sorted(p.name for p in path.glob("*.npy")) if remote else sorted(archive.namelist())
    assert names == ["anchors.npy", "dates.npy", "image.npy", "label.npy", "static.npy"]
    for name in names:
        with (path.joinpath(name).open("rb") if remote else archive.open(name)) as stream:
            signature = hashlib.sha256()
            while block := stream.read(1024 * 1024):
                signature.update(block)
        digest.update(f"{event}/{name} {signature.hexdigest()}\n".encode())
    if archive:
        anchors = np.load(io.BytesIO(archive.read("anchors.npy"))).tolist()
        assert anchors == next(group[event] for group in manifest.values() if event in group)
        for name in names:
            with archive.open(name) as stream:
                version = np.lib.format.read_magic(stream)
                header = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}[version]
                shape, _, dtype = header(stream)
                fields.setdefault(name, set()).add((str(dtype), shape[1:] if name != "static.npy" else shape))
        archive.close()

def definition(key, name):
    return next(n for n in ast.parse(cells[key]).body if getattr(n, "name", None) == name)

scope = {"Dataset": torch.utils.data.Dataset, "DataLoader": DataLoader, "torch": torch, "BATCH": 4}
for key, name in [("data", "Windows"), ("training", "GPUWindows"), ("training", "batch_loader")]:
    exec(compile(ast.Module(body=[definition(key, name)], type_ignores=[]), "<notebook>", "exec"), scope)
order_hash = hashlib.sha256()
for split in ("train", "val", "test"):
    rows = scope["Windows"](root, manifest[split]).rows
    indexed = object.__new__(scope["GPUWindows"])
    indexed.rows = rows
    indexed.batch = lambda indices: indices
    schedules = [(s, e) for s in range(42,47) for e in range(1,41)] if split == "train" else [(0,0)]
    for seed, epoch in schedules:
        gen = torch.Generator().manual_seed(seed*1000 + epoch) if split == "train" else None
        for batch in scope["batch_loader"](indexed, gen):
            order_hash.update(json.dumps([rows[i] for i in batch], separators=(",", ":")).encode()+b"\n")
out = dict(arrays_sha256=digest.hexdigest(), batch_order_sha256=order_hash.hexdigest(),
           torch=torch.__version__, cells_sha256={k:sha(v.encode()) for k,v in cells.items()},
           dimensions={k:sorted(v) for k,v in fields.items()})
if remote:
    inventory = list(csv.DictReader((entry / "inventory.csv").open()))
    folders = [p for p in (root / "runs").iterdir() if p.is_dir()]
    out["started"] = sorted(p.name for p in folders)
    out["complete"] = {p.name:json.loads((p/"complete.json").read_text()) for p in folders if (p/"complete.json").exists()}
    out["epochs"] = {p.name:len(json.loads((p/"history.json").read_text())) for p in folders if (p/"history.json").exists()}
    partial = next(r["run_id"] for r in inventory if r["status"] == "partial")
    before = json.loads((entry / "runs" / partial / "history.json").read_text())
    after = json.loads((root / "runs" / partial / "history.json").read_text())
    out["resumed"] = [partial,len(before),len(after),before == after[:len(before)]]
print(json.dumps(out))
