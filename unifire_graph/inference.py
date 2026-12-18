"""Load a single V6 Space checkpoint, independent of the number of observed dates."""
import hashlib
import json
from pathlib import Path
import torch
from universal_v6 import Universal


def load_model(seed=42, device="cpu"):
    folder = Path(__file__).resolve().parent
    m = json.loads((folder/"selection.json").read_text(encoding="utf8"))
    if seed not in m["seeds"]:
        raise ValueError("Expected 42, 43 or 45")
    ck = m["files"][str(seed)]
    path = folder/f"seed{seed}.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != ck["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["run_id"],state["protocol"],state["epoch"]) != (ck["run_id"],m["id"],ck["epoch"]):
        raise ValueError("Wrong checkpoint")
    model = Universal(m["kind"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()
