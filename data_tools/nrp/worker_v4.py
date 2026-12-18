"""V4 shares the immutable V2 data, 8-day cache and checkpoint loop."""
import subprocess
import torch
from torch import nn
import window_worker as cache_worker
from edge_v4 import EdgeGraph
from telegraph_v4 import TeleGraph
from tasknet_v4 import TaskNet
from matchgraph_v4 import MatchGraph


class EightDays(nn.Module):
    """Adapt cache-format encoders. Earlier observations are never loaded."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, terrain):
        assert x.shape[1:3] == (8, 8)
        return self.model(torch.cat((torch.zeros_like(x[:, :2]), x), 1), terrain)


def create(c, kind):
    prefix, family, mode = kind.split("_")
    assert prefix == "win08"
    if family == "edge":
        return EdgeGraph(mode)
    return EightDays({"tele": TeleGraph, "task": TaskNet, "match": MatchGraph}[family](mode))


if __name__ == "__main__":
    cfg, plan, manifest = cache_worker.init()
    cache_worker.model_for = create
    proc = None
    try:
        try:
            proc = subprocess.Popen(["nvidia-smi","--query-gpu=utilization.gpu,memory.used",
                                     "--format=csv,noheader,nounits","-l","30"])
        except OSError:
            pass
        cache_worker.worker(cfg, plan, manifest)
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait()
