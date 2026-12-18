"""Check historical V1 to V4 forward methods with random CPU weights, without datasets."""
from pathlib import Path
from importlib import import_module
import sys
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"history")]

CASES = [
    ("v1_graph","Unified","graph no_graph"),
    ("graph_v2","GraphV2","v2_plain v2_graph v2_coupled v2_rollout"),
    ("propagate_v3","PropagationNet","self temporal spread"),
    ("flux_v3","FluxNet","self short wide"),
    ("directed_v3","DirectedNet","self time space"),
    ("memory_v3","MemoryGraph","self recent after"),
    ("refine_v3","Refinement","self near regional"),
    ("persistence_v3","PersistenceGraph","self local cluster"),
    ("scale_v3","ScaleGraph","self grid hub"),
    ("advance_v3","AdvanceGraph","self near far"),
    ("lag_v3","LagGraph","self one three"),
    ("routes_v3","TaskRoutes","self time full"),
    ("guard_v3","OneWayRoutes","self time full"),
    ("asymmetric_v3","AsymmetricRoutes","self time full"),
    ("edge_v4","EdgeGraph","self smooth detail"),
    ("telegraph_v4","TeleGraph","self near far"),
    ("tasknet_v4","TaskNet","self pair chain"),
    ("matchgraph_v4","MatchGraph","self lag flow"),
]

@torch.no_grad()
def run():
    assert __debug__
    torch.set_num_threads(2)
    torch.manual_seed(720)
    x=torch.rand(1,10,8,64,64)
    topo=torch.rand(1,3,64,64)
    total=0
    for module,name,modes in CASES:
        cls=getattr(import_module(module),name)
        for mode in modes.split():
            model=cls(mode).eval()
            frames = x[:, -8:] if module == "edge_v4" else x
            y=model(frames,topo)
            assert y.shape == (1,7,64,64) and torch.isfinite(y).all(),(module,mode)
            if module in ("telegraph_v4","tasknet_v4","matchgraph_v4"):
                altered=frames.clone()
                altered[:,:2].add_(1.0)
                torch.testing.assert_close(model(altered,topo),y)
            print(module,name,mode,sum(p.numel() for p in model.parameters()))
            total+=1
    print("PASS on CPU with torch",torch.__version__, "Historical forward calls checked:", total)
if __name__=="__main__":
    run()
