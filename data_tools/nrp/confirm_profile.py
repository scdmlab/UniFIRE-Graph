"""Extend the original two-system timing loop to four, leaving profile_review.py intact."""
from pathlib import Path
import inspect
import profile_review as original
from confirm_stage import OUT,guard
from universal_v35 import Universal as V35
import torch


class Independent35(original.Independent):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.active,self.burned,self.growth=(V35(k) for k in ("af","ba","front"))


def run():
    guard()
    assert "5070 Ti" in torch.cuda.get_device_name() and torch.__version__=="2.9.0+cu128"
    src=inspect.getsource(original.main).split("    lines=")[0]
    src=src.replace('{"Space":Universal("space"),"Separate":Independent()}',
        '{"v6.space":Universal("space"),"v35.center":V35("center"),"Separate-V6":Independent(),"Separate-V35":Independent35()}')
    src=src.replace("        for rr in", """        peaks={k:[] for k in models}
        for rr in""")
    src=src.replace("                net=models[k]", """                net=models[k]
                torch.cuda.reset_peak_memory_stats()
                before=torch.cuda.memory_allocated()""")
    src=src.replace("        for k,net in models.items():\n            rows.append", """                peaks[k].append(torch.cuda.max_memory_allocated()-before)
        for k,net in models.items():
            resident=sum(p.numel()*p.element_size() for p in [x,t,*net.parameters(),*net.buffers()])
            rows.append""")
    src=src.replace("median_ms=statistics", """peak_MiB=(resident+max(peaks[k]))/2**20,workspace_peak_MiB=max(peaks[k])/2**20,
                     median_ms=statistics""")
    ns=dict(vars(original),OUT=OUT,V35=V35,Independent35=Independent35)
    assert "peak_MiB" in src and "Separate-V35" in src
    (OUT/"profile_loop.py.txt").write_text(src,encoding="utf8")
    exec(compile(src,"profile_loop","exec"),ns)
    ns["main"]()


if __name__=="__main__":
    run()
