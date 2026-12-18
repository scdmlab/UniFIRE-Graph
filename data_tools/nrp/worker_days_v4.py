"""V4 extension: graph operators see the exact requested count of observed days."""
import subprocess
import window_worker
from heads_days_v4 import EdgeDays, TaskDays, TeleDays
from match_days_v4 import MatchDays


def create(c,kind):
    window,family,mode=kind.split("_")
    days=int(window.removeprefix("win"))
    cls={"edge":EdgeDays,"task":TaskDays,"tele":TeleDays,"match":MatchDays}[family]
    return cls(mode,days)


if __name__=="__main__":
    cfg,plan,manifest=window_worker.init()
    window_worker.model_for=create
    proc=None
    try:
        try:
            proc=subprocess.Popen(["nvidia-smi","--query-gpu=utilization.gpu,memory.used",
                                   "--format=csv,noheader,nounits","-l","35"])
        except OSError:
            pass
        window_worker.worker(cfg,plan,manifest)
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait()
