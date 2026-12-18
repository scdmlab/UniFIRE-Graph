"""Run one predeclared matched triple, then give the slot back to A100."""
import os
import window_worker
from worker_days_v4 import create

if __name__=="__main__":
    cfg,plan,manifest=window_worker.init()
    assert plan["id"]=="8473f2608914ba43"
    seed={1:42,2:43}[int(os.environ["LANE"])]
    rows=[r for r in plan["rows"] if r["seed"]==seed and r["kind"].startswith("win01_task_")]
    assert len(rows)==3 and all(r["run_id"] in plan["test_ids"] for r in rows)
    window_worker.model_for=create
    # Only the queue slice changes. Original protocol, seed, epochs, data,
    # checkpoint paths, exclusive locks and both evaluations are unchanged.
    window_worker.worker(cfg,dict(plan,rows=rows,test_ids=[r["run_id"] for r in rows]),manifest)
