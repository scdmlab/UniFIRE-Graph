"""Read only the V10 scoped logs and check the validation/test lineage."""
import sys,time,json
from concurrent.futures import ThreadPoolExecutor
from launch_v10 import OUT,V9,read,save
from collect_windows import query,scan
from report_v5 import validate
import numpy as np


def collect(phase):
    assert phase in ("val","test")
    p=read(OUT/"plan.json")
    modes=p["modes"] if phase=="val" else ["raw",read(OUT/"selection.json")["kind"]]
    sel="study="+p["id"]+",app.kubernetes.io/part-of=tang-wildfire-v10,phase="+phase
    pods=json.loads(query("get","pods","-l",sel,"-o","json"))["items"]
    statuses=[]
    with ThreadPoolExecutor(3) as pool:
        for status,rows in pool.map(scan,pods):
            print(status["pod"],status["phase"],status.get("latest",""),flush=True)
            statuses.append(status)
            for r in rows:
                s,k,d=r["seed"],r["kind"],r["days"]
                assert s in p["seeds"] and d in p["days"] and k in modes
                assert r["split"]==phase and r["id"]==p["id"] and r["run_id"]==f"{s}_{k}"
                ref=read(V9/phase/f"{s}_focus_{d:02d}.json")
                assert r["checkpoint_sha256"]==ref["checkpoint_sha256"]==p["initial"][str(s)]["sha256"]
                events=sorted(ref["event_counts"])
                a=np.asarray([ref["event_counts"][e] for e in events])
                validate(r,events,a[:,:,0]+a[:,:,2])
                out=OUT/phase/f"{s}_{k}_{d:02d}.json"
                if out.exists():
                    assert read(out)==r
                else:
                    save(out,r)
    save(OUT/("status_"+phase+".json"),statuses)
    n=sum((OUT/phase/f"{s}_{k}_{d:02d}.json").exists() for s in p["seeds"] for k in modes for d in p["days"])
    print(phase,n,"/",len(modes)*18,flush=True)
    return n==len(modes)*18


if __name__=="__main__":
    for _ in range(16):
        if collect(sys.argv[1]):
            break
        if "--watch" not in sys.argv:
            break
        time.sleep(15)

