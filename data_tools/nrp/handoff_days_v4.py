"""Eight A100s: four ongoing V4-days jobs plus four successors to V4.

The only write to Kubernetes is an idempotent change from suspend=true to
suspend=false on the four pre-created successor Jobs. No pods are deleted.
All jobs train independently on the PVC once started.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from collect_windows import query,scan
from launch_days_v4 import EIGHT,OUT,read,save


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def finished(job):
    return any(x["type"] in ("Complete","Failed") and x["status"]=="True"
               for x in job.get("status",{}).get("conditions",[]))


def successors():
    """Reuse the exact worker image, queue and per-run locks. LANE is local to each pool."""
    jobs=[]
    for lane in range(4):
        job=read(OUT/f"a100-{lane}.json")
        assert job["metadata"]["name"]==f"tang-wf4d-8473f26089-a100-{lane}"
        assert job["spec"]["suspend"] is True
        job["metadata"]["name"]=f"tang-wf4d-8473f26089-relay-{lane}"
        job["metadata"]["labels"]["pool"]="relay"
        job["spec"]["template"]["metadata"]["labels"]["pool"]="relay"
        jobs.append(job)
    save(OUT/"successors.json",dict(apiVersion="v1",kind="List",items=jobs))


def resume_lanes(old, new, release):
    if (old,new)!=("31f0398d9adb1b4d","8473f2608914ba43"):
        raise ValueError("This handoff is specific to the two approved studies")
    selector=f"scdmlab/member=tang,study in ({old},{new})"
    jobs=json.loads(query("get","jobs","-l",selector,"-o","json"))["items"]
    keyed={j["metadata"]["name"]:j for j in jobs}
    expected={f"tang-wfv4-{old[:10]}-a100-{i}" for i in range(4)}
    expected.update(f"tang-wf4d-{new[:10]}-{pool}-{i}" for pool in ("a100","relay") for i in range(4))
    assert set(keyed)==expected, set(keyed).symmetric_difference(expected)
    states=[]
    for lane in range(4):
        first=keyed[f"tang-wf4d-{new[:10]}-a100-{lane}"]
        assert not first["spec"].get("suspend",False)
        states.append("finished" if finished(first) else "released")
    for lane in range(4):
        name=f"tang-wf4d-{new[:10]}-relay-{lane}"
        before=keyed[f"tang-wfv4-{old[:10]}-a100-{lane}"]
        after=keyed[name]
        assert after["metadata"]["labels"]["study"]==new
        assert after["metadata"]["labels"]["lane"]==str(lane)
        assert after["metadata"]["namespace"]=="scdmlab"
        spec=after["spec"]
        assert spec.get("parallelism",1)==1 and spec.get("completions",1)==1
        containers=spec["template"]["spec"]["containers"]
        assert len(containers)==1 and containers[0]["resources"]["limits"]["nvidia.com/a100"]=="1"
        safe=finished(before) and not any(before.get("status",{}).get(k) for k in ("active","terminating"))
        if spec.get("suspend",False):
            if safe and release:
                patch=[dict(op="test",path="/metadata/uid",value=after["metadata"]["uid"]),
                       dict(op="test",path="/spec/suspend",value=True),
                       dict(op="replace",path="/spec/suspend",value=False)]
                answer=query("patch","job",name,"--type=json","-p",json.dumps(patch))
                print(stamp(),answer.strip(),flush=True)
                state="released"
            else:
                state="ready" if safe else "waiting for 8-day job"
        else:
            assert safe
            state="finished" if finished(after) else "released"
        states.append(state)
    save(OUT/"handoff.json",dict(time=stamp(),limit=8,initial=states[:4],after_eight_day_jobs=states[4:]))
    return states


def collect(plan):
    runs={r["run_id"]:r for r in plan["rows"]}
    selector="study="+plan["id"]+",app.kubernetes.io/part-of=tang-wildfire-v4-days"
    pods=json.loads(query("get","pods","-l",selector,"-o","json"))["items"]
    states=[]
    with ThreadPoolExecutor(8) as pool:
        for status,records in pool.map(scan,pods):
            states.append(status)
            for r in records:
                rid,split=r["run_id"],r["split"]
                assert r["id"]==plan["id"] and split in ("val","test")
                assert len(r["event_counts"])==(7 if split=="val" else 12)
                assert all(r[k]==v for k,v in runs[rid].items())
                f=OUT/split/(rid+".json")
                if f.exists():
                    assert read(f)==r,str(f)
                else:
                    save(f,r)
    save(OUT/"status.json",states)
    counts=[]
    for split in ("val","test"):
        found={p.stem for p in (OUT/split).glob("*.json")}
        assert found<=runs.keys()
        counts.append(len(found))
    print(stamp(),"validation/test",counts,"of",len(runs),flush=True)
    return counts


def drive(release):
    old=read(EIGHT/"plan.json")
    new=read(OUT/"plan.json")
    assert old["id"]==new["eight_id"]
    deadline=time.monotonic()+6*3600
    errors=0
    states=["waiting for cluster"]*4
    last_report=-1
    while time.monotonic()<deadline:
        try:
            states=resume_lanes(old["id"],new["id"],release)
            print(stamp(),states,flush=True)
            if not release:
                return
            if "released" in states or "finished" in states:
                counts=collect(new)
                if all(x in ("released","finished") for x in states):
                    if not (EIGHT/"results.json").exists():
                        import collect_v4
                        collect_v4.collect()
                    if counts[0]//12>last_report and counts[0]<159 and (EIGHT/"results.json").exists():
                        # Intermediate monitoring uses validation scores only.
                        p=Path(__file__).with_name("report_days_v4.py")
                        if p.exists():
                            code="import report_days_v4; report_days_v4.main(val_only=True)"
                            r=subprocess.run([sys.executable,"-B","-c",code],cwd=p.parent)
                            if r.returncode==0:
                                last_report=counts[0]//12
                if states==["finished"]*8:
                    if counts != [159,159]:
                        raise RuntimeError("Inspect incomplete jobs on the study PVC")
                    import report_days_v4
                    report_days_v4.main()
                    print(stamp(),"FINISHED",flush=True)
                    return
            errors=0
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired,json.JSONDecodeError) as exc:
            errors+=1
            print(stamp(),"Temporary collection failure",exc,flush=True)
            if errors>20:
                raise
        time.sleep(20 if any(x.startswith("waiting") for x in states) else 80)
    raise TimeoutError("Inspect study progress")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--release-and-watch",action="store_true")
    parser.add_argument("--generate-successors",action="store_true")
    args=parser.parse_args()
    if args.generate_successors:
        successors()
    else:
        drive(args.release_and_watch)
