"""One finite run: collect train results, freeze validation picks, test, summarize.

This is a local client. All training and evaluation Jobs release their own GPU.
Restarting this client reuses the frozen plan, checkpoints and completed results.
"""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from deploy_v2 import DEP, ROOT, GPU_CAP
from select_v2 import choose
from status_v2 import K, PLAN, scan


def script(name,*args):
    subprocess.run([sys.executable,"-B",str(Path(__file__).with_name(name)),*args],check=True)


def test_slots(items):
    # A training Job that has yet to acquire a GPU still reserves its slot.
    # Only hand over slots after the corresponding Job has finally exited.
    prefix="tang-wfv2-"+PLAN["plan_id"][:8]+"-"
    remaining=set(range(GPU_CAP))
    for job in items:
        if any(c["type"] in ("Complete","Failed") and c["status"]=="True"
               for c in job.get("status",{}).get("conditions",[])):
            continue
        name=job["metadata"]["name"]
        if name not in {prefix+f"primary-{i:02}" for i in range(GPU_CAP)}:
            raise RuntimeError("Unknown active training Job: "+name)
        remaining.discard(int(name[-2:]))
    return remaining


def run_test():
    for _ in range(60):
        active=json.loads(subprocess.check_output(K+["get","jobs","-l",
            "study="+PLAN["plan_id"]+",phase=train","-o","json"]))["items"]
        free=test_slots(active)
        if free:
            break
        time.sleep(5)
    else:
        raise RuntimeError("No training slots have been released.")
    script("deploy_v2.py","holdout",str(GPU_CAP),"--phase","test","--a100",str(GPU_CAP))
    jobs=json.loads((DEP/"holdout.json").read_text())["items"]
    assert len(jobs)==GPU_CAP+1
    for obj in jobs:
        name=obj["metadata"]["name"]
        assert obj["metadata"]["namespace"]=="scdmlab"
        assert name.startswith("tang-wfv2-"+PLAN["plan_id"][:8]+"-")
        if obj["kind"]=="Job":
            if int(name[-2:]) not in free:
                continue
            spec=obj["spec"]["template"]["spec"]
            assert len(spec["containers"])==1
            for resources in spec["containers"][0]["resources"].values():
                assert {k:v for k,v in resources.items() if k.startswith("nvidia.com/")}=={"nvidia.com/a100":"1"}
        response=subprocess.run(K+["create","-f","-"],input=json.dumps(obj).encode(),capture_output=True)
        if response.returncode:
            err=response.stderr.decode(errors="replace")
            if "AlreadyExists" not in err and not ("exceeded quota" in err and "a100" in err):
                raise RuntimeError(err[:600])
            print(err[:190],flush=True)
        else:
            print(response.stdout.decode().strip(),flush=True)


def monitor(phase,names,deadline):
    target=ROOT/("validation" if phase=="train" else "records")
    errors=0
    while time.monotonic()<deadline:
        actual={f.stem for f in target.glob("*.json")}
        if actual==names:
            return
        if not actual<=names:
            raise ValueError("Unplanned records: "+str(actual-names))
        print(datetime.now().isoformat(timespec="seconds"),phase,len(actual),"/",len(names),flush=True)
        try:
            state=scan(phase,False)
            errors=0
        except (OSError,subprocess.CalledProcessError,subprocess.TimeoutExpired,json.JSONDecodeError) as exc:
            errors+=1
            if errors>=8:
                raise
            print("Transient collection failure",exc,flush=True)
            time.sleep(45)
            continue
        active=[r for r in state if r[1]=="Running" and len(r)>6 and "/40 validation=" in r[-1]]
        if active:
            print("Epoch rates:",[(r[0],r[6]) for r in active],flush=True)
        left=len(names-{f.stem for f in target.glob("*.json")})
        if left==0:
            return
        if not any(r[1] in ("Pending","Running") for r in state):
            raise RuntimeError("Workers exited with missing results: "+str(left))
        time.sleep(95 if phase=="train" and left>max(8,len(active)+1) else 25)
    raise TimeoutError("Inspect current worker status and resume from saved results")


if __name__=="__main__":
    monitor("train",{r["run_id"] for r in PLAN["rows"]},time.monotonic()+4*3600)
    sel=choose(ROOT)
    if not all((ROOT/"records"/(n+".json")).exists() for n in sel["selected"]):
        run_test()
        monitor("test",set(sel["selected"]),time.monotonic()+3600)
    script("report_v2.py")
    print("FINISHED",PLAN["plan_id"],flush=True)
