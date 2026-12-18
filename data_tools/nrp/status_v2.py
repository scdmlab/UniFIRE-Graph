"""Read only the logs of this study. Keep a local copy of each verified result."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import re
import statistics
import subprocess
import datetime
import time
from deploy_v2 import ROOT, save


K=["kubectl","--context","nautilus","-n","scdmlab","--request-timeout=30s"]
PLAN=json.loads((ROOT/"plan.json").read_text())
KNOWN={r["run_id"]:r for r in PLAN["rows"]}


def process(p):
    name=p["metadata"]["name"]
    label=name.split(PLAN["plan_id"][:8]+"-")[-1]
    phase=p["status"]["phase"]
    if phase=="Pending":
        st=p["status"].get("containerStatuses",[{}])[0].get("state",{}).get("waiting",{})
        return [label,phase,st.get("reason","unscheduled"),st.get("message","")[:110]]
    proc=subprocess.run(K+["logs",name,"--timestamps","--tail=-1"],capture_output=True,encoding="utf8",errors="replace")
    if proc.returncode:
        return [label,phase,"ERROR",proc.stderr[:150]]
    raw=[line.split(" ",1) for line in proc.stdout.splitlines() if " " in line]
    lines=[s for t,s in raw]
    stamp=lambda t: datetime.datetime.fromisoformat(t.replace("Z","+00:00")).timestamp()
    ep=[]
    start=None
    for t,s in raw:
        if s.startswith("BEGIN "):
            ep=[]
            start=None
        if " step 1/" in s:
            start=stamp(t)
        if "/40 validation=" in s:
            ep.append(stamp(t))
    rate=((ep[-1]-ep[0])/(len(ep)-1) if len(ep)>1 else (ep[-1]-start if ep and start else None))
    gpu=next((s.split(" 2.6.")[0][4:] for s in lines if s.startswith("GPU ")), "?")
    util=[int(s.split(",")[0]) for s in lines if re.fullmatch(r"[0-9]+, [0-9]+",s)]
    times=[]
    for line in lines:
        if not line.startswith("RESULT "):
            continue
        _,key,encoded=line.split(" ",2)
        if key not in {"validation","records"}:
            raise ValueError(line[:40])
        d=json.loads(encoded)
        rid=d["run_id"]
        assert d["plan_id"]==PLAN["plan_id"] and all(d[k]==v for k,v in KNOWN[rid].items())
        if key=="records":
            assert len(d["events"])==12
        assert len(d["event_counts"])==7
        path=ROOT/key/(rid+".json")
        if path.exists():
            if json.loads(path.read_text())!=d:
                raise ValueError("Conflicting results: "+rid)
        else:
            save(path,d)
        times.append(round(d["elapsed"]))
    tail=next((s for s in reversed(lines) if not re.fullmatch(r"[0-9]+, [0-9]+",s)),"-")
    return [label,phase,gpu,"util",round(statistics.mean(util[-6:])) if util else "-",times,
            round(rate,2) if rate else None,tail[:140]]


def scan(phase, verbose):
    pods=json.loads(subprocess.check_output(K+["get","pods","-l",f"study={PLAN['plan_id']},phase={phase}","-o","json"]))["items"]
    print("PODS",dict(Counter(p["status"]["phase"] for p in pods)),flush=True)
    with ThreadPoolExecutor(7) as pool:
        status=list(pool.map(process,pods))
    print("DEVICE",dict(Counter(row[2] for row in status)),flush=True)
    for row in status:
        if (verbose and row[2]!="unscheduled") or row[1]=="Failed" or row[2]=="ERROR" or "Error" in row[-1]:
            print(*row,flush=True)
    n=0
    for key in ("validation","records"):
        n=len(list((ROOT/key).glob("*.json")))
        print(key,n,flush=True)
    save(ROOT/("status_"+phase+".json"),status)
    return status


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--brief",action="store_true")
    parser.add_argument("--until-training",action="store_true")
    opt=parser.parse_args()
    for _ in range(15 if opt.until_training else 1):
        st=scan("test" if opt.test else "train",not opt.brief)
        if not opt.until_training or any(r[1]=="Failed" or (len(r)>6 and r[6] and "/40 " in r[-1]) for r in st):
            break
        time.sleep(30)
