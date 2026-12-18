"""Read-only NRP collector for the sealed five-seed queue. Never select a run by score."""
import argparse
from collections import Counter
import concurrent.futures as cf
import csv
from datetime import datetime,timezone
import json
import math
import re
import subprocess
import time

from five_common import OUT, read, write, units, targets, decode
from five_launch import K, SELECT, get, check
from five_report import generate, require
from five_view import generate_view

RAW=OUT/"packets"


def verify(p,rows,packet):
    row=packet["row"]
    run=row["run_id"]
    require(packet["id"]==p["id"] and row==rows[run],run+" metadata mismatch")
    require(packet["lane"] in range(8),run+" lane")
    if packet.get("flex_runner"):
        spec=flex_spec()
        require(packet["flex_runner"]==spec["sha"] and row["version"] in spec["versions"]
                and not row["parent"] and packet["gpu"].replace(" ","-") in spec["cards"]
                and packet["devices"][-1]["gpu"]==packet["gpu"]
                and packet["devices"][-1]["lane"]==packet["lane"],run+" unexpected independent worker")
    else:
        require("A100" in packet["gpu"] and not packet.get("ts_runner"),run+" unexpected GPU")
    require(len(packet["history"])==row["epochs"] and all(map(math.isfinite,packet["history"])),run+" history")
    require(math.isfinite(packet["elapsed"]) and packet["elapsed"]>0,run+" elapsed")
    require(re.fullmatch("[0-9a-f]{64}",packet["sha256"]),run+" checkpoint")
    require(set(packet["output"])==set(targets(p,row)),run+" outputs")
    if p.get("study")=="swin_pair":
        require(row["version"]=="swin_pair" and set(packet["sizes"].values())=={4}
                and "A100" in packet["gpu"] and row["epochs"]==40,run+" paired training mismatch")
    days={str(d) for d in p["days"]}
    require(set(packet["sizes"])==days and set(packet["sizes"].values())<={1,2,4},run+" batches")
    for byday in packet["output"].values():
        require(set(byday)==days,run+" histories")
    if not row["parent"]:
        require(packet["initial"] is None,run+" unexpected parent")
    else:
        require(re.fullmatch("[0-9a-f]{64}",packet["initial"]),run+" parent")
    return run


def flex_spec():
    from five_common import digest
    if not hasattr(flex_spec,"entry"):
        s=read(OUT/"flex.json")
        require(s["sha"]=="c69df33688fbab7e52b13502636d2c030210f0305e0b025621caca3025a2582a"
                and digest(s["cm"]["data"]["five_flex_worker.py"])==s["sha"]
                and s["id"]=="7b3bc38c6c45fdaf" and s["versions"]==[12,24,27,30,32,33],
                "Unexpected worker manifest")
        flex_spec.entry=s
    return flex_spec.entry


def expand(p,packets,unit_source=units):
    records=[]
    awaiting=[]
    ready=set()
    for row in unit_source(p):
        run=row["run_id"]
        if run not in packets:
            continue
        packet=packets[run]
        parent=row["parent"]
        if parent:
            if parent not in ready:
                awaiting.append(run)
                continue
            require(packet["initial"]==packets[parent]["sha256"],run+" initial checkpoint inconsistent")
        ready.add(run)
        if row["model"]=="v9.focus":
            raw=packet["output"]["v9.focus"]
            for key,views in packet["output"].items():
                for day,events in views.items():
                    for e,q in events.items():
                        n=7 if key.endswith(".raw") else 3
                        require(q[:n]==raw[day][e][:n],run+" calibration changed locked outputs "+key)
        for name,byday in packet["output"].items():
            for d,counts in byday.items():
                records.append(dict(model=name,id=p["id"],fold=row["fold"],seed=row["seed"],
                    split="oof" if row["fold"]>=0 else "val",days=int(d),epoch=row["epochs"],
                    run_id=run,checkpoint_sha256=packet["sha256"],event_counts=counts))
    return records,awaiting


def audit(out,rows,packets):
    """Source of truth for training coverage, including pretrain-only weights."""
    path=out/"fits.csv"
    tmp=path.with_suffix(".csv.tmp")
    with tmp.open("w",encoding="utf8",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["run_id","model","fold","seed","parent","epochs","status","gpu","lane","elapsed_seconds",
                         "checkpoint_sha256","initial_sha256","training_loss_at_end","micro_10_8_5_3_2_1",
                         "worker","general_device_attempts"])
        for run,r in rows.items():
            a=packets.get(run)
            fields=[r[k] for k in ("run_id","model","fold","seed","parent","epochs")]
            if not a:
                writer.writerow(fields+["pending"]+[""]*9)
                continue
            status="waiting for parent" if r["parent"] and r["parent"] not in packets else "received"
            writer.writerow(fields+[status,a["gpu"],a["lane"],round(a["elapsed"],3),a["sha256"],a["initial"],
                                    a["history"][-1]," ".join(str(a["sizes"][str(d)]) for d in (10,8,5,3,2,1)),
                                    "flex" if a.get("flex_runner") else "a100",
                                    json.dumps(a.get("devices",[]),separators=(",",":"))])
    tmp.replace(path)


def remote(pod):
    name=pod["metadata"]["name"]
    status=pod["status"]
    phase=status["phase"]
    lane=pod["metadata"]["labels"]["lane"]
    states=[x["state"] for x in status.get("containerStatuses",[])]
    s=dict(pod=name,lane=lane,phase=phase,reason=status.get("reason",""),last="",errors=[],done=0)
    s["pool"]=pod["metadata"]["labels"].get("pool","unknown")
    s["assigned"]=bool(pod["spec"].get("nodeName"))
    if phase=="Pending" or any("waiting" in st for st in states):
        s["reason"]=next((st["waiting"]["reason"] for st in states if "waiting" in st),"Scheduling")
        return s,[]
    args=K+["logs",name,"--tail=-1"]
    try:
        raw=subprocess.run(args,encoding="utf8",errors="replace",capture_output=True,timeout=90,check=True).stdout
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as ex:
        s["errors"].append("Log unavailable "+str(ex.stderr or ex)[:180])
        return s,[]
    incoming=[]
    for line in raw.splitlines():
        if line.startswith("PACK "):
            try:
                incoming.append(decode(line[5:]))
            except Exception as exc:
                s["errors"].append("Truncated packet "+str(exc)[:100])
        elif line.startswith(("INCOMPLETE ","Traceback (","RuntimeError","AssertionError","ValueError","ImportError","ModuleNotFoundError","OSError","KeyError")):
            s["errors"].append(line[:260])
        elif line.startswith(("EPOCH ","READY ","BEGIN ","RESUME ","CACHE_READY ","DONE ","GPU ","FINISHED ")):
            s["last"]=line[:160]
            if line.startswith("GPU "):
                s["gpu"]=line[:160]
    s["done"]=len(incoming)
    return s,incoming


def sync(local=False,extra=(),pair=False):
    if pair:
        from swin_pair_launch import check as load_plan, OUT as dest
        from swin_pair_units import units as unit_source
    else:
        load_plan,dest,unit_source=check,OUT,units
    p,*_=load_plan()
    rows={r["run_id"]:r for r in unit_source(p)}
    raw=dest/"packets"
    pods=[]
    packets={}
    added=set()
    raw.mkdir(parents=True,exist_ok=True)
    def insert(x,stored=None):
        run=verify(p,rows,x)
        if stored is not None:
            require(stored.stem==run,"Wrong packet filename")
        if run in packets:
            require(packets[run]==x,run+" conflicting packet")
        elif stored is None:
            added.add(run)
        packets[run]=x
    for f in raw.glob("*.json"):
        insert(read(f),f)
    for packet in extra:
        insert(packet)
    if not local:
        workers=get("pods","-l",SELECT+",study="+p["id"])["items"]
        workers=[pod for pod in workers if pod["metadata"]["labels"].get("lane") in list("01234567")]
        with cf.ThreadPoolExecutor(4) as workers_pool:
            for s,received in workers_pool.map(remote,workers):
                pods.append(s)
                for packet in received:
                    insert(packet)
    records,awaiting=expand(p,packets,unit_source)
    stats=generate(dest,p,records)
    for run in sorted(added):
        write(raw/(run+".json"),packets[run],True)
    audit(dest,rows,packets)
    counts=Counter(s["phase"] for s in pods)
    devices=Counter()
    for s in pods:
        pool="A100" if s["pool"]=="a100" else "通用卡"
        if s["phase"]=="Running" and "gpu" in s:
            gpu=s["gpu"].split(" 2.6.0")[0].removeprefix("GPU NVIDIA ").removeprefix("GeForce ")
            devices[gpu+" 运行中"]+=1
        elif s["phase"] in ("Pending","Running"):
            devices[pool+(" 启动中" if s["assigned"] else " 排队中")]+=1
    complete=len(rows)==len(packets) and not awaiting and stats["received"]==stats["expected"]
    info=dict(id=p["id"],at=datetime.now(timezone.utc).isoformat(),local=local,complete=complete,
              fits=len(packets),target=len(rows),new=len(added),**stats,awaiting=awaiting,counts=dict(counts),
              devices=dict(devices),seconds=round(sum(a["elapsed"] for a in packets.values()),2),
              gpu_fits=dict(Counter(a["gpu"] for a in packets.values())))
    print(json.dumps(info,ensure_ascii=False),flush=True)
    generate_view(dest,p,info)
    if not local:
        write(dest/"status.json",dict(**info,pods=pods))
        for s in pods:
            print(s["lane"],s["phase"],s["reason"],s["done"],s["last"],s["errors"][-3:],flush=True)
    return complete


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--local",action="store_true")
    cli.add_argument("--pair",action="store_true",help="Only the independent SwinUNETR-3D study")
    cli.add_argument("--watch",type=int,default=0,help="Minutes of read-only polling")
    a=cli.parse_args()
    deadline=time.monotonic()+a.watch*60
    while True:
        try:
            main_done=True if a.pair else sync(a.local)
            pair_done=sync(a.local,pair=True) if a.pair or (OUT/"swin_pair"/"registered.json").exists() else True
            if main_done and pair_done:
                break
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
            if not a.watch:
                raise
            print("connection interrupted",error,flush=True)
        if time.monotonic()>=deadline:
            break
        time.sleep(180)
