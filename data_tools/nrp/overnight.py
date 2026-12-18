"""Reproducible, validation-only NRP runs on the existing wildfire PVC.

Each new round has its own source, hypothesis, config map, output directory and
lock namespace. The next round is designed after the previous report is read.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

import numpy as np
from launch_v3 import HERE, read, save
from collect_windows import query, scan
from report_v5 import validate

ROOT=HERE.parents[1]/"outputs"
REFERENCE=ROOT/"unified_wildfire_v14"
RUN=ROOT/"wildfire_night_20261215"
NS="scdmlab"
K=["kubectl","--context","nautilus","-n",NS,"--request-timeout=45s"]
END=datetime.fromisoformat("2026-12-15T09:12:00-06:00")


def output(v):
    return ROOT/f"unified_wildfire_v{v}"


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


def load_plan(v):
    plan=read(output(v)/"plan.json")
    body={k:t for k,t in plan.items() if k not in ("id","plan_id")}
    assert sha(json.dumps(body,sort_keys=True))[:16]==plan["plan_id"]==plan["id"]
    assert plan["version"]==v and plan["days"]==[10,8,5,3,2,1] and plan["seeds"]==[42,43,45]
    return plan


def immutable(path,data):
    if path.exists():
        if read(path)!=data:
            raise ValueError(f"Existing study differs at {path}. Use a new version.")
    else:
        save(path,data)


def smoke(v,config):
    import torch
    from universal_v8 import Universal as Message
    Model=importlib.import_module(f"universal_v{v}").Universal
    torch.set_num_threads(2)
    torch.manual_seed(42)
    reference=Message("message").eval()
    counts=set()
    for d in (1,2,3,5,8,10):
        x=torch.rand(2,d,8,32,40)
        terrain=torch.rand(2,3,32,40)
        with torch.no_grad():
            y=reference(x,terrain).float()
        for k in config["arms"]:
            torch.manual_seed(42)
            model=Model(k,reference.state_dict())
            counts.add((sum(p.numel() for p in model.parameters()),
                        sum(p.numel() for p in model.parameters() if p.requires_grad)))
            assert {id(p) for p in model.parameters() if p.requires_grad}=={
                id(p) for p in model.residual.parameters() if p.requires_grad}
            opt=torch.optim.AdamW(model.residual.parameters(),lr=config["lr"])
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                z=model(x,terrain)
                assert z.shape==y.shape and torch.isfinite(z).all()
                if not step:
                    torch.testing.assert_close(z,y)
                fixed=config["frozen_channels"]
                assert torch.equal(z[:,fixed],y[:,fixed])
                z.float().square().mean().backward()
                assert all(p.grad is None for p in model.base.parameters())
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.residual.parameters()
                           if p.requires_grad)
                opt.step()
    assert len(counts)==1
    params,trained=counts.pop()
    print("All lengths and arms passed initial identity, two backward passes, protected outputs.",params,trained)
    return params,trained


def prepare(v,lanes,*,seal=True):
    assert 15<=v<100 and 1<=lanes<=8
    if v>15 and seal:
        assert (output(v-1)/"decision.json").exists() and (output(v-1)/"analysis_zh.md").is_file()
    spec=read(HERE/f"design_v{v}.json")
    assert set(spec)=={"train","target","hypothesis","arms","epochs","lr","frozen_channels"} or (
        set(spec)=={"train","target","hypothesis","arms","epochs","lr","frozen_channels","extra_files"})
    assert spec["arms"][:2]==["node","uniform"] and len(set(spec["arms"]))==len(spec["arms"])>=3
    assert all(re.fullmatch("[a-z][a-z0-9_]*",a) for a in spec["arms"])
    assert 1<=spec["epochs"]<=40 and .000001<=spec["lr"]<=.01
    assert set(spec["frozen_channels"])<=set(range(7))
    template=read(REFERENCE/"val.json")
    cm,*jobs=template["items"]
    data=cm["data"]
    src=json.loads(data.pop("plan.json"))
    assert src==read(REFERENCE/"plan.json") and src["id"]=="235f704eaf017ad7"
    assert {n:sha(s) for n,s in data.items()}==src["files"]
    for n in ("universal_v12.py","universal_v14.py"):
        del data[n]
    worker=data.pop("worker_v14.py")
    assert worker.count("study-v14")==1 and worker.count("universal_v14")==1
    worker=worker.replace("study-v14",f"study-v{v}").replace("universal_v14",f"universal_v{v}")
    worker=worker.replace('assert phase in ("val","test")','assert phase=="val"')
    assert 'assert phase=="val"' in worker
    if v==23:
        # Use exactly V20's worker apart from the study ID, model import
        # and the intervention declared in AF_SCHEDULE.md.
        original=read(output(20)/"val.json")["items"][0]["data"]
        assert worker==original["worker_v20.py"].replace("study-v20","study-v23").replace(
            "universal_v20","universal_v23")
        assert worker.count("        model.train()")==1
        assert worker.count("        schedule.step()")==1
        worker=worker.replace("        model.train()",
            "        model.set_epoch(epoch)\n        model.train()")
        worker=worker.replace("        schedule.step()",'''        schedule.step()
        active_digest=model.active_digest()
        if epoch>2:
            assert active_digest==history[1]["active_digest"]
            assert all(w.grad is None and not w.requires_grad for w in model.residual.active.parameters())
        if epoch in (2,12):
            print("AF_DIGEST",rid,epoch,active_digest,flush=True)''')
        assert worker.count("rec = dict(epoch=epoch, loss=")==1
        worker=worker.replace("rec = dict(epoch=epoch, loss=",
                              "rec = dict(epoch=epoch, active_digest=active_digest, loss=")
        anchor='checkpoint_sha256=sha, selection_score=state["metric"]'
        assert worker.count(anchor)==1
        worker=worker.replace(anchor,anchor+''',
                                      af_epoch2=history_af[1]["active_digest"],
                                      af_epoch12=history_af[11]["active_digest"]''')
        anchor='            sha = digest(folder / "best.pt")'
        assert worker.count(anchor)==1
        worker=worker.replace(anchor,anchor+'''
            history_af=json.loads((folder/"history.json").read_text())
            assert len(history_af)==12
            assert len({h["active_digest"] for h in history_af[1:]})==1''')
    data[f"worker_v{v}.py"]=worker
    for name in [f"universal_v{v}.py", *spec.get("extra_files",[])]:
        assert name not in data and re.fullmatch(r"[a-z][a-z0-9_]*\.py",name)
        data[name]=(HERE/name).read_bytes().decode()
    for name,value in data.items():
        if name.endswith(".py"):
            compile(value,name,"exec")
    for mod in ("universal_v8.py","universal_v6.py","evidence_v6.py","graph_v2.py"):
        assert data[mod]==(HERE/mod).read_bytes().decode()
    if v==23:
        for mod in spec["extra_files"]:
            assert data[mod]==original[mod]
    params,trained=smoke(v,spec)
    p={k:src[k] for k in ("original","days","seeds","schedule","reference","initial","validate_every")}
    p.update(spec)
    p.update(version=v,params=params,trainable=trained,lanes=lanes,
             rows=[dict(seed=s,kind=k,run_id=f"{s}_{k}",base="bce_dice",physics="arrival",aug="d4")
                   for s in p["seeds"] for k in p["arms"]],
             files={n:sha(t) for n,t in data.items()})
    p["id"]=p["plan_id"]=sha(json.dumps(p,sort_keys=True))[:16]
    data["plan.json"]=json.dumps(p)
    name=f"tang-wfv{v}-{p['id'][:10]}-val"
    labels={"scdmlab/member":"tang","app.kubernetes.io/part-of":f"tang-wildfire-v{v}",
            "study":p["id"],"phase":"val","night":"wf-20261215"}
    assert cm["immutable"]
    cm["metadata"]=dict(name=name,namespace=NS,labels=labels)
    from copy import deepcopy
    template["items"]=[cm]
    for i in range(lanes):
        j=deepcopy(jobs[i%len(jobs)])
        meta=dict(labels,lane=str(i),pool="a100")
        j["metadata"]=dict(namespace=NS,name=f"{name}-{i}",labels=meta)
        t=j["spec"]["template"]
        t["metadata"]["labels"]=meta
        pod=t["spec"]
        pod["volumes"][1]["configMap"]["name"]=name
        assert pod["volumes"][0]["persistentVolumeClaim"]["claimName"]=="tang-unified-wildfire-v1"
        c,=pod["containers"]
        assert all(r["nvidia.com/a100"]=="1" for r in c["resources"].values())
        assert {e["name"]:e.get("value") for e in c["env"]}["PHASE"]=="val"
        for e in c["env"]:
            if e["name"]=="LANE":
                e["value"]=str(i)
        c["command"]=["python","-u","-B",f"/study/worker_v{v}.py"]
        j["spec"]["activeDeadlineSeconds"]=2700
        template["items"].append(j)
    if not seal:
        return p,template
    out=output(v)
    immutable(out/"plan.json",p)
    immutable(out/"val.json",template)
    print(name,len(p["rows"]),"runs",lanes,"lanes")


def submit(v):
    out=output(v)
    p=load_plan(v)
    if (out/"submitted.json").exists() or (out/"decision.json").exists():
        raise RuntimeError("Already submitted. Use collect.")
    minutes=(END-datetime.now(timezone.utc)).total_seconds()/60
    if minutes<25 or (v==34 and minutes<=37):
        raise RuntimeError("Nightly submission period ended.")
    bundle=read(out/"val.json")
    cm,*jobs=bundle["items"]
    assert json.loads(cm["data"]["plan.json"])==p
    assert {n:sha(t) for n,t in cm["data"].items() if n!="plan.json"}==p["files"]
    assert len(jobs)==p["lanes"] and 1<=len(jobs)<=8
    for j in jobs:
        assert j["metadata"]["namespace"]==NS and j["metadata"]["labels"]["study"]==p["id"]
        pod=j["spec"]["template"]["spec"]
        c,=pod["containers"]
        assert c["command"]==["python","-u","-B",f"/study/worker_v{v}.py"]
        assert c["resources"]["limits"]["nvidia.com/a100"]=="1"
        # Five-fold studies contain 30 or 45 full fits, or 60 residual fits.
        cap=5400 if v in (21,22,25,26,29,31,34) and len(p.get("folds",[]))==5 else 2700
        j["spec"]["activeDeadlineSeconds"]=min(cap,int(minutes*60)-180)
    active=json.loads(query("get","pods","-l","scdmlab/member=tang",
                           "--field-selector=status.phase!=Succeeded,status.phase!=Failed","-o","json"))["items"]
    busy=0
    for item in active:
        if item["metadata"]["labels"].get("night")=="wf-20261215":
            raise RuntimeError("Night experiment still active. Collect it first.")
        for c in item["spec"]["containers"]:
            busy+=sum(int(n) for k,n in c.get("resources",{}).get("limits",{}).items()
                      if k.startswith("nvidia.com/"))
    quota=json.loads(query("get","resourcequota","a100-limit","-o","json"))["status"]
    key="requests.nvidia.com/a100"
    available=min(8-busy,int(quota["hard"][key])-int(quota["used"].get(key,0)))
    if available<len(jobs):
        raise RuntimeError(f"Need {len(jobs)} available slots, have {available}.")
    current=json.loads(query("get","jobs","-l","night=wf-20261215","-o","json"))["items"]
    if any(j["metadata"]["labels"]["study"]==p["id"] or
           (not j["spec"].get("suspend") and not j.get("status",{}).get("succeeded")
            and not j.get("status",{}).get("failed")) for j in current):
        raise RuntimeError("Existing or incomplete overnight job. Inspect before retrying.")
    subprocess.run(K+["create","-f","-"],input=json.dumps(bundle),text=True,check=True,timeout=110)
    immutable(out/"submitted.json",dict(id=p["id"],utc=datetime.now(timezone.utc).isoformat(),
              jobs=[j["metadata"]["name"] for j in jobs],deadline=jobs[0]["spec"]["activeDeadlineSeconds"]))


def collect(v):
    p=load_plan(v)
    out=output(v)
    days=p["days"]
    rows={r["run_id"]:r for r in p["rows"]}
    manifest=read(ROOT/"nrp_unified_wildfire_v1/input/manifest.json")
    events=sorted(manifest["val"])
    assert len(events)==7
    anchor=read(ROOT/"unified_wildfire_v8/val/42_message_10.json")
    truth=np.asarray([anchor["event_counts"][e] for e in events])
    support=truth[...,0]+truth[...,2]
    records,stamps,active_digests={},{},{}
    def verify(r,path=None):
        rid,d=r["run_id"],r["days"]
        dest=out/"val"/f"{rid}_{d:02d}.json"
        assert r["id"]==p["id"] and r["split"]=="val" and d in days and rid in rows
        if v==23:
            assert re.fullmatch("[0-9a-f]{64}",r["af_epoch2"]) and r["af_epoch2"]==r["af_epoch12"]
            assert active_digests.setdefault(rid,r["af_epoch2"])==r["af_epoch2"]
        assert all(r[k]==value for k,value in rows[rid].items())
        assert path is None or path==dest
        stamp=(r["epoch"],r["checkpoint_sha256"],r["selection_score"])
        assert 1<=stamp[0]<=p["epochs"] and (stamp[0]==1 or stamp[0]%p["validate_every"]==0)
        assert re.fullmatch("[0-9a-f]{64}",stamp[1]) and stamps.setdefault(rid,stamp)==stamp
        validate(r,events,support)
        assert records.setdefault((rid,d),r)==r
        if path is None and not dest.exists():
            save(dest,r)
    for f in (out/"val").glob("*.json"):
        verify(read(f),f)
    selector=f"night=wf-20261215,study={p['id']},phase=val,scdmlab/member=tang"
    pods=json.loads(query("get","pods","-l",selector,"-o","json"))["items"]
    states=[]
    with ThreadPoolExecutor(4) as pool:
        for state,results in pool.map(scan,pods):
            for r in results:
                verify(r)
            states.append(state)
            print(state["pod"],state["phase"],state.get("gpu",""),state.get("latest",""),flush=True)
    save(out/"status_val.json",states)
    for rid,stamp in stamps.items():
        if all((rid,d) in records for d in days):
            scores=[records[rid,d]["score"] for d in days]
            assert math.isclose(.75*sum(scores)/len(scores)+.25*scores[0],stamp[2],abs_tol=1e-7)
    print(f"{len(records)}/{len(rows)*len(days)} records",flush=True)
    if len(records)==len(rows)*len(days):
        if v==24:
            from report_v24 import main
        elif v==27:
            from report_v27 import main
        elif v==30:
            from report_v30 import main
        elif v==32:
            from report_v32 import main
        elif v==33:
            from report_v33 import main
        else:
            from report_overnight import main
        main(v)
        return True
    if not any(s["phase"] in ("Pending","Running") for s in states):
        raise RuntimeError("Incomplete, no active workers. Inspect logs and resume only missing work.")
    return False


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("prepare","submit","collect"))
    ap.add_argument("version",type=int)
    ap.add_argument("--lanes",type=int,default=3)
    ap.add_argument("--watch",action="store_true")
    a=ap.parse_args()
    if a.action=="prepare":
        prepare(a.version,a.lanes)
    elif a.action=="submit":
        submit(a.version)
    else:
        while not collect(a.version) and a.watch:
            time.sleep(30)
