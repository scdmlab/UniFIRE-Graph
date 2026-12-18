"""Read this new PVC. Watch mode also submits one sealed E2 rescore after all fits."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import subprocess
import time
import numpy as np
from confirm_stage import OUT,K,SELECT,PVC,get,reader,guard,sha
from five_common import read,write,identity,DAYS
from confirm_audit import TEST,SHORTIDS,save

CASES=["A_-2_42_v35.center","B_-2_1001_v6.space","B_-2_1001_v35.center"]
RAW=OUT/"packets"

def verify(p,row,x):
    assert x["id"]==p["id"] and x["row"]==row and "A100" in x["gpu"] and x["elapsed"]>0
    f=row["fold"]
    if row["phase"]=="diag":
        assert len(x["output"])==13 and "send_off" in x["output"]
        assert x["output"]["center"]==read(RAW/(row["source"]+".json"))["output"]["test" if f==-2 else "oof"]
        return
    assert len(x["losses"])==40 and np.isfinite(x["losses"]).all()
    assert all(len(x[k+"_sha256"])==64 for k in ("initial","final","evaluated","checkpoint"))
    if f==-2:
        assert x["epoch"] in [1,*range(2,41,2)] and x["path"]=="runs/"+row["run_id"]+"/best.pt"
        splits=dict(test=TEST,short=SHORTIDS,val=p["dev"])
    else:
        assert x["epoch"]==40 and x["evaluated_sha256"]==x["final_sha256"]
        splits=dict(val=p["dev"]) if f==-1 else dict(oof=p["folds"][f])
    assert splits.keys()==x["output"].keys()
    for sp,ids in splits.items():
        data=x["output"][sp]
        assert set(data)==set(map(str,[5] if sp=="short" else DAYS))
        support=None
        for g in data.values():
            assert sorted(g)==sorted(ids)
            a=np.asarray([g[e] for e in ids])
            assert a.shape==(len(ids),7,3) and a.min()>=0
            actual=a[...,0]+a[...,2]
            if support is None: support=actual
            assert np.array_equal(actual,support)
            if sp in ("val","oof"):
                assert actual.tolist()==[p["truth"][e][0] for e in ids]

def sync(local=False,watch=False):
    guard()
    p=read(OUT/"plan.json")
    assert p["id"]==identity(p)
    rows={r["run_id"]:r for r in p["rows"]}
    RAW.mkdir(exist_ok=True)
    ck=OUT/"checkpoints"
    ck.mkdir(exist_ok=True)
    root="/results/"+p["id"]+"/"
    pod=None
    status=read(OUT/"status.json") if (OUT/"status.json").exists() else {}
    if not local:
        pods=get("pods","-l",SELECT)["items"]
        jobs=[q for q in pods if q["metadata"]["labels"].get("study")==p["id"]]
        status.update(pods=dict(Counter(q["status"]["phase"] for q in jobs)),utc=datetime.now(timezone.utc).isoformat())
        available=[q for q in pods if q["status"]["phase"]=="Running" and not q["metadata"].get("deletionTimestamp")
                   and any(v.get("persistentVolumeClaim",{}).get("claimName")==PVC for v in q["spec"]["volumes"])]
        if available:
            pod=available[0]["metadata"]["name"]
        elif not status["pods"].get("Pending") and not status.get("complete"):
            pod=reader(True)
    def query(*cmd):
        return subprocess.check_output(K+["exec",pod,"--",*cmd],timeout=145)
    if pod:
        names=query("sh","-c",'if [ -d "$1" ]; then ls -1 "$1"; fi',"read",root+"results").decode().splitlines()
        missing=[n for n in names if n.endswith(".json") and not (RAW/n).exists()]
        assert all(n[:-5] in rows for n in missing)
        dec=json.JSONDecoder()
        for i in range(0,len(missing),24):
            batch=missing[i:i+24]
            raw=query("cat",*[root+"results/"+n for n in batch]).decode()
            for n in batch:
                x,pos=dec.raw_decode(raw)
                raw=raw[pos:].lstrip()
                verify(p,rows[n[:-5]],x)
                write(RAW/n,x,True)
            assert not raw
    packets={}
    for rid,r in rows.items():
        path=RAW/(rid+".json")
        if path.exists():
            x=read(path)
            verify(p,r,x)
            packets[rid]=x
    rescored=OUT/"e2_rescore"
    rescored.mkdir(exist_ok=True)
    if len(packets)==619 and pod:
        if watch:
            from confirm_rescore import launch
            launch()
        names=query("sh","-c",'if [ -d "$1" ]; then ls -1 "$1"; fi',"read",root+"e2_rescore").decode().splitlines()
        for n in names:
            if not n.endswith(".json") or (rescored/n).exists(): continue
            assert rows[n[:-5]]["model"]=="v35.valid"
            q=json.loads(query("cat",root+"e2_rescore/"+n))
            write(rescored/n,q,True)
    extra_count=0
    for rid,x in list(packets.items()):
        if x["row"]["model"]!="v35.valid": continue
        path=rescored/(rid+".json")
        if not path.exists(): continue
        q=read(path)
        assert q["id"]==p["id"] and q["row"]==rows[rid] and "A100" in q["gpu"]
        assert q["checkpoint_sha256"]==x["checkpoint_sha256"]
        assert q["output"]["10"]==x["output"]["oof"]["10"]
        packets[rid]=dict(x,output={"oof":q["output"]},rescore_gpu=q["gpu"])
        verify(p,rows[rid],packets[rid])
        extra_count+=1
    cases=[]
    for rid in CASES:
        f=ck/(rid+".pt")
        entry=dict(run_id=rid,epoch="",sha256="",file="checkpoints/"+f.name,status="pending")
        if rid in packets:
            x=packets[rid]
            if not f.exists() and pod:
                blob=query("cat",root+x["path"])
                assert hashlib.sha256(blob).hexdigest()==x["checkpoint_sha256"]
                f.write_bytes(blob)
            if f.exists():
                assert sha(f)==x["checkpoint_sha256"]
                import torch,five_models
                z=torch.load(f,map_location="cpu",weights_only=True)
                assert (z["protocol"],z["run_id"],z["epoch"])==(p["id"],rid,x["epoch"])
                five_models.build(rows[rid]["version"],rows[rid]["kind"]).load_state_dict(z["model"],strict=True)
                entry.update(epoch=z["epoch"],sha256=sha(f),status="verified")
        cases.append(entry)
    save("checkpoints.csv",cases)
    status.update(id=p["id"],received=len(packets),stages={s:sum(q["row"]["phase"]==s for q in packets.values()) for s in ("A","B","C","diag","E")},
                  e2_rescored=extra_count,complete=len(packets)==619 and extra_count==25 and all(r["status"]=="verified" for r in cases))
    write(OUT/"status.json",status)
    print(status,flush=True)
    fields="run_id phase model seed fold".split()
    extra="gpu lane node pod torch elapsed wall_seconds params initial_sha256 final_sha256 evaluated_sha256 checkpoint_sha256 path epoch selection rescore_gpu".split()
    save("fits.csv",[dict({k:r[k] for k in fields},status="received" if rid in packets else "outstanding",
        **{k:packets.get(rid,{}).get(k,"") for k in extra}) for rid,r in rows.items() if r["phase"]!="diag"])
    save("incomplete.csv",[{k:r[k] for k in fields} for rid,r in rows.items() if rid not in packets],fields)
    from confirm_report import generate
    generate(p,{k:v for k,v in packets.items() if v["row"]["model"]!="v35.valid" or "rescore_gpu" in v},status)
    return status["complete"]

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--local",action="store_true")
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    while True:
        try:
            if sync(args.local,args.watch): break
        except (subprocess.SubprocessError,OSError) as e:
            if not args.watch: raise
            print(type(e).__name__,str(e)[:420],flush=True)
        if not args.watch: break
        time.sleep(180)
