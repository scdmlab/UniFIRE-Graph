"""Recover a missing local packet after log rotation, only from the study's own result directory."""
import argparse
from copy import deepcopy
import json
import subprocess
import time

from five_launch import SELECT,K,PVC,check,get
from five_common import OUT,units
from five_sync import RAW,sync


def snapshot(p,runs,reader):
    selector=SELECT+",study="+p["id"]
    pod_list=get("pods","-l",selector)["items"]
    available=[]
    for pod in pod_list:
        if pod["status"]["phase"]!="Running" or "deletionTimestamp" in pod["metadata"]:
            continue
        s=pod["spec"]
        if any(v["name"]=="results" and v["persistentVolumeClaim"]["claimName"]==PVC for v in s["volumes"]):
            available.append(pod["metadata"]["name"])
    if not available and reader:
        name=PVC+"-reader-"+str(int(time.time()))
        p,_,_,jobs=check()
        spec=jobs[0]["spec"]["template"]["spec"]
        tags=deepcopy(jobs[0]["metadata"]["labels"])
        del tags["lane"]
        tags["pool"]="read-only"
        res={"cpu":"1","memory":"1Gi","ephemeral-storage":"1Gi"}
        job=dict(apiVersion="batch/v1",kind="Job",metadata=dict(name=name,namespace="scdmlab",labels=tags),
           spec=dict(backoffLimit=0,activeDeadlineSeconds=900,ttlSecondsAfterFinished=1800,
             template=dict(metadata=dict(labels=tags),spec=dict(automountServiceAccountToken=False,restartPolicy="Never",
              volumes=[dict(name="results",persistentVolumeClaim=dict(claimName=PVC,readOnly=True))],
              containers=[dict(name="reader",image=spec["containers"][0]["image"],command=["sleep","600"],
                        resources=dict(requests=res,limits=res),volumeMounts=[dict(name="results",mountPath="/results",readOnly=True)])]))))
        subprocess.run(K+["create","-f","-"],input=json.dumps(job),encoding="utf8",check=True,timeout=70)
        for _ in range(20):
            time.sleep(6)
            mine=get("pods","-l",selector+",job-name="+name)["items"]
            if len(mine)==1 and mine[0]["status"]["phase"]=="Running":
                return snapshot(p,runs,False)
        raise RuntimeError("Reader pending. No second reader needed.")
    if not available:
        raise RuntimeError("No running study pod. Use --reader only when a recovery is necessary.")
    pod=available[0]
    def query(*args):
        return subprocess.check_output(K+["exec",pod,"--",*args],encoding="utf8",timeout=80)
    root="/results/"+p["id"]+"/results/"
    names={n for n in query("ls","-1",root).splitlines() if n.endswith(".json")}
    assert names<={r+".json" for r in runs}
    missing=sorted(n for n in names if not (RAW/n).exists())
    print("durable",len(names),"recover",len(missing),flush=True)
    dec=json.JSONDecoder()
    packets=[]
    for i in range(0,len(missing),64):
        files=missing[i:i+64]
        raw=query("cat",*[root+n for n in files])
        for f in files:
            pkt,pos=dec.raw_decode(raw)
            assert f==pkt["row"]["run_id"]+".json" and pkt["id"]==p["id"]
            packets.append(pkt)
            raw=raw[pos:].lstrip()
        assert not raw
    return packets


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--pair",action="store_true",help="Only recover independent SwinUNETR-3D packets")
    cli.add_argument("--reader",action="store_true",help="If all workers are gone, mount only this study's results read-only on a temporary CPU job.")
    args=cli.parse_args()
    if args.pair:
        from swin_pair_launch import check,PVC,OUT
        from swin_pair_units import units
        RAW=OUT/"packets"
    p,*_=check()
    rows={u["run_id"] for u in units(p)}
    if not all((RAW/(r+".json")).is_file() for r in rows):
        found=snapshot(p,rows,args.reader)
        if found:
            sync(extra=found,pair=args.pair)
