"""Repair a mixed-device panel by rerunning all, and only, the four 3090 runs.

Original study, model, optimizer, manifest and seed order are unchanged. Results
are never edited. Preserve the original 108 records and assemble a separate
all-A100 panel from intact records with full row-level provenance.
"""
import argparse
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from overnight import ROOT,END,K,NS,output,load_plan,read,immutable,query,scan,save,sha

src=output(18)
dst=ROOT/"unified_wildfire_v18_a100"
p=load_plan(18)
repeats=("42_absorb","42_both","43_absorb","45_burn")
study=p["id"]+"-a100"
selector="night=wf-20261215,scdmlab/member=tang,phase=val,study="+study
prefix="tang-wfv18-"+p["id"][:10]+"-matched"


def audit():
    fixed={}
    changes=[0,0,0]
    for row in p["rows"]:
        rid=row["run_id"]
        for d in p["days"]:
            name=f"{rid}_{d:02d}.json"
            x=read(src/"val"/name)
            y=read(output(8)/"val"/f"{row['seed']}_message_{d:02d}.json")
            assert x["id"]==p["id"] and x["split"]=="val" and x["days"]==d
            assert all(x[key]==v for key,v in row.items())
            diffs=[sum(x["event_counts"][e][i]!=vals[i] for e,vals in y["event_counts"].items()) for i in range(3)]
            assert (rid in repeats)==("3090" in x["gpu"])==bool(sum(diffs))
            changes=[a+b for a,b in zip(changes,diffs)]
            if rid not in repeats:
                assert "A100" in x["gpu"]
                fixed[name]=x
    assert len(fixed)==84 and changes==[89,117,83]
    immutable(dst/"plan.json",p)
    immutable(dst/"device_audit.json",dict(protocol=p["id"],original=src.name,rerun_ids=list(repeats),
              frozen_triplets_different=changes,retained_runs=14,criterion="Every 3090 run is replaced in full, before ranking."))
    for name,r in fixed.items():
        immutable(dst/"val"/name,r)


def submit():
    assert not (dst/"submitted.json").exists()
    minutes=(END-datetime.now(timezone.utc)).total_seconds()/60
    assert minutes>25
    cm,*jobs=read(src/"val.json")["items"]
    deployed=json.loads(query("get","configmap",cm["metadata"]["name"],"-o","json"))
    assert deployed["immutable"] and deployed["data"]==cm["data"]
    assert deployed["metadata"]["labels"]["night"]=="wf-20261215"
    assert json.loads(cm["data"]["plan.json"])==p
    assert all(sha(cm["data"][k])==h for k,h in p["files"].items())
    assert not json.loads(query("get","jobs","-l",selector,"-o","json"))["items"]
    active=json.loads(query("get","pods","-l","scdmlab/member=tang",
                            "--field-selector=status.phase!=Succeeded,status.phase!=Failed","-o","json"))["items"]
    busy=sum(int(n) for pod in active for c in pod["spec"]["containers"]
             for k,n in c["resources"]["limits"].items() if k.startswith("nvidia.com/"))
    assert not any(pod["metadata"]["labels"].get("night")=="wf-20261215" for pod in active)
    quota=json.loads(query("get","resourcequota","a100-limit","-o","json"))["status"]
    q="requests.nvidia.com/a100"
    assert min(8-busy,int(quota["hard"][q])-int(quota["used"].get(q,0)))>=4
    wrapper="""import sys
sys.path.insert(0,'/study')
import worker_v18 as w
from pathlib import Path
c,p,manifest=w.init()
assert 'A100' in w.torch.cuda.get_device_name()
assert p['id']==%r
p['rows']=[r for r in p['rows'] if r['run_id'] in %r]
assert len(p['rows'])==4
w.ROOT=Path('/workspace/v18-a100-replay')
w.worker(c,p,manifest)
"""%(p["id"],repeats)
    compile(wrapper,"replay","exec")
    jobs=jobs[:4]
    for i,j in enumerate(jobs):
        assert j["metadata"]["namespace"]==NS
        j["metadata"]["name"]=f"{prefix}-{i}"
        t=j["spec"]["template"]
        for meta in (j["metadata"],t["metadata"]):
            assert meta["labels"]["night"]=="wf-20261215" and meta["labels"]["scdmlab/member"]=="tang"
            meta["labels"]["study"]=study
        c,=t["spec"]["containers"]
        assert c["resources"]["limits"]["nvidia.com/a100"]=="1"
        c["command"]=["python","-B","-u","-c",wrapper]
        j["spec"]["activeDeadlineSeconds"]=min(1800,int(minutes*60)-180)
    obj=dict(apiVersion="v1",kind="List",items=jobs)
    immutable(dst/"matched_jobs.json",obj)
    subprocess.run(K+["create","-f","-"],input=json.dumps(obj),text=True,check=True,timeout=90)
    immutable(dst/"submitted.json",dict(utc=datetime.now(timezone.utc).isoformat(),selector=selector,
                                         root="/workspace/v18-a100-replay/study-v18/"+p["id"]))


def collect():
    from report_overnight import main
    states=[]
    pods=json.loads(query("get","pods","-l",selector,"-o","json"))["items"]
    with ThreadPoolExecutor(4) as pool:
        for status,results in pool.map(scan,pods):
            states.append(status)
            print(status["pod"],status["phase"],status.get("latest",""))
            for r in results:
                assert r["run_id"] in repeats and r["days"] in p["days"] and r["id"]==p["id"]
                assert r["split"]=="val" and "A100" in r["gpu"]
                row,=[item for item in p["rows"] if item["run_id"]==r["run_id"]]
                assert all(r[k]==v for k,v in row.items())
                immutable(dst/"val"/f"{r['run_id']}_{r['days']:02d}.json",r)
    save(dst/"status_val.json",states)
    n=len(list((dst/"val").glob("*.json")))
    print(n,"/108 matched records, including 84 unchanged originals.")
    if n!=108:
        return
    summary=main(18,dst)
    for kind in ("node","uniform","burn"):
        for seed in (42,43,45):
            for d in p["days"]:
                key=f"{seed}_{kind}_{d:02d}.json"
                a,b=(read(f/"val"/key) for f in (output(17),dst))
                assert a["event_counts"]==b["event_counts"] and a["epoch"]==b["epoch"],key
    summary["source_panel"]=dst.name
    summary["hardware_repeat"]=read(dst/"device_audit.json")
    immutable(src/"decision.json",summary)
    print("All 54 shared V17 controls reproduced on A100.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["audit","submit","collect"])
    args=cli.parse_args()
    audit()
    if args.action=="submit": submit()
    if args.action=="collect": collect()
