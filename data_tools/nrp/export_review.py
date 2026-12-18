"""Bring the specific locked weights needed by the 5-day supplemental review to this workspace."""
from launch_review import OUT,V6,read,save
from export_universal import K
import json,hashlib,subprocess,time,re

TARGET=OUT/"weights"
MODELS=((6,"plain"),(6,"self"),(6,"space"),(8,"message"),(9,"focus"))


def paths():
    items={}
    for version,kind in MODELS:
        folder=V6.parent/f"unified_wildfire_v{version}"
        p=read(folder/"plan.json")
        assert re.fullmatch("[a-f0-9]{16}",p["id"]) and p["seeds"]==[42,43,45]
        for seed in p["seeds"]:
            rid=f"{seed}_{kind}"
            rec=read(folder/"val"/f"{rid}_05.json")
            assert rec["run_id"]==rid and rec["id"]==p["id"]
            sha=rec["checkpoint_sha256"]
            if version>6:
                assert read(folder/"selection.json")["checkpoints"][rid]==sha
            f=f"{rid}.pt"
            items[f]=dict(path=f"/workspace/study-v{version}/{p['id']}/runs/{rid}/best.pt",
                          run_id=rid,id=p["id"],sha256=sha,epoch=rec["epoch"])
    return items


def fetch(control=False, last=False):
    TARGET.mkdir(exist_ok=True,parents=True)
    index=TARGET/("review_controls.json" if control else "selection.json")
    if control:
        from launch_review import ARMS
        p=read(OUT/"plan.json")
        assert p["id"]=="54a173fa5fa91499"
        files=read(index) if index.exists() else {}
        for kind in ARMS:
            for seed in (42,43,45):
                rid=f"{seed}_{kind}"
                rec=OUT/"val"/f"{rid}_05.json"
                if not rec.exists():
                    continue
                r=read(rec)
                assert (r["id"],r["run_id"],r["days"])==(p["id"],rid,5)
                d=dict(path=f"/workspace/study-v6-review/{p['id']}/runs/{rid}/best.pt",
                       run_id=rid,id=p["id"],sha256=r["checkpoint_sha256"],epoch=r["epoch"])
                assert files.setdefault(rid+".pt",d)==d
        assert set(files)<={f"{s}_{k}.pt" for s in (42,43,45) for k in ARMS}
        for f,d in files.items():
            assert d["path"]==f"/workspace/study-v6-review/{p['id']}/runs/{f[:-3]}/best.pt"
    else:
        files=paths()
        if index.exists():
            assert read(index)==files
    save(index,files)
    todo=[]
    for f,d in files.items():
        dest=TARGET/f
        if f.endswith("_space.pt") and not dest.exists():
            b=(V6/"selected"/("seed"+f[:2]+".pt")).read_bytes()
            assert hashlib.sha256(b).hexdigest()==d["sha256"]
            dest.write_bytes(b)
        if not dest.exists():
            todo.append(f)
        else:
            assert hashlib.sha256(dest.read_bytes()).hexdigest()==d["sha256"]
    final=[]
    if last:
        assert control
        for s in (42,43,45):
            for k in ("noarrival","af","ba","front"):
                f=f"{s}_{k}.pt"
                if f in files:
                    final.append(f)
    if not todo and not final:
        return
    job=read(V6.parent/"unified_wildfire_v5/verify.json")
    name="tang-wf6r-weights-"+str(int(time.time()))
    job["metadata"]["name"]=name
    for m in [job["metadata"],job["spec"]["template"]["metadata"]]:
        m["labels"]["app.kubernetes.io/part-of"]="tang-wildfire-v6-review"
        m["labels"]["phase"]="export"
    spec=job["spec"]["template"]["spec"]
    c,=spec["containers"]
    assert c["volumeMounts"][0]["readOnly"] and spec["volumes"][0]["persistentVolumeClaim"]["claimName"]=="tang-unified-wildfire-v1"
    c["command"]=["python","-B","-c","import time; time.sleep(240)"]
    job["spec"]["activeDeadlineSeconds"]=330
    subprocess.run(K+["create","-f","-"],input=json.dumps(job),text=True,check=True)
    for _ in range(35):
        pods=json.loads(subprocess.check_output(K+["get","pods","-l","job-name="+name,"-o","json"]))
        active=[x["metadata"]["name"] for x in pods["items"] if x["status"]["phase"]=="Running"]
        if active:
            break
        time.sleep(2)
    else:
        raise RuntimeError("Export pod did not start")
    for f in todo:
        b=subprocess.check_output(K+["exec",active[0],"--","cat",files[f]["path"]],timeout=55)
        assert hashlib.sha256(b).hexdigest()==files[f]["sha256"]
        (TARGET/f).write_bytes(b)
        print("Verified",f,len(b),flush=True)
    if final:
        import io,torch
        folder=OUT/"last40"/"weights"
        folder.mkdir(exist_ok=True,parents=True)
        metadata=folder/"index.json"
        info=read(metadata) if metadata.exists() else {}
        for f in final:
            dest=folder/f
            if dest.exists():
                assert hashlib.sha256(dest.read_bytes()).hexdigest()==info[f]["sha256"]
                continue
            path=files[f]["path"].removesuffix("best.pt")+"last.pt"
            assert path==f"/workspace/study-v6-review/{p['id']}/runs/{f[:-3]}/last.pt"
            b=subprocess.check_output(K+["exec",active[0],"--","cat",path],timeout=55)
            ck=torch.load(io.BytesIO(b),map_location="cpu",weights_only=True)
            assert (ck["run_id"],ck["protocol"],ck["epoch"])==(f[:-3],p["id"],40)
            info[f]=dict(path=path,sha256=hashlib.sha256(b).hexdigest(),epoch=40)
            save(metadata,info)
            dest.write_bytes(b)
            print("Verified final epoch",f,len(b),flush=True)


if __name__=="__main__":
    import sys
    fetch(control="--controls" in sys.argv,last="--last" in sys.argv)

