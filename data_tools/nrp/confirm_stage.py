"""Transfer only the 34 frozen five-day events to this study's private results PVC."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
import sys
import zlib
from five_common import read, write

HERE=Path(__file__).resolve().parent
O=HERE.parents[1]/"outputs"
OUT=O/"wildfire_v27_confirm_20261216"
OLD=O/"wildfire_five_20261215"
SHORT=O/"unified_wildfire_v6_review/short5"
K=["kubectl","--context","nautilus","-n","scdmlab","--request-timeout=120s"]
SERIES="wf-v27-confirm-20261216"
PVC="tang-"+SERIES
LABEL={"scdmlab/member":"tang","study-series":SERIES,"app.kubernetes.io/part-of":"tang-unified-wildfire"}
SELECT="scdmlab/member=tang,study-series="+SERIES
PREREG="c25c947aac75fe93f4f8e7f06920d89cb7b4fb8baac732c00e1b0d3275e6dc51"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def get(*args):
    data=subprocess.check_output(K+["get",*args,"-o","json"],timeout=135)
    return json.loads(data) if data.strip() else None

def create(doc,dry=False):
    subprocess.run(K+["create","-f","-"]+(["--dry-run=server"] if dry else []),
                   input=json.dumps(doc).encode(),check=True,timeout=150)

def guard():
    assert __debug__ and sha(OUT/"PREREG.md")==PREREG and read(OUT/"cpu_checks.json")["checks"]=="PASS"

def reader(ro):
    name=PVC+("-read" if ro else "-stage")
    tags=dict(LABEL,role="read" if ro else "stage")
    res={"cpu":"1","memory":"2Gi","ephemeral-storage":"1Gi"}
    image=read(OLD/"bundle.json")["items"][2]["spec"]["template"]["spec"]["containers"][0]["image"]
    spec=dict(automountServiceAccountToken=False,restartPolicy="Never",
        volumes=[dict(name="results",persistentVolumeClaim=dict(claimName=PVC,readOnly=ro))],
        containers=[dict(name="transfer",image=image,command=["sleep","900" if ro else "3600"],
        resources=dict(requests=res,limits=res),volumeMounts=[dict(name="results",mountPath="/results",readOnly=ro)])])
    q=SELECT+",role="+tags["role"]
    if not get("jobs","-l",q)["items"]:
        create(dict(apiVersion="batch/v1",kind="Job",metadata=dict(name=name,namespace="scdmlab",labels=tags),
            spec=dict(backoffLimit=0,activeDeadlineSeconds=1200 if ro else 3900,ttlSecondsAfterFinished=60,
                      template=dict(metadata=dict(labels=tags),spec=spec))))
    for _ in range(90):
        for pod in get("pods","-l",q)["items"]:
            if pod["status"]["phase"]=="Running":
                assert any(v.get("persistentVolumeClaim",{}).get("claimName")==PVC for v in pod["spec"]["volumes"])
                return pod["metadata"]["name"]
        time.sleep(5)
    raise RuntimeError("transfer pending")

def stage():
    guard()
    p=read(SHORT/"protocol.json")
    assert sha(SHORT/"manifest.json")==p["manifest"] and len(p["files"])==170
    files={k.replace(chr(92),"/"):v for k,v in p["files"].items()}
    files["manifest.json"]=p["manifest"]
    assert all(sha(SHORT/n)==h for n,h in files.items())
    assert len(read(SHORT/"manifest.json"))==34
    pvc=get("pvc",PVC,"--ignore-not-found")
    if not pvc:
        create(dict(apiVersion="v1",kind="PersistentVolumeClaim",metadata=dict(name=PVC,namespace="scdmlab",labels=LABEL),
            spec=dict(storageClassName="rook-cephfs-central",accessModes=["ReadWriteMany"],
                      resources=dict(requests=dict(storage="12Gi")))))
    else:
        assert LABEL.items()<=pvc["metadata"]["labels"].items()
    pod=reader(False)
    cmd=K+["exec","-i",pod,"--","python","-c"]
    script="""import sys,zlib,hashlib,json,pathlib
root=pathlib.Path('/results/short5')
buf=memoryview(zlib.decompress(sys.stdin.buffer.read()))
for name,size,sha in json.loads(sys.argv[1]):
    path=root/name
    assert root in path.resolve().parents
    path.parent.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(buf[:size]).hexdigest()==sha
    if not path.exists():
        tmp=path.with_suffix('.partial')
        tmp.write_bytes(buf[:size])
        tmp.replace(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    buf=buf[size:]
assert not buf
"""
    sent=0
    for root in sorted({str(Path(n).parent.as_posix()) for n in files}):
        batch=[(n,(SHORT/n).stat().st_size,h) for n,h in files.items() if Path(n).parent.as_posix()==root]
        packet=zlib.compress(b"".join((SHORT/n).read_bytes() for n,_,_ in batch),1)
        for i in range(3):
            try:
                subprocess.run(cmd+[script,json.dumps(batch)],input=packet,timeout=160,check=True)
                break
            except (subprocess.SubprocessError,OSError):
                if i==2: raise
        sent+=len(batch)
        print("verified",sent,root,flush=True)
    assert sent==171
    write(OUT/"staged.json",dict(pvc=PVC,protocol=sha(SHORT/"protocol.json"),files=files),True)

if __name__=="__main__":
    stage()
