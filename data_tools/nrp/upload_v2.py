"""Send only pre-verified TS-SatFire event archives to our NRP restore Job."""
import concurrent.futures
import hashlib
import json
import subprocess
import tarfile
import time
from pathlib import Path

SRC = Path("outputs/nrp_unified_wildfire_v1/input/events")
K = ["kubectl","--context","nautilus","-n","scdmlab"]
REMOTE = """
import tarfile,sys,pathlib,hashlib,os,json
incoming=pathlib.Path("/workspace/study-v2/incoming")
sha=json.loads(pathlib.Path("/workspace/inbox/upload.sha256.json").read_text())
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as t:
    for entry in t:
        name=entry.name
        assert name==pathlib.Path(name).name and name.endswith('.zip') and entry.isfile()
        digest=sha['events/'+name]
        dest=incoming/name
        temp=incoming/(name+'.tmp'+str(os.getpid()))
        h=hashlib.sha256()
        with t.extractfile(entry) as f, temp.open('wb') as o:
            while b:=f.read(1048576):
                h.update(b)
                o.write(b)
        assert h.hexdigest()==digest
        os.replace(temp,dest)
        print(name,flush=True)
"""


def target():
    result = subprocess.check_output(K+["get","pods","-l","job-name=tang-wfv2-restore-1214","-o","json"])
    return next(p["metadata"]["name"] for p in json.loads(result)["items"]
                if p["status"]["phase"]=="Running" and p["metadata"]["name"].startswith("tang-wfv2-restore-1214-"))


def send(paths):
    for attempt in range(4):
        try:
            pod=target()
            with subprocess.Popen(K+["exec","-i",pod,"--","python","-c",REMOTE],stdin=subprocess.PIPE) as proc:
                with tarfile.open(fileobj=proc.stdin, mode="w|", bufsize=256*1024) as tar:
                    for path in paths:
                        tar.add(path,arcname=path.name)
                proc.stdin.close()
                if proc.wait(timeout=120)==0:
                    return
        except (OSError,subprocess.SubprocessError,StopIteration) as exc:
            print("Retrying",str(exc)[:120],flush=True)
        time.sleep(2)
    raise RuntimeError(paths)


if __name__=="__main__":
    checks=json.loads((SRC.parents[1]/"upload.sha256.json").read_text())
    files=sorted(SRC.glob("*.zip"), key=lambda p:-p.stat().st_size)
    assert len(files)==59
    for p in files:
        assert hashlib.sha256(p.read_bytes()).hexdigest()==checks["events/"+p.name]
    pod=target()
    done=set(subprocess.check_output(K+["exec",pod,"--","ls","/workspace/study-v2/incoming"]).decode().splitlines())
    files=[p for p in files if p.name not in done]
    print("Verified 59 archives, sending",len(files),sum(p.stat().st_size for p in files),"bytes",flush=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(send,[files[i::10] for i in range(min(len(files),10))]))
