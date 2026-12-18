"""Stage only the prespecified, validation-selected checkpoint files."""
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


ROOT = Path(__file__).resolve().parent
TARGET = "/workspace/main-holdout-v1"
DRIVE = "gdrive:FireST-GraphNet/unified_wildfire_a100_v1/runs"
KUBE = ["kubectl", "--context", "nautilus", "-n", "scdmlab"]
RCLONE = str(next((Path(os.environ["LOCALAPPDATA"])/"Microsoft/WinGet/Packages").glob(
    "Rclone.Rclone_*/rclone-*-windows-amd64/rclone.exe")))

# Verify before publishing, and never replace a conflicting checkpoint.
RECEIVE = """
import hashlib,os,shutil,sys
from pathlib import Path
p=Path(sys.argv[1]); expected=sys.argv[2]
p.parent.mkdir(parents=True,exist_ok=True)
tmp=p.with_suffix('.receiving')
with tmp.open('wb') as f: shutil.copyfileobj(sys.stdin.buffer,f,2**20)
with tmp.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
        raise ValueError('transport checksum mismatch '+str(p))
if p.exists():
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
            raise ValueError('conflicting destination '+str(p))
    tmp.unlink()
else: tmp.replace(p)
"""


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put(pod, path, dest, sha):
    for retry in range(5):
        with path.open("rb") as stream:
            run = subprocess.run(KUBE+["exec","-i",pod,"--","python","-c",RECEIVE,dest,sha],
                                 stdin=stream)
        if run.returncode == 0:
            return
        time.sleep(1+retry)
    raise RuntimeError("Failed to transfer "+dest)


def main():
    plan_path=ROOT/"plan.json"
    plan=json.loads(plan_path.read_text(encoding="utf-8-sig"))
    with (ROOT.parent/"input/inventory.csv").open(encoding="utf-8-sig") as f:
        inv={r["run_id"]:r["status"] for r in csv.DictReader(f)}
    needed=[r["run_id"] for r in plan["runs"] if inv[r["run_id"]]=="completed"]
    assert len(needed)==len(set(needed)) and all(re.fullmatch(r"[a-z0-9_]+",rid) for rid in needed)
    paths=[rid+"/best.pt" for rid in needed]
    filterfile=ROOT/"transfer-paths.txt"
    filterfile.write_text("\n".join(paths)+"\n",encoding="utf-8")
    filters=["--files-from",str(filterfile),"--fast-list"]
    cache=ROOT/"colab-weights"
    cache.mkdir(exist_ok=True)
    def read_metadata():
        result=subprocess.check_output([RCLONE,"lsjson",DRIVE,"-R","--files-only","--hash",*filters])
        return {x["Path"]:x["Hashes"]["sha256"] for x in json.loads(result)}
    print("Downloading and inspecting selected Drive weights",len(needed),flush=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        listing=pool.submit(read_metadata)
        subprocess.run([RCLONE,"copy",DRIVE,str(cache),"--transfers","7","--checksum",*filters],check=True)
        hashes=listing.result()
    assert set(hashes)==set(paths), "Incomplete Drive source"
    for rel in paths:
        if digest(cache/rel)!=hashes[rel]: raise ValueError("Drive checksum mismatch "+rel)
    (ROOT/"source-drive-sha256.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")
    pod=subprocess.check_output(KUBE+["get","pods","-l","batch.kubernetes.io/job-name=tang-wf-main-holdout-stage-v1",
        "--field-selector=status.phase=Running","-o","jsonpath={.items[0].metadata.name}"],text=True)
    free=int(subprocess.check_output(KUBE+["exec",pod,"--","python","-c",
        "import shutil;print(shutil.disk_usage('/workspace').free)"]))
    total=sum((cache/rel).stat().st_size for rel in paths)
    assert free>total+512*2**20, "Insufficient storage"
    print("Verified all Drive hashes; delivering",total,"bytes to",pod,flush=True)
    put(pod,plan_path,TARGET+"/plan.json",digest(plan_path))
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        futures=[pool.submit(put,pod,cache/rel,TARGET+"/weights/"+rel,hashes[rel]) for rel in paths]
        for n,task in enumerate(concurrent.futures.as_completed(futures),1):
            task.result()
            if n%10==0: print("Delivered",n,"of",len(paths),flush=True)
    metadata={"plan_sha256":digest(plan_path),"weights":{rid:hashes[rid+"/best.pt"] for rid in needed}}
    manifest=ROOT/"transport.json"
    manifest.write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    put(pod,manifest,TARGET+"/transport.json",digest(manifest))
    subprocess.run(KUBE+["wait","--for=condition=complete","job/tang-wf-main-holdout-stage-v1","--timeout=100s"],check=True)
    subprocess.run(KUBE+["logs","job/tang-wf-main-holdout-stage-v1","--tail=2"],check=True)


if __name__=="__main__":
    main()
