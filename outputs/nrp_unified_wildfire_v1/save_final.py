"""Copy the verified NRP outputs to the personal project archive and verify its hashes."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

base = Path(__file__).resolve().parent
dest = base / "final-results"
dest.mkdir(exist_ok=True)
kube = ["kubectl","--context","nautilus","-n","scdmlab","exec","tang-wf-final-export-v1-8lqjn","--"]
rc = str(next((Path(os.environ["LOCALAPPDATA"])/"Microsoft/WinGet/Packages").glob("Rclone.Rclone_*/rclone-*-windows-amd64/rclone.exe")))
remote = "nrp-central:scdmlab/wildfire/tang/firest-graphnet/unified_wildfire_a100_v1/final-results-v1"
manifest = "/workspace/export-final-v1/archive_manifest.json"
for _ in range(240):
    proc = subprocess.run(kube+["cat",manifest],capture_output=True)
    if proc.returncode == 0:
        items = json.loads(proc.stdout)
        (dest/"archive_manifest.json").write_bytes(proc.stdout)
        break
    time.sleep(5)
else:
    raise TimeoutError("Archive manifest unavailable")

def copy_file(entry):
    name, meta = entry
    path = dest/name
    tmp = path.with_suffix(path.suffix+".part")
    for retry in range(6):
        if not path.exists():
            pos = tmp.stat().st_size if tmp.exists() else 0
            if pos < meta["size"]:
                with tmp.open("ab") as out:
                    p = subprocess.run(kube+["tail","-c",f"+{pos+1}",meta["source"]],stdout=out)
                if p.returncode:
                    time.sleep(3)
                    continue
            if tmp.stat().st_size != meta["size"]:
                raise IOError(name+" size mismatch")
            with tmp.open("rb") as f:
                actual = hashlib.file_digest(f,"sha256").hexdigest()
            if actual != meta["sha256"]:
                tmp.unlink()
                continue
            tmp.replace(path)
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=meta["sha256"]:
                raise IOError(name+" checksum mismatch")
        subprocess.run([rc,"copyto",str(path),remote+"/"+name,"--immutable","--s3-upload-cutoff","2Gi"],check=True)
        print("Saved",name,flush=True)
        return
    raise IOError("Transfer failed: "+name)

with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(pool.map(copy_file,items.items()))
subprocess.run([rc,"copyto",str(dest/"archive_manifest.json"),remote+"/archive_manifest.json","--immutable"],check=True)
hashes = subprocess.check_output([rc,"hashsum","MD5",remote],text=True)
saved = {line.split(None,1)[1].strip():line.split(None,1)[0] for line in hashes.splitlines() if line.strip()}
for name in [*items,"archive_manifest.json"]:
    with (dest/name).open("rb") as f:
        assert hashlib.file_digest(f,"md5").hexdigest()==saved[name],name
(base/"final-transfer-verified.json").write_text(json.dumps({"remote":remote,"verified_files":len(items)+1}))
subprocess.run(kube+["touch","/workspace/export-final-v1/transfer-verified"],check=True)
print("Verified all project archive files",flush=True)
