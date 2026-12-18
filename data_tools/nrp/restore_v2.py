"""Restore the archived TS-SatFire events into an isolated working directory."""
import hashlib
import json
import os
import shutil
import time
import zipfile
from pathlib import Path


def restore():
    base = Path("/workspace")
    work = base/"study-v2"
    work.mkdir(exist_ok=True)
    incoming = work/"incoming"
    events = work/"events"
    for directory in (incoming,events):
        directory.mkdir(exist_ok=True)
    manifest = json.loads((base/"inbox/manifest.json").read_text())
    protocol = dict(version=1,manifest=manifest,batch=4,epochs=40,window=10,horizon=5)
    assert hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest() == "aa23713278a3800c2fba57c54f5b88e241f8bdc0294772e25da811a3d3b5539a"
    wanted = sorted(e for s in manifest.values() for e in s)
    assert len(set(wanted)) == len(wanted) == 59
    archive_sha = json.loads((base/"inbox/upload.sha256.json").read_text())
    names = ["anchors.npy","dates.npy","image.npy","label.npy","static.npy"]
    done = set()
    deadline = time.monotonic() + 1800
    print("ACCEPTING",len(wanted),flush=True)
    while len(done) != len(wanted):
        for event in wanted:
            archive = incoming/(event+".zip")
            if event in done or not archive.exists():
                continue
            with archive.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest() != archive_sha["events/"+archive.name]:
                    raise ValueError(f"Wrong archive for {event}")
            dest = events/event
            dest.mkdir(exist_ok=True)
            with zipfile.ZipFile(archive) as z:
                assert sorted(z.namelist()) == names
                for name in names:
                    temp = dest/(name+".tmp")
                    with z.open(name) as src, temp.open("wb") as dst:
                        shutil.copyfileobj(src,dst)
                    os.replace(temp,dest/name)
            done.add(event)
            print(f"EXTRACTED {len(done)} / {len(wanted)} {event}",flush=True)
        if time.monotonic() >= deadline:
            raise TimeoutError("Missing event uploads: "+str(set(wanted)-done))
        if len(done) < len(wanted):
            time.sleep(1)
    h=hashlib.sha256()
    for event in wanted:
        for n in names:
            with (events/event/n).open("rb") as f:
                sub=hashlib.file_digest(f,"sha256").hexdigest()
            h.update(f"{event}/{n} {sub}\n".encode())
    assert h.hexdigest()=="5a82f9b8593eefaeb460b2b8123221fd0a51b27b730e8cbe8f273fb3a0bad6f2"
    (work/"VERIFIED").write_text(h.hexdigest())
    print("VERIFIED",h.hexdigest(),flush=True)


if __name__ == "__main__":
    restore()
