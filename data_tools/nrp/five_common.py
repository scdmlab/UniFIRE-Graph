"""Reproducible work units. No validation-best, performance gate or seed selection."""
import base64
import hashlib
import json
import zlib
from pathlib import Path

SEEDS=[1001,1002,1003,1004,1005]
DAYS=[10,8,5,3,2,1]
NAME="wf-five-20261215"
OUT=Path(__file__).resolve().parent.parent.parent/"outputs"/"wildfire_five_20261215"


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def identity(p):
    return digest(json.dumps({k:v for k,v in p.items() if k not in ("id","plan_id")},sort_keys=True))[:16]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path,data,locked=False):
    if locked and path.exists():
        if data!=read(path):
            raise ValueError(f"Immutable {path}")
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(path)


def encode(data):
    s=json.dumps(data,allow_nan=False,separators=(",",":")).encode()
    return base64.b64encode(zlib.compress(s,6)).decode()


def decode(line):
    return json.loads(zlib.decompress(base64.b64decode(line,validate=True)))


def key(v,k):
    return (f"v{v}" if v!="ts3d" else v)+"."+k


def rid(m,fold,s):
    return ("d" if fold==-1 else f"f{fold}")+f"_{s}_{m}"


def versions():
    return [6,"6_review",8,9,10,11,23,33,30,24,27,32,20,12,13,14,15,16,17,18,19,28,7,5,"ts3d"]


def units(p):
    # The order below is locked before the first run. All available cells run.
    models={m["key"]:m for m in [*p["models"],p["pretrain"]]}
    order=p["order"]
    assert len(order)==len(set(order))==107
    assert set(order)=={m for m,a in models.items() if not a.get("calibration")}
    seen=set()
    for block in p["blocks"]:
        for f in block["folds"]:
            for m in block["models"]:
                a=models[m]
                for s in p["seeds"]:
                    run=rid(m,f,s)
                    before=rid(a["parent"],f,s) if a["parent"] else None
                    assert run not in seen and (before is None or before in seen)
                    seen.add(run)
                    yield dict(run_id=run,model=m,seed=s,fold=f,parent=before,epochs=a["epochs"],
                               version=a["version"],kind=a["kind"])
    assert len(seen)==107*30


def targets(p,row):
    if row["version"]==2:
        return []
    keys=[row["model"]]
    if row["model"]=="v9.focus":
        keys.extend(m["key"] for m in p["models"] if m.get("calibration"))
    return keys
