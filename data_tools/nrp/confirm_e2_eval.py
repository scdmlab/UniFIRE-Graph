"""Inference only. Run on the original immutable ConfigMap after all training entries."""
import sys
sys.path.insert(0,"/study")
import torch
import os
from pathlib import Path
import json
import five_worker as fw
from five_common import identity,read,DAYS
from confirm_explore import Explore,attach_mask
from queue_v2 import WORK,init
from group_folds_overnight import split
from window_worker import recent

c,p,manifest=init()
assert __debug__ and p["id"]==identity(p)=="e9bbe2498c52ebbe"
assert "A100" in torch.cuda.get_device_name()
root=Path("/results")/p["id"]
dest=root/"e2_rescore"
dest.mkdir(exist_ok=True)
assert all((root/"results"/(r["run_id"]+".json")).exists() for r in p["rows"])
pool=dict(sorted(manifest["train"].items()))
master=c["GPUWindows"](c["Windows"](WORK/"events",dict(sorted({**pool,**manifest["val"]}.items()))))
def masked_recent(ds,d):
    view=recent(ds,d)
    # Bind only AFTER forming the requested suffix, never on the master cache.
    attach_mask(view)
    assert view.batch([0])[0].shape[1]==d
    return view
fw.recent=masked_recent
for row in p["rows"]:
    if row["model"]!="v35.valid": continue
    rid=row["run_id"]
    path=dest/(rid+".json")
    if path.exists(): continue
    q=read(root/"results"/path.name)
    assert q["row"]==row and q["id"]==p["id"]
    ck=root/q["path"]
    assert fw.sha(ck)==q["checkpoint_sha256"]
    m=Explore("valid")
    m.load_state_dict(fw.get_weight(ck,p["id"],rid,40)["model"],strict=True)
    held=fw.subset(master,split(pool,p["folds"],row["fold"])["oof"])
    pred=fw.evaluate(c,p,row,held,m.cuda().eval(),{})[row["model"]]
    assert pred["10"]==q["output"]["oof"]["10"]
    item=dict(id=p["id"],row=row,checkpoint_sha256=q["checkpoint_sha256"],gpu=torch.cuda.get_device_name(),output=pred)
    c["atomic_text"](path,json.dumps(item,allow_nan=False,separators=(",",":")))
    print("SCORED",rid,flush=True)
