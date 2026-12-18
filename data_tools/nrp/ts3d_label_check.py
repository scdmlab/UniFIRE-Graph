"""Sensitivity to the alternative source of burned labels, on our exact crop/mask.
This diagnostic changes only the source of positive labels, not our eligibility.
It does not reproduce every aspect of the original data-generation script.
"""
import csv,json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
ROOT=Path(__file__).resolve().parents[2]/"outputs"
D=ROOT/"unified_wildfire_ts3d"
R=ROOT/"unified_wildfire_v6_review"/"last40"/"events"


def main():
    events=json.loads((ROOT/"nrp_unified_wildfire_v1/input/manifest.json").read_text())["test"]
    with (D/"ref/event_rules.csv").open() as f:
        rules={r["event"]:int(r["label_sel"]) for r in csv.DictReader(f)}
    assert len(rules)==24 and len(events)==12 and set(events)<=rules.keys()
    rows=[]
    for event,anchors in events.items():
        sel=rules[event]
        labels=np.load(R/event/"label.npy").astype(bool)
        active,ba,obs=labels.transpose(1,0,2,3)
        af=np.logical_or.accumulate(active,axis=0)
        tif=sorted((Path("D:/ts-satfire")/event/"VIIRS_Day").glob("*_VIIRS_Day.tif"))
        assert len(tif)==len(ba) and np.array_equal(anchors,np.load(R/event/"anchors.npy"))
        day=[]
        for f in tif:
            with rasterio.open(f) as ds:
                win=Window((ds.width-256)//2,(ds.height-256)//2,256,256)
                x=ds.read([7,8],window=win,masked=True).astype("float32").filled(np.nan)
                assert tuple(ds.descriptions[6:8])==("af","first")
                day.append(x)
        a,b=np.stack(day).transpose(1,0,2,3)
        assert np.array_equal(active,np.isfinite(a)&(a>0))
        assert np.array_equal(ba,np.logical_or.accumulate(np.isfinite(b),axis=0))
        current=np.isfinite(b)&(b>0)
        alt_ba=af if sel else current
        alt_growth=af if sel else (af|np.logical_or.accumulate(current,axis=0))
        i=np.asarray(anchors)
        def diff(x):
            return x[i+1]&~x[i]
        for task,left,right,mask in (("BA",ba[i],alt_ba[i],obs[i]),
                                      ("D1",diff(ba),diff(alt_growth),obs[i]&obs[i+1])):
            x,y=left&mask,right&mask
            ix,un=int((x&y).sum()),int((x|y).sum())
            rows.append(dict(event=event,anchors=len(i),label_sel=sel,task=task,
                project=int(x.sum()),alternative=int(y.sum()),intersection=ix,union=un,
                agreement_iou=ix/un if un else 1.,changed_dates=int((x^y).any(axis=(1,2)).sum())))
    with (D/"label_agreement.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for t in ("BA","D1"):
        for sel in (1,0,None):
            rr=[r for r in rows if r["task"]==t and (sel is None or r["label_sel"]==sel)]
            print(t,sel,len(rr),"changed",sum(r["changed_dates"] for r in rr),"/",sum(r["anchors"] for r in rr),
                  "mean IoU",round(100*np.mean([r["agreement_iou"] for r in rr]),3))

if __name__=="__main__":
    main()
