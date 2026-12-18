"""Diagnostic for the public Pred label rule on this particular raw archive.
Compare direct boolean conversion and explicit finite-positive conversion.
This does not identify which files or code produced the published scores.
"""
from pathlib import Path
import csv
import numpy as np
import rasterio
from rasterio.windows import Window

ROOT=Path(__file__).resolve().parents[2]/'outputs/unified_wildfire_ts3d'

def main():
    out=[]
    with (ROOT/'ref/event_rules.csv').open() as f:
        rules={r['event']:int(r['label_sel']) for r in csv.DictReader(f)}
    assert len(rules)==24
    for event,sel in rules.items():
        folder=Path('D:/ts-satfire')/event/'VIIRS_Day'
        days=sorted(folder.glob('*.tif'))
        assert days
        raw=[]
        for path in days:
            with rasterio.open(path) as ds:
                assert ds.count>=7 and ds.height>=384 and ds.width>=384
                a=ds.read([7,8] if ds.count==8 else [7],window=Window(128,128,256,256))
                if len(a)==1:
                    a=np.concatenate((a,np.zeros_like(a)))
                raw.append(a)
        data=np.stack(raw)[:,:(1 if sel else 2)]
        for t in [2,4,6]:
            if t>=len(days):
                continue
            row=dict(event=event,label_sel=sel,days=t,windows=len(days)-t,missing_fraction=float(np.isnan(data).mean()))
            for name,mask in [('direct',data.astype(bool)),('finite_positive',np.isfinite(data)&(data>0))]:
                ba=np.logical_or.accumulate(mask.any(1),axis=0)
                growth=ba[t:] & ~ba[t-1:-1]
                row[name+'_empty']=int((~growth.any(axis=(1,2))).sum())
                row[name+'_pixels']=int(growth.sum())
            out.append(row)
    with (ROOT/'missing_check.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for t in (2,4,6):
        r=[q for q in out if q['days']==t]
        print(t,len(r),sum(q['windows'] for q in r),[(key,sum(q[key] for q in r)) for key in ('direct_empty','finite_positive_empty','direct_pixels','finite_positive_pixels')])
if __name__=='__main__':
    main()
