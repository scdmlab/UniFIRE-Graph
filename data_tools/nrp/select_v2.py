"""Freeze matched comparisons from validation scores only, before test inference."""
from collections import defaultdict
import csv
import json
import statistics
from pathlib import Path

from deploy_v2 import ROOT, NEW, SEEDS, save


def choose(root):
    plan=json.loads((root/"plan.json").read_text())
    val=root/"validation"
    grouped=defaultdict(list)
    for row in plan["rows"]:
        d=json.loads((val/(row["run_id"]+".json")).read_text())
        if not all(d[k]==v for k,v in row.items()) or d["plan_id"]!=plan["plan_id"]:
            raise ValueError(row)
        if len(d["event_counts"])!=7 or len(d["iou"])!=7 or not 0<=d["score"]<=1:
            raise ValueError(d["run_id"])
        grouped[tuple(d[k] for k in ("kind","base","physics","aug"))].append(d)
    assert all(sorted(r["seed"] for r in rows)==list(SEEDS) for rows in grouped.values())
    means={key:statistics.mean(r["score"] for r in rows) for key,rows in grouped.items()}
    ordered=sorted(grouped,key=lambda k:(-means[k],k))
    primary=next(k for k in ordered if k[0] in NEW)
    best={kind:next(k for k in ordered if k[0]==kind) for kind in sorted({k[0] for k in grouped})}
    augmented=next(k for k in ordered if k[-1]=="d4" and k[0] in NEW)
    include=set(best.values())|{augmented}
    # Compare all new heads with the same loss and augmentation as the primary,
    # as well as the shared pre-specified BCE+Dice control series.
    include.update(k for k in grouped if k[1]=="bce_dice" and k[3]=="raw")
    include.update(k for k in grouped if k[0] in NEW and (k[1],k[3])==(primary[1],primary[3]))
    include.update((kind,base,p,a) for kind,base,_,a in list(include)
                   for p in ("none","arrival","both") if (kind,base,p,a) in grouped)
    ids=lambda k:[r["run_id"] for r in grouped[k]]
    selection=dict(plan_id=plan["plan_id"],primary=ids(primary),
                   selected=[rid for k in ordered if k in include for rid in ids(k)],
                   by_kind={kind:ids(k) for kind,k in best.items()},augmented=ids(augmented),
                   primary_mean=means[primary],rule=plan["selection"])
    dest=root/"selection.json"
    if dest.exists() and json.loads(dest.read_text())!=selection:
        raise ValueError("Previous selection differs")
    save(dest,selection)
    with (root/"all_validation.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["kind","base","physics","aug","selected","primary","validation_iou","af","ba","front",
                    "d1","d2","d3","d4","d5",*["score_"+str(s) for s in SEEDS]])
        for k in ordered:
            ious=[statistics.mean(v) for v in zip(*(r["iou"] for r in grouped[k]))]
            w.writerow([*k,k in include,k==primary,means[k],*ious[:2],statistics.mean(ious[2:]),*ious[2:],
                        *[r["score"] for r in grouped[k]]])
    print(primary,means[primary],"selected",len(selection["selected"]))
    return selection


if __name__=="__main__":
    choose(ROOT)
