"""Evaluate the preregistered validation criteria. Does not access test counts."""
from launch_v9 import OUT, V8, ARMS, read, save
from score_v9 import tasks, metric
from report_v5 import validate
import numpy as np


def decide(p):
    assert read(OUT/"plan.json")==p
    ref=read(V8/"plan.json")
    assert ref["id"]==p["reference"] and ref["original"]==p["original"]
    events=sorted(read(OUT.parent/"nrp_unified_wildfire_v1/input/manifest.json")["val"])
    assert len(events)==7
    results, support={},None
    for a in ("message",*ARMS):
        data=[]
        for s in p["seeds"]:
            control=a=="message"
            root,plan=(V8,ref) if control else (OUT,p)
            rid=f"{s}_{a}"
            batch=[read(root/"val"/f"{rid}_{n:02d}.json") for n in p["days"]]
            assert len({(r["checkpoint_sha256"],r["epoch"],r["selection_score"]) for r in batch})==1
            if control:
                assert batch[0]["checkpoint_sha256"]==p["initial"][str(s)]["sha256"]
            else:
                assert abs(metric(batch)-batch[0]["selection_score"])<1e-7
            for d,r in zip(p["days"],batch):
                assert (r["id"],r["split"],r["days"],r["run_id"],r["kind"],r["seed"])==(plan["id"],"val",d,rid,a,s)
                if support is None:
                    x=np.array([r["event_counts"][e] for e in events])
                    support=x[:,:,0]+x[:,:,2]
                validate(r,events,support)
            data.append([tasks(r) for r in batch])
        results[a]=np.mean(data,axis=0)
    info={}
    for a in ARMS:
        diff=results[a]-results["message"]
        af,ba,front,pos,score=diff.mean(0).tolist()
        at10=float(diff[0,4])
        count=int(np.sum((diff[:,0]>0)&(diff[:,3]>0)))
        q=.5*af+.25*(front+pos)
        passed=(min(af,front,pos,score,at10)>0 and ba>=-.0002 and a!="tune")
        info[a]=dict(af=af,ba=ba,front=front,nonempty=pos,score=score,ten=at10,
                      wins=count,quality_gain=q,eligible=passed)
        print(a, "delta pp: AF, BA, FFPM, FFPM positive, score, score10 =",
              *(round(v*100,4) for v in (af,ba,front,pos,score,at10)),count,passed)
    eligible=[a for a in ARMS if info[a]["eligible"]]
    chosen=max(eligible, key=lambda a:(info[a]["wins"],info[a]["quality_gain"]),default=None)
    record=dict(id=p["id"],split="val",baseline="V8 message",deltas=info,selected=chosen)
    save(OUT/"validation_choice.json",record)
    print("Selected:",chosen)
    return chosen


if __name__=="__main__":
    decide(read(OUT/"plan.json"))

