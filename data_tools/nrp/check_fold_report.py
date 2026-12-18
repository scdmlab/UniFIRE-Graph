"""Test the event-fold and component-fold reports in memory on artificial counts."""
import json
import numpy as np
from fold_report_overnight import (render, check_model_set, verify_sources, MAIN,
                                   scores, positive_only, iou)
from fold_study_overnight import groups
from fold_v22_overnight import build
from overnight import load_plan
from group_study_overnight import build as linked_plan


def main():
    pool,_=groups()
    old=load_plan(21)
    future,_=build(6,simulate=True)
    check_model_set(old)
    check_model_set(future)
    sources={("val",k,10):dict(epoch=v["epoch"],checkpoint_sha256=v["sha256"])
             for k,v in future["initial"].items()}
    verify_sources(future,old,sources)
    # Each lead has different zero-target fires. Empty prediction on empty
    # truth scores one in the legacy metric but is not a true positive.
    grouped25,_=linked_plan(25,6,True)
    grouped26,_=linked_plan(26,6,True)
    for p in (old,future,grouped25,grouped26):
        ids=sum(p["folds"],[])
        assert len(ids)==40 and set(ids)==set(pool)
        grouped=p["version"] in (25,26)
        a,b=MAIN[p["version"]][0]
        panels={}
        for sp,n in [("oof",40),("val",40 if grouped else 35)]:
            x=np.zeros((6,3,n,7,3),dtype=np.int64)
            x[...,0]=1
            x[...,2]=1
            for lead in range(5):
                x[:,:,lead:lead+lead+1,lead+2,:]=0
            panels[sp]={k:x.copy() for k in set(p["arms"])|{"message"}}
            z=panels[sp][a]
            z[...,0,0]=2
            z[...,0,2]=0
            z[:,:,0,2,1]=3
        decision,md,events=render(p,ids,panels)
        result=decision["effects"][f"{a} - {b}"]
        assert decision["positive_events"]==[40,40,39,38,37,36,35]
        assert result["empty_fp_delta"]==54 and result["fire_wins"]==40
        assert abs(result["positive_ffpm"])<1e-10
        assert result["growth_parts"]["false_alarm_groups_introduced"]==18
        assert result["growth_parts"]["false_alarm_groups_removed"]==0
        assert result["growth_parts"]["empty_contribution"]==-.5
        assert result["growth_parts"]["nonempty_contribution"]==0
        assert abs(result["macro"]["composite"]-(50-100/40/5)/3)<1e-10
        assert len(events.splitlines())==1+40*6*3*len(panels["oof"])
        assert "折外" in md
        if grouped:
            assert "分量等权综合" in md and "原 V11 local" not in md
            assert set(decision["development"])==set(panels["val"])
            diag=decision["component_diagnostics"]
            assert len(diag["components"])==24
            pr=diag["effects"][decision["primary"]]
            np.testing.assert_allclose(pr["event_equal"]["composite"],result["macro"]["composite"])
            assert pr["wins"]==24
            # Exercise days, seeds and event weights on heterogeneous counts.
            # Use the same label support for every prediction of one event.
            rng=np.random.default_rng(p["version"])
            support=rng.integers(1,700,size=(40,7))
            support[:2,2:]=0
            rand={}
            for k in sorted(panels["oof"]):
                tp=rng.integers(0,support+1,size=(6,3,40,7))
                fp=rng.integers(0,100,size=tp.shape)
                rand[k]=np.stack((tp,fp,support-tp),axis=-1)
            val={k:np.roll(x,-8,axis=2) for k,x in rand.items()}
            ds,_,_=render(p,ids,dict(oof=rand,val=val))
            json.dumps(ds,allow_nan=False)
            for name,e in ds["component_diagnostics"]["effects"].items():
                for task,delta in e["event_equal"].items():
                    np.testing.assert_allclose(ds["effects"][name]["macro"][task],delta,atol=1.e-10)
        else:
            assert "原 V11" in md
        json.dumps(decision,allow_nan=False)
        # Independent nested-loop implementation of positive scores.
        y=panels["oof"][a]
        mask=y[0,0,...,0]+y[0,0,...,2]>0
        means=[np.mean([100*tp/(tp+fp+fn) for tp,fp,fn in
                         y[:,:,:,j,:].reshape(-1,3) if tp+fn]) for j in range(7)]
        np.testing.assert_allclose(positive_only(iou(y),mask).mean((0,1)),means)
        assert scores(iou(y)).shape==(6,3,40,9)
        print("Verified synthetic V%d folds, unequal supports, empty hits, signed differences, source and CSV shape."%p["version"])


if __name__=="__main__":
    main()
