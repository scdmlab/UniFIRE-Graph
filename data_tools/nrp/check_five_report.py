"""In-memory synthetic checks of the five-seed development and grouped report."""
import argparse
import csv
import hashlib
import io
from copy import deepcopy
from time import perf_counter

import numpy as np

import five_report as r


def plan(n=7):
    ids = [str(i) for i in range(40)]
    folds = [ids[i:i+8] for i in range(0,40,8)]
    components = [p for f in folds[:4] for p in (f[:4],f[4:6],f[6:7],f[7:])] + [[e] for e in folds[4]]
    keys = ["v6.self", "v6.space", "v6_review.noarrival", *r.SPECIAL, "v11.local"]
    keys += [f"sim.{i}" for i in range(n-len(keys))]
    models = [dict(key=k, epochs=16 if k == "v11.local" else 40, calibration=k=="v11.local") for k in keys]
    truth = {}
    for i in range(47):
        positive = [100]*7
        if i in (0,40):
            positive[0] = positive[2] = 0
        if i in (1,41):
            positive[6] = 0
        truth[str(i)] = [positive, [100]*7]
    return dict(id="synthetic",seeds=list(r.SEEDS),days=list(r.DAYS),folds=folds,components=components,truth=truth,
                models=models,dev=[str(i) for i in range(40,47)])


def fake(p):
    for m in p["models"]:
        key = m["key"]
        for fold,fires in enumerate([p["dev"],*p["folds"]],start=-1):
            for s in p["seeds"]:
                rid = f"f{fold}_{key}_{s}"
                digest = hashlib.sha256(rid.encode()).hexdigest()
                for d in p["days"]:
                    counts = {}
                    for e in fires:
                        i = int(e)
                        z = [i+(s-1000)+d+j for j in range(7)]
                        if key == "v6.space":
                            z[1] += 10
                        q = [[t,0,100-t] for t in z]
                        if i in (0,40):
                            q[0] = [0,0,0]
                            q[2] = [0,3 if s==1005 else 0,0]
                        if i in (1,41):
                            q[6] = [0,4,0]
                        if key in r.SPECIAL:
                            # The other six/two channels must never enter the score.
                            active = r.SPECIAL[key]
                            q = [x if active.start <= j < active.stop else [999,999,999]
                                 for j,x in enumerate(q)]
                        counts[e] = q
                    yield dict(model=key, fold=fold, seed=s, days=d, epoch=m["epochs"],
                               id=p["id"], run_id=rid, checkpoint_sha256=digest,
                               split="oof" if fold >= 0 else "val", event_counts=counts)


def check_bootstrap(x,p,ids):
    b = r.Bootstrap(ids,p["components"],draws=200)
    samples = b.scores(x)
    assert (b.seeds.sum(1)==5).all() and np.ptp(b.fire.sum(1)) > 0
    assert np.isnan(samples["alarm_rate"]).any() and np.isfinite(samples["alarm_rate"]).any()
    for j in range(20):
        fires = np.repeat(np.arange(len(ids)),b.fire[j])
        seeds = np.repeat(np.arange(5),b.seeds[j])
        a = x[seeds][:,:,fires]
        exact = r.summary(a)
        for k,v in samples.items():
            np.testing.assert_allclose(v[j], exact[k], rtol=0, atol=1e-9, equal_nan=True)
    # D1 has one less positive fire, D5 has one less, 36 alarms among 60 empty groups.
    m = r.summary(x)
    np.testing.assert_allclose(m["alarm_rate"], 60, atol=1e-10)
    assert m["alarm_groups"] == 36 and m["alarm_pixels"] == 138 and m["empty_groups"] == 60
    assert m["d1_alarm_rate"] == 20 and m["d5_alarm_rate"] == 100 and np.isnan(m["d4_alarm_rate"])
    np.testing.assert_allclose(m["legacy_ffpm"]-m["zero_ffpm"], 100*24/(40*5*6*5), atol=1e-10)
    z = np.mean([s-1000+d for s in p["seeds"] for d in p["days"]])
    af = np.mean(np.arange(1,40)) + z
    ba = np.mean(np.arange(40)) + z + 1
    daily = [np.mean([i for i in range(40) if (i,c) not in ((0,2),(1,6))])+z+c for c in range(2,7)]
    np.testing.assert_allclose([m[f"nonempty_{k}"] for k in r.CHANNELS], [af,ba,*daily], atol=1e-10)
    np.testing.assert_allclose(m["nonempty_composite"], (af+ba+np.mean(daily))/3, atol=1e-10)
    # All empty prediction must neither get credit nor inflate conditional performance.
    blank = np.zeros_like(x)
    blank[...,2] = x[...,0]+x[...,2]
    n = r.summary(blank)
    assert n["legacy_ffpm"] > 0 and n["zero_ffpm"] == n["nonempty_ffpm"] == n["alarm_rate"] == 0
    np.testing.assert_allclose(n["legacy_ffpm"], 1)
    blank[...,2] = 1
    assert np.isnan(r.summary(blank)["alarm_rate"])
    np.testing.assert_allclose(b.scores(blank)["alarm_rate"], np.nan, equal_nan=True)


def csv_rows(reports, name):
    return list(csv.DictReader(io.StringIO(reports[name+".csv"])))


def check_generated(p, rows):
    reports, status = r.render(p,rows)
    assert status == {"received":1260,"expected":1260,"systems":5,"oof":5,"val":5}
    assert all(f"原 FFPM 为 {200/(5*n):.4f}%" in reports["REPORT.md"] for n in (7,40))
    assert not csv_rows(reports,"incomplete")
    assert len(csv_rows(reports,"progress")) == 35
    assert len(csv_rows(reports,"seed_scores")) == 2*5*5
    assert len(csv_rows(reports,"history_scores")) == 2*5*6*6
    all_rows = csv_rows(reports,"overall")
    assert [a["model"] for a in all_rows] == ["v6.self","v6.space","v6_review.noarrival","Separate","v11.local"]*2
    assert all(row["status"]=="complete" for row in all_rows)
    assert [int(row["received"]) for row in all_rows] == [150,150,150,450,150,30,30,30,90,30]
    contrasts = csv_rows(reports, "comparisons")
    assert len(contrasts)==2*2*len(r.CI_METRICS)
    for q in contrasts:
        if q["right"] == "Separate":
            target = 0
        elif q["metric"] == "nonempty_ba":
            target = 10
        elif q["metric"] in ("legacy_composite","nonempty_composite"):
            target = 10/3
        else:
            target = 0
        np.testing.assert_allclose([float(q[t]) for t in ("estimate","lo","hi")], target, atol=1e-10)
        assert int(q["n_boot"]) == 5000 if q["metric"]!="alarm_rate" else 1<int(q["n_boot"])<5000
    old = rows[-1]
    incomplete, status = r.render(p, reversed(rows[:-1]))
    assert status["received"] == 1259 and status["oof"] == 4 and status["val"] == 5
    gap, = csv_rows(incomplete, "incomplete")
    assert (gap["source"],gap["seed"],gap["missing_days"]) == (old["model"],str(old["seed"]),str(old["days"]))
    withheld = csv_rows(incomplete, "overall")[4]
    assert withheld["status"]=="partial" and withheld["nonempty_ba"]=="" and withheld["complete_seeds"]=="4"
    assert not any(q["model"]=="v11.local" and q["split"]=="oof" for q in csv_rows(incomplete, "seed_scores"))
    empty, status = r.render(p, [])
    assert status["received"]==status["oof"]==status["val"]==0
    assert len(csv_rows(empty, "incomplete"))==7*6*5
    assert len(csv_rows(empty, "overall"))==10
    for name in reports:
        if name.endswith(".csv"):
            assert reports[name].splitlines()[0] == empty[name].splitlines()[0]
    assert empty["REPORT.md"].count("—") > 100


def check_bad_inputs(p,models,rows):
    def reject(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        raise AssertionError("Accepted corrupt input")
    reject(r.plan_info, dict(p,seeds=[42,*r.SEEDS[1:]]))
    reject(r.plan_info, dict(p,dev=["1",*p["dev"][1:]]))
    reject(r.plan_info, dict(p,components=p["components"][:-1]))
    reject(r.plan_info, dict(p,models=p["models"][:-2]))
    reject(r.collect,p,models,[rows[0], rows[0]])
    source = dict(rows[-1],model="v9.focus")
    calibration_models = {**models, "v9.focus": dict(epochs=16)}
    r.collect(p,calibration_models,[source,rows[-1]])
    reject(r.collect,p,calibration_models,[dict(source,checkpoint_sha256="f"*64),rows[-1]])
    excess = deepcopy(rows[1]["event_counts"])
    excess["41"][1][1] += 1
    reject(r.collect,p,models,[dict(rows[1],event_counts=excess)])
    bad = deepcopy(rows[1]["event_counts"])
    bad["40"][1][0] += 1
    neg = deepcopy(rows[1]["event_counts"])
    neg["40"][1][0] = -1
    for k,v in (("id","wrong"),("seed",42),("model","alien"),("split","oof"),("epoch",1),
                ("checkpoint_sha256","z"*64),("checkpoint_sha256","1"*64),("run_id","other"),
                ("event_counts",bad),("event_counts",neg),("event_counts",{})):
        reject(r.collect,p,models,[rows[0],dict(rows[1],**{k:v})])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full",action="store_true")
    args = ap.parse_args()
    assert __debug__
    p = plan()
    models,systems = r.plan_info(p)
    rows = list(fake(p))
    data = r.collect(p,models,rows)
    x = r.assemble(data, systems["v6.self"], list(range(5)))
    check_bootstrap(x,p,sum(p["folds"],[]))
    check_generated(p,rows)
    check_bad_inputs(p,models,rows)
    print("Synthetic checks passed, 1260 records, separate channels, missing cases, 5000 paired draws, 18 rejection checks.")
    if args.full:
        p = plan(119)
        t = perf_counter()
        reports, status = r.render(p,fake(p))
        assert status["received"] == status["expected"] == 119*180
        print(status, "seconds",round(perf_counter()-t,2),len(reports["REPORT.md"]))


if __name__ == "__main__":
    main()
