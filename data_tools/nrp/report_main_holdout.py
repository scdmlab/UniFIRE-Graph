"""Report event-macro holdout performance for the frozen wildfire validation selections."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from select_main_holdout import ARCHITECTURES, PHYSICS, SEEDS, plan_digest


def ratio(numerator, denominator, empty=np.nan):
    return numerator / denominator if denominator else empty


def event_metrics(row):
    counts = np.asarray(row["counts"], dtype=float)
    assert counts.shape == (7, 3)
    scores = [ratio(tp, tp + fp + fn, 1.0) for tp, fp, fn in counts]
    af, ba = scores[:2]
    growth = np.mean(scores[2:])
    tp, fp, fn = counts[0]
    values = dict(three_task_iou=(af+ba+growth)/3, af_iou=af, ba_iou=ba,
                  front_mean_iou=growth, af_precision=ratio(tp,tp+fp),
                  af_recall=ratio(tp,tp+fn),
                  ba_signed_area_error_ha=row["ba_signed_error_ha_sum"]/row["windows"],
                  ba_mean_absolute_area_error_ha=row["ba_abs_error_ha_sum"]/row["windows"])
    cumulative = np.asarray(row["reconstructed_ba_counts"])
    assert cumulative.shape == (5, 3)
    values["reconstructed_ba_mean_iou"] = np.mean([ratio(a,a+b+c,1.0) for a,b,c in cumulative])
    for h in range(5):
        matched_p, pred, matched_t, truth = row["boundary_counts"][h]
        if pred and truth:
            p,r = matched_p/pred, matched_t/truth
            f1 = ratio(2*p*r,p+r,0)
        else:
            f1 = float(not (pred or truth))
        values[f"front_iou_d{h+1}"] = scores[2+h]
        values[f"front_boundary_f1_d{h+1}"] = f1
        values[f"no_growth_false_area_ha_d{h+1}"] = ratio(
            row["no_growth_fp_ha"][h], row["no_growth_windows"][h])
    return values


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k:"" if isinstance(v,float) and not np.isfinite(v) else v for k,v in row.items()})


def main(plan_path, result_dir, out, manifest_path):
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    out.mkdir(parents=True,exist_ok=True)
    events = sorted(manifest["test"])
    assert len(events)==12
    by_recipe = {}
    event_rows = []
    seeds = plan["seeds"]
    models = sorted(plan["selected_by_model"])
    if (tuple(seeds) != SEEDS or models != sorted(ARCHITECTURES)
            or plan_digest(plan) != plan["plan_id"]):
        raise ValueError("Unexpected study subset or plan digest")
    expected = {(model, plan["common_recipe"]["loss"], physics, seed)
                for model, physics, seed in itertools.product(models, PHYSICS, seeds)}
    expected.update((m, r["loss"], r["physics"], seed)
                    for m, r in plan["selected_by_model"].items() for seed in seeds)
    actual = {(r["model"], r["loss"], r["physics"], r["seed"]) for r in plan["runs"]}
    if actual != expected or len(actual) != len(plan["runs"]):
        raise ValueError("Unexpected or missing holdout configuration")
    ids = [spec["run_id"] for spec in plan["runs"]]
    assert len(set(ids))==len(ids)
    assert set(ids)=={p.stem for p in result_dir.glob("*.json")}
    result_plan_id = None
    for spec in plan["runs"]:
        rid = spec["run_id"]
        data = json.loads((result_dir/(rid+".json")).read_text(encoding="utf-8-sig"))
        assert all(data[k]==spec[k] for k in ("run_id","model","seed","loss","physics"))
        if result_plan_id is None:
            result_plan_id = data["plan_id"]
        if (data["plan_id"] != result_plan_id or
                result_plan_id not in (plan["plan_id"], plan.get("source_plan_id", plan["plan_id"]))):
            raise ValueError("Unknown or mixed evaluation plans")
        assert data["protocol"] == plan["protocol"]
        assert set(data["events"])==set(events)
        values = []
        for e in events:
            record = data["events"][e]
            assert record["windows"]==len(manifest["test"][e])
            metrics = event_metrics(record)
            event_rows.append(dict(run_id=rid,event=e,**metrics))
            values.append(list(metrics.values()))
        key = (spec["model"],spec["loss"],spec["physics"])
        by_recipe.setdefault(key,{})[int(spec["seed"])] = np.asarray(values)
    names = list(metrics)
    groups = {}
    summaries = []
    seed_rows = []
    for key, by_seed in sorted(by_recipe.items()):
        groups[key] = cube = np.stack([by_seed[s] for s in seeds])
        setting = dict(zip(("model","loss","physics"),key))
        per_seed = np.nanmean(cube,axis=1)
        for i, seed in enumerate(seeds):
            seed_rows.append(dict(**setting,seed=seed,**dict(zip(names,per_seed[i]))))
        summaries.append(dict(**setting, **dict(zip(names,np.nanmean(per_seed,axis=0)))))
    def matches(row, recipe):
        return all(row[k]==recipe[k] for k in ("loss","physics"))
    common = plan["common_recipe"]
    write_table(out/"fixed_loss_physics_ablation.csv",[r for r in summaries if r["loss"]==common["loss"]])
    write_table(out/"common_recipe_architectures.csv",[r for r in summaries if matches(r,common)])
    write_table(out/"validation_selected_architectures.csv",[r for r in summaries if matches(r,plan["selected_by_model"][r["model"]])])
    write_table(out/"scores_by_seed.csv",seed_rows)
    write_table(out/"scores_by_event.csv",event_rows)
    comparisons = []
    draws = np.random.default_rng(731).integers(len(events),size=(10000,len(events)))
    def paired(label, key_a, key_b):
        diff = groups[key_a]-groups[key_b]
        # Pair on both seed and fire. Intervals resample fires conditional on the retained seeds.
        for n,metric in enumerate(names[:4]):
            d = diff[:,:,n].mean(0)
            low,high = np.quantile(d[draws].mean(1),[.025,.975])
            comparisons.append(dict(comparison=label, model_a=key_a[0],model_b=key_b[0],
                                    loss=key_a[1],physics_a=key_a[2],physics_b=key_b[2],
                                    metric=metric,delta=d.mean(),ci95_lower=low,ci95_upper=high,
                                    positive_seeds=int((diff[:,:,n].mean(1)>0).sum())))
    loss = common["loss"]
    for physics in ("none","state","local","both"):
        paired("graph_minus_no_graph",("graph",loss,physics),("no_graph",loss,physics))
    for model,physics in itertools.product(models,("state","local","both")):
        paired("physics_minus_none",(model,loss,physics),(model,loss,"none"))
    write_table(out/"paired_effects.csv",comparisons)
    print(f"Verified {len(ids)} checkpoints, {len(events)} events, {len(seed_rows)} seed rows.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["plan","results","report","manifest"]:
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    main(a.plan,a.results,a.report,a.manifest)
