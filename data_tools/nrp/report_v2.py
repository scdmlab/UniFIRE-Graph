"""Compare frozen v2 wildfire recipes to the retained v1 holdout runs.

Run from the repository root with python data_tools/nrp/report_v2.py.
This reads previously scored predictions. It does not perform model selection.
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
SEEDS = (42, 43, 45)
DAYS = tuple(f"front_iou_d{i}" for i in range(1, 6))
DIRECT = ("af_iou", "ba_iou", *DAYS)
NAMES = ("three_task_iou", "af_iou", "ba_iou", "front_mean_iou",
         *DAYS, "reconstructed_ba_mean_iou")
KEYS = ("kind", "base", "physics", "aug")


def load(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig") as f:
        return json.load(f)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, table):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def counts(data, windows):
    events = data["events"]
    require(events.keys() == windows.keys(), f"Holdout event mismatch in {data['run_id']}")
    entries = []
    for name, n in windows.items():
        row = events[name]
        c, b = row["counts"], row["reconstructed_ba_counts"]
        require(row["windows"] == n and len(c) == 7 and len(b) == 5,
                f"Invalid event counts or windows in {data['run_id']} / {name}")
        entries.append(c + b)
    return np.asarray(entries)


def metrics(cube, empty=1.0):
    """Return equal-fire scores before aggregation. Axis order is seed, fire, metric."""
    union = cube.sum(-1)
    q = np.divide(cube[..., 0], union, out=np.full(union.shape, float(empty)), where=union > 0)
    af, ba, front = q[..., 0], q[..., 1], q[..., 2:7].mean(-1)
    out = dict(three_task_iou=(af + ba + front) / 3, af_iou=af, ba_iou=ba,
               front_mean_iou=front, **{name: q[..., h] for h, name in enumerate(DAYS, 2)})
    if q.shape[-1] == 12:
        out["reconstructed_ba_mean_iou"] = q[..., 7:].mean(-1)
    return out


def legacy_cubes(legacy, pub, windows):
    recipes = rows(pub / "validation_selected_architectures.csv")
    require(len(recipes) == 5 and {r["model"] for r in recipes} ==
            {"graph", "no_graph", "unet", "convlstm", "swinunetr"}, "Incomplete v1 references")
    table = rows(pub / "scores_by_event.csv")
    event_scores = {(r["run_id"], r["event"]): r for r in table}
    require(len(event_scores) == len(table), "Duplicate v1 event row")
    # Raw counts disambiguate a perfect nonempty prediction from empty/empty.
    raw = load(pub / "holdout_raw_events.json.gz")
    archive = {r["run_id"]: r for r in raw}
    require(len(archive) == len(raw), "Duplicate v1 checkpoint")
    refs = {}
    for r in recipes:
        ident = [r[k] for k in ("model", "loss", "physics")]
        label = "/".join(["v1", *ident])
        ids = ["_".join([str(seed), *ident]) for seed in SEEDS]
        cube = np.stack([counts(archive[rid], windows) for rid in ids])
        for name, matrix in metrics(cube).items():
            expected = [[float(event_scores[rid, e][name]) for e in windows] for rid in ids]
            require(np.allclose(matrix, expected, atol=1e-10, rtol=0) and
                    abs(matrix.mean() - float(r[name])) < 1e-10,
                    f"Published v1 scores disagree with counts for {label} / {name}")
        refs[label] = cube
    paired = load(legacy / "final-results" / "paired_test_counts.json")
    by_seed = {(r["system"], r["seed"]): r["counts"] for r in paired}
    require(len(paired) == len(by_seed) == 6, "Incomplete or duplicate paired runs")
    for system in ("joint", "separate"):
        records = [by_seed[system, seed] for seed in SEEDS]
        require(all(rec.keys() == windows.keys() for rec in records),
                f"Unmatched events in paired {system}")
        refs[f"paired/{system}"] = np.asarray([[rec[e] for e in windows] for rec in records])
    # Routing is exact on each daily map. Cumulative IoU cannot be derived from
    # marginal daily counts, so the routed comparison reports direct tasks only.
    refs["paired/hybrid_d1"] = np.concatenate(
        (refs["paired/joint"][:, :, :3], refs["paired/separate"][:, :, 3:7]), axis=2)
    return refs


def read_selected(root, selection, windows):
    ids, primary = selection["selected"], selection["primary"]
    require(selection["plan_id"] and len(ids) == len(set(ids)) and len(primary) == 3
            and len(set(primary)) == 3 and set(primary) <= set(ids), "Invalid selection")
    by_recipe = defaultdict(dict)
    val_rows = []
    for rid in ids:
        require(Path(rid).name == rid, "Invalid run filename")
        row = load(root / "records" / f"{rid}.json")
        key = tuple(row[k] for k in KEYS)
        seed = row["seed"]
        require(row["run_id"] == rid and row.get("plan_id", selection["plan_id"]) == selection["plan_id"]
                and seed in SEEDS and seed not in by_recipe[key] and key[3] in ("raw", "d4")
                and all(isinstance(k, str) and k and "/" not in k for k in key),
                f"Unexpected run identity, duplicate seed or plan in {rid}")
        iou = np.asarray(row["iou"], dtype=float)
        require(iou.shape == (7,) and np.all((iou >= 0) & (iou <= 1)) and row["epoch"] > 0
                and abs((iou[0] + iou[1] + iou[2:].mean()) / 3 - row["score"]) < 1e-6,
                f"Invalid best-validation metrics in {rid}")
        val_rows.append(dict(run_id=rid, primary=rid in primary, **dict(zip(KEYS, key)),
                             seed=seed, best_epoch=row["epoch"], val_three_task_iou=row["score"],
                             val_front_mean_iou=iou[2:].mean(),
                             **{"val_" + k: x for k, x in zip(DIRECT, iou)}))
        by_recipe[key][seed] = row
    labels, cubes = {}, {}
    chosen = None
    for key, group in sorted(by_recipe.items()):
        require(set(group) == set(SEEDS), f"Incomplete selected recipe {key}")
        label = labels[key] = "/".join(["v2", *key])
        if {row["run_id"] for row in group.values()} == set(primary):
            chosen = label
        cubes[label] = np.stack([counts(group[s], windows) for s in SEEDS])
    require(chosen is not None, "The primary IDs do not form one three-seed recipe")
    return labels, cubes, chosen, val_rows


@lru_cache(None)
def draws(n):
    return np.random.default_rng(731).integers(n, size=(10000, n))


def paired(a, b):
    diff = a - b
    d = diff.mean(0)
    lo, hi = np.quantile(d[draws(len(d))].mean(1), [0.025, 0.975])
    by_seed = diff.mean(1)
    return dict(n_events=len(d), mean_a=float(a.mean()), mean_b=float(b.mean()),
                delta=float(d.mean()), ci95_lower=float(lo), ci95_upper=float(hi),
                positive_seeds=int((by_seed > 0).sum()),
                **{f"delta_{seed}": float(x) for seed, x in zip(SEEDS, by_seed)})


def comparison_pairs(labels, refs):
    for (kind, base, physics, aug), label in labels.items():
        for ref in refs:
            yield "selected_vs_reference", label, ref
        match = labels.get((kind, base, "none", aug))
        if physics != "none" and match:
            yield "physics_minus_none", label, match
        plain = labels.get(("v2_plain", base, physics, aug))
        if kind == "v2_graph" and plain:
            yield "graph_minus_plain", label, plain


def main(root, legacy, out):
    pub = legacy / "main-holdout-v1" / "publication"
    test = load(pub / "event_manifest.json")["test"]
    windows = {e: len(test[e]) for e in sorted(test)}
    require(len(windows) == 12 and sum(windows.values()) == 121, "Unexpected test split")
    selection = load(root / "selection.json")
    refs = legacy_cubes(legacy, pub, windows)
    labels, new, primary, val_rows = read_selected(root, selection, windows)
    truth = refs["paired/separate"][0, :, :, 0] + refs["paired/separate"][0, :, :, 2]
    all_scores, summaries, by_seed, by_event, sensitivity = {}, [], [], [], []
    for label, cube in {**new, **refs}.items():
        channels = 7 if label == "paired/hybrid_d1" else 12
        require(cube.shape == (3, len(windows), channels, 3)
                and np.issubdtype(cube.dtype, np.integer) and np.all(cube >= 0)
                and np.all(cube[..., 0] + cube[..., 2] == truth[None, :, :channels]),
                f"Invalid counts or different test target support for {label}")
        default = metrics(cube)
        # Restrict individual channels to the same positive-truth fires in both
        # systems. No cross-horizon aggregate over different event sets.
        positive = {k: default[k][:, truth[:, i] > 0] for i, k in enumerate(DIRECT)}
        variants = {"empty_one": default, "empty_zero": metrics(cube, 0),
                    "positive_truth": positive}
        all_scores[label] = variants
        tag = dict(recipe=label, primary=label == primary)
        summaries.append(dict(**tag, **{k: float(default[k].mean()) if k in default else None
                                         for k in NAMES}))
        for i, seed in enumerate(SEEDS):
            by_seed.append(dict(**tag, seed=seed, **{k: default[k][i].mean() if k in default else None
                                                     for k in NAMES}))
            for j, event in enumerate(windows):
                by_event.append(dict(**tag, seed=seed, event=event,
                                     **{k: default[k][i, j] if k in default else None for k in NAMES}))
        for mode, values in variants.items():
            for name, matrix in values.items():
                sensitivity.append(dict(**tag, convention=mode, metric=name,
                                        n_events=matrix.shape[1], iou=matrix.mean()))
    effects = []
    for contrast, a, b in comparison_pairs(labels, refs):
        for mode, values in all_scores[a].items():
            for name, matrix in values.items():
                other = all_scores[b][mode].get(name)
                if other is not None:
                    effects.append(dict(comparison=contrast, recipe_a=a, recipe_b=b,
                                        primary=a == primary, convention=mode, metric=name,
                                        **paired(matrix, other)))
    report = dict(
        plan_id=selection["plan_id"], primary=primary, primary_runs=selection["primary"],
        seeds=SEEDS, test_events=len(windows), test_windows=sum(windows.values()),
        selected_runs=len(val_rows), selected_recipes=len(new),
        validation_primary_mean=float(np.mean([r["val_three_task_iou"] for r in val_rows if r["primary"]])),
        test_primary=next(row for row in summaries if row["primary"]),
        test_primary_vs_references=[row for row in effects if row["primary"]
                                    and row["comparison"] == "selected_vs_reference"
                                    and row["convention"] == "empty_one"
                                    and row["metric"] == "three_task_iou"],
        unmatched_physics=[name for (k, l, p, a), name in labels.items()
                           if p != "none" and (k, l, "none", a) not in labels],
        notes=[
            "The primary recipe is read from the frozen validation selection. Holdout results do not rerank it.",
            "These are exploratory comparisons on a previously examined test set and post hoc seed subset.",
            "The principal IoU uses empty union = 1. Equal weight goes to each event, then each seed.",
            "Sensitivity includes empty union = 0 and per-channel fires with nonempty truth.",
            "Differences are A minus B paired by seed and fire. Intervals resample fires 10,000 times "
            "after averaging differences across seeds, with no multiple-comparison correction.",
            "Hybrid uses paired joint AF, BA and D1 and paired separate D2-D5. Reconstructed BA is unavailable.",
            "Only a selected counterpart matching architecture, base loss and augmentation is used for physics effects.",
        ])
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("validation", val_rows), ("test_summary", summaries),
                        ("test_by_seed", by_seed), ("test_by_event", by_event),
                        ("empty_sensitivity", sensitivity), ("paired_effects", effects)):
        write(out / f"{name}.csv", table)
    (out / "primary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Verified {len(val_rows)} selected runs and {len(refs)} references across {len(windows)} fires.")
    print(f"Primary {primary} | validation {report['validation_primary_mean']:.5f} | "
          f"test {report['test_primary']['three_task_iou']:.5f}")
    print(f"Report written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUTS / "unified_wildfire_v2")
    parser.add_argument("--legacy", type=Path, default=OUTPUTS / "unified_wildfire_42_43_45")
    parser.add_argument("--out", type=Path, help="Default is ROOT/report")
    args = parser.parse_args()
    main(args.root, args.legacy, args.out or args.root / "report")
