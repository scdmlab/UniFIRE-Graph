"""Select validation recipes or reproduce an existing study on the retained subset."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from statistics import fmean

from paired_metrics import SEEDS

DEFAULT_BASE = Path(__file__).resolve().parents[2] / "outputs/unified_wildfire_42_43_45"
ARCHITECTURES = ("graph", "no_graph", "unet", "convlstm", "swinunetr")
LOSSES = ("bce", "weighted_bce", "dice", "focal", "bce_dice", "focal_boundary_time")
PHYSICS = ("both", "none", "state", "local")


def markers(base, output, inventory):
    records = {}

    def add(run_id, marker, source):
        if run_id in records:
            raise ValueError(f"Duplicate validation marker: {run_id}")
        expected = "colab" if inventory[run_id]["status"] == "completed" else "nrp"
        if source != expected:
            raise ValueError(f"Unexpected validation source for {run_id}: {source}")
        records[run_id] = marker

    for path in sorted((output / "colab-validation").glob("*/complete.json")):
        if path.parent.name in inventory:
            add(path.parent.name, json.loads(path.read_bytes()), "colab")
    for path in sorted((base / "final-results").glob("main-*.tar")):
        with tarfile.open(path) as archive:
            for item in archive:
                parts = PurePosixPath(item.name).parts
                if (len(parts) == 3 and parts[0] == "runs" and parts[1] in inventory
                        and parts[2] == "complete.json" and item.isfile()):
                    with archive.extractfile(item) as stream:
                        add(parts[1], json.load(stream), "nrp")
    if records.keys() != inventory.keys():
        missing = sorted(inventory.keys() - records.keys())
        raise ValueError(f"Validation inventory incomplete: {len(missing)} missing; {missing[:5]}")
    return records


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plan_digest(plan):
    unsigned = {k: v for k, v in plan.items() if k != "plan_id"}
    return hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def local_source(base):
    """Use the existing raw study for the default analysis, never for a fresh run."""
    if base.resolve() == DEFAULT_BASE.resolve():
        return DEFAULT_BASE.parent / "nrp_unified_wildfire_v1"
    return None


def select(base, original=None):
    """With original, reuse its validation choices without fitting new ones to the subset."""
    if original is not None and base.resolve() == original.resolve():
        raise ValueError("The analysis directory must be separate from its source")
    source_dir = original or base
    out = base / "main-holdout-v1"
    protocol = json.loads((source_dir / "input/gpu_cache_benchmark.json").read_bytes())["protocol"]
    expected = {f"{s}_{a}_{l}_{p}" for s,a,l,p in itertools.product(SEEDS,ARCHITECTURES,LOSSES,PHYSICS)}
    with (source_dir / "input/inventory.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if original is not None:
        rows = [r for r in rows if r["run_id"] in expected]
    inventory = {r["run_id"]: r for r in rows}
    if len(rows) != len(expected) or inventory.keys() != expected:
        raise ValueError("Training inventory differs from the planned factorial matrix")
    records = markers(source_dir, source_dir / "main-holdout-v1", inventory)
    groups = defaultdict(list)
    validated = []
    for run_id, row in inventory.items():
        marker = records[run_id]
        score = marker["score"]
        seed = int(row["seed"])
        model, loss, phys = (row[k] for k in ("model", "loss", "physics"))
        if f"{seed}_{model}_{loss}_{phys}" != run_id:
            raise ValueError(f"Inventory fields disagree with id: {run_id}")
        if marker["protocol"] != protocol or marker["epochs"] != 40 or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid completion marker: {run_id}")
        groups[(model,loss,phys)].append(score)
        source = "colab" if row["status"] == "completed" else "nrp"
        validated.append(dict(run_id=run_id, seed=seed, model=model, loss=loss, physics=phys,
                              source=source, validation_score=score))
    if len(groups) != len(expected) // len(SEEDS) or any(len(scores) != len(SEEDS) for scores in groups.values()):
        raise ValueError("Validation scores are unbalanced across configurations")

    config_rows = [dict(model=a,loss=l,physics=p,seed_count=len(scores),mean_validation_score=fmean(scores))
                   for (a,l,p),scores in sorted(groups.items())]
    recipe_rows = [dict(loss=l,physics=p,model_count=len(ARCHITECTURES),seed_count=len(SEEDS),
                        mean_validation_score=fmean(fmean(groups[a,l,p]) for a in ARCHITECTURES))
                   for l,p in itertools.product(LOSSES,PHYSICS)]

    def rank(row):
        return (-row["mean_validation_score"], row["loss"], row["physics"])

    if original is None:
        common = min((r for r in recipe_rows if r["physics"] != "none"),key=rank)
        selected = {a:min((r for r in config_rows if r["model"] == a),key=rank) for a in ARCHITECTURES}
        rule = ("Rank constrained recipes by mean validation score across architectures and seeds. "
                "Cross the leading loss with every architecture and physics setting. Include each "
                "architecture's validation winner across all settings. Break ties by loss and physics.")
    else:
        prior = json.loads((original/"main-holdout-v1/plan.json").read_bytes())
        if prior["plan_id"] != plan_digest(prior) or prior["protocol"] != protocol:
            raise ValueError("Source holdout plan or protocol has changed")
        def recipe_key(r):
            return r["loss"], r["physics"]
        common = next(r for r in recipe_rows if recipe_key(r) == recipe_key(prior["common_recipe"]))
        selected = {a: next(r for r in config_rows if r["model"] == a and
                            recipe_key(r) == recipe_key(prior["best_by_model"][a])) for a in ARCHITECTURES}
        rule = ("Post hoc sensitivity analysis after observing degenerate predictions from separate "
                "progression models. Keep the original validation-selected recipes fixed and recompute "
                "all reported scores over the retained runs. Subset validation ranks can differ.")
    chosen = [dict(r) for r in validated if r["loss"] == common["loss"] or (
        r["loss"] == selected[r["model"]]["loss"] and r["physics"] == selected[r["model"]]["physics"])]
    plan = dict(protocol=protocol, version=2, seeds=list(SEEDS), validation_count=len(validated),
                selection_rule=rule, common_recipe=common, selected_by_model=selected, runs=chosen,
                common_factorial_count=len(ARCHITECTURES)*len(PHYSICS)*len(SEEDS),
                per_architecture_selected_count=len(ARCHITECTURES)*len(SEEDS))
    if original is not None:
        if chosen != [r for r in prior["runs"] if r["run_id"] in expected]:
            raise ValueError("Retained checkpoint selections do not match the original plan")
        plan["source_plan_id"] = prior["plan_id"]
    plan["plan_id"] = plan_digest(plan)
    path = out/"plan.json"
    if path.exists() and json.loads(path.read_bytes()) != plan:
        raise ValueError("Existing frozen plan differs; refusing to replace it")
    out.mkdir(parents=True, exist_ok=True)
    if original is not None:
        (base/"input").mkdir(exist_ok=True)
        csv_write(base/"input/inventory.csv", rows)
        for name in ("manifest.json", "gpu_cache_benchmark.json"):
            shutil.copyfile(original/"input"/name, base/"input"/name)
    csv_write(out/"validation_scores.csv",validated)
    csv_write(out/"validation_by_architecture.csv",config_rows)
    csv_write(out/"validation_by_recipe.csv",sorted(recipe_rows,key=rank))
    drive = [r["run_id"]+"/best.pt" for r in chosen if r["source"]=="colab"]
    (out/"drive-weights.txt").write_text("\n".join(drive)+"\n",encoding="utf-8")
    if not path.exists():
        tmp=out/"plan.json.tmp"
        tmp.write_text(json.dumps(plan, indent=2)+"\n",encoding="utf-8")
        tmp.replace(path)
    print(json.dumps({"verified":len(records), "recipe":common, "selected":selected,
                      "runs":len(chosen), "from_drive":len(drive), "plan_id":plan["plan_id"]},indent=2))
    return plan


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=DEFAULT_BASE)
    cli.add_argument("--from-study", type=Path, help="Reuse the original study's fixed recipe choices")
    args = cli.parse_args()
    select(args.base, args.from_study or local_source(args.base))
