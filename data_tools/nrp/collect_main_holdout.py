"""Collect frozen holdout results and generate the publication tables locally."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zlib

from report_main_holdout import main as report
from paired_metrics import SEEDS, summarize
from select_main_holdout import DEFAULT_BASE, local_source, plan_digest, select


def read_job_log():
    kubectl = ["kubectl", "--context", "nautilus", "-n", "scdmlab"]
    job = "tang-wf-holdout-results-v1"
    subprocess.run(kubectl + ["wait", "--for=condition=complete", "--timeout=60s", "job/"+job], check=True)
    pods = json.loads(subprocess.check_output(kubectl + [
        "get", "pods", "-l", "job-name="+job, "--field-selector=status.phase=Succeeded", "-o", "json",
    ]))
    name = max(pods["items"], key=lambda p:p["metadata"]["creationTimestamp"])["metadata"]["name"]
    return subprocess.check_output(kubectl + ["logs", "pod/"+name, "--tail=-1"])


def decode(log, plan):
    lines = log.splitlines()
    checks = [line.split()[1].decode() for line in lines if line.startswith(b"SHA256 ")]
    completed = [int(line.split()[1]) for line in lines if line.startswith(b"COMPLETE ")]
    ids = [r["run_id"] for r in plan["runs"]]
    if len(checks) != 1 or completed != [len(ids)]:
        raise ValueError("Export is incomplete or does not match the frozen plan")
    chunks = [line[5:] for line in lines if line.startswith(b"DATA ")]
    blob = zlib.decompress(base64.b64decode(b"".join(chunks), validate=True))
    if hashlib.sha256(blob).hexdigest() != checks[0]:
        raise ValueError("Export checksum mismatch")
    records = json.loads(blob)
    if len(set(ids)) != len(ids) or [r["run_id"] for r in records] != ids:
        raise ValueError("Exported run IDs differ from the plan")
    for spec, r in zip(plan["runs"], records):
        if any(r[k] != spec[k] for k in ("model","seed","physics","loss")):
            raise ValueError(f"Incorrect checkpoint identity: {r['run_id']}")
        if r["protocol"] != plan["protocol"] or r["plan_id"] != plan["plan_id"]:
            raise ValueError(f"Incorrect evaluation protocol: {r['run_id']}")
    return blob, records


def publish(stage, destination):
    # On retries, compare any existing product before exposing new files.
    if destination.is_dir():
        for file in stage.iterdir():
            existing = destination/file.name
            if existing.exists() and existing.read_bytes() != file.read_bytes():
                raise ValueError(f"An existing product differs from this export: {existing}")
        for file in stage.iterdir():
            if not (destination/file.name).exists():
                file.replace(destination/file.name)
    else:
        stage.replace(destination)


def retained_results(base, original, plan):
    """Read raw count records without changing their original evaluation identities."""
    pub = original / "main-holdout-v1/publication"
    hashes = {name: digest for digest, name in
              (line.split() for line in (pub/"SHA256SUMS").read_text().splitlines())}
    name = "holdout_raw_events.json.gz"
    raw = (pub/name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != hashes[name]:
        raise ValueError("Source holdout counts failed checksum verification")
    selected = {r["run_id"]:r for r in plan["runs"]}
    records = [r for r in json.loads(gzip.decompress(raw)) if r["run_id"] in selected]
    if [r["run_id"] for r in records] != list(selected):
        raise ValueError("Holdout counts are missing, duplicated or reordered")
    for r in records:
        if (r["plan_id"] != plan["source_plan_id"] or r["protocol"] != plan["protocol"]
                or any(r[k] != v for k, v in selected[r["run_id"]].items())):
            raise ValueError(f"Source record does not match the selection: {r['run_id']}")

    src = original / "final-results"
    name = "paired_test_counts.json"
    paired = (src/name).read_bytes()
    original_hash = json.loads((src/"archive_manifest.json").read_bytes())[name]["sha256"]
    if hashlib.sha256(paired).hexdigest() != original_hash:
        raise ValueError("Source paired counts failed checksum verification")
    paired = [r for r in json.loads(paired) if r["seed"] in SEEDS]
    test = json.loads((base/"input/manifest.json").read_bytes())["test"]
    summary = summarize(paired, test)
    out = base / "final-results"
    out.mkdir(exist_ok=True)
    (out/name).write_text(json.dumps(paired, separators=(",", ":")), encoding="utf-8")
    report_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    (out/"paired_test_summary.json").write_text(report_text, encoding="utf-8")
    (base/"paired_test_summary.json").write_text(report_text, encoding="utf-8")
    (base/"README.md").write_text(f"""# Wildfire sensitivity analysis

{plan['selection_rule']}

Training seeds in this analysis are {', '.join(map(str, SEEDS))}. The data split and event bootstrap keep their original randomization.

- `main-holdout-v1/publication/` contains the {plan['validation_count']} validation records and the {len(records)} retained holdout checkpoints' results. The raw counts retain their source plan ID. The subset plan has a separate digest.
- `paired_test_summary.json` compares joint and independent Graph systems trained separately from the main matrix with BCE + Dice and no physics terms. Per-seed differences follow the order above. Positive differences favor joint training. The intervals resample test fires with the retained seeds fixed.
- `final-results/paired_test_counts.json` contains the paired event counts. The {4*len(SEEDS)} training runs behind them include one joint model and three single-task models per seed.
- `input/inventory.csv` preserves the run numbers and status at the Colab handoff. The final validation results record the completing platform.
""", encoding="utf-8")
    return json.dumps(records, separators=(",", ":")).encode(), records


def collect(base, log=None, original=None):
    out = base/"main-holdout-v1"
    plan = select(base, original) if original else json.loads((out/"plan.json").read_bytes())
    if plan_digest(plan) != plan["plan_id"]:
        raise ValueError("Local plan digest mismatch")
    if original is not None:
        blob, records = retained_results(base, original, plan)
    else:
        blob, records = decode(log if log is not None else read_job_log(), plan)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        results, publication = Path(tmp)/"results", Path(tmp)/"publication"
        results.mkdir()
        publication.mkdir()
        for r in records:
            rid = r["run_id"]
            if not rid or any(c not in "abcdefghijklmnopqrstuvwxyz_0123456789" for c in rid):
                raise ValueError(f"Invalid run identifier: {rid!r}")
            (results/(rid+".json")).write_text(json.dumps(r, separators=(",", ":")), encoding="utf-8")
        manifest = base/"input/manifest.json"
        report(out/"plan.json", results, publication, manifest)
        for name in ("plan.json", "validation_scores.csv", "validation_by_architecture.csv", "validation_by_recipe.csv"):
            shutil.copyfile(out/name, publication/name)
        shutil.copyfile(manifest, publication/"event_manifest.json")
        shutil.copyfile(Path(__file__).with_name("holdout_grid_areas.json"), publication/"holdout_grid_areas.json")
        (publication/"holdout_raw_events.json.gz").write_bytes(gzip.compress(blob, mtime=0))
        (publication/"README.md").write_text(f"""# Wildfire holdout results

{plan["selection_rule"]}

This analysis covers {len(records)} test checkpoints and {plan["validation_count"]} validation records. The common recipe combines `{plan['common_recipe']['loss']}` with `{plan['common_recipe']['physics']}`. All comparisons use the same 12 fire events and training seeds {', '.join(map(str, plan["seeds"]))}.

## Tables

- `common_recipe_architectures.csv` compares the {len(plan["selected_by_model"])} architectures under the common recipe.
- `validation_selected_architectures.csv` reports each architecture under its own validation-selected recipe.
- `fixed_loss_physics_ablation.csv` crosses the shared base loss with all four physics settings for each architecture.
- `paired_effects.csv` reports Graph minus No-Graph and each physics setting minus no physics, at matched loss, event and seed. The unadjusted 95% percentile intervals use 10,000 event bootstrap samples, averaging the retained seeds within each event. Positive-seed counts cover the same seeds.
- `scores_by_seed.csv` and `scores_by_event.csv` retain the disaggregated results. The validation CSVs, frozen plan, event manifest and per-row pixel areas document selection and inputs.

## Metrics

The probability threshold is 0.5. The seven channels are active fire, cumulative burned area, and new burned area on days 1 through 5. Each event contributes equally after pooling its valid-pixel counts across windows. The three-task IoU averages active-fire IoU, burned-area IoU and the mean of the five progression IoUs. An empty prediction and empty truth give IoU 1. An undefined precision or recall is excluded from its macro average. Burned-area error is predicted area minus reference area, computed per window on valid pixels and averaged within events. Absolute error is computed before averaging.

Boundary F1 uses interior foreground boundaries inferred from valid foreground/background neighbours and a tolerance of one pixel in Euclidean grid distance. Four orthogonal neighbours qualify. Absent crop neighbours and nodata do not create edges. If both event-level boundary counts are empty, F1 is 1. On the test grids, one grid step is approximately 245–307 m east–west or 374–375 m north–south. Burned-area and false-positive area are expressed in hectares using WGS84 geodesic areas for each raster row. False-positive area on no-growth days averages over valid event-window/horizon pairs with an empty observed growth mask. An event without such a window is omitted for that horizon.

## Raw data and verification

`holdout_raw_events.json.gz` contains the per-checkpoint, per-event counts. Each confusion-count row is ordered TP, FP, FN. Each progression boundary row is ordered matched predicted, total predicted, matched reference and total reference. The five reconstructed cumulative burned-area rows use the same TP/FP/FN ordering. Area and no-growth fields contain sums and window counts. The SHA-256 digest of the decompressed export is `{hashlib.sha256(blob).hexdigest()}`. File-level hashes are in `SHA256SUMS`.
""", encoding="utf-8")
        hashes = []
        for path in sorted(publication.iterdir()):
            hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
        (publication/"SHA256SUMS").write_text("".join(hashes), encoding="utf-8")
        if (out/"results").exists():
            foreign = {p.name for p in (out/"results").glob("*.json")} - {p.name for p in results.iterdir()}
            if foreign:
                raise ValueError(f"Existing result IDs outside frozen plan: {sorted(foreign)}")
        publish(results, out/"results")
        publish(publication, out/"publication")
    print(f"Collected {len(records)} runs. Publication package: {out/'publication'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--log-file", type=Path, help="Read a saved export log")
    source.add_argument("--from-study", type=Path, help="Recompute a local sensitivity analysis using existing counts")
    args = parser.parse_args()
    if args.log_file:
        collect(args.base, log=args.log_file.read_bytes())
    else:
        collect(args.base, original=args.from_study or local_source(args.base))
