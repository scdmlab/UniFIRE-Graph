"""Recompute a running report from immutable per-run records, without cluster access."""
import csv
import io
import numpy as np

from launch_v3 import OUT, SEEDS, read
from metrics_v3 import compare


def verified(folder, split, plan):
    rows = {r["run_id"]: r for r in plan["rows"]}
    if split == "test":
        chosen = read(folder/"selection.json")
        if chosen["id"] != plan["id"]:
            raise ValueError("Test selection is from another plan")
        rows = {i: rows[i] for i in chosen["ids"]}
    results = []
    for f in sorted((folder/split).glob("*.json")):
        r = read(f)
        row = rows[f.stem]
        if (r["id"] != plan["id"] or r["split"] != split or
                any(r[k] != v for k, v in row.items())):
            raise ValueError(f"Record and plan differ in {f}")
        events = r["event_counts"]
        counts = np.asarray([events[e] for e in sorted(events)])
        if counts.shape != (dict(val=7, test=12)[split], 7, 3):
            raise ValueError(f"Incomplete event counts in {f}")
        union = counts.sum(-1)
        iou = np.divide(counts[..., 0], union, out=np.ones_like(union, dtype=float),
                        where=union > 0).mean(0)
        score = np.mean([iou[0], iou[1], iou[2:].mean()])
        if not (np.allclose(iou, r["iou"], rtol=0, atol=1e-7) and
                np.isclose(score, r["score"], rtol=0, atol=1e-7)):
            raise ValueError(f"Recomputed metrics do not match {f}")
        results.append(r)
    return results, len(rows)


def summarize(records, plan, split):
    group = {m: [r for r in records if r["kind"] == m] for m in plan["models"]}
    control = group[plan["control"]]
    if len(control) < len(SEEDS):
        return
    for kind, rows in group.items():
        if len(rows) != len(SEEDS):
            continue
        if split == "val" and len({r["parameters"] for r in rows + control}) != 1:
            raise ValueError("Matched variants differ in parameter count")
        d = compare(rows, control)
        af, ba, growth = d["graph_tasks"]
        scores = {f"score_{r['seed']}": r["score"] for r in rows}
        yield dict(round=plan["round"], split=split, model=kind, control=plan["control"],
                   score=d["graph"], AF=af, BA=ba, growth=growth, gain=d["delta"],
                   gain_AF=d["task_delta"][0], gain_BA=d["task_delta"][1],
                   gain_growth=d["task_delta"][2], gain_empty0=d["delta_empty0"],
                   gain_positive=d["delta_positive"], seeds_better=sum(x > 1e-12 for x in d["by_seed"]),
                   fires_better=sum(x > 1e-12 for x in d["by_event"]), fires=len(d["events"]),
                   paired_low=d["ci95"][0], paired_high=d["ci95"][1], **scores)


def sensitivity(records, plan):
    """Positive-target validation gains, dropping one paired fire without refitting."""
    def counts(m):
        group = sorted((r for r in records if r["kind"] == m), key=lambda r: r["seed"])
        if [r["seed"] for r in group] != list(SEEDS):
            return None
        return np.array([[r["event_counts"][e] for e in events] for r in group])

    if not records:
        return
    events = sorted(records[0]["event_counts"])
    base = counts(plan["control"])
    if base is None:
        return
    for m in plan["models"][1:]:
        graph = counts(m)
        if graph is None:
            continue
        pair = np.stack((graph, base))
        support = pair[..., 0] + pair[..., 2]
        if not np.all(support == support[0, 0]):
            raise ValueError("Target support differs")
        iou = pair[..., 0] / np.maximum(1, pair.sum(-1))
        diff = (iou[0] - iou[1]).mean(0)
        for omit in [None, *events]:
            positive = (support[0, 0] > 0) & np.array([e != omit for e in events])[:, None]
            if not np.all(positive.any(0)):
                continue
            means = (diff * positive).sum(0) / positive.sum(0)
            tasks = [*means[:2], means[2:].mean()]
            if omit is None:
                reference = compare([r for r in records if r["kind"] == m],
                                    [r for r in records if r["kind"] == plan["control"]])
                if not np.isclose(np.mean(tasks), reference["delta_positive"], atol=1e-10):
                    raise ValueError("Positive-only metric disagrees with paired estimate")
            yield dict(round=plan["round"], model=m, omitted=omit or "none",
                       gain_AF=tasks[0], gain_BA=tasks[1], gain_growth=tasks[2],
                       gain_positive=np.mean(tasks))


def main():
    rows = []
    notes = []
    checks = []
    for f in sorted(OUT.glob("r*/plan.json"), key=lambda item: int(item.parent.name[1:])):
        folder = f.parent
        plan = read(f)
        for split in ("val", "test"):
            if split == "test" and not (folder/split).exists():
                continue
            records, total = verified(folder, split, plan)
            notes.append(f"- {folder.name} {split}   {len(records)}/{total}   [{plan['id']}]({folder.name}/plan.json)")
            rows.extend(summarize(records, plan, split))
            if split == "val":
                checks.extend(sensitivity(records, plan))
    if not rows:
        return
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (OUT/"paired.csv").write_text(buf.getvalue(), encoding="utf-8", newline="")
    if checks:
        with (OUT/"sensitivity.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(checks[0]))
            writer.writeheader()
            writer.writerows(checks)
    report = [
        "# Wildfire graph comparison", "",
        "Only complete sets of seeds 42, 43 and 45 enter the table. Each row is paired "
        "with the self-only version of its own model. All variants keep the temporal image "
        "stack and the convolutional network. Gains are in percentage points.", "",
        "| Round | Split | Model | IoU | AF | BA | D1–5 | Gain (pp) | Positive-only gain (pp) | Seeds improved | Fires improved |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        stats = " | ".join(f"{r[k]:.5f}" for k in ("score", "AF", "BA", "growth"))
        gains = "— | — | — | —"
        if r["model"] != r["control"]:
            pos = r["gain_positive"]
            value = f"{100*pos:+.3f}" if pos is not None else "n/a"
            gains = (f"{100*r['gain']:+.3f} | {value} | {r['seeds_better']}/3 | "
                     f"{r['fires_better']}/{r['fires']}")
        report.append(f"| {r['round']} | {r['split']} | {r['model']} | {stats} | {gains} |")
    report.extend(["", "## Verified records", "", *notes, "",
        "[Single-fire sensitivity](sensitivity.csv) recomputes validation gains on positive "
        "targets after omitting each fire in turn. Models are not refit. The CSV gives "
        "absolute IoU differences, with all fires included in rows marked 'none'.", "",
        "The headline IoU weights the three tasks equally. Daily increments receive equal "
        "weight within the fire-front task. Empty unions score one. The positive-only check "
        "excludes fires with empty target support separately for each output.", "",
        "This is an adaptive validation study. The seven validation fires guide model design. "
        "The three seeds were selected in earlier work. The 12 test fires were used in "
        "prior studies. Paired intervals in [paired.csv](paired.csv) resample fires and "
        "leave seeds fixed. They do not adjust for model selection.", ""])
    (OUT/"report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(notes))


if __name__ == "__main__":
    main()
