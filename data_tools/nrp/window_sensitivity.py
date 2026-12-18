"""Event-paired temporal contrasts, including sensitivity to empty masks."""
import csv
import numpy as np

from report_windows import (ARMS, CHANNELS, LENGTHS, OUT, SEEDS, V2, available,
                            baseline, read, verify_plan)

METRICS = ("overall", "af", "ba", "front", *CHANNELS[2:])
RULES = {"empty_one": "delta", "empty_zero": "delta_empty0", "positive_only": "delta_positive"}


def summarize(channels):
    growth = channels[..., 2:].mean(-1)
    total = (channels[..., 0] + channels[..., 1] + growth) / 3
    return np.concatenate([total[..., None], channels[..., :2], growth[..., None],
                           channels[..., 2:]], axis=-1)


def cube(records, days, events):
    data = {(arm, row["seed"]): row["event_counts"] for n, arm, row in records if n == days}
    return np.array([[[data[arm, seed][e] for e in events] for seed in SEEDS] for arm in ARMS])


def estimates(counts, rule, freq):
    # counts axes: arm, seed, event, output, TP/FP/FN.
    truth = counts[..., 0] + counts[..., 2]
    assert np.all(truth == truth[0, 0])
    union = counts.sum(-1)
    iou = np.divide(counts[..., 0], union, where=union > 0,
                    out=np.full(union.shape, float(rule == "empty_one")))
    eligible = truth[0, 0] > 0 if rule == "positive_only" else np.ones_like(truth[0, 0], bool)
    assert eligible.any(0).all()
    scores = summarize((iou * eligible).sum(-2) / eligible.sum(0))
    # Resample fires as complete units. Keep all three seeds together.
    change = (iou[1] - iou[0]).mean(0) * eligible
    denom = freq @ eligible
    assert np.all(denom > 0), "Undefined paired draw for nonempty truth"
    bootstrap = summarize((freq @ change) / denom)
    return scores, bootstrap


def analyze(root=OUT):
    summary, plan = read(root / "paired.json"), read(root / "plan.json")
    original = read(V2 / "plan.json")
    assert summary["id"] == plan["id"]
    manifest = verify_plan(plan, original)
    contrasts, blanks, averages = [], [], []
    for split in ("test", "val"):
        events = sorted(manifest[split])
        records = list(baseline(split, original, manifest[split]))
        records.extend(available(root, split, plan, {}))
        draws = np.random.default_rng(731).integers(len(events), size=(10000, len(events)))
        freq = np.column_stack([(draws == i).sum(1) for i in range(len(events))])
        pairs = summary[split]["pairs"]
        data = {n: cube(records, n, events) for n in LENGTHS if str(n) in pairs}
        for days, counts in data.items():
            support = counts[..., 0] + counts[..., 2]
            assert np.array_equal(support, data[10][..., 0] + data[10][..., 2])
            for e, k in np.argwhere(support[0, 0] == 0):
                for s, seed in enumerate(SEEDS):
                    fp = counts[:, s, e, k, 1]
                    blanks.append(dict(split=split, days=days, fire=events[e], output=CHANNELS[k],
                                       seed=seed, plain_fp=fp[0], graph_fp=fp[1],
                                       extra_correct_empty=int(fp[1] == 0) - int(fp[0] == 0)))
        for rule, key in RULES.items():
            observed, sampled = {}, {}
            for days, counts in data.items():
                scores, boot = estimates(counts, rule, freq)
                point = scores.mean(1)
                effect = point[1] - point[0]
                observed[days], sampled[days] = effect, boot
                low, high = np.quantile(boot, [.025, .975], axis=0)
                ref = pairs[str(days)]
                assert np.isclose(effect[0], ref[key], rtol=0, atol=1e-10)
                if rule == "empty_one":
                    assert np.allclose([low[0], high[0]], ref["ci95"], rtol=0, atol=1e-10)
                    assert np.allclose(effect[1:], ref["task_delta"] + ref["day_delta"])
                for j, metric in enumerate(METRICS):
                    contrasts.append(dict(split=split, rule=rule, metric=metric, days=days,
                                          plain=point[0, j], graph=point[1, j], delta=effect[j],
                                          ci95_low=low[j], ci95_high=high[j],
                                          positive_seeds=int((scores[1, :, j] > scores[0, :, j]).sum())))
            if len(data) == len(LENGTHS):
                # Same draws across windows. Never treat five views of one fire
                # as five independent observations.
                short = np.mean([observed[n] for n in LENGTHS[1:]], axis=0)
                sims = np.mean([sampled[n] for n in LENGTHS[1:]], axis=0)
                for kind, mean, values in (("mean_short", short, sims),
                                           ("change_from_10", short-observed[10], sims-sampled[10])):
                    low, high = np.quantile(values, [.025, .975], axis=0)
                    for j, metric in enumerate(METRICS):
                        averages.append(dict(split=split, rule=rule, metric=metric, contrast=kind,
                                             delta=mean[j], ci95_low=low[j], ci95_high=high[j]))
    for stem, rows in (("sensitivity", contrasts), ("empty_truth", blanks), ("short_mean", averages)):
        if rows:
            with (root / (stem + ".csv")).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(stem, len(rows))


if __name__ == "__main__":
    analyze()
