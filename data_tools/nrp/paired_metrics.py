"""Paired event-level metrics for the post hoc wildfire seed subset."""

import numpy as np


SEEDS = (42, 43, 45)


def iou(counts):
    denom = counts.sum(-1)
    return np.divide(counts[..., 0], denom, out=np.ones_like(denom, dtype=float), where=denom>0)


def summarize(paired, event_ids):
    """Return joint minus separate contrasts, in SEEDS order, resampling fires."""
    event_ids = sorted(event_ids)
    systems = ("joint", "separate")
    expected = {(seed, system) for seed in SEEDS for system in systems}
    rows = {(row["seed"], row["system"]): row["counts"] for row in paired}
    if len(paired) != len(expected) or rows.keys() != expected:
        raise ValueError("Expected one joint and one separate result per retained seed")
    if not event_ids or len(event_ids) != len(set(event_ids)):
        raise ValueError("Test event identifiers must be unique and nonempty")
    if any(counts.keys() != set(event_ids) for counts in rows.values()):
        raise ValueError("Paired counts do not cover exactly the test events")

    def metrics(system):
        counts = np.asarray([[rows[seed, system][e] for e in event_ids] for seed in SEEDS])
        if (counts.shape != (len(SEEDS), len(event_ids), 12, 3)
                or not np.issubdtype(counts.dtype, np.integer) or (counts < 0).any()):
            raise ValueError("Expected nonnegative TP, FP and FN counts for all twelve outputs")
        s = iou(counts)
        af, ba = s[..., 0], s[..., 1]
        front, cumulative = s[..., 2:7].mean(-1), s[..., 7:].mean(-1)
        aggregate = np.stack([af, ba, front, (af + ba + front) / 3, cumulative], axis=-1)
        return np.concatenate([aggregate, s[..., 2:7]], axis=-1)

    joint, separate = map(metrics, systems)
    delta = joint - separate
    draws = np.random.default_rng(731).integers(len(event_ids), size=(10000, len(event_ids)))
    ci = np.quantile(delta.mean(0)[draws].mean(1), [.025, .975], axis=0)
    names = ["af", "ba", "front_mean", "three_task_mean", "reconstructed_ba_mean",
             *[f"front_day_{n}" for n in range(1, 6)]]
    return {
        name: dict(joint=float(joint[..., i].mean()), separate=float(separate[..., i].mean()),
                   delta=float(delta[..., i].mean()), delta_by_seed=delta[..., i].mean(1).tolist(),
                   paired_event_ci95=ci[:, i].tolist())
        for i, name in enumerate(names)
    }
