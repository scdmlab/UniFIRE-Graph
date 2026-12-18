"""Descriptive Graph minus control comparisons on paired wildfire events.

Use the seven direct output count triplets for the intended split. V2 held-out
reports store the test counts in events[event]["counts"], while event_counts
in those same reports is the validation data from the training checkpoint.
"""

import numpy as np


SEEDS = (42, 43, 45)


def _cube(records):
    rows = {r["seed"]: r["event_counts"] for r in records}
    if len(records) != len(SEEDS) or set(rows) != set(SEEDS):
        raise ValueError("Expected exactly one record per seed 42, 43, 45")
    events = sorted(rows[SEEDS[0]])
    if not events or any(set(group) != set(events) for group in rows.values()):
        raise ValueError("Expected the same nonempty event set for all seeds")
    counts = np.asarray([[rows[s][e] for e in events] for s in SEEDS])
    if (counts.shape != (len(SEEDS), len(events), 7, 3)
            or not np.issubdtype(counts.dtype, np.integer) or (counts < 0).any()):
        raise ValueError("Expected seven nonnegative integer TP/FP/FN triplets per event")
    return events, counts


def _tasks(iou):
    return np.stack([iou[..., 0], iou[..., 1], iou[..., 2:].mean(-1)], axis=-1)


def compare(graph, control):
    """Compare two lists of {seed, event_counts} records on a common split.

    IoU is averaged over fires and seeds with equal weights for AF, BA and
    mean daily growth. The primary empty-union score is one. The positive-only
    diagnostic averages over fires with nonzero target support per channel,
    then equally weights all five horizons and the three tasks. It is undefined
    if any channel has no positive ground truth in the entire split.

    The percentile interval resamples paired fires, keeping seeds fixed. It
    describes this comparison and does not correct for adaptive selection.
    """
    events, g = _cube(graph)
    other_events, c = _cube(control)
    if events != other_events:
        raise ValueError("Graph and control event identifiers differ")
    counts = np.stack((g, c))
    truth = counts[..., 0] + counts[..., 2]
    if not np.all(truth == truth[0, 0]):
        raise ValueError("Different target supports across seeds or model arms")
    union = counts.sum(-1)
    iou = np.divide(counts[..., 0], union, out=np.ones(union.shape), where=union > 0)
    tasks = _tasks(iou)
    scores = tasks.mean(-1)
    diff = scores[0] - scores[1]
    by_event = diff.mean(0)
    n = len(events)
    draws = np.random.default_rng(731).integers(n, size=(10000, n))
    interval = np.quantile(by_event[draws].mean(1), [0.025, 0.975])

    zero_tasks = _tasks(np.where(union > 0, iou, 0.0))
    positive = truth[0, 0] > 0
    n_positive = positive.sum(0)
    positive_delta = None
    if np.all(n_positive):
        # Seed and event order are identical across both model arms.
        channel_delta = (iou[0] - iou[1]).mean(0)
        positive_delta = float(_tasks((channel_delta * positive).sum(0) / n_positive).mean())
    return dict(
        graph=float(scores[0].mean()), control=float(scores[1].mean()),
        delta=float(diff.mean()), ci95=interval.tolist(),
        seeds=list(SEEDS), by_seed=diff.mean(1).tolist(),
        events=events, by_event=by_event.tolist(),
        graph_tasks=tasks[0].mean((0, 1)).tolist(),
        control_tasks=tasks[1].mean((0, 1)).tolist(),
        task_delta=(tasks[0] - tasks[1]).mean((0, 1)).tolist(),
        day_delta=(iou[0, ..., 2:] - iou[1, ..., 2:]).mean((0, 1)).tolist(),
        delta_empty0=float((zero_tasks[0] - zero_tasks[1]).mean()),
        delta_positive=positive_delta, positive_events=n_positive.tolist(),
    )
