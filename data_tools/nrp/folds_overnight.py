"""Five deterministic event-level folds of the existing 40 training fires."""
import hashlib
import json
from itertools import combinations


# Exact train and validation IDs and anchor dates, independent of dictionary order.
ANCHOR_HASH = "d67cfdf4720f84fe518a64c4e0dcc1dc0b4060ad27aeaf75581a0aee7e400109"
SIZES = [83, 84, 84, 84, 84]


def make_folds(train: dict) -> list[list[str]]:
    """Balance by window counts using only training ID and number of anchors."""
    weights = {e: len(a) for e, a in train.items()}
    if len(weights) != 40 or sum(weights.values()) != 419 or min(weights.values()) < 1:
        raise ValueError("Expected 40 training fires with 419 windows")
    folds = [[] for _ in range(5)]
    loads = [0] * 5
    for e in sorted(weights, key=lambda e: (-weights[e], e)):
        i = min((j for j in range(5) if len(folds[j]) < 8), key=lambda j: (loads[j], j))
        folds[i].append(e)
        loads[i] += weights[e]

    # Steepest descent on the sum of squared loads. Ties use fold indices
    # then event IDs. Each accepted swap strictly decreases an integer cost.
    while sorted(loads) != SIZES:
        best = None
        for i, j in combinations(range(5), 2):
            for a in folds[i]:
                for b in folds[j]:
                    delta = weights[b] - weights[a]
                    cost = 2 * delta * (loads[i] - loads[j] + delta)
                    move = (cost, i, j, a, b)
                    if cost < 0 and (best is None or move < best):
                        best = move
        if best is None:
            raise ValueError("Could not balance this training manifest by exchanging fires")
        _, i, j, a, b = best
        folds[i].remove(a)
        folds[j].remove(b)
        folds[i].append(b)
        folds[j].append(a)
        loads[i] += weights[b] - weights[a]
        loads[j] += weights[a] - weights[b]
    return [sorted(fold) for fold in folds]


def validate_folds(train, val, folds):
    """Fail closed on changed anchors, leakage, missing fires or wrong batch counts."""
    for group, events, windows in ((train, 40, 419), (val, 7, 73)):
        if not isinstance(group, dict) or len(group) != events:
            raise ValueError("Unexpected event count")
        for event, anchors in group.items():
            if not isinstance(event, str) or not event.isdigit():
                raise ValueError("Expected numeric event ID strings")
            if (not isinstance(anchors, list) or not anchors
                    or any(type(a) is not int or a < 9 for a in anchors)
                    or sorted(set(anchors)) != anchors):
                raise ValueError(f"Invalid history, duplicate or unordered anchors for {event}")
        if sum(map(len, group.values())) != windows:
            raise ValueError("Unexpected number of windows")
    if set(train).intersection(val):
        raise ValueError("An event overlaps the training and validation sets")
    anchor_data = json.dumps({"train": train, "val": val}, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(anchor_data.encode()).hexdigest() != ANCHOR_HASH:
        raise ValueError("The training or validation anchors differ from the original manifest")
    if not isinstance(folds, list) or len(folds) != 5:
        raise ValueError("Expected five folds")
    seen = set()
    sizes = []
    for fold in folds:
        if (not isinstance(fold, list) or len(fold) != 8
                or any(not isinstance(e, str) or e not in train for e in fold)
                or sorted(set(fold)) != fold or seen.intersection(fold)):
            raise ValueError("Expected eight sorted, unique, disjoint training IDs per fold")
        seen.update(fold)
        remaining = set(train).difference(fold)
        left = sum(len(train[e]) for e in remaining)
        held = sum(len(train[e]) for e in fold)
        if (len(remaining) != 32 or left not in (335, 336) or left + held != 419
                or (left + 3) // 4 != 84 or (held + 3) // 4 != 21):
            raise ValueError("Expected 84 fitting and 21 held-fold batches of at most four")
        sizes.append(held)
    if seen != set(train) or sorted(sizes) != SIZES:
        raise ValueError("Incomplete or unbalanced fold coverage")
    if folds != make_folds(train):
        raise ValueError("Fold assignment changed from the deterministic split")
    return True


if __name__ == "__main__":
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "outputs/nrp_unified_wildfire_v1/input/manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    train, val = manifest["train"], manifest["val"]
    folds = make_folds(train)
    validate_folds(train, val, folds)
    if make_folds(dict(reversed(list(train.items())))) != folds:
        raise RuntimeError("The fold assignment depends on dictionary insertion order")
    for i, fold in enumerate(folds):
        n = sum(len(train[e]) for e in fold)
        print(f"Fold {i}: {n} held, {419 - n} fitting windows", *fold)
    invalid = [row[:] for row in folds]
    invalid[1] = sorted([folds[0][0], *folds[1][1:]])
    try:
        validate_folds(train, val, invalid)
    except ValueError:
        print("Verified repeatability, exact anchor lists and rejection of overlapping folds.")
    else:
        raise RuntimeError("Overlapping folds were accepted")
