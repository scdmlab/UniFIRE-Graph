"""Development-only masks for pixels shared with any of the 40 training fires.

True means to exclude the location when computing a sensitivity analysis.
No labels or predictions are read. The same ten-day criterion is used for all
input lengths. The footprint is geometric and does not require matching dates.
"""
from collections import Counter
import hashlib
import json

import numpy as np

from audit_overlap_overnight import DATA, OUT, extent, get


ROOT = OUT / "wildfire_night_20261215"
EDGES = "635d55132d7e436662783d856d05baf538a0ad73fafe2d18bfd11c928c0b9f46"


def _read(path):
    return json.loads(path.read_bytes())


def _times(event, rows):
    static, dates, anchors = get(event, "static", "dates", "anchors")
    assert static.shape == (3, 256, 256) and np.all(np.diff(dates) == 1)
    assert anchors.tolist() == rows and len(set(rows)) == len(rows)
    assert min(rows) >= 9 and max(rows) < len(dates)
    return static, dates


def build():
    """Return event -> exact/footprint -> bool [len(val anchors), 256, 256]."""
    assert __debug__
    manifest = _read(DATA / "manifest.json")
    train, dev = manifest["train"], manifest["val"]
    assert len(train) == 40 and len(dev) == 7 and not train.keys() & dev.keys()
    assert sum(map(len, dev.values())) == 73
    audit = _read(ROOT / "spatial_audit.json")
    pairs = [row["events"] for row in audit["links"]]
    assert len(set(map(tuple, pairs))) == len(pairs) == 26
    assert hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest() == EDGES == audit["edges_sha256"]
    references = {tuple(p["events"]): p for p in _read(ROOT / "overlap_pairs.json") + audit["strip_audit"]}
    assert len(references) == 22
    kinds = Counter()
    yy, xx = np.ogrid[:256, :256]
    masks = {}
    for event, rows in dev.items():
        v_static, v_dates = _times(event, rows)
        v_image = None
        exact = np.zeros((len(rows), 256, 256), dtype=np.bool_)
        footprint = np.zeros_like(exact)
        # Independently derive the footprint by testing translated coordinates
        # against all four image bounds, without relying on extent().
        bounds = np.zeros((256, 256), dtype=np.bool_)
        expected = 0
        for link in audit["links"]:
            pair = tuple(link["events"])
            if event not in pair or pair[1 - pair.index(event)] not in train:
                continue
            side = pair.index(event)
            other = pair[1 - side]
            kinds[link["category"]] += 1
            t_static, t_dates = _times(other, train[other])
            # Offset in the archive is second coordinate minus first.
            dy, dx = link["offset"]
            sy, sx = (dy, dx) if side == 0 else (-dy, -dx)
            i, u = extent(sy)
            j, v = extent(sx)
            assert (i, u) == extent(dy)[::1 - 2*side]
            assert (j, v) == extent(dx)[::1 - 2*side]
            bounds |= (yy + sy >= 0) & (yy + sy < 256) & (xx + sx >= 0) & (xx + sx < 256)
            footprint[:, i, j] = True
            a, b = v_static[:, i, j], t_static[:, u, v]
            assert a.shape == b.shape == (3, link["height"], link["width"])
            same = (a == b).all(axis=0)
            assert same.sum() == link["exact_static"]
            corr = np.corrcoef(a[0].ravel(), b[0].ravel())[0, 1]
            np.testing.assert_allclose(corr, link["elevation_r"], rtol=0, atol=1e-10)
            t_cutoffs = {int(t_dates[t]): t for t in train[other]}
            matched = [(k, s, t_cutoffs[int(v_dates[s])]) for k, s in enumerate(rows)
                       if int(v_dates[s]) in t_cutoffs]
            assert len(np.intersect1d(v_dates, t_dates)) == link["shared_dates"]
            if link["category"] == "approx":
                assert not matched and not link["shared_dates"] and pair not in references
                continue
            ref = references[pair]
            assert ref["offset"] == link["offset"] and ref["static_pixels"] == same.sum()
            assert ref["same_cutoffs"] == len(matched)
            expected += ref["full_history_pixels"]
            count = 0
            if matched:
                if v_image is None:
                    v_image, = get(event, "image")
                    assert v_image.shape == (len(v_dates), 8, 256, 256)
                t_image, = get(other, "image")
                assert t_image.shape == (len(t_dates), 8, 256, 256)
                for k, s, t in matched:
                    vs, ts = slice(s - 9, s + 1), slice(t - 9, t + 1)
                    np.testing.assert_array_equal(v_dates[vs], t_dates[ts])
                    x, y = v_image[vs, :, i, j], t_image[ts, :, u, v]
                    shared = same & (x == y).all(axis=(0, 1)) & (x != 0).any(axis=1).all(axis=0)
                    count += int(shared.sum())
                    exact[k, i, j] |= shared
                del t_image
            assert count == ref["full_history_pixels"], (pair, count)
        assert np.all(footprint == bounds) and not (exact & ~footprint).any()
        # In this fixed set, the training rectangles for each development
        # event are disjoint. Their archived exact counts must add to the union.
        assert int(exact.sum()) == expected
        masks[event] = {"exact": exact, "footprint": footprint}
    assert kinds == {"patch": 7, "strip": 1, "approx": 2}
    assert sum(int(x["exact"].sum()) for x in masks.values()) == 621594
    assert sum(int(x["footprint"].sum()) for x in masks.values()) == 1961892
    return masks


if __name__ == "__main__":
    masks = build()
    for event, pair in masks.items():
        print(event, pair["exact"].shape, {name: int(x.sum()) for name, x in pair.items()})
    print("Verified 73 development samples and ten links to training fires.")
