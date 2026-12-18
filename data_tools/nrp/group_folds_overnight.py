"""Partition events conservatively using ROI positions and terrain matches.

Only the event pairs (no labels, outcomes, or prediction counts), the number
of available windows and the event IDs determine the split.
"""
from functools import lru_cache
import hashlib
import json
from folds_overnight import ANCHOR_HASH

EDGE_DIGEST="635d55132d7e436662783d856d05baf538a0ad73fafe2d18bfd11c928c0b9f46"


def components(train,dev,edges):
    edges=sorted(sorted(pair) for pair in edges)
    assert hashlib.sha256(json.dumps(edges,separators=(",",":")).encode()).hexdigest()==EDGE_DIGEST
    events=set(train)|set(dev)
    assert len(events)==47 and len(train)==40 and len(dev)==7
    unseen=set(events)
    adjacency={e:set() for e in events}
    for e,f in edges:
        adjacency[e].add(f)
        adjacency[f].add(e)
    clusters=[]
    while unseen:
        queue=[min(unseen)]
        cluster=[]
        while queue:
            e=queue.pop()
            if e in unseen:
                unseen.remove(e)
                queue.extend(adjacency[e])
                if e in train:
                    cluster.append(e)
        if cluster:
            clusters.append(sorted(cluster))
    assert len(clusters)==24 and sum(map(len,clusters))==40
    assert sorted(map(len,clusters))==[1]*15+[2]*6+[3,4,6]
    return sorted(clusters)


def assign(train,clusters):
    """Pack whole components in five equal-size folds, balancing windows."""
    def weight(group):
        return sum(len(train[e]) for e in group)
    ordered=sorted(clusters,key=lambda g:(-len(g),-weight(g),g))
    target=(84,84,84,84,83)
    @lru_cache(None)
    def fit(index,slots):
        if index==len(ordered):
            return () if not any(n or w for n,w in slots) else None
        group=ordered[index]
        n,w=len(group),weight(group)
        seen=set()
        for i in sorted(range(5),key=lambda j:(-slots[j][1],-slots[j][0],j)):
            if slots[i] in seen:
                continue
            seen.add(slots[i])
            r,s=slots[i][0]-n,slots[i][1]-w
            if r<0 or s<r or (r==0 and s):
                continue
            result=fit(index+1,slots[:i]+((r,s),)+slots[i+1:])
            if result is not None:
                return (i,)+result
        return None
    indices=fit(0,tuple((8,c) for c in target))
    assert indices is not None
    folds=[[] for _ in target]
    for i,g in zip(indices,ordered):
        folds[i].extend(g)
    assert tuple(weight(f) for f in folds)==target and all(len(f)==8 for f in folds)
    return [sorted(f) for f in folds]


def split(train,folds,i):
    assert 0<=i<5 and len(folds)==5
    out=set(folds[i])
    inner=set(folds[(i+1)%5])
    fit=set(train)-out-inner
    assert len(out)==len(inner)==8 and len(fit)==24 and not out&inner
    parts={k:{e:train[e] for e in sorted(ids)} for k,ids in (("fit",fit),("val",inner),("oof",out))}
    assert sum(map(len,parts["fit"].values())) in (251,252)
    assert all(sum(map(len,parts[k].values())) in (83,84) for k in ("val","oof"))
    return parts


def design(train,dev,edges):
    source=json.dumps({"train":train,"val":dev},sort_keys=True,separators=(",",":"))
    assert hashlib.sha256(source.encode()).hexdigest()==ANCHOR_HASH
    clusters=components(train,dev,edges)
    folds=assign(train,clusters)
    for i in range(5):
        parts=split(train,folds,i)
        assert set.union(*map(set,parts.values()))==set(train)
        for c in clusters:
            assert sum(set(c)<=set(g) for g in parts.values())==1
        for k,g in parts.items():
            assert set(g).isdisjoint(dev)
            for e,f in edges:
                if e in train and f in train:
                    assert (e in g)==(f in g)
    return clusters,folds


def local_inputs():
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]/"outputs"
    manifest=json.loads((root/"nrp_unified_wildfire_v1/input/manifest.json").read_text(encoding="utf8"))
    matches=json.loads((root/"wildfire_night_20261215/spatial_links.json").read_text(encoding="utf8"))
    return manifest["train"],manifest["val"],sorted(matches)


if __name__=="__main__":
    train,dev,edges=local_inputs()
    groups,folds=design(train,dev,edges)
    assert design(dict(reversed(list(train.items()))),dev,edges[::-1])==(groups,folds)
    for i,f in enumerate(folds):
        sizes={k:sum(map(len,g.values())) for k,g in split(train,folds,i).items()}
        print("fold",i,sizes,f)
    try:
        design(train,dev,edges[:-1])
    except AssertionError:
        print("Validated component separation, deterministic ordering, missing edge detection.")
    else:
        raise AssertionError("Missing linkage was accepted")
