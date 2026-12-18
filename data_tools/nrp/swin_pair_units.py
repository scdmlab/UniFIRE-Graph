"""Independent balanced four-arm comparison. Never depend on arrival weights."""
from five_common import rid,DAYS,SEEDS

KINDS=("noarrival","af","ba","front")


def units(p):
    assert p["study"]=="swin_pair" and p["seeds"]==SEEDS and p["days"]==DAYS
    assert [m["kind"] for m in p["models"]]==list(KINDS)
    for f in (0,1,2,3,4,-1):
        for seed in p["seeds"]:
            for m in p["models"]:
                assert m["key"]=="swin_pair."+m["kind"] and m["epochs"]==40
                assert not m["parent"] and m["physics"]=="none" and m["base"]=="bce_dice"
                yield dict(run_id=rid(m["key"],f,seed),model=m["key"],seed=seed,fold=f,parent=None,
                           epochs=40,version="swin_pair",kind=m["kind"])
