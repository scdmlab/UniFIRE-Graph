import ast
import csv
import hashlib
import itertools
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

base = Path(__file__).parent
def read(name):
    return json.loads((base / name).read_text(encoding="utf-8-sig"))

def epoch_time(text):
    return datetime.fromisoformat(text.rstrip("Z")[:26] + "+00:00").timestamp()

reference = read("audit-reference.json")
nrp = read("audit-nrp-snapshot.json")
notebook = read("audit-drive-notebook.ipynb")
for cell in notebook["cells"]:
    content = "".join(cell["source"]).rstrip("\n")
    hashes = {hashlib.sha256(s.encode()).hexdigest() for s in [content, content+"\n"]}
    assert {reference["cells_sha256"][cell["id"]], nrp["cells_sha256"][cell["id"]]} <= hashes
assert reference["arrays_sha256"] == nrp["arrays_sha256"]
assert reference["batch_order_sha256"] == nrp["batch_order_sha256"]
data = next("".join(cell["source"]) for cell in notebook["cells"] if cell["id"] == "data")
keys = ("SEEDS", "MODELS", "LOSSES", "PHYSICS")
dims = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(data).body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in keys}
ids = ["_".join(map(str, row)) for row in itertools.product(*(dims[k] for k in keys))]
rows = list(csv.DictReader((base / "input/inventory.csv").open(encoding="utf-8-sig")))
assert ids == [row["run_id"] for row in rows] and len(ids) == len(set(ids)) == 720
runs = read("audit-drive-runs.json")
finished = [r for r in runs if r["Name"] == "complete.json"]
ctime = {r["Path"].split("/")[0]:epoch_time(r["ModTime"]) for r in finished}
assert len(ctime) == len(finished) and set(ctime) == {r["run_id"] for r in rows if r["status"]=="completed"}
assert [r["Path"].split("/")[0] for r in runs if r["Name"] == "last.pt"] == [nrp["resumed"][0]]
pending = [r for r in rows if r["run_id"] not in ctime]
shards = [[r["run_id"] for r in pending[slot::4]] for slot in range(4)]
assert not set(nrp["started"]).difference(set(ids) - ctime.keys())
assert set(itertools.chain.from_iterable(shards)).isdisjoint(ctime)
assert set(itertools.chain.from_iterable(shards)) | ctime.keys() == set(ids)
assert nrp["resumed"][1:] == [21,40,True]
protocol = read("input/gpu_cache_benchmark.json")["protocol"]
assert all(x["protocol"] == protocol and x["epochs"] == 40 for x in nrp["complete"].values())
man = read("audit-drive-manifest.json")
assert (base/"input/manifest.json").read_bytes() == (base/"audit-drive-manifest.json").read_bytes()
events = read("audit-drive-events.json")
drive_sha = {r["Name"]:r["Hashes"]["sha256"] for r in events}
assert len(drive_sha) == len(events)
stage = read("upload.sha256.json")
for split in man.values():
    for event in split:
        name = event+".zip"
        assert hashlib.sha256((base/"input/events"/name).read_bytes()).hexdigest() == drive_sha[name] == stage["events/"+name]
assert all(count == 0 for count in read("audit-unused-anchors.json").values())
unused = set(drive_sha) - {e+".zip" for group in man.values() for e in group}
assert unused == set(read("audit-unused-anchors.json"))
lookup = {r["run_id"]:r for r in rows}
timings = defaultdict(list)
for prev, curr in zip(ids, ids[1:]):
    if curr in ctime and prev in ctime:
        delta = ctime[curr]-ctime[prev]
        if delta > 0:
            timings[lookup[curr]["model"]].append(delta)
historical = {k:statistics.median(v) for k,v in timings.items()}
logs = (base/"audit-nrp-epochs.log").read_text(encoding="utf-8-sig").splitlines()
points = defaultdict(dict)
for line in logs:
    match = re.search(r"a100-(\d+)-v1-.*?\] (\S+) (\S+) epoch (\d+)/40 validation=",line)
    if match:
        slot,stamp,rid,epoch=match.groups()
        slot=int(slot)
        assert rid in shards[slot]
        points[(slot,rid)][int(epoch)] = epoch_time(stamp)
rates = defaultdict(list)
for (slot,rid),ep in points.items():
    for e,t in ep.items():
        if e-1 in ep:
            rates[slot].append((t-ep[e-1])*40/historical[lookup[rid]["model"]])
times = {}
for slot, group in enumerate(shards):
    scale = statistics.median(rates[slot])
    total = sum((1-max(points[(slot,r)], default=0)/40)*historical[lookup[r]["model"]] for r in group)
    times[slot] = {"runs":len(group),"NRP_to_Colab_ratio":round(scale,3),"hours_remaining":round(total*scale/3600,2)}
summary = dict(as_of_utc=datetime.fromtimestamp(max(t for ep in points.values() for t in ep.values()),tz=timezone.utc).isoformat(),
               planned=len(ids),colab_complete=len(ctime),nrp_assigned=len(pending),duplicate_assignments=0,
               missing_assignments=0,finished_at_NRP_snapshot=len(nrp["complete"]),resumed=nrp["resumed"],
               splits={k:{"events":len(v),"windows":sum(map(len,v.values()))} for k,v in man.items()},
               unused_Drive_caches_with_zero_windows=len(unused),verified_array_files=sum(map(len,man.values()))*5,
               arrays_sha256=nrp["arrays_sha256"],batch_order_sha256=nrp["batch_order_sha256"],
               colab_source_reference_torch=reference["torch"],nrp_torch=nrp["torch"],
               historical_median_seconds_per_run={k:round(v,1) for k,v in historical.items()},
               shards=times,number_of_epochs_used_for_NRP_speed={s:len(v) for s,v in rates.items()})
print(json.dumps(summary,ensure_ascii=False,indent=2))
