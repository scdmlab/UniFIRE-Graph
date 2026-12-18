"""Build an independent five-observation-day cache for the V6 review.

Run locally with Python and rasterio. This only reads the source rasters and
main split. It uses the notebook's complete packing and target code unchanged.
"""
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RAW = Path("D:/ts-satfire")
NOTEBOOK = ROOT / "data_tools/colab/unified_wildfire_a100.ipynb"
ORIGINAL = ROOT / "outputs/nrp_unified_wildfire_v1/input/manifest.json"
DEST = ROOT / "outputs/unified_wildfire_v6_review/short5"
MEMBERS = ("anchors.npy", "dates.npy", "image.npy", "label.npy", "static.npy")


def definitions():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8-sig"))
    data, = (cell for cell in notebook["cells"] if cell.get("id") == "data")
    c = {}
    exec(compile("".join(data["source"]), str(NOTEBOOK), "exec"), c)
    if (c["T"], c["K"], c["SIZE"]) != (10, 5, 256):
        raise ValueError("Unexpected source protocol")
    # This is a fresh namespace. Both pack_event and Windows use its globals.
    c["T"] = 5
    return c


def unpack(archive, target):
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != list(MEMBERS):
            raise ValueError(f"Unexpected archive layout in {archive}")
        with z.open("anchors.npy") as f:
            anchors = np.load(f, allow_pickle=False).tolist()
        if anchors:
            target.mkdir()
            for name in MEMBERS:
                with z.open(name) as src, (target / name).open("xb") as dest:
                    shutil.copyfileobj(src, dest)
    return anchors


def check_windows(c, root, manifest):
    windows = c["Windows"](root, manifest)
    if not len(windows) or len(windows) != sum(map(len, manifest.values())):
        raise ValueError("Missing windows")
    shapes = [(5, 8, 256, 256), (3, 256, 256)] + [(7, 256, 256)] * 2 + [(5, 256, 256)] * 2
    for index, (event, anchor) in enumerate(windows.rows):
        *fields, name = windows[index]
        if name != event or [x.shape for x in fields] != shapes:
            raise ValueError(f"Unexpected shapes at {event}/{anchor}")
        if not all(x.dtype == np.float32 and np.isfinite(x).all() for x in fields):
            raise ValueError(f"Invalid values at {event}/{anchor}")
    return len(windows)


def main():
    original = json.loads(ORIGINAL.read_text(encoding="utf-8-sig"))
    excluded = set().union(*(original[key] for key in ("train", "val", "test")))
    all_events = {p.name: p for p in RAW.iterdir() if (p / "VIIRS_Day").is_dir()}
    candidates = sorted(all_events.keys() - excluded)
    if len(excluded) != 59 or len(candidates) != 119 or not excluded <= all_events.keys():
        raise ValueError("Main split or local event inventory has changed")
    if DEST.exists():
        raise FileExistsError(f"Refusing to replace {DEST}")
    c = definitions()
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.resolve().is_relative_to(ROOT / "outputs"):
        raise ValueError("Output directory is not inside the project")
    manifest, records = {}, {}
    with TemporaryDirectory(dir=DEST.parent, prefix="short5-") as scratch:
        stage = Path(scratch) / "short5"
        events = stage / "events"
        events.mkdir(parents=True)
        for j, name in enumerate(candidates, 1):
            event = all_events[name]
            archive = Path(scratch) / "event.zip"
            packed = c["pack_event"](event, archive)
            anchors = unpack(archive, events / name) if packed else []
            record = records[name] = dict(packed=packed, anchors=anchors)
            if anchors:
                dates = np.load(events / name / "dates.npy").astype("datetime64[D]")
                record["cutoff_dates"] = dates[anchors].astype(str).tolist()
                manifest[name] = anchors
            if j % 10 == 0 or j == len(candidates):
                print(f"Checked {j}/{len(candidates)}, eligible {len(manifest)}", flush=True)

        windows = check_windows(c, events, manifest)
        summary = dict(
            source=RAW.resolve().as_posix(),
            notebook=NOTEBOOK.relative_to(ROOT).as_posix(),
            notebook_sha256=hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest(),
            excluded_manifest=ORIGINAL.relative_to(ROOT).as_posix(),
            excluded_manifest_sha256=hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
            excluded_event_ids=sorted(excluded), candidates=len(candidates),
            T=c["T"], K=c["K"], SIZE=c["SIZE"],
            eligible_events=len(manifest), windows=windows, records=records,
            scope="All eligible unseen event IDs. Event ID exclusion alone does not rule out spatial or temporal overlap.",
        )
        for name, data in (("manifest", manifest), ("eligibility", summary)):
            (stage / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        if not stage.resolve().is_relative_to(DEST.parent.resolve()) or DEST.exists():
            raise ValueError("Unexpected cache path or existing destination")
        stage.rename(DEST)
    print(f"{len(manifest)} events, {windows} anchors at {DEST}")


if __name__ == "__main__":
    main()
