"""Re-evaluate V6 joint and specialist checkpoints without changing model selection.

--prepare       Verify and unpack only the validation and test archives.
No arguments    Reproduce epoch 40, reusing matching local records on restart.
--best          Additionally evaluate the original selected weights on this GPU.
--report-only   Read existing counts and regenerate the tables, with no inference.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from metrics_v3 import SEEDS
from report_review import OUT, SINGLE, checked_counts
from report_v9 import DAILY, HEADS, METRICS, bootstrap, scores
from report_windows import LENGTHS, ci, pct, read, signed, table


HERE = Path(__file__).resolve().parent
ROOT = OUT / "last40"
ARCHIVE = OUT.parent / "nrp_unified_wildfire_v1"
NOTEBOOK = HERE.parent / "colab/unified_wildfire_a100.ipynb"
EVENTS = ROOT / "events"
MEMBERS = {"anchors.npy", "dates.npy", "image.npy", "label.npy", "static.npy"}
SPLITS = {"val": (7, 73), "test": (12, 121)}
ARMS = ("noarrival", *SINGLE)
RUNS = [f"{s}_{a}" for s in SEEDS for a in ARMS]
LABEL = {"last40": "固定第 40 轮", "best": "原选点本机复现", "nrp": "原选点 NRP",
         "noarrival": "联合", "separate": "三模型", "val": "验证集", "test": "测试集"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def protocol():
    plan = read(OUT / "plan.json")
    checks = read(ARCHIVE / "upload.sha256.json")
    source = ARCHIVE / "input/manifest.json"
    if digest(source) != checks["manifest.json"]:
        raise ValueError("Manifest differs from upload")
    manifest = read(source)
    cfg = dict(version=1, manifest=manifest, batch=4, epochs=40, window=10, horizon=5)
    if (hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest() != plan["original"]
            or tuple(plan["seeds"]) != SEEDS or tuple(plan["days"]) != LENGTHS or plan["epochs"] != 40):
        raise ValueError("Unexpected data protocol or training plan")
    for name, sha in plan["files"].items():
        path = NOTEBOOK if name == NOTEBOOK.name else HERE / name
        if digest(path) != sha:
            raise ValueError(f"Training source changed: {path}")
    for split, sizes in SPLITS.items():
        group = manifest[split]
        if sizes != (len(group), sum(map(len, group.values()))):
            raise ValueError(f"Unexpected samples in {split}")
    if set(manifest["val"]) & set(manifest["test"]):
        raise ValueError("Overlapping evaluation events")
    return plan, manifest, checks


def prepare(manifest, checks):
    """Allow only the five flat NPY names in each SHA-verified event archive."""
    if EVENTS.resolve() != OUT.resolve() / "last40" / "events":
        raise ValueError("Unsafe event cache path")
    EVENTS.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for event, anchors in manifest[split].items():
            if not re.fullmatch(r"[A-Za-z0-9_]+", event):
                raise ValueError(f"Invalid event name {event!r}")
            key = f"events/{event}.zip"
            path = ARCHIVE / "input" / key
            if digest(path) != checks[key]:
                raise ValueError(f"Archive digest mismatch for {event}")
            target = EVENTS / event
            if target.resolve() != EVENTS.resolve() / event:
                raise ValueError(f"Unexpected link at {target}")
            target.mkdir(exist_ok=True)
            with ZipFile(path) as z:
                if (len(z.namelist()) != len(MEMBERS) or set(z.namelist()) != MEMBERS
                        or sum(m.file_size for m in z.infolist()) > 512 * 1024**2):
                    raise ValueError(f"Unexpected archive layout in {path}")
                for name in sorted(MEMBERS):
                    dest = target / name
                    if dest.is_symlink() or dest.resolve() != target.resolve() / name:
                        raise ValueError(f"Unexpected link at {dest}")
                    with z.open(name) as src:
                        if dest.exists():
                            if hashlib.file_digest(src, "sha256").hexdigest() != digest(dest):
                                raise ValueError(f"Cached event differs from the archive: {dest}")
                        else:
                            with tempfile.TemporaryDirectory(dir=target) as tmp:
                                member = Path(tmp) / name
                                with member.open("xb") as out:
                                    shutil.copyfileobj(src, out, length=1024**2)
                                member.rename(dest)
            if np.load(target / "anchors.npy", allow_pickle=False).tolist() != anchors:
                raise ValueError(f"Anchor mismatch for {event}")
        print("Verified", split, *SPLITS[split], "events / dates", flush=True)


def save_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        source = Path(tmp) / path.name
        source.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
        source.rename(path)


def record_path(source, split, rid, d):
    folder = OUT if source == "nrp" else ROOT / "records" / source
    return folder / split / f"{rid}_{d:02d}.json"


def infer(plan, manifest, sources):
    import torch
    from unified_worker import colab_definitions
    from window_worker import recent
    from worker_review import make_model, selection

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_name()
    c = colab_definitions(NOTEBOOK)
    if (c["T"], c["K"], c["BATCH"], c["EPOCHS"]) != (10, 5, 4, 40):
        raise ValueError("Unexpected notebook settings")
    recipes = {r["run_id"]: r for r in plan["rows"]}
    for source in sources:
        weights = (ROOT if source == "last40" else OUT) / "weights"
        missing = [rid for rid in RUNS if not (weights / f"{rid}.pt").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {source} checkpoints: {', '.join(missing)}")
        for split in SPLITS:
            cache = None
            for rid in RUNS:
                row = recipes[rid]
                path = weights / f"{rid}.pt"
                sha = digest(path)
                ck = torch.load(path, map_location="cpu", weights_only=True)
                epoch = ck["epoch"]
                if (ck["protocol"] != plan["id"] or ck["run_id"] != rid or not 1 <= epoch <= 40
                        or source == "last40" and epoch != 40):
                    raise ValueError(f"Wrong checkpoint in {path}")
                if source == "best":
                    original = read(record_path("nrp", "val", rid, 10))
                    if (original["checkpoint_sha256"], original["epoch"]) != (sha, epoch):
                        raise ValueError(f"Not the selected checkpoint for {rid}")
                model = make_model(row["kind"], c)
                model.load_state_dict(ck["model"], strict=True)
                del ck
                model.cuda().eval()
                meta = dict(row, id=plan["id"], source=source, split=split, epoch=epoch,
                            checkpoint_sha256=sha, gpu=gpu, torch_version=str(torch.__version__))
                for d in LENGTHS:
                    dest = record_path(source, split, rid, d)
                    if dest.exists():
                        r = read(dest)
                        if any(r[k] != v for k, v in dict(meta, days=d).items()):
                            raise ValueError(f"Existing replay does not match: {dest}")
                        continue
                    if cache is None:
                        cache = c["GPUWindows"](c["Windows"](EVENTS, manifest[split]))
                    loader = c["batch_loader"](recent(cache, d))
                    with torch.no_grad():
                        value = c["evaluate"](model, loader, torch.device("cuda"))
                    save_record(dest, dict(meta, days=d, task_score=selection(row, value), **value))
                del model
                print(source, split, rid, "epoch", epoch, "complete", flush=True)
            del cache


def ready(source):
    return all(record_path(source, split, rid, d).is_file()
               for split in SPLITS for rid in RUNS for d in LENGTHS)


def load_counts(source, split, events, plan, stamps):
    """Stack by history, seed, event, active output and TP/FP/FN."""
    baseline = read(OUT.parent / "unified_wildfire_v6" / split / "42_space_10.json")
    raw = np.asarray([baseline["event_counts"][e] for e in events])
    truth = raw[..., 0] + raw[..., 2]
    recipes = {r["run_id"]: r for r in plan["rows"]}
    cubes, epochs, devices = {}, {}, set()
    for arm in ARMS:
        seeds, epochs[arm] = [], []
        for seed in SEEDS:
            rid = f"{seed}_{arm}"
            history = []
            for d in LENGTHS:
                path = record_path(source, split, rid, d)
                r = read(path)
                expected = dict(recipes[rid], id=plan["id"], split=split, days=d)
                if source != "nrp":
                    expected["source"] = source
                if (any(r[k] != v for k, v in expected.items()) or not 1 <= r["epoch"] <= 40
                        or source == "last40" and r["epoch"] != 40):
                    raise ValueError(f"Wrong record at {path}")
                key = ("last40" if source == "last40" else "selected", rid)
                stamp = (r["checkpoint_sha256"], r["epoch"])
                if not re.fullmatch("[a-f0-9]{64}", stamp[0]) or stamps.setdefault(key, stamp) != stamp:
                    raise ValueError(f"Checkpoint mismatch in {path}")
                devices.add(r["gpu"])
                counts, _ = checked_counts(r, events, truth)
                history.append(counts)
            seeds.append(history)
            epochs[arm].append(stamp[1])
        cubes[arm] = np.stack(seeds, axis=1)
    cubes["separate"] = np.concatenate([cubes[a] for a in SINGLE], axis=3)
    epochs["separate"] = [" / ".join(str(epochs[a][j]) for a in SINGLE) for j in range(len(SEEDS))]
    return {a: cubes[a] for a in ("noarrival", "separate")}, epochs, devices


def summarize(split, source, cubes, epochs):
    """One row per system, length and seed, plus averages and paired intervals."""
    metrics = {a: scores(x) for a, x in cubes.items()}
    present = metrics["noarrival"][2]
    empty = ~present[:, 2:]
    n = len(present)
    draws = np.random.default_rng(731).integers(n, size=(10_000, n))
    rows = {}
    for i, d in enumerate((*LENGTHS, "mean")):
        ix = slice(None) if d == "mean" else slice(i, i + 1)
        diff = metrics["noarrival"][1][ix] - metrics["separate"][1][ix]
        intervals = bootstrap(diff.mean((0, 1)), present, draws)
        for j, seed in enumerate((*SEEDS, "mean")):
            ss = slice(None) if seed == "mean" else slice(j, j + 1)
            for arm, cube in cubes.items():
                q = cube[ix, ss]
                predicted = q[..., 0] + q[..., 1]
                counts = predicted.sum((0, 1, 2))
                row = dict(split=split, source=source, kind=arm, days=d, seed=seed,
                           epoch=epochs[arm][j] if seed != "mean" else "")
                for k, v in metrics[arm][0].items():
                    row[k] = v[ix, ss].mean()
                for k, count in zip(("af", "ba", *DAILY), counts):
                    row["pred_" + k] = int(count)
                front = predicted[..., 2:]
                row.update(pred_front=int(counts[2:].sum()), zero_front=int(not front.any()),
                           tp_front=int(q[..., 2:, 0].sum()), zero_baseline=empty.mean(),
                           empty_credit=((front == 0) & empty).mean(),
                           empty_false_alarm=(front[..., empty] > 0).mean(),
                           front_empty0=row["front"] - ((front == 0) & empty).mean())
                for k in METRICS:
                    row["delta_" + k] = (metrics["noarrival"][0][k][ix, ss]
                                         - metrics["separate"][0][k][ix, ss]).mean()
                    lo, hi = intervals[k] if seed == "mean" else (None, None)
                    row["ci_low_" + k], row["ci_high_" + k] = lo, hi
                rows[arm, d, seed] = row
    return rows


def section(lines, split, groups):
    lines.extend(["## " + LABEL[split], ""])
    for d, title in (("mean", "六种输入长度等权均值"), (10, "10 天输入")):
        lines.extend([f"### {title}", ""])
        absolute, paired, by_seed = [], [], []
        for source, rows in groups.items():
            r = rows["noarrival", d, "mean"]
            cells = [LABEL[source]]
            for k in METRICS:
                interval = ci((r["ci_low_" + k], r["ci_high_" + k]))
                cells.append(f"{signed(r['delta_' + k])} [{interval}]")
            paired.append(cells)
            for arm in ("noarrival", "separate"):
                r = rows[arm, d, "mean"]
                absolute.append([LABEL[source], LABEL[arm],
                                 *[pct(r[k]) for k in (*METRICS, "empty_credit", "front_empty0",
                                                       "empty_false_alarm")]])
                for s in SEEDS:
                    r = rows[arm, d, s]
                    by_seed.append([LABEL[source], LABEL[arm], s, r["epoch"],
                                    *[pct(r[k]) for k in METRICS],
                                    *[f"{r['pred_' + k]:,}" for k in ("af", "ba", "front")],
                                    "是" if r["zero_front"] else "否"])
        lines.extend([f"在该划分上始终预测无新增的 FFPM 为 {pct(r['zero_baseline'])}%，"
                      "仅计真值非空火场时为 0%。", ""])
        table(lines, ["检查点", "系统", *HEADS, "空并集贡献", "空并集计 0", "空目标误报率"], absolute)
        lines.extend(["**联合减三模型，差值与配对 95% 区间（百分点）**", ""])
        table(lines, ["检查点", *HEADS], paired)
        lines.extend(["**逐种子 IoU 与预测正像素总次数**", ""])
        table(lines, ["检查点", "系统", "种子", "轮次", *HEADS,
                      "AF 正像素", "BA 正像素", "FFPM 正像素", "FFPM 全零"], by_seed)


def report(plan, manifest, sources):
    sources = list(sources)
    if ready("nrp"):
        sources.insert(0, "nrp")
    lines = [
        "# V6 单任务蔓延预测退化与固定轮次复核", "",
        "原验证流程按三任务综合或单任务的验证 IoU 选点，六时长均值占 75%，10 天另占 25%。"
        "观察到蔓延任务可能偏向全零预测后，补充比较同一批训练的第 40 轮。"
        "该事后诊断保留原选点结果，不按测试表现改选轮次。", "",
        "联合模型为 Space 无 arrival，三个独立模型也只用 BCE + Dice。"
        "三模型仅取各自监督的 AF、BA、FFPM 通道，轮次按这一顺序列出。"
        "所有权重对六种输入长度共用，均为普通推理。每个划分的分数只使用该划分的火场。", "",
        "每个火场逐通道跨日期汇总有效像素，IoU 空并集计 1。AF、BA 和未来五日新增 IoU 均值"
        "各占综合分的三分之一。非空 FFPM 每日仅计真值非空的火场。空并集贡献为真值和预测"
        "都为空的火场与预测日组合占比。空并集计 0 列移除该贡献，分母不变。空目标误报率"
        "表示真值为空的火场与预测日组合中出现至少一个误报像素的比例。", "",
        "表内分数以百分数显示。正像素为有效掩膜内 TP + FP，按日期、预测日和所列输入长度"
        "累计次数，重复位置可多次计数。仅当五天预测正像素之和为零时标记 FFPM 全零。"
        "每个长度的逐日结果另见 [scores.csv](scores.csv)，分数为小数，计数为总次数，"
        "所有 delta 均为联合减三模型。", "",
        "区间采用 10,000 次配对火场重采样，同一抽样保留全部对应的种子和时长。"
        "非空 FFPM 区间跳过至少一个预测日无正例的抽样。种子 42、43、45 曾经筛选，"
        "测试火场已用于开发，区间未校正筛选和多重比较。", "",
    ]
    if "nrp" not in sources:
        lines.extend(["原 NRP 记录尚未齐全，本页未汇总该组。", ""])
    if "best" not in sources:
        lines.extend(["未包含原选点在本机的复现。跨设备比较也可能受到数值舍入影响。", ""])
    rows, stamps, local = [], {}, set()
    for split in SPLITS:
        groups = {}
        for source in sources:
            cubes, epochs, devices = load_counts(source, split, sorted(manifest[split]), plan, stamps)
            if source != "nrp":
                local.update(devices)
            group = summarize(split, source, cubes, epochs)
            groups[source] = group
            rows.extend(group.values())
        section(lines, split, groups)
    if len(local) != 1:
        raise ValueError(f"Local runs must use the same GPU type: {local}")
    lines[2:2] = [f"本机复现使用 {next(iter(local))}，CUDA BF16，概率阈值 0.5。", ""]
    with (ROOT / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    print("Reported", sources, "rows", len(rows), ROOT, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    parser.add_argument("--best", action="store_true")
    args = parser.parse_args()
    plan, manifest, checks = protocol()
    sources = ["last40"]
    if args.best or ready("best"):
        sources.append("best")
    if not args.report_only:
        prepare(manifest, checks)
        if args.prepare:
            return
        infer(plan, manifest, sources)
    report(plan, manifest, sources)


if __name__ == "__main__":
    main()
