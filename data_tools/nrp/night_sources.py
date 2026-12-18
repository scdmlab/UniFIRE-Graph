"""Local audit of archived training code and paths recorded by the workers.

No remote filesystem access. No evaluation or loading of weight binaries.
"""
import csv
import io
import json
import hashlib
from pathlib import Path
import re

from night_archive import ROOT, EXPECTED
from report_v24 import folder, read, identity, table, DAYS, SEEDS, REVIEW

HERE = Path(__file__).resolve().parent
HISTORICAL = [6, REVIEW, 8, 9, 11, 12, 13, 14]
SUBSETS = {6: ["plain", "self", "time", "space", "joint"], REVIEW: ["noarrival"],
           8: ["point", "message"], 9: ["focus"], 11: ["local"]}
MAIN = {REVIEW: "universal_v6", 11: "support_v11", 21: "universal_v8",
        22: "universal_v20", 25: "universal_v8", 26: "universal_v20", 29: "universal_v27",
        31: "universal_v6", 34: "universal_v30"}


def sha(content):
    return hashlib.sha256(content.encode("utf8")).hexdigest()


def bundle(v, orig):
    path = folder(v)
    p = read(path/"plan.json")
    assert identity(p) == p["id"] == p["plan_id"] and p["original"] == orig
    assert p["days"] == DAYS and p["seeds"] == SEEDS
    fn = "a100.json" if v in (6, REVIEW) else "val.json"
    cm, *jobs = read(path/fn)["items"]
    assert cm["kind"] == "ConfigMap" and jobs
    data = cm["data"]
    assert json.loads(data["plan.json"]) == p
    assert {k:sha(val) for k,val in data.items() if k != "plan.json"} == p["files"]
    worker = "worker_review.py" if v == REVIEW else f"worker_v{v}.py"
    mod = MAIN.get(v, f"universal_v{v}") + ".py"
    assert mod in p["files"] and worker in p["files"]
    trainer = data[worker].replace(" ", "")
    if v == REVIEW:
        assert 'ifkind=="noarrival":\nreturnUniversal("space")' in trainer
    assert mod[:-3] in data.get("fold_train.py", "") + data[worker], (v, mod)
    version = str(v).replace("_", "-")
    if v != 11:
        assert 'folder=root/"runs"/rid' in trainer and '"best.pt"' in trainer
        if "folds" in p:
            assert """root=ROOT/f"study-v{plan['version']}"/plan["id"]""" in trainer
        else:
            assert f'root=ROOT/"study-v{version}"/plan["id"]' in trainer
    else:
        assert 'best=ROOT/"study-v9"/p["reference"]/"runs"/info["run_id"]/"best.pt"' in trainer
    assert any('ROOT=Path("/workspace")' in data[k].replace(" ", "") for k in p["files"] if k.endswith(".py"))
    for j in jobs:
        spec = j["spec"]["template"]["spec"]
        mounts = spec["containers"][0]["volumeMounts"]
        names = {m["mountPath"]:m["name"] for m in mounts}
        vols = {m["name"]:m for m in spec["volumes"]}
        assert vols[names["/workspace"]]["persistentVolumeClaim"]["claimName"] == "tang-unified-wildfire-v1"
        assert vols[names["/study"]]["configMap"]["name"] == cm["metadata"]["name"]
    matches = []
    for k in p["files"]:
        assert Path(k).name == k
        if (HERE/k).is_file():
            assert (HERE/k).read_text(encoding="utf8") == data[k], (v,k)
            matches.append(k)
    assert mod in matches
    return p, mod, worker, fn, len(matches)


def fit_list(v,p):
    if v in SUBSETS:
        return [dict(run_id=f"{s}_{k}",seed=s,kind=k) for s in SEEDS for k in SUBSETS[v]]
    assert len(p["rows"]) == EXPECTED.get(v,len(p["arms"])*3)
    return p["rows"]


def replay_ids(v,p):
    if v != 18:
        return set()
    path = folder("18_a100")
    assert read(path/"plan.json") == p
    repeat = set(read(path/"device_audit.json")["rerun_ids"])
    assert len(repeat) == 4
    for j in read(path/"matched_jobs.json")["items"]:
        spec = j["spec"]["template"]["spec"]
        launch = spec["containers"][0]["command"][-1]
        assert "w.ROOT=Path('/workspace/v18-a100-replay')" in launch and p["id"] in launch
        assert all(repr(rid) in launch for rid in repeat)
        assert any(m.get("configMap",{}).get("name") == f"tang-wfv18-{p['id'][:10]}-val"
                   for m in spec["volumes"])
    return repeat


def inventory(v, p, locked, writer):
    replay = replay_ids(v,p)
    base = folder("18_a100" if v == 18 else v)
    rows = fit_list(v,p)
    assert len({r["run_id"] for r in rows}) == len(rows)
    inits = set()
    for row in rows:
        rid = row["run_id"]
        fingerprints = set()
        for split in (["val","oof"] if "folds" in p else ["val"]):
            for day in DAYS:
                r = read(base/split/f"{rid}_{day:02d}.json")
                assert (r["id"],r["split"],r["days"]) == (p["id"],split,day)
                assert all(r[k] == a for k,a in row.items())
                fingerprints.add((r["checkpoint_sha256"],r["epoch"]))
        (digest, epoch), = fingerprints
        assert re.fullmatch("[0-9a-f]{64}",digest)
        prefix = "/workspace/v18-a100-replay" if rid in replay else "/workspace"
        path = f"{prefix}/study-v{str(v).replace('_','-')}/{p['id']}/runs/{rid}/best.pt"
        parent = ""
        if p.get("initial"):
            key = f"f{row['fold']}_{row['seed']}_message" if "fold" in row else str(row["seed"])
            ref = p["initial"][key]
            parent = ref["sha256"]
            pid, run, source_epoch, source_path = locked[parent]
            assert (pid, run) == (p["reference"],ref["run_id"])
            assert ref.get("epoch",source_epoch) == source_epoch and ref.get("path",source_path) == source_path
            inits.add(key)
        if v == 11:
            assert parent == digest and source_epoch == epoch
            path = source_path
        else:
            assert digest not in locked
            locked[digest] = p["id"], rid, epoch, path
        writer.writerow([v, p["id"], rid, row["seed"], row.get("fold",""), row["kind"], epoch,
                         digest, path, parent, base.name, "calibration" if v == 11 else "fit"])
    assert inits == set(p.get("initial",{}))
    return len(rows)


def main():
    assert __debug__
    orig = read(folder(8)/"plan.json")["original"]
    lines = ["# 模型实现、验证记录与检查点位置", ""]
    rows, locked, sources = [], {}, set()
    total = compared = nfits = 0
    versions = [v for v in EXPECTED if (folder(v)/"analysis_zh.md").is_file()]
    buf = io.StringIO()
    wr = csv.writer(buf)
    wr.writerow(["version","plan","run_id","seed","fold","arm","epoch","sha256","worker_path",
                 "initial_sha256","output_dir","type"])
    for v in HISTORICAL+versions:
        p, mod, worker, fn, matched = bundle(v,orig)
        n = inventory(v,p,locked,wr)
        if v in versions:
            nfits += n
        sources.update(p["files"].values())
        total += len(p["files"])
        compared += matched
        root = f"../{folder(v).name}"
        rows.append([f"[V{v}]({root}/plan.json)", f"[{mod}](../../data_tools/nrp/{mod})",
                     f"[{worker}]({root}/{fn})", len(p["files"]), n])
    assert nfits == sum(EXPECTED[v] for v in versions)
    assert len(locked) == sum(x[-1] for x in rows)-3
    lines.extend([f"从 {len(rows)} 个本地作业包读取计划与源码，逐项重算 SHA-256，"
                  f"{total} 项代码或笔记本引用全部与各自计划一致，去重后有 {len(sources)} 份不同内容。"
                  f"其中 {compared} 项在 data_tools/nrp 下有同名文件，统一换行后也与封包文本一致。"
                  "多个版本会复用基础实现。有些入口脚本由提交程序即时生成，完整文本在作业包的 items[0].data 中。", "",
                  f"[检查点清单](checkpoint_index.csv) 收录本夜 {nfits} 次正式拟合和 "
                  f"{len(locked)-nfits} 个历史参照检查点，另列 3 条共用 V9 Focus 权重的 V11 Local 校准记录。"
                  "逐一核对六时长、选模和适用的折外记录共用的摘要与轮次。"
                  "凡计划带 initial，按来源计划、种子和适用的折号追溯至原始记录，核对摘要及已登记的路径。", "",
                  "**路径依据归档程序推导。** worker_path 是 NRP 训练容器挂载卷内的位置，"
                  "这些路径不在本地电脑上。摘要来自已导出的计数记录。"
                  "此次没有重新读取集群上的权重二进制文件，不能保证当前仍可下载。", "",
                  "## 如何定位一行结果", "",
                  "1. 由下表进入版本计划和模型源码。入口链接指向当时的作业包，使用显示的键可找到对应脚本。",
                  "2. 在清单中按 version、arm、seed 过滤，分折研究还要指定 fold。"
                  "例如 V23 的 fire、种子 42 对应 42_fire。V23 的结构继承 V20，V23 文件主要控制 AF 的更新时点。",
                  "3. 在 outputs 下的 output_dir 中按 val 或 oof 查找 run_id 加下划线和两位天数的 JSON 文件。"
                  "例如 [42_fire 的十天开发结果](../unified_wildfire_v23/val/42_fire_10.json)。"
                  "val 是选模事件，oof 是对应折中未参与训练或选模的事件。",
                  "4. 初始权重列可关联另一行 sha256。V18 仅收录正式 A100 结果，四条复跑路径有额外目录。"
                  "V6 Review 仅列复用的 noarrival，V9 仅列 Focus，V11 仅列 Local。", ""])
    table(lines, ["版本计划","核心实现","封包中的入口","引用数","清单行数"], rows)
    lines.extend(["[核查程序](../../data_tools/nrp/night_sources.py) · [正式训练计数](NIGHT_ARCHIVE.md)", ""])
    for name, body in (("checkpoint_index.csv",buf.getvalue()),("SOURCES.md","\n".join(lines))):
        dest = ROOT/name
        tmp = dest.with_suffix(dest.suffix+".tmp")
        tmp.write_bytes(body.encode("utf8"))
        tmp.replace(dest)
    print("Verified",len(rows),"bundles,",total,"source references,",len(locked),"distinct checkpoints,",nfits,"overnight.")


if __name__ == "__main__":
    main()
