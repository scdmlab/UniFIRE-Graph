"""Export the graph chosen by validation, then build an offline PyTorch package."""
import argparse
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED

from export_universal import export_selected
from launch_v7 import OUT, HERE, read
from package_space import DOC, LOADER
from report_v7 import choose


def metadata():
    p, decision = read(OUT/"plan.json"),read(OUT/"selection.json")
    kind = choose()[0]
    assert decision["kind"] == kind and decision["id"] == p["id"]
    m = dict(study="V7",kind=kind,id=p["id"],seeds=p["seeds"],days=p["days"],files={})
    for seed in m["seeds"]:
        rid = f"{seed}_{kind}"
        record = read(OUT/"val"/(rid+"_10.json"))
        assert record["checkpoint_sha256"] == decision["checkpoints"][rid]
        m["files"][str(seed)] = dict(run_id=rid,epoch=record["epoch"],sha256=record["checkpoint_sha256"],
            path=f"/workspace/study-v7/{p['id']}/runs/{rid}/best.pt")
    return m, p


def main(export):
    m,p = metadata()
    target = OUT / "selected"
    if export:
        export_selected(m, target)
    assert read(target/"selection.json") == m
    kind = m["kind"]
    loader = LOADER.replace("V6 Space", "V7 " + kind).replace("from universal_v6", "from universal_v7")
    doc = DOC.replace("V6 Space","V7 " + kind.title())
    doc += """
## V7 继续训练

三个种子分别从各自的 V6 Space 权重开始，新增 16 轮训练预算，按验证分保留每个种子的一个检查点。
训练时限制 10 天模型在 8 天模型判为背景、训练标签也为背景的区域过度扩大烧毁区。
推理时只运行一次给定时长的网络。测试结果用于评估，是否优于 V6 请以配对报告为准。
"""
    doc += {"scar":"Scar 使用地形邻域和前后期光谱差异修正烧毁区。",
            "range":"Range 用 1 到 3 跳的有向传播为各预测日汇总空间信息。",
            "fused":"Fused 同时使用地形邻域烧毁区修正和分预测日的有向传播。"}[kind]
    package = OUT/f"V7_{kind.title()}.zip"
    sources = ["graph_v2.py","evidence_v6.py","universal_v6.py","refine_v7.py","universal_v7.py"]
    with ZipFile(package,"w",compression=ZIP_DEFLATED) as z:
        z.writestr("README.md",doc)
        z.writestr("inference.py",loader)
        z.write(target/"selection.json","selection.json")
        for n in sources:
            raw = (HERE/n).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == p["files"][n]
            z.writestr(n,raw)
        for seed, info in m["files"].items():
            path = target/f"seed{seed}.pt"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
            z.write(path,path.name)
    with ZipFile(package) as z:
        assert z.testzip() is None
    print(package, package.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export",action="store_true")
    main(parser.parse_args().export)
