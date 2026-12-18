"""Run the validation-selected model on the same TS-SatFire dates, then disable its edges."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from export_universal import TARGET, V5, OUT, read, save
from metrics_v3 import compare
from unified_worker import colab_definitions
from window_worker import recent

HERE = Path(__file__).resolve().parent
ARCHIVE = OUT.parent / "nrp_unified_wildfire_v1"


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("File checksum mismatch: " + str(path))


def load_model(seed=42, device="cpu"):
    """Returns one classifier, for all lengths. Input: normalized VIIRS [B,L,8,H,W], terrain [B,3,H,W]."""
    m = read(TARGET / "selection.json")
    root = {"V5": V5, "V6": OUT}[m["study"]]
    plan = read(root / "plan.json")
    assert plan["id"] == m["id"]
    for name, sha in plan["files"].items():
        path = HERE/name if name.endswith(".py") else HERE.parent/"colab"/name
        verify(path, sha)
    if m["study"] == "V6":
        from universal_v6 import Universal
    else:
        from universal_v5 import Universal
    file = TARGET/f"seed{seed}.pt"
    info = m["files"][str(seed)]
    verify(file, info["sha256"])
    ck = torch.load(file, map_location="cpu", weights_only=True)
    assert ck["protocol"] == plan["id"] and ck["run_id"] == info["run_id"]
    assert ck["epoch"] == info["epoch"] and ck["run_id"] == f"{seed}_{m['kind']}"
    model = Universal(m["kind"])
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval()


def cache_test():
    path = HERE.parent / "colab/unified_wildfire_a100.ipynb"
    verify(path, read(OUT/"plan.json")["files"][path.name])
    c = colab_definitions(path)
    checks = read(ARCHIVE/"upload.sha256.json")
    verify(ARCHIVE/"input/manifest.json",checks["manifest.json"])
    split = read(ARCHIVE/"input/manifest.json")["test"]

    class Zipped(c["Windows"]):
        def arrays(self, event):
            if event not in self.cache:
                name = f"events/{event}.zip"
                verify(ARCHIVE/"input"/name, checks[name])
                with np.load(ARCHIVE/"input"/name, allow_pickle=False) as z:
                    self.cache[event] = [z[k] for k in ("image","label","static")]
            return self.cache[event]

    windows = Zipped(ARCHIVE/"input/events",split)
    assert len(windows) == 121 and len(split) == 12
    return c, c["GPUWindows"](windows)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    choice = read(TARGET/"selection.json")
    study, kind = choice["study"], choice["kind"]
    root = {"V5": V5, "V6": OUT}[study]
    c, cache = cache_test()
    gpu = torch.cuda.get_device_name()
    rows = {}
    for seed in choice["seeds"]:
        model = load_model(seed, "cuda")
        switch = model if study == "V6" else model.edge
        assert switch.mode == kind
        for mode in (kind, "self"):
            switch.mode = mode
            for days in choice["days"]:
                result = c["evaluate"](model, c["batch_loader"](recent(cache, days)), torch.device("cuda"))
                result.update(seed=seed,days=days,run_id=f"{seed}_{kind}",gpu=gpu,
                              mode=mode,checkpoint_sha256=choice["files"][str(seed)]["sha256"])
                rows.setdefault((days,mode), []).append(result)
                save(TARGET/"replay"/f"{seed}_{mode}_{days:02d}.json", result)
            print(study, kind, seed, "replayed", mode, flush=True)
        del model, switch
    report = ["# 同一份权重关闭图消息的复核", "",
              f"固定验证集选定的 {study} {kind} 和每个种子的权重，在 {gpu} 上复算原 12 个测试火场。"
              "再将新增的消息传递切换为自环，卷积、输入、权重、标签与阈值均保持不变。"
              "表中两项 IoU 是本机复算值，差值为百分点。最后一列比较本机开启图消息与 NRP 原始分数。", "",
              "关闭消息会改变内部特征分布。这项检查衡量已训练网络对消息的依赖程度，"
              "独立训练 Self 对照仍用于判断引入图后的训练收益。该检查不参与选型。", "",
              "| 输入天数 | 开启 IoU % | 关闭 IoU % | 开启减关闭 | 活动火 | 烧毁区 | 五日蔓延 | 本机减 NRP |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    summary = {}
    for days in choice["days"]:
        original = [read(root/"test"/f"{s}_{kind}_{days:02d}.json") for s in choice["seeds"]]
        full, off = rows[days,kind], rows[days,"self"]
        assert all(x["checkpoint_sha256"] == z["checkpoint_sha256"] for x,z in zip(full,original))
        eff, device = compare(full, off), compare(full, original)
        if days == 1 and kind in ("time","flow"):
            assert all(x["event_counts"] == y["event_counts"] for x,y in zip(full,off))
        summary[days] = dict(effect=eff,local_delta=device)
        changes = [eff["delta"], *eff["task_delta"], device["delta"]]
        report.append(f"| {days} | {100*eff['graph']:.3f} | {100*eff['control']:.3f} | "
                      + " | ".join(f"{100*v:+.3f}" for v in changes) + " |")
    save(TARGET/"edge_effect.json",summary)
    (TARGET/"edge_effect_zh.md").write_text("\n".join(report)+"\n",encoding="utf8")
    print("\n".join(report[-6:]))


if __name__ == "__main__":
    main()
