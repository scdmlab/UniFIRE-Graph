"""Across-length effect, retaining each fire as a single sampling unit."""
import numpy as np
from export_universal import validated_choice, OUT, V5, read, save
from report_days_v4 import load_split, protocols, OUT as V4
from metrics_v3 import compare


def main():
    choice = validated_choice()
    plans, manifest = protocols(V4)
    epochs = {}
    load_split(V4, plans, "val", manifest["val"], epochs, [])
    old, _, events = load_split(V4, plans, "test", manifest["test"], epochs, [])
    root = {"V5":V5, "V6":OUT}[choice["study"]]
    def records(d, name):
        if name == "original":
            return old[d, "plain"]
        return [read(root / "test" / f"{s}_{name}_{d:02d}.json") for s in choice["seeds"]]

    report = [f"# {choice['study']} {choice['kind']} 的跨时长配对比较", "",
              "选型按验证集预设规则完成。这里将六种输入天数各赋相同权重，统计选定模型相对三个对照的测试表现。"
              "先在每个火场内部对三个种子和六种时长求平均，再对 12 个火场进行 10,000 次配对重采样。"
              "所有变化均以百分点计。95% 区间没有校正模型筛选或多重比较。", "",
              "| 对照 | 领先时长 | 平均差 | 95% 区间 | 活动火 | 烧毁区 | 未来新增 | 真值非空 | 领先火场 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    result = {}
    for name, label in (("original","逐时长 Plain"),("plain","同轮 Plain"),("self","同轮 Self")):
        scores = [compare(records(d,choice["kind"]),records(d,name)) for d in choice["days"]]
        assert all(set(x["events"]) == set(events) and x["events"] == scores[0]["events"] for x in scores)
        by_fire = np.mean([r["by_event"] for r in scores],axis=0)
        n = len(by_fire)
        assert n == 12
        samples = np.random.default_rng(731).integers(n,size=(10000,n))
        lo,hi = np.quantile(by_fire[samples].mean(axis=1),[.025,.975])
        tasks = np.mean([r["task_delta"] for r in scores],axis=0)
        assert np.isclose(tasks.mean(),by_fire.mean(), atol=1e-10)
        gain = np.mean([r["delta_positive"] for r in scores])
        wins = sum(x["delta"] > 0 for x in scores)
        result[name] = dict(mean=by_fire.mean().item(),ci95=[float(lo),float(hi)],tasks=tasks.tolist(),
                            positive=float(gain),wins=wins,by_length=scores)
        show = " | ".join(f"{100*x:+.3f}" for x in [*tasks,gain])
        report.append(f"| {label} | {wins}/6 | {100*by_fire.mean():+.3f} | {100*lo:+.3f} 至 {100*hi:+.3f} | "
                      f"{show} | {int((by_fire>0).sum())}/12 |")
    report += ["", "同轮 Self 使用同规模的可训练层和局部输入。该对照衡量新增消息与相关特征构造的合计作用。"
               "三种子为此前筛选的子集，测试火场也已多次用于开发，结论只适用于本次探索性比较。", "",
               "[逐时长排名和单项结果](report_zh.md) · [按火场和种子分解](paired_summary.json)"]
    save(OUT/"paired_summary.json", result)
    (OUT/"paired_summary_zh.md").write_text("\n".join(report)+"\n", encoding="utf8")
    print("Saved", OUT/"paired_summary_zh.md")


if __name__ == "__main__":
    main()
