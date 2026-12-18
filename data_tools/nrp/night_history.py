"""Post-hoc paired history contrast, restricted to development and spatial folds.

This audit asks whether passing spatial messages offsets lost temporal context.
It never selects architectures, time-dependent checkpoints or thresholds.
"""
import csv
import io
import numpy as np

import night_matrix as dev
import night_groups as group

f = group.f
ROOT = dev.ROOT
METRICS = ["综合", "AF", "BA", "FFPM", "非空 FFPM"]
KEYS = ["composite", "af", "ba", "ffpm", "positive_ffpm"]
DAYS = [10, 8, 5, 3, 2, 1]
SEEDS = [42, 43, 45]


def development():
    with (ROOT / "development_matrix.csv").open(encoding="utf8") as inp:
        index = {r["model"]: r for r in csv.DictReader(inp)}
    models, truth, seen = {}, {}, set()
    for version, arms in [(6, ["plain", "self", "space"]), (8, ["point", "message"])]:
        p = dev.read(dev.folder(version) / "plan.json")
        assert p["id"] == p["plan_id"] == dev.identity(p)
        assert p["days"] == DAYS and p["seeds"] == SEEDS
        for k in arms:
            x, _ = dev.check(p, version, k, truth, seen)
            raw = index[f"V{version} {k}"]
            assert raw["plan"] == p["id"]
            for name, value in dev.summarize(x).items():
                np.testing.assert_allclose(value, float(raw[name]), atol=1e-9, rtol=0)
            models[k] = x.transpose(1, 0, 2, 3, 4)
    return models


def spatial():
    ref, old = f.collect(25, local=True)
    models = {}
    for v in (25, 31):
        p, ids, data = group.read_panels(v, ref, old)
        assert p["seeds"] == SEEDS and p["days"] == DAYS and ids == sum(ref["folds"], [])
        assert all(p[k] == ref[k] for k in ("folds", "components", "ordered_groups"))
        d = f.read(f.output(v) / "decision.json")
        assert p["id"] == d["id"]
        for k, x in data["oof"].items():
            assert k not in models
            group.verify(metrics(f.iou(x), present(x)).mean((0, 1)), d["oof"][k])
            models[k] = x
    return models


def present(x):
    n = x[..., 0] + x[..., 2]
    np.testing.assert_array_equal(n, np.broadcast_to(n[0, 0], n.shape))
    return n[0, 0] > 0


def metrics(y, support):
    return group.five(y, support)


def contrast(y):
    assert y.shape[0] == 6
    return y[3:].mean(0) - y[:3].mean(0)


def vector(row):
    return [f"{x:+.4f}" for x in row]


def report_panel(lines, writer, label, raw, pairs, n):
    assert all(a.shape == (6, 3, n, 7, 3) for a in raw.values())
    anchor = raw["space"]
    for a in raw.values():
        np.testing.assert_array_equal(a[..., 0]+a[..., 2], anchor[..., 0]+anchor[..., 2])
    support = present(anchor)
    y = {k: f.iou(x) for k, x in raw.items()}
    m = {k: metrics(v, support) for k, v in y.items()}
    lines.extend([f"## {label}", "", "### 同一检查点从十天缩到一天的变化", "",
                  "下表直接用一天减十天。负值表示缩短历史后该任务变差。", ""])
    f.table(lines, ["模型", *METRICS],
            [[k, *vector((a[-1]-a[0]).mean(0))] for k, a in m.items()])
    gaps, rows, variance = [], [], []
    for a, b in pairs:
        name = f"{a} − {b}"
        diff = y[a] - y[b]
        delta = m[a] - m[b]
        np.testing.assert_allclose(metrics(diff, support), delta, atol=1e-10, rtol=0)
        by_len = delta.mean(1)
        gaps.append([name, *vector(by_len[:, 0]), *vector([by_len[:, 0].mean()])])
        short = contrast(delta)
        average = short.mean(0)
        np.testing.assert_allclose(average, contrast(by_len), atol=1e-10, rtol=0)
        np.testing.assert_allclose(average[0], average[1:4].mean(), atol=1e-10, rtol=0)
        minus = []
        for omit in range(7 if n == 7 else 5):
            include = np.arange(n) != omit if n == 7 else np.arange(n)//8 != omit
            minus.append(contrast(metrics(diff[:, :, include], support[include])).mean(0))
        blocks = np.array(minus)
        rows.append([name, *vector(average), *vector([by_len[-1, 0]-by_len[0, 0]])])
        variance.append([name, *vector(short[:, 0]),
                         f"[{blocks[:, 0].min():+.4f}, {blocks[:, 0].max():+.4f}]",
                         f"[{blocks[:, 4].min():+.4f}, {blocks[:, 4].max():+.4f}]"])
        for i, seed in enumerate(SEEDS):
            for j, d in enumerate(DAYS):
                writer.writerow([label, a, b, seed, d, *delta[j, i]])
            writer.writerow([label, a, b, seed, "short_minus_long", *short[i]])
    if "plain" in y:
        np.testing.assert_allclose(m["space"]-m["plain"],
                                   (m["self"]-m["plain"])+(m["space"]-m["self"]),
                                   atol=1e-10, rtol=0)
    lines.extend(["### 每个输入长度的综合差", ""])
    f.table(lines, ["对照", *[f"{d} 天" for d in DAYS], "均值"], gaps)
    lines.extend(["### 短历史下额外获得的差值", ""])
    f.table(lines, ["对照", *METRICS, "仅比较 1 天与 10 天的综合差变化"], rows)
    lines.extend(["### 短历史额外差值的稳定性", "",
                  "前三列按种子分别计算综合差值的变化。后两列保留三种子，逐一剔除"
                  + ("一个开发火场" if n == 7 else "一个完整评估折")
                  + "再按剩余火场重算。范围只反映评估构成变化，无重训。", ""])
    f.table(lines, ["对照", *SEEDS, "剔除后综合范围", "剔除后非空 FFPM 范围"], variance)


def main():
    assert __debug__ and list(f.DAYS) == dev.DAYS == DAYS and list(f.SEEDS) == dev.SEEDS == SEEDS
    lines = ["# 空间邻域能补回多少缩短历史带来的损失", "",
             "**短历史下相对优势扩大最多的任务是烧毁区制图。** "
             "空间分组中，Space 和 Self 的 BA 差在短历史组比长历史组多 0.7221 点，"
             "Message 与 Point 多 0.6929 点。两对的非空 FFPM 优势都没有同步扩大。"
             "十天缩至一天，四个模型 BA 各损失 16.54 至 18.52 点，空间处理只能补回其中很小一部分。", "",
             "开发集上 Space 相比 Plain 的六时长平均优势为 0.7397 点。"
             "其中 0.5938 点在 Self 相比 Plain 时就已出现。"
             "仅比较同参数的 Space 与 Self，两个评估方案中各有五个长度综合较高，"
             "十天均较低，优势没有随着输入缩短而单调增大。", "",
             "事后诊断，单位为 IoU 百分点。短历史取 1、2、3 天，长历史取 5、8、10 天，组内等权。"
             "对每对配置，先在同一个长度上用前者减后者，再用短历史的平均差减去长历史的平均差。"
             "正值表示相对优势在短历史更大。若两组的绝对成绩都下降，这个正值也不能说明短输入效果更好。"
             "最右列另用一天的配对差减十天的配对差，检查两端。", "",
             "Space 与 Self 同参数，四条空间处理路径一起切换。Plain 与 Self 的差还受架构影响。"
             "Message 与 Point 共享上游的空间处理，只改变每日图块间通信。"
             "三种子、六长度和火场逐一配对。FFPM 先按预测日再等权合并，非空列逐日筛选有增长的火场。"
             "同一日的正例支持对所有时长严格相同。", ""]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["panel", "left", "right", "seed", "history", *KEYS])
    pairs = [("space", "self"), ("message", "point")]
    report_panel(lines, w, "原七场开发集，V6 和 V8", development(),
                 [("space", "plain"), ("self", "plain"), *pairs], 7)
    report_panel(lines, w, "空间分组的 40 场折外预测，V31 和 V25", spatial(), pairs, 40)
    lines.extend(["## 适用范围", "",
                  "两个协议的训练规模、选模火场和计分火场不同，分别在各自表中作差。"
                  "七场已用于开发，折外评估来自原训练池，均没有新增独立火灾。"
                  "长度分组在看过已有结果后确定，未据此更改模型或阈值。"
                  "所有时长都取相同截止日的后缀，一天仍可利用当日昼夜观测，不能检验跨日演化或实际起火首日。",
                  "", "[时长覆盖](HISTORY_COVERAGE.md) · [四条路径](SPACE_OPERATOR.md) · "
                  "[逐种子配对差](history_differences.csv) · [复算程序](../../data_tools/nrp/night_history.py)", ""])
    assert len(buf.getvalue().splitlines()) == 1 + 6*3*7
    (ROOT/"history_differences.csv").write_bytes(buf.getvalue().encode("utf8"))
    (ROOT/"HISTORY_DIFFERENCES.md").write_bytes("\n".join(lines).encode("utf8"))
    print("Checked four development and two grouped pairs, 126 seed/history summaries.")


if __name__ == "__main__":
    main()
