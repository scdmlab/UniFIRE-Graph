"""Exact four-switch attribution for locked V6 Space CPU predictions.

--self-test exercises synthetic counts in memory, without local artifacts.
"""
import argparse
from itertools import permutations, product
import re
import numpy as np

if __package__:
    from .report_v24 import ROOT, SEEDS, DAYS, FIRES, read, require, table, iou, composite
else:
    from report_v24 import ROOT, SEEDS, DAYS, FIRES, read, require, table, iou, composite


DEST = ROOT / "wildfire_night_20261215"
BITS = (1, 2, 4, 8)
NAMES = ("AF 热对比与支持", "BA 锐化", "来源平滑", "状态邻域")
KEYS = list(product(SEEDS, DAYS, FIRES))
WINDOWS = dict(zip(FIRES, (2, 1, 5, 4, 23, 28, 10)))


def panel(rows, prior):
    def index(records, shape):
        result, digests = {}, {}
        for row in records:
            s, d, e = key = row["seed"], row["days"], row["event"]
            require(key in KEYS and key not in result, f"Unexpected or duplicate {key}")
            h = row["checkpoint_sha256"]
            require(re.fullmatch("[0-9a-f]{64}", h) and digests.setdefault(s, h) == h,
                    f"Expected one checkpoint per seed at {key}")
            a = np.asarray(row["counts"])
            limit = WINDOWS[e]*256**2
            require(a.shape == shape and a.dtype.kind in "iu" and (a >= 0).all()
                    and (a <= limit).all() and (a.sum(-1) <= limit).all(), f"Invalid counts at {key}")
            result[key] = a.astype(np.int64)
        require(len(result) == len(KEYS) and len(set(digests.values())) == len(SEEDS),
                "Need 126 records and three distinct checkpoints")
        return np.stack([result[k] for k in KEYS]), digests

    x, digests = index(rows, (16, 7, 3))
    ref, hashes = index((r for r in prior if r["kind"] == "space"), (3, 7, 3))
    require(digests == hashes and np.array_equal(x[:, 15], ref.sum(1)), "V6 Space CPU mismatch")
    x = x.swapaxes(0, 1).reshape(16, 3, 6, 7, 7, 3)
    truth = x[..., 0] + x[..., 2]
    require((truth == truth[0, 0, 0]).all(), "Inconsistent truth support")
    mask = truth[0, 0, 0, :, 2:] > 0
    require((truth[0, 0, 0, :, :3] > 0).all()
            and (mask[:, 1:] == (np.array(FIRES) != "21890502")[:, None]).all(),
            "Unexpected positive events")
    for ch, bit in enumerate((1, 2)):
        require(np.array_equal(x[..., ch, :], x[np.arange(16) & bit, ..., ch, :]),
                "Current prediction changed under unrelated switches")
    return x, mask


def coefficients():
    # Columns are complete intervention masks. Rows are total, four Shapley
    # values, then four one-at-a-time contrasts evaluated at all-on.
    eye = np.eye(16)
    changes = np.zeros((4, 16))
    orders = list(permutations(BITS))
    for order in orders:
        on = 0
        for bit in order:
            changes[BITS.index(bit)] += eye[on | bit] - eye[on]
            on |= bit
    changes /= len(orders)
    for i, bit in enumerate(BITS):
        for m in range(16):
            if not (m & bit):
                w = (1/4, 1/12, 1/12, 1/4)[bin(m).count("1")]
                require(changes[i, m] == -w and changes[i, m | bit] == w, "Permutation weights")
    return np.vstack((eye[15]-eye[0], changes, [eye[15]-eye[15 ^ bit] for bit in BITS]))


def effect(z):
    r = np.tensordot(coefficients(), z, axes=1)
    np.testing.assert_allclose(r[0], r[1:5].sum(0), atol=1e-10, rtol=0)
    return r


def metrics(y, mask):
    # y is mask, seed, history, fire, channel. All conditional means use a
    # separate eligible fire set at each lead, including after dropping a fire.
    g = y[..., 2:]
    nonempty = (g*mask).sum(-2) / mask.sum(0)
    mean = y.mean(-2)
    return np.stack([composite(mean), mean[..., 0], mean[..., 1], mean[..., 2:].mean(-1),
                     nonempty.mean(-1), mean[..., 2], mean[..., 3:].mean(-1),
                     nonempty[..., 1:].mean(-1), (g*mask).mean((-2, -1)),
                     (g*~mask).mean((-2, -1))], -1)


def fmt(xs, signed=True):
    return [format(0 if abs(x) < 5e-5 else x, "+.4f" if signed else ".4f") for x in xs]


def render(rows, prior):
    x, mask = panel(rows, prior)
    y = 100*iou(x)
    m = metrics(y, mask)
    avg = m.mean((1, 2))
    z = effect(m)
    means = z.mean((1, 2))
    np.testing.assert_allclose(m[..., 3], m[..., 8]+m[..., 9], atol=1e-10, rtol=0)
    np.testing.assert_allclose(m[..., 4]*5, m[..., 5]+4*m[..., 7], atol=1e-10, rtol=0)
    no_alarm = (x[..., 2:, 1][..., ~mask] == 0).sum(-1)
    np.testing.assert_allclose(m[..., 9], 100*no_alarm/35, atol=1e-10, rtol=0)
    event = effect(np.stack([composite(y), y[..., 0], y[..., 1], y[..., 2:].mean(-1)], -1)).mean((1, 2))
    np.testing.assert_allclose(event.mean(1), means[:, :4], atol=1e-10, rtol=0)
    omitted = []
    for j in range(len(FIRES)):
        keep = np.arange(len(FIRES)) != j
        omitted.append(effect(metrics(y[..., keep, :], mask[keep])).mean((1, 2)))
    omission = np.stack(omitted, 1)
    titles = ("综合", "AF", "BA", "FFPM", "非空 FFPM", "D1", "D2–D5", "非空 D2–D5", "有增长贡献", "空组贡献")
    names = ("全开 − 全关", *NAMES, *["单关"+n for n in NAMES])
    lines = ["# 固定 V6 Space 权重后，四条空间路径分别改变了什么", "",
             "只做推理干预。每个种子固定同一份 V6 Space 权重，输入为原七场开发火灾的 73 个截止日。"
             "按种子 42、43、45 和六种时长核对 126 组结果。全开时的权重摘要与各通道 TP、FP、FN 已逐项与"
             "[既有 CPU 全图结果](overlap_cpu_counts.json)核对。全关仍用 Space 权重，不能视作重训的 Self。", "",
             "## 四处开关", "",
             "1. AF 热对比与支持。用 3×3 低热背景修正热对比，并按邻域热度计算支持量。关闭时使用本地对比与热度。",
             "2. BA 锐化。末帧特征加上其与 3×3 均值之差的一半。关闭时直接用末帧。",
             "3. 来源平滑。对增长头的后四个来源通道按地形门控与 3×3 均值混合。关闭时保留原通道。",
             "4. 状态邻域。增长头接收两张当前预测的 9×9 最大值图。关闭时重复中心概率。", "",
             "四位掩码按上述顺序分别取值 1、2、4、8。每组运行全部 16 种组合。AF 和 BA 的输出还经状态卷积传至增长头，"
             "所以前两项也能改变 FFPM。共享骨干、卷积、历史汇总和图块统计不变。", "",
             "## 总差与归因", "",
             "每场先汇总截止日的像素计数再算 IoU，空并集计 1，火场、种子与时长等权。"
             "FFPM 取未来五日各日新增烧毁区 IoU 的平均。综合取 AF、BA、FFPM 的等权平均。"
             "非空指标逐日只纳入有增长的火场，D1 有七场，D2 到 D5 各六场。"
             "最后两列则保留全部火场作分母，相加还原原 FFPM。", "",
             "前两行是 IoU 百分数。其后为百分点。总差下四行是 Shapley 值，逐项计算全部 24 种开启顺序的平均边际变化，"
             "四行相加还原总差。单关行取全开减去仅关闭指定项，正值表示关闭后分数下降。单关结果不要求可加。", ""]
    table(lines, ["条件", *titles],
          [["全开", *fmt(avg[15], False)], ["全关", *fmt(avg[0], False)]]
          + [[name, *fmt(v)] for name, v in zip(names, means)])
    lines += ["## 按种子、时长和火场复核", "",
              "下列均为百分点。列出总差与四项分解。省略按结构恒为零的当前任务差值。"
              "前表按种子和时长分别平均，后表按火场分别平均。逐场剔除时保持权重不变，重算余下六场。", ""]
    by_group, by_fire = [], []
    for i, name in enumerate(names[:5]):
        for col in range(5):
            if col in (1, 2) and i not in (0, col):
                continue
            values = z[i, ..., col]
            by_group.append([name, titles[col], *fmt(values.mean(1)), *fmt(values.mean(0))])
            if col == 4:
                continue
            e = event[i, :, col]
            win, loss = int((e > 1e-10).sum()), int((e < -1e-10).sum())
            a = omission[i, :, col]
            by_fire.append([name, titles[col], *fmt(e), f"{win}/{7-win-loss}/{loss}",
                            "["+", ".join(fmt([a.min(), a.max()]))+"]"])
    table(lines, ["对照", "指标", *SEEDS, *[f"{t} 天" for t in DAYS]], by_group)
    table(lines, ["对照", "指标", *FIRES, "正/平/负", "逐场剔除"], by_fire)
    lines += ["四个开关存在相互作用，分解依赖全关的定义。替换训练中常见的输入可能引起分布偏移。"
              "这些结果衡量固定模型在当前阈值下对推理路径的依赖，无法识别各模块的重训收益或因果作用。"
              "七场参与过选模，且存在[局部重合](PIXEL_OVERLAP.md)。逐场剔除范围只作敏感性检查。", "",
              "[干预计数](space_paths_cpu.json) · [复算程序](../../data_tools/nrp/report_space_paths.py)", ""]
    return "\n".join(lines), means


def self_test():
    rows, ref = [], []
    for s, d, e in KEYS:
        a = np.zeros((16, 7, 3), dtype=int)
        a[..., 2] = 100
        for i in range(16):
            if i & 1:
                a[i, 0] = (100, 0, 0)
            if i & 2:
                a[i, 1] = (100, 0, 0)
            if i & 4 and i & 8:
                a[i, 2] = (100, 0, 0)
            if i & 8:
                a[i, 3] = (100, 0, 0)
            if e == "21890502":
                a[i, 3:] = 0
                a[i, 4, 1] = int(i & 3 == 3)
        stamp = dict(seed=s, days=d, event=e, checkpoint_sha256=f"{s:064x}")
        rows.append(dict(stamp, counts=a.tolist()))
        prior = np.zeros((3, 7, 3), dtype=int)
        prior[2] = a[15]
        ref.append(dict(stamp, kind="space", counts=prior.tolist()))
    md, z = render(rows[::-1], ref)
    require("单关" in md, "Missing single-off contrasts")
    np.testing.assert_allclose(z[:5, 3], [240/7, -10/7, -10/7, 10, 10+120/7])
    np.testing.assert_allclose(z[:, 4], [40, 0, 0, 10, 30, 0, 0, 20, 40], atol=1e-10)
    np.testing.assert_allclose(z[:5, 9], [-20/7, -10/7, -10/7, 0, 0], atol=1e-10)
    # Among four late leads, gain six positive D2 targets and lose one empty D3.
    np.testing.assert_allclose(z[0, [1, 2, 5, 6, 7]], [100, 100, 100, 125/7, 25])
    # One positive D4 at a single seed/history/event needs all four switches.
    # Each is last in six of the 24 orders. Each single-off loses the full gain.
    a = np.array(rows[0]["counts"])
    b = np.array(ref[0]["counts"])
    a[15, 5] = b[2, 5] = (100, 0, 0)
    _, z2 = render([dict(rows[0], counts=a.tolist()), *rows[1:]],
                   [dict(ref[0], counts=b.tolist()), *ref[1:]])
    increments = np.array([1, .25, .25, .25, .25, 1, 1, 1, 1])
    for col, count in ((3, 7), (4, 6)):
        np.testing.assert_allclose((z2-z)[:, col], increments*100/(18*5*count), atol=1e-10)
    cases = [rows[:-1], rows+[rows[0]], [dict(rows[0], checkpoint_sha256="f"*64), *rows[1:]]]
    for i, c, k in [(15, 2, 1), (2, 0, 1), (0, 4, 2), (1, 4, 0)]:
        a = np.array(rows[0]["counts"])
        a[i, c, k] += -1 if i == 1 else 1
        cases.append([dict(rows[0], counts=a.tolist()), *rows[1:]])
    for corrupt in cases:
        try:
            panel(corrupt, ref)
        except ValueError:
            continue
        raise RuntimeError("Accepted corrupt records")
    print("V6 locked Space: all 24 permutations, 16 masks, 126 synthetic rows, "
          "three interactions, conditional denominators, empty groups and seven rejection checks passed.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    if p.parse_args().self_test:
        self_test()
        return
    md, z = render(read(DEST/"space_paths_cpu.json"), read(DEST/"overlap_cpu_counts.json"))
    out = DEST/"SPACE_PATHS.md"
    tmp = out.with_suffix(".md.tmp")
    tmp.write_bytes(md.encode("utf8"))
    tmp.replace(out)
    print("Space paths verified. Full minus all off (composite, AF, BA, FFPM, positive FFPM):", *fmt(z[0, :5]))


if __name__ == "__main__":
    main()
