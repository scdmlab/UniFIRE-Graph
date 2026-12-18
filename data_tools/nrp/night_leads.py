"""Inspect fixed development checkpoints by observation length and forecast day."""
import csv
import io
import numpy as np
import night_matrix as dev


ROOT = dev.ROOT
FOCUS = "V23 fire"
REF = ["V23 node", "V8 message", "V11 local", "V6 plain"]
NAMES = ["AF", "BA", "D1", "D2", "D3", "D4", "D5"]


def panel(x):
    """Seed, history, event, output, TP/FP/FN to history, metric."""
    assert x.shape == (3, 6, 7, 7, 3)
    support = x[..., 0] + x[..., 2]
    assert (support == support[0, 0]).all()
    mask = support[0, 0] > 0
    assert mask.sum(0).tolist() == [7, 7, 7, 6, 6, 6, 6]
    y = 100 * dev.iou(x)
    avg = y.mean((0, 2))
    pos = (y.mean(0) * mask).sum(1) / mask.sum(0)
    np.testing.assert_allclose(avg[:, :3], pos[:, :3], atol=1e-10, rtol=0)
    fp = x[..., 1][:, :, ~mask]
    assert fp.shape == (3, 6, 4)
    empty_scores = (fp == 0).sum((0, 2)) * 100 / (3 * 7 * 5)
    np.testing.assert_allclose(avg[:, 2:].mean(1),
                               (pos[:, 2:] * mask[:, 2:].mean(0)).mean(1) + empty_scores, atol=1e-10, rtol=0)
    return {
        "score": dev.composite(avg), "af": avg[:, 0], "ba": avg[:, 1], "ffpm": avg[:, 2:].mean(1),
        "nonempty": pos[:, 2:].mean(1), "nonempty_d2_5": pos[:, 3:].mean(1),
        **{f"day_{i+1}": v for i,v in enumerate(avg[:, 2:].T)},
        **{f"nonempty_day_{i+1}": v for i,v in enumerate(pos[:, 2:].T)},
        "empty_groups": (fp > 0).sum((0, 2)), "empty_fp": fp.sum((0, 2)),
    }


def verified():
    with (ROOT / "development_matrix.csv").open(encoding="utf8") as inp:
        ref = {r["model"]: r for r in csv.DictReader(inp)}
    raw, rows, seen, truth = {}, {}, set(), {}
    for v in dev.HISTORY + dev.NIGHT:
        p = dev.read(dev.folder(v)/"plan.json")
        assert dev.identity(p) == p["id"] == p["plan_id"]
        assert p["days"] == dev.DAYS and p["seeds"] == dev.SEEDS
        arms = dev.LIMIT[v] if v in dev.LIMIT else p["arms"]
        for k in arms:
            name = dev.name(v,k)
            old = ref[name]
            assert name not in rows and old["plan"] == p["id"]
            x, epochs = dev.check(p,v,k,truth,seen)
            assert old["epochs"] == "/".join(map(str,epochs))
            raw[name] = x
            r = rows[name] = panel(x)
            for key, values in r.items():
                actual = values.sum() if key in ("empty_groups","empty_fp") else values.mean()
                np.testing.assert_allclose(actual, float(old[key]), atol=1e-9, rtol=0, err_msg=name+" "+key)
            np.testing.assert_allclose(r["score"], [float(old[f"history_{d}"]) for d in dev.DAYS],
                                       atol=1e-9, rtol=0)
    assert set(rows) == set(ref) and len(rows) == 79 and len(seen) == 237
    for arm in ("node","fire","uniform","joint"):
        pair = raw["V23 "+arm], raw["V8 message"]
        np.testing.assert_array_equal(pair[0][...,2,:], pair[1][...,2,:])
        np.testing.assert_array_equal(pair[0][:,-1,:,1,:], pair[1][:,-1,:,1,:])
    return rows


def block(lines, data, delta=False, positive=False):
    keys = ["nonempty", "nonempty_d2_5"] if positive else ["score","af","ba","ffpm"]
    keys += [("nonempty_" if positive else "")+f"day_{i}" for i in range(1,6)]
    headings = ["非空 FFPM","非空 D2–D5"] if positive else ["综合","AF","BA","FFPM"]
    matrix = np.stack([data[k] for k in keys], axis=1)
    fmt = "+.4f" if delta else ".4f"
    cells = [[d, *[format(x,fmt) for x in a]] for d,a in zip(
        dev.DAYS+["均值"], np.vstack([matrix,matrix.mean(0)]))]
    dev.table(lines, ["输入天数", *headings, *NAMES[2:]], cells)


def compare_arms(lines, models):
    import fold_report_overnight as f
    keys = ["score", "af", "ba", "ffpm", "nonempty", *[f"nonempty_day_{d}" for d in range(2, 6)]]
    ref = dev.read(dev.folder(20)/"plan.json")
    first, second = [], []
    for v in (23,20,22,26):
        p = dev.read(dev.folder(v)/"plan.json")
        assert p["files"]["universal_v20.py"] == ref["files"]["universal_v20.py"]
        assert p["params"] == 341652 and p["trainable"] == 13681 and p["epochs"] == 12
        if v in (23,20):
            m = {a:np.array([models[f"V{8 if a=='message' else v} {a}"][k].mean() for k in keys])
                 for a in ("node","fire","message")}
        else:
            checked, ids, raw = f.load(v)
            assert checked == p and len(set(ids)) == 40
            report = dev.read(dev.folder(v)/"decision.json")
            assert report["id"] == p["id"]
            m = {}
            for a in ("node","fire","message"):
                x = raw["oof"][a]
                assert x.shape == (6,3,40,7,3)
                present = (x[0,0,...,0] + x[0,0,...,2]) > 0
                y = f.iou(x).mean((0,1))
                pos = f.positive_only(y,present)
                m[a] = np.r_[f.scores(y.mean(0))[:4], pos[2:].mean(), pos[3:]]
                d = report["oof"][a]
                np.testing.assert_allclose(m[a][:5], [*[d["macro"][k] for k in f.KEYS[:4]], d["positive_ffpm"]],
                                           atol=1e-9, rtol=0)
        for out,control in ((first,"node"),(second,"message")):
            out.append([f"[V{v}](../unified_wildfire_v{v}/analysis_zh.md)", *f.signed(m["fire"]-m[control])])
    lines.extend(["## 同一条修正分支在不同实验中的逐日差异", "",
                  "下两表均以百分点表示。前四项使用原规则，后五项仅保留相应日有新增真值的火场。"
                  "D1 直接沿用 Message。fire 只在新增的后四日修正分支启用邻边，node 关闭这条邻边。"
                  "两者都训练了附加参数。第二张表比较整套修正与对应的原始 Message，含训练预算和参数变化。", "",
                  "V23 与 V20 用原七场开发集，只有 V23 提前停止 AF 更新。"
                  "V22 和 V26 采用 V20 的更新日程，各自只计同折配对的评估火场。"
                  "V22 用事件分折，V26 用空间分组，两者都从原训练池的相同 40 场取得评估结果。"
                  "这里只比较各行的方向，不能合并样本或视为 V23 的折外复现。", "",
                  "四组 fire 对 node 的非空 FFPM 差为 +0.0249 至 +0.0315 点，改善很小。"
                  "改善分布的日期不一致。V23 的非空 D4 高 0.1174 点，空间分组 V26 的 D4 却低 0.0033 点。"
                  "V26 相对原骨干的综合低 0.0715 点，局部改进没有抵消 AF 和 BA 的损失。", ""])
    for title,rows in (("fire 减同版本 node",first),("fire 减相应 Message",second)):
        lines.extend(["### "+title,""])
        dev.table(lines, ["版本","综合","AF","BA","FFPM","非空 FFPM","非空 D2","非空 D3","非空 D4","非空 D5"],rows)


def main():
    assert __debug__
    models = verified()
    x = models[FOCUS]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["model","input_days",*x.keys()])
    for name,m in models.items():
        for i,d in enumerate(dev.DAYS):
            writer.writerow([name,d,*[m[k][i] for k in x]])
    lines = ["# 观察多少天与预测第几天的区别", "",
             "**V23 fire 与 V11 Local 的分差随观测历史和预测日而改变。** "
             "使用 10、8、5 天时，V23 的 D5 IoU 分别高 0.5006、0.4533、0.5027 个百分点。"
             "使用 3、2、1 天时则低 0.1646、0.3423、0.2167 点。D3 在六种长度都低于 V11。"
             "只看后五日平均会掩盖这两种变化。", "",
             "对照同版的 node 时，V23 fire 在六种长度的 D4 都有改善，平均 +0.1006 点。"
             "D2、D3 平均各低 0.0044、0.0278 点。"
             "这项比较比跨版本差异更能说明新增邻边的作用，仍受重训和共同选模影响。", "",
             "行表示模型可见的历史长度，D1 至 D5 表示截止日之后第几天的新增烧毁区域。"
             "AF 与 BA 评估截止日当天。每次输入都输出全部七张图。每个配置和种子仅使用一份事先选好的权重。"
             "原七场开发集上六种历史长度的综合均值最高为 V23 fire，本页固定分析这个配置，不按天数切换。", "",
             "每个火场先合并各截止日的像素计数，再对火场和三个种子等权。五日 FFPM 是 D1 至 D5 的均值，"
             "综合是 AF、BA、五日 FFPM 等权平均。原规则计空并集为 1。另列的非空分数逐日排除无新增的火场，"
             "D1 仍有七场，D2 至 D5 各有六场。不能将两种口径直接作差来表示误报。", "",
             "## V23 fire 的原始 IoU，单位为百分数", ""]
    block(lines,x)
    lines.extend(["## V23 fire 在真实新增火场的 IoU，单位为百分数",""])
    block(lines,x,positive=True)
    for name in REF:
        diff = {k: x[k]-models[name][k] for k in x}
        lines.extend([f"## V23 fire 减 {name}，单位为百分点", ""])
        block(lines,diff,True)
        block(lines,diff,True,True)
    compare_arms(lines,models)
    lines.extend(["## 复核与限制", "",
                  "V23 在冻结的 V8 Message 上增加当前火情与后四日的修正分支。"
                  "逐场逐种子核对了四个 V23 配置在六种长度下的 D1 计数与 V8 Message 一致，"
                  "一天输入的 BA 计数也一致。D1 的零差由结构决定。"
                  "V23 fire 与 node 仅切换新增的 D2–D5 邻域传递，两组都保留 V8 的图。"
                  "训练时回传与选模会使 AF、BA 也出现差异。V11 Local 来自另一套微调和输出校准，"
                  "V6 Plain 则有参数量和信息通路差异。", "",
                  "原七场部分从 1,422 条验证记录复算，覆盖 79 组和 237 个检查点。逐组核对了逐日均值、"
                  "各长度综合、各日非空分母、空目标误报数和记录的选模轮次。"
                  "该开发集曾反复用于比较，模型之间也有相同计数。此表不用于挑选新的结构或阈值。", "",
                  "[全部 79 组与六个长度](by_history_and_lead.csv) · [开发集总表](DEVELOPMENT_MATRIX.md) · "
                  "[时长覆盖](HISTORY_COVERAGE.md) · [V23 分析](../unified_wildfire_v23/analysis_zh.md) · "
                  "[复算程序](../../data_tools/nrp/night_leads.py)", ""])
    assert len(buf.getvalue().splitlines()) == 1 + 79 * 6
    for name, body in (("BY_HISTORY_AND_LEAD.md","\n".join(lines)),("by_history_and_lead.csv",buf.getvalue())):
        path = ROOT/name
        tmp = path.with_suffix(path.suffix+".tmp")
        tmp.write_bytes(body.encode("utf8"))
        tmp.replace(path)
    print("Verified 79 x 6 history profiles and seven output channels.")


if __name__ == "__main__":
    main()
