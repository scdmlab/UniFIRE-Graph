"""Reconcile V6 unified and independent models on their original validation set.

Read only the two plans, pinned Python sources and the 90 specified validation
records. The sole output is SPECIALISTS.md. No checkpoint or dataset is opened.
"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "outputs"
DEST = ROOT / "wildfire_night_20261215" / "SPECIALISTS.md"
PINS = {"v6": "e808e98cf344cbd2", "v6_review": "54a173fa5fa91499"}
FIRES = ["20899673", "21890502", "22141596", "24332704", "24332764", "24332939", "24461328"]
SEEDS = [42, 43, 45]
DAYS = [10, 8, 5, 3, 2, 1]
PARTS = {"af": [0], "ba": [1], "front": list(range(2, 7))}
KINDS = [*PARTS, "noarrival", "space"]
LABELS = {"af": "专项 AF", "ba": "专项 BA", "front": "专项 FFPM",
          "noarrival": "统一，关闭 arrival", "space": "统一，开启 arrival", "sep": "三个专项"}
ORDER = ["sep", "noarrival", "space"]


def get(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(x):
    return hashlib.sha256(x).hexdigest()


def verify_plans():
    plans = {}
    for v, expected in PINS.items():
        p = plans[v] = get(ROOT / f"unified_wildfire_{v}" / "plan.json")
        body = {k:v for k,v in p.items() if k not in ("id", "plan_id")}
        assert sha(json.dumps(body, sort_keys=True).encode())[:16] == p["id"] == p["plan_id"] == expected
        assert (p["seeds"], p["days"], p["schedule"]) == (SEEDS, DAYS, [10, *DAYS])
        assert (p["lr"], p["epochs"], p["validate_every"]) == (.0006, 40, 2)
        for filename, digest in p["files"].items():
            if filename.endswith(".py"):
                assert Path(filename).name == filename and sha((HERE / filename).read_bytes()) == digest
    old, ref = plans.values()
    assert ref["reference"] == old["id"] and ref["original"] == old["original"]
    assert all(ref["files"][k] == h for k,h in old["files"].items() if k != "worker_v6.py")
    return plans


def check_architecture():
    """On CPU, verify identical initialization and literal zero padding."""
    import torch
    from universal_v6 import Universal
    from controls_review import build
    torch.set_num_threads(2)
    params = {}
    with torch.no_grad():
        for seed in SEEDS:
            models = {}
            for k in KINDS:
                torch.manual_seed(seed)
                model = models[k] = (build(k) if k in PARTS else Universal("space")).cpu().eval()
                count = sum(p.numel() for p in model.parameters())
                assert params.setdefault(k, count) == count
            reference = models["space"].state_dict()
            for k, model in models.items():
                assert all(torch.equal(x, reference[name]) for name,x in model.state_dict().items())
            for d in DAYS:
                x, t = torch.rand(1,d,8,32,40), torch.rand(1,3,32,40)
                y = models["space"](x,t)
                assert y.shape == (1,7,32,40)
                for k in KINDS[:-1]:
                    expected = y.clone()
                    if k in PARTS:
                        expected[:, [j for j in range(7) if j not in PARTS[k]]] = 0
                    assert torch.equal(models[k](x,t), expected), (seed,d,k)
    return params


def iou(counts):
    union = counts.sum(-1)
    return np.divide(counts[..., 0], union, out=np.ones_like(union, dtype=float), where=union>0)


def composite(a):
    return (a[...,0] + a[...,1] + a[...,2:].mean(-1))/3


def load(plans, params):
    counts, epochs, stamps = {}, {}, set()
    truth = None
    placeholders = {}
    for k in KINDS:
        v = "v6" if k == "space" else "v6_review"
        p = plans[v]
        a = counts[k] = np.zeros((3,6,7,7,3), dtype=np.int64)
        epochs[k] = []
        for j,s in enumerate(SEEDS):
            row = dict(seed=s, kind=k, run_id=f"{s}_{k}", aug="d4", base="bce_dice",
                       physics="arrival" if k=="space" else "none")
            assert p["rows"].count(row)==1
            keys, scores = set(), []
            for i,d in enumerate(DAYS):
                r = get(ROOT / f"unified_wildfire_{v}" / "val" / f"{s}_{k}_{d:02d}.json")
                assert all(r[name]==val for name,val in dict(row, id=p["id"], split="val", days=d).items())
                assert sorted(r["event_counts"])==FIRES and r["gpu"].startswith("NVIDIA A100")
                keys.add((r["checkpoint_sha256"],r["epoch"],r["selection_score"],r["gpu"]))
                z = np.array([r["event_counts"][f] for f in FIRES])
                assert z.shape==(7,7,3) and z.dtype.kind in "iu" and (z>=0).all()
                a[j,i]=z
                support = z[...,0]+z[...,2]
                if truth is None:
                    truth = support
                np.testing.assert_array_equal(support, truth)
                mean = iou(z).mean(0)
                np.testing.assert_allclose(mean,r["iou"],atol=1.e-7,rtol=0)
                if k in PARTS:
                    # Zero logits score as positive. On every unused channel
                    # all targets appear in TP and the same pixels are flagged.
                    for ch in set(range(7))-set(PARTS[k]):
                        assert not z[:,ch,2].any()
                        np.testing.assert_array_equal(placeholders.setdefault(ch,z[:,ch]),z[:,ch])
                    score = mean[PARTS[k]].mean()
                else:
                    score = composite(mean)
                    np.testing.assert_allclose(score,r["score"],atol=1.e-7,rtol=0)
                if v=="v6_review":
                    assert params[k]==r["params"]
                    np.testing.assert_allclose(score,r["task_score"],atol=1.e-7,rtol=0)
                scores.append(score)
            assert len(keys)==1
            digest,epoch,selection,_ = keys.pop()
            assert re.fullmatch(r"[0-9a-f]{64}",digest) and digest not in stamps
            stamps.add(digest)
            assert epoch in (1,*range(2,41,2))
            epochs[k].append(epoch)
            np.testing.assert_allclose(.75*np.mean(scores)+.25*scores[0],selection,atol=1.e-7,rtol=0)
    assert len(stamps)==15 and len(placeholders)==7
    # No untrained output participates in the independent predictions.
    counts["sep"] = np.concatenate([counts[k][...,idx,:] for k,idx in PARTS.items()],axis=-2)
    out = {k:counts[k] for k in ORDER}
    assert all(x.shape==(3,6,7,7,3) for x in out.values())
    assert np.array_equal(np.argwhere(truth==0), [[FIRES.index("21890502"),j] for j in range(3,7)])
    assert epochs["front"]==[1,1,1]
    assert not out["sep"][...,3:,:2].any() and not out["sep"][2,...,2:,:2].any()
    return out, epochs, truth>0


def summarize(z, mask):
    """The final two non-count axes are event and task. Average days equally."""
    means = 100*iou(z).mean(axis=(0,1))
    all_tasks = means.mean(0)
    positive = np.array([means[mask[:,i],i].mean() for i in range(7)])
    return np.array([composite(all_tasks), *all_tasks[:2], all_tasks[2:].mean(),
                     positive[2:].mean(), composite(positive)]), all_tasks, positive


def table(lines, heads, rows):
    lines.extend(["| "+" | ".join(map(str,heads))+" |","| "+" | ".join(["---"]*len(heads))+" |"])
    for row in rows:
        assert len(row)==len(heads)
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")


def fmt(row,signed=False):
    return [format(x,"+.4f" if signed else ".4f") for x in row]


def report(plans,params,counts,epochs,mask):
    scores = {k:summarize(c,mask) for k,c in counts.items()}
    main = {k:r[0] for k,r in scores.items()}
    changes = {k:main[k]-main["sep"] for k in ORDER[1:]}
    delta = changes["noarrival"]
    assert delta[0]<0 and delta[1]<0 and delta[2]<0 and delta[3]<0 and delta[4]>0 and delta[5]>0
    assert all(np.all(scores[k][2][2:]>scores["sep"][2][2:]) for k in ORDER[1:])
    n = sum(params[k] for k in PARTS)
    empty_part = 100*int((~mask[:,2:]).sum())/35
    assert np.isclose(main["sep"][3],main["sep"][4]+empty_part)
    lines = [
        "# V6 Space 与三个独立任务模型的验证集复核","",
        f"**结论取决于空目标的计分。** 按原规则，关闭 arrival 的统一模型综合 IoU 比三个专项低 {abs(delta[0]):.4f} 个百分点。"
        f"其中 AF 低 {abs(delta[1]):.4f} 点，BA 低 {abs(delta[2]):.4f} 点，FFPM 低 {abs(delta[3]):.4f} 点。"
        f"但在有新增烧毁的火场上，统一模型的五日平均 FFPM 高 {delta[4]:.4f} 点，五个预测日的均值分别都更高。"
        "两个结论分别回答总体计分与有增长时的定位能力。专项在空目标上没有误报，统一模型则会误报。","",
        "## 统一与独立训练","",
        "沿用 40 场拟合、7 场选模，训练 40 轮。每组使用 42、43、45 三个种子。输入为最近 10、8、5、3、2、1 天的八通道观测和三个静态通道，不输入气象。"
        "每个模型的一个种子只用一个检查点处理六个时长。对每场火先汇总各截止日的 TP、FP、FN，再算 IoU。"
        "历史长度、种子、火场分别等权，综合为 AF、BA 和五日平均 FFPM 等权。原规则把空并集计为 1。","",
        "主对照是关闭 arrival 的统一模型与三份专项网络。两边均使用 BCE 与 Dice、相同的 D4 增强、窗口配方和优化日程。"
        "统一模型由三个任务共同训练，AF 与 BA 的预测还输入蔓延头。专项各自从头训练，只有自己的目标参与损失。"
        "其中蔓延专项保留两个内部状态通道，由五日增长损失学习，未接收 AF 或 BA 的额外标签，也不读取另两个专项的输出。"
        "开启 arrival 的原 V6 Space 另外用到后续累计烧毁区监督，作为补充对照。","",
        "## 原指标与条件指标","",
        "模型分数为 IoU 百分比，差为统一减专项的百分点。非空 FFPM 对每个预测日只平均真值有新增的火场，再等权平均五日。"
        "条件综合仅将 FFPM 换为该非空值。AF、BA 在 7 场均有正例。条件指标用于检查空目标影响，保持原选模结果。",""]
    cols = ["综合","AF","BA","FFPM","非空 FFPM","条件综合"]
    table(lines,["模型",*cols],[[LABELS[k],*fmt(main[k])] for k in ORDER]+
          [[LABELS[k]+" 减专项",*fmt(v,True)] for k,v in changes.items()])
    lines.extend(["## 为什么专项 FFPM 的原得分更高","",
                  "三个蔓延专项都选中第 1 轮。D2 到 D5 在全部 7 场、6 个历史长度和 3 个种子上均没有预测任何新增像素。"
                  "种子 45 连 D1 也没有预测新增。火场 21890502 的 D2 到 D5 均无真值增长。"
                  f"专项在这四列每天均为 14.2857%，即 7 场中 1 场得满分、6 场得零分。五日均分中有 {empty_part:.4f} 个百分点来自空对空。"
                  "其余只来自 D1。下表先按原规则，再按非空目标列出各预测日。",""])
    table(lines,["模型","计分","D1","D2","D3","D4","D5"],
          [[LABELS[k],rule,*fmt(scores[k][idx][2:])] for k in ORDER for idx,rule in ((1,"原规则"),(2,"非空"))])
    lines.extend(["D1 有 7 场正例，D2 至 D5 各 6 场。下表按火场、历史长度、种子及预测日划组。"
                  "真值为空的 72 组都来自同一场。像素次数有重复观测，不能按独立样本处理。",""])
    rows=[]
    for k,c in counts.items():
        growth=c[...,2:,:]
        fp=growth[...,1][...,~mask[:,2:]]
        pred=growth[...,:2].sum(-1)
        rows.append([LABELS[k],int((pred>0).sum()),int((pred[...,1:]>0).sum()),
                     int((fp>0).sum()),int(fp.sum()),int(growth[...,1:,0].sum())])
    table(lines,["模型","有预测组 / 630","D2–D5 有预测组 / 504","有误报空组 / 72","空组误报次数","D2–D5 命中次数"],rows)
    lines.extend(["## 配对差的稳定性","",
                  "各行只固定一项分组，其他维度等权。均为统一减专项，单位为百分点。",""])
    for k in ORDER[1:]:
        rows=[]
        for axis,items in enumerate([SEEDS,DAYS]):
            for j,item in enumerate(items):
                def group(model):
                    return summarize(np.take(counts[model],[j],axis=axis),mask)[0]
                diff = group(k)-group("sep")
                assert diff[0]<0 and diff[-1]>0
                rows.append([f"种子 {item}" if axis==0 else f"观测 {item} 天", *fmt(diff,True)])
        lines.extend(["### "+LABELS[k],""])
        table(lines,["分组",*cols],rows)
    lines.extend(["### 每场综合差与剔除敏感性","",
                  "逐场列出原规则下的差值。最后两列在保持权重不变时，每次剔除该场，重新计算余下六场的原综合差。"
                  "这只能反映单个火场的影响。",""])
    rows, single=[], []
    for i,f in enumerate(FIRES):
        def fire(model):
            return 100*iou(counts[model][:,:,i]).mean(axis=(0,1))
        values=[]
        for k in ORDER[1:]:
            v=fire(k)-fire("sep")
            values.append([composite(v),*v[:2],v[2:].mean()])
        loo=[(7*changes[k][0]-v[0])/6 for k,v in zip(ORDER[1:],values)]
        rows.append([f,*fmt(values[0],True),*fmt([values[1][0],*loo],True)])
        single.append([*values[0],*loo])
    single=np.array(single)
    no_growth=single[FIRES.index("21890502")]
    assert no_growth[3]==-80 and all(no_growth[-2:]>0)
    table(lines,["火场","关 综合","关 AF","关 BA","关 FFPM","开 综合","剔除后 关","剔除后 开"],rows)
    lines.extend([f"关闭 arrival 时，统一模型在 7 场中有 {(single[:,0]>0).sum()} 场的综合分高于专项，{(single[:,3]>0).sum()} 场的 FFPM 更高。"
                  "火场 21890502 的 FFPM 低了 80 点，单场便足以改变排名。关闭和开启 arrival 时，"
                  f"剔除这场后的综合差分别为 {no_growth[-2]:+.4f} 和 {no_growth[-1]:+.4f} 点。该场仍计入所有主表。"
                  "全量原综合与条件综合在三个种子和六个历史长度上均呈相反方向。","",
                  "## 参数与选模核对","",
                  f"每个种子的三份专项合计 {n:,} 个参数。统一模型有 {params['space']:,} 个，少 {100*(1-params['space']/n):.2f}%。"
                  "参数差不直接代表推理速度或峰值显存。专项有三次独立选模机会，统一模型只选一个检查点。"
                  "两侧都使用六时长平均的 75% 加 10 天分数的 25%，专项使用所属任务分数，统一使用综合分。",""])
    table(lines,["模型","参数",*[f"种子 {s} 的轮次" for s in SEEDS]],
          [[LABELS[k],f"{params[k]:,}",*epochs[k]] for k in KINDS])
    lines.extend([
        "两份训练计划与对应 Python 源码的 SHA256 已核对。两份计划登记的原数据指纹和训练笔记本指纹一致。"
        "本地 CPU 模拟核对了三种子六时长的初始化、对应输出及专项占位通道。"
        "复算了 90 份验证记录的逐通道 IoU、监督任务得分与加权选模分数，核对每组同一检查点的哈希记录和轮次。"
        "15 个检查点的记录指纹各不相同。未重新读取权重文件或全程训练历史，无法独立核实历史最高轮次。","",
        "专项记录中无关通道被填为零 logit，按阈值会变成全阳性。已检查这类通道的计数，最终只取 AF 专项第 1 列、BA 专项第 2 列和蔓延专项第 3 至 7 列。"
        "未使用任何专项记录中包含占位通道的整体分数。","",
        "七场已多次用作开发集，种子曾经过筛选，不同事件的区域还可能重合。"
        "这些结果仅适合内部诊断，无法分离共享编码器、显式任务连接与选模规则各自的贡献，也不支持对独立火场作精度保证。","",
        f"- [V6 Space 计划](../unified_wildfire_v6/plan.json) `{plans['v6']['id']}` 与 [验证记录](../unified_wildfire_v6/val)。",
        f"- [专项和无 arrival 计划](../unified_wildfire_v6_review/plan.json) `{plans['v6_review']['id']}` 与 [验证记录](../unified_wildfire_v6_review/val)。",
        "- [模型源码](../../data_tools/nrp/controls_review.py) 与 [训练和选模](../../data_tools/nrp/worker_review.py)。",
        "- [复核脚本](../../data_tools/nrp/specialists_overnight.py) 可在项目根目录用 `python -B data_tools/nrp/specialists_overnight.py` 执行。",""])
    return "\n".join(lines)


def main():
    if not __debug__:
        raise RuntimeError("Do not disable integrity checks.")
    plans = verify_plans()
    params = check_architecture()
    text = report(plans,params,*load(plans,params))
    DEST.write_bytes(text.encode("utf8"))
    print("Verified both V6 plans, 15 checkpoints and 90 validation records.", DEST)


if __name__ == "__main__":
    main()
