"""Reconstruct event supports from the 47 development archives, without model code."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "outputs"
INPUT = ROOT / "nrp_unified_wildfire_v1" / "input"
STUDY = ROOT / "unified_wildfire_v21"
REPORT = ROOT / "wildfire_night_20261215" / "LABEL_AUDIT.md"
CHANNELS = ["AF", "BA", "D1", "D2", "D3", "D4", "D5"]
KINDS = ("point", "message")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def day(n):
    return str(np.datetime64(int(n), "D"))


def table(lines, header, rows):
    lines += ["| " + " | ".join(map(str, row)) + " |"
              for row in [header, ["---"] * len(header), *rows]]
    lines.append("")


def audit_event(e, anchors, whole, windows):
    require(e.isdecimal() and len(e) == 8, f"Invalid event identifier {e}")
    with zipfile.ZipFile(INPUT / "events" / f"{e}.zip") as arc:
        def load(name):
            with arc.open(name + ".npy") as f:
                return np.load(f, allow_pickle=False)
        labels, dates, indices = [load(k) for k in ("label", "dates", "anchors")]
    require(dates.ndim == 1 and dates.dtype.kind in "iu", f"Invalid dates {e}")
    require(indices.dtype.kind in "iu" and indices.tolist() == anchors
            and anchors == sorted(set(anchors)), f"Anchor mismatch {e}")
    require(labels.shape == (len(dates), 3, 256, 256) and labels.dtype.kind in "biu"
            and labels.min() >= 0 and labels.max() <= 1, f"Invalid labels {e}")
    whole[sha256(labels).hexdigest()].append(e)
    labels = labels.astype(bool)
    af, ba, observed = labels.transpose(1, 0, 2, 3)
    dates = dates.astype(np.int64)
    gaps = [(day(dates[j]), day(dates[j+1])) for j in np.flatnonzero(np.diff(dates) != 1)]
    missed = []
    supports, valid, excluded = np.zeros((3, 7), dtype=np.int64)
    for i in anchors:
        require(9 <= i < len(dates) - 5, f"Window out of bounds {e} {i}")
        if not (np.diff(dates[i-9:i+6]) == 1).all():
            missed.append(day(dates[i]))
        windows[sha256(labels[i-9:i+6]).hexdigest()].append((e, day(dates[i])))
        for ch in range(7):
            if ch < 2:
                mask = observed[i]
                truth = af[i] if ch == 0 else ba[i]
            else:
                j = i + ch - 1
                mask = observed[j] & observed[j-1]
                truth = ba[j] & ~ba[j-1]
            valid[ch] += np.count_nonzero(mask)
            supports[ch] += np.count_nonzero(mask & truth)
            excluded[ch] += np.count_nonzero(~mask & truth)
    bad_frames = [(day(dates[j]),int((~observed[j]).sum()),
                   sum(i-9<=j<=i for i in anchors),sum(i<=j<=i+5 for i in anchors))
                  for j in np.flatnonzero((~observed).any((1,2)))]
    return dict(frames=len(dates), gaps=gaps, missed=missed, anchors=len(anchors),bad=bad_frames,
                dates=[day(dates[i]) for i in anchors], first=day(dates[0]), last=day(dates[-1]),
                af=int(af.sum()), ba0=int(ba[0].sum()), ba1=int(ba[-1].sum()),
                invalid=int((~observed).sum()), incomplete=int((~observed).any((1,2)).sum()),
                blank=int((~observed.any((1,2))).sum()),
                reversals=int((ba[:-1] & ~ba[1:]).sum()),
                supports=supports, valid=valid, excluded=excluded)


def verify_v21(manifest, events):
    folds, empty, seen = {}, defaultdict(list), {}
    tests = 0
    for split, part, n in (("oof", "train", 8), ("val", "val", 7)):
        expected = set(manifest[part])
        for fold in range(5):
            for s in (42, 43, 45):
                for k in KINDS:
                    rid = f"f{fold}_{s}_{k}"
                    for d in (1, 2, 3, 5, 8, 10):
                        key = f"{rid}_{d:02d}.json"
                        rec = read(STUDY / split / key)
                        require((rec["split"], rec["run_id"], rec["seed"], rec["days"],
                                 rec["fold"], rec["kind"]) == (split, rid, s, d, fold, k), key)
                        counts = rec["event_counts"]
                        ids = set(counts)
                        require(len(ids) == n and ids <= expected, key)
                        if split == "oof":
                            require(folds.setdefault(fold, ids) == ids, key)
                        for e, values in counts.items():
                            x = np.asarray(values)
                            ev = events[e]
                            require(x.shape == (7, 3) and x.dtype.kind in "iu" and (x >= 0).all(), key)
                            require(np.array_equal(x[:,0]+x[:,2], ev["supports"]), f"{key} {e} TP+FN")
                            require((x.sum(1) <= ev["valid"]).all(), f"{key} {e} union exceeds valid mask")
                            tests += 7
                            for ch in np.flatnonzero(ev["supports"] == 0):
                                empty[e, ch, k].append(int(x[ch,1]))
                        seen[split] = seen.get(split, 0) + 1
    require(set.union(*folds.values()) == set(manifest["train"]), "Fold event coverage")
    require(seen == {"val":180, "oof":180} and tests == 18900, "Missing V21 records")
    return tests, empty


def main():
    m = read(INPUT / "manifest.json")
    manifest = {k:m[k] for k in ("train","val")}
    tr, va = manifest.values()
    require((len(tr),len(va),sum(map(len,tr.values())),sum(map(len,va.values()))) == (40,7,419,73)
            and set(tr).isdisjoint(va), "Unexpected split")
    whole, windows = defaultdict(list), defaultdict(list)
    events = {e:audit_event(e,anchors,whole,windows)
              for group in manifest.values() for e,anchors in group.items()}
    checks, empty = verify_v21(manifest,events)
    def total(name, ids=events):
        return sum(events[e][name] for e in ids)
    gaps = [(e, *g) for e in events for g in events[e]["gaps"]]
    missed = [(e, d) for e in events for d in events[e]["missed"]]
    copies = [ids for ids in whole.values() if len(ids)>1]
    repeated = [ids for ids in windows.values() if len({e for e,_ in ids})>1]
    lines = ["# V21 标签与验证计数独立复核", "",
             f"本地共复核 47 场火灾、{total('frames'):,} 个归档日期帧和 {total('anchors')} 个截止日。"
             f"依据原始标签重算的正例数与 180 份折外记录和 180 份选模记录的 {checks:,} 项 TP + FN 全部相同。"
             "所有 TP + FP + FN 均未超过对应的有效像素数。这项检查不能独立还原模型预测或证明标注正确。", "",
             "只读取训练和验证事件的标签、日期和截止日索引。每个归档的索引与清单顺序完全相同，"
             "无重复索引。五个留出折各含 8 场，互不重复。原来的 7 场仅参与选模。", "",
             "## 日期、标签与掩码", ""]
    table(lines,["组别","火场","日期帧","截止日","部分或全部无效的帧","整帧无效","无效像素次数","BA 回退像素次数"],
          [[label,len(ids),*[total(k,ids) for k in ("frames","anchors","incomplete","blank","invalid","reversals")]]
           for label,ids in (("训练池",tr),("选模集",va))])
    table(lines,["事件","存在无效像素的日期","无效像素","包含该日的 10 天输入窗口","包含该日的截止日至 D5 标签窗口"],
          [[e,*values] for e in events for values in events[e]["bad"]])
    lines.extend([f"逐事件日期序列的非连续相邻日期共 {len(gaps)} 对。"
                  f"10 天输入加 5 天预测的窗口中有 {len(missed)} 个不连续窗口。"
                  f"跨事件的整段三通道标签完全相同的组数为 {len(copies)}，"
                  f"跨事件的 15 天三通道标签窗口完全相同的组数为 {len(repeated)}。"
                  "以 SHA256 比较完整像素序列，无法排除相邻区域或部分时空重叠。",""])
    for k,rows in (("日期间隔",gaps),("异常窗口",missed),("重复整段",copies),("重复窗口",repeated)):
        if rows:
            lines.extend([f"{k} {rows}", ""])
    lines.extend(["截止日的 AF 和 BA 使用当天观测掩码。第 h 天的新增是当天 BA 为 1、前一天 BA 为 0 的像素，"
                  "仅当前后两天掩码都有效时计入。依 V21 固定的预处理代码，观测有效只要求一个日间影像波段存在有限值，"
                  "没有单独保证活动火标注完整。下表跨截止日累计，重复观测同一像素会重复计数。",""])
    table(lines,["组别","指标",*CHANNELS],
          [[label,name,*total(key,ids).tolist()]
           for label,ids in (("训练池",tr),("选模集",va))
           for name,key in (("有效像素次数","valid"),("有效正例次数","supports"),("被掩码排除的正例次数","excluded"))])
    lines.extend(["## 含空目标的事件", "",
                  "以下统计针对该事件所有评估截止日汇总后的真值。零值表示该通道在这些截止日无有效正例。",""])
    affected = [e for e in events if (events[e]["supports"]==0).any()]
    table(lines,["事件","组别","首末日期","截止日数",*CHANNELS],
          [[e,"训练池" if e in tr else "选模集",a["first"]+" 至 "+a["last"],a["anchors"],*a["supports"].tolist()]
           for e in affected for a in [events[e]]])
    lines.extend(["下表每格先列发生误报的组数与空目标总组数，再列累计误报像素次数。"
                  "同一训练事件按 3 个种子和 6 种时长分为 18 组，选模事件还在五折中重复，不能视作独立样本。",""])
    def fp(e,ch,k):
        vals=empty[e,ch,k]
        return f"{sum(x>0 for x in vals)}/{len(vals)}，{sum(vals):,}"
    table(lines,["事件","通道","Point","Message"],
          [[e,CHANNELS[ch],*[fp(e,ch,k) for k in KINDS]]
           for e in affected for ch in np.flatnonzero(events[e]["supports"]==0)])
    a,b=events["24103611"],events["24333012"]
    lines.extend([f"- 24103611 的 {a['frames']} 帧影像中，存档 AF 正例累计为 {a['af']}，"
                  f"观测掩码无效像素累计为 {a['invalid']}，BA 从首日 {a['ba0']} 增至末日 {a['ba1']:,} 个像素。"
                  "应保留并注明这一异常，不能仅据此断定真实无火、源标注缺失或模型误报的原因。",
                  f"- 24333012 的整段 AF 有 {b['af']:,} 个正例像素次数，唯一评估截止日 {b['dates'][0]} 的 AF 为零。"
                  "不能把该截止日的空目标推广到整场火灾。",
                  "- 24332956 的 D3–D5 与 24462753 的 D5 均为空。空并集计 1 时，从没有误报变为任意数量的误报，"
                  "该组 IoU 就会从 1 降到 0。应同时报告空目标组数、误报像素次数与有增长时的 IoU。","",
                  "未改动训练数据、截止日或评价规则，也未排除任何事件。"
                  "本次从缓存标签复核，未核对原始传感器文件、夜间波段或地理边界。","",
                  "[复核脚本](../../data_tools/nrp/audit_overnight_labels.py) · [V21 五折报告](../unified_wildfire_v21/report_zh.md)",""])
    REPORT.write_text("\n".join(lines),encoding="utf-8")
    print(checks, "matched channel counts.",len(gaps),"date gaps,",len(copies),"duplicate stacks,",len(repeated),"duplicate windows.")


if __name__=="__main__":
    main()
