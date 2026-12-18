"""Check the two failure modes that motivate the V7 intervention. Never used to rank models."""
import numpy as np
from launch_v7 import OUT, V6, read
from report_v7 import choose


def counts(split,kind,days):
    rows = [read((V6 if kind == "space" else OUT)/split/f"{s}_{kind}_{days:02}.json")
            for s in (42,43,45)]
    names = sorted(rows[0]["event_counts"])
    return names, np.asarray([[r["event_counts"][e] for e in names] for r in rows])


def main():
    choice = choose()[0]
    assert choice == read(OUT/"selection.json")["kind"]
    arms = ["space","extend","align","local",choice]
    lines = ["# 误报和远期火线复核", "",
             "本页只解释结果。选型使用全部验证火场，未针对下面的单个火场、种子或某一天调整阈值。", "",
             "## 验证集烧毁区误报", "",
             "火场 22141596 是设计新约束前发现的异常。表中为相同预测日期上误报的像素次数，"
             "同一位置在不同日期可以重复计数。最后两列覆盖全部 7 个验证火场与 3 个种子。", "",
             "| 模型 | 8 天种子 43 | 10 天种子 43 | 10 天全验证集误报 | 10 天全验证集漏报 |",
             "|---|---:|---:|---:|---:|"]
    for arm in arms:
        events,b = counts("val",arm,10)
        e,a = counts("val",arm,8)
        assert events==e
        i=events.index("22141596")
        lines.append(f"| {arm} | {a[1,i,1,1]:,} | {b[1,i,1,1]:,} | {b[:,:,1,1].sum():,} | {b[:,:,1,2].sum():,} |")
    for split,name in (("val","验证"),("test","测试")):
        lines += ["", f"## {name}集的 10 天输入与 5 天蔓延预测", "",
                  "逐日 IoU 按火场与种子平均，空并集记 1。末两列按 D3–D5 的全部有效像素汇总精确率和召回率，"
                  "目标面积大的事件权重更高。所有指标使用百分数。", "",
                  "| 模型 | D1 | D2 | D3 | D4 | D5 | D3–5 精确率 | D3–5 召回率 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in arms:
            _,raw=counts(split,arm,10)
            x = raw[:,:,2:]
            den = x.sum(-1)
            days = np.divide(x[...,0],den,out=np.ones_like(den,dtype=float),where=den>0).mean((0,1))
            tp,fp,fn = x[:,:,2:].sum((0,1,2))
            vals = [*days, tp/max(1,tp+fp), tp/max(1,tp+fn)]
            lines.append(f"| {arm} | " + " | ".join(f"{100*v:.3f}" for v in vals)+" |")
    (OUT/"diagnostics_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
