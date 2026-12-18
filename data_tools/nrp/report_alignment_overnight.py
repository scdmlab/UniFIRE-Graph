"""Validate and summarize CPU state-map displacement with unmodified anchors."""
import json
import numpy as np
from report_fixed_state import SEEDS,DAYS,FIRES,ROOT,table,iou,summarize,fmt,panel


NAMES={"both":"原位置","rotate":"共同错位","af_only":"仅 AF 错位","ba_only":"仅 BA 错位",
       "floor":"共同错位并保留中心下限"}


def read(file):
    return json.loads((ROOT/file).read_text(encoding="utf8"))


def render():
    records=read("fixed_state_cpu.json")
    _,mask=panel(records)
    previous={(r["seed"],r["days"],r["event"]):r for r in records}
    raw=read("state_alignment_cpu.json")
    series={(r["seed"],r["days"],r["event"]):r for r in raw}
    assert set(series)==set(previous) and len(raw)==126
    for key,r in series.items():
        a=previous[key]
        assert r["checkpoint_sha256"]==a["checkpoint_sha256"]
        assert r["counts"]["both"]==a["counts"]["both"] and set(r["counts"])==set(NAMES)
    x=np.array([[[[series[s,d,e]["counts"][k] for e in FIRES] for d in DAYS]
                  for s in SEEDS] for k in NAMES])
    assert x.shape==(5,3,6,7,7,3) and x.dtype.kind in "iu" and (x>=0).all()
    assert (x[...,:2,:]==x[:1,...,:2,:]).all()
    truth=x[...,0]+x[...,2]
    assert (truth==truth[:1,:1,:1]).all()
    y=iou(x)
    scores,days,nonempty=summarize(y,mask)
    assert mask.sum(0).tolist()==[7,6,6,6,6]
    fp=x[...,2:,1][:,:,:,~mask].reshape((len(NAMES),-1))
    lines=["# 保持已训练权重，检验火线头是否使用邻居的空间位置","",
           "这是在[固定权重通道替换](FIXED_STATE.md)之后增加的探索性干预。"
           "只移动 V8 Message 输入火线头的两张 9×9 最大值图，原图、中心预测和其余特征不变。"
           "共同错位把两张最大值图一起旋转 180 度，保留两者的联合数值分布，但打乱与本地像素的空间对应。"
           "单独错位各移动其中一张。最后一个对照对共同错位后的图施加逐像素下限，即不低于对应中心值，这会改变数值分布。","",
           f"共同错位后，非空 FFPM 从 {scores[0,4]:.4f}% 变为 {scores[1,4]:.4f}%。"
           f"原位置减共同错位的差为 {fmt(scores[0,4]-scores[1,4])} 个百分点。"
           "这里的干预会制造训练中不常见的组合，不宜将差值解读成图优于另一种训练架构的增益。","",
           "## 固定权重验证 IoU（%）","",
           "非空 FFPM 先对每个预测日有增长的场次平均，再对五天平均。D1 有 7 场，D2–D5 各 6 场。"
           "原始 FFPM 空并集计 1。空目标误报来自 21890502 的 72 个重复观测组。",""]
    table(lines,["干预","综合","FFPM","非空 FFPM","空组误报数","误报像素次数"],
          [[v,*[fmt(scores[i,j],False) for j in (0,3,4)],int((fp[i]>0).sum()),int(fp[i].sum())]
           for i,v in enumerate(NAMES.values())])
    table(lines,["非空结果",*[f"D{k}" for k in range(1,6)]],
          [[v,*[fmt(z,False) for z in nonempty[i]]] for i,v in enumerate(NAMES.values())])
    lines+=["## 原位置减各项干预的差值（百分点）","",
            "种子与时长列为非空 FFPM。逐场一表按所有预测日原规则计算，包含空目标。",""]
    by_pair=((y[...,2:]*mask).sum(3)/mask.sum(0)).mean(-1)
    np.testing.assert_allclose(scores[:,4],by_pair.mean((1,2)),rtol=0,atol=1.e-10)
    d=by_pair[0]-by_pair[1:]
    table(lines,["干预","非空差",*SEEDS,*[f"{i} 天" for i in DAYS]],
          [[name,*[fmt(v) for v in (a.mean(),*a.mean(1),*a.mean(0))]]
           for name,a in zip(list(NAMES.values())[1:],d)])
    event=y[...,2:].mean((1,2,4))
    table(lines,["干预",*FIRES],
          [[name,*[fmt(v) for v in event[0]-a]] for name,a in zip(list(NAMES.values())[1:],event[1:])])
    lines+=["同一批三种子、六个时长、七场验证火灾，CPU float32，同一判定阈值。"
            "两次本机运行的原位置计数全部相同，所有干预的 AF、BA 当前预测计数均相同。"
            "七场反复参与开发，不能据此推断新区域表现。这种错位仅检验已训练模型在当前条件下对空间关系的依赖。","",
            "[假设](STATE_PROTOCOL.md) · [原始计数](state_alignment_cpu.json) · [前向程序](../../data_tools/nrp/state_alignment_cpu.py)",""]
    return "\n".join(lines)


if __name__=="__main__":
    text=render()
    (ROOT/"STATE_ALIGNMENT.md").write_bytes(text.encode("utf8"))
    print("V8 alignment diagnostic passed all original CPU count and current-state checks.")
