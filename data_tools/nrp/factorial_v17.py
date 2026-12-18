"""Matched validation contrasts for V17; no test or candidate selection."""
from pathlib import Path
import numpy as np
from report_v12 import load,read,table,DAYS,SEEDS
from report_overnight import analyze


def factorial():
    root=Path(__file__).resolve().parents[2]/"outputs/unified_wildfire_v17"
    _,checked=analyze(17,root)
    p=read(root/"plan.json")
    assert checked["id"]==p["id"] and p["frozen_channels"]==[0,1,2]
    c,mask=load(root,p,"val",p["arms"],{})
    assert np.array_equal(mask[:,1:],np.broadcast_to(mask[:,1:2],mask[:,1:].shape))
    include=mask[:,1]
    names=sorted(read(root/"val/42_static_10.json")["event_counts"])
    events=np.asarray(names)[include]
    # D2-D5, three seeds and seven fires, of which six are positive at all four leads.
    arr={k:100*x[:,:,include,3:].mean(-1) for k,x in c.items()}
    distance,terrain,burn,static=(arr[k] for k in ("distance","terrain","burn","static"))
    contrasts={
        "地形主效应":.5*((terrain-distance)+(static-burn)),
        "烧毁概率主效应":.5*((burn-distance)+(static-terrain)),
        "交互作用":static-terrain-burn+distance,
        "完整图减纯距离":static-distance,
        "完整图减地形":static-terrain,
        "完整图减烧毁概率":static-burn,
        "完整图减均匀":static-arr["uniform"],
        "完整图减自身":static-arr["node"],
        "完整图减 V8":static-arr["message"],
        "完整图减 V11":static-arr["local"]}
    lines=["# V17 正例 D2–D5 的配对拆分","",
           "四个预测日均有新增的六场火按场等权。下表仅分析这四日的新增烧毁区 IoU。差值以百分点计。"
           "每项主效应为另一个因子开与关时的两项配对增益的均值。交互作用为同时开启两项的增益减去各自单独开启的增益。"
           "各组独立训练及选模，不能解释为固定同一套权重后开关边的因果差。", "",
           "零增长火场为 "+", ".join(np.asarray(names)[~include])+"。其误报只作个案诊断。", ""]
    body=[]
    for k,d in contrasts.items():
        byfire=d.mean((0,1))
        leave=(byfire.sum()-byfire)/(len(byfire)-1)
        body.append([k,f"{d.mean():+.4f}",*[f"{x:+.4f}" for x in d.mean((0,2))],
                     f"{(byfire>0).sum()}/{len(byfire)}",f"[{leave.min():+.4f}, {leave.max():+.4f}]"])
    table(lines,["差值","平均",*SEEDS,"胜出火场","逐次剔除一场"],body)
    for header,axis in (([f"{d} 天" for d in DAYS],(1,2)),(list(events),(0,1))):
        table(lines,["差值",*header],[[k,*[f"{x:+.4f}" for x in a.mean(axis)]] for k,a in contrasts.items()])
    (root/"factorial_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Saved V17 validation contrasts to factorial_zh.md.")


if __name__=="__main__":
    factorial()
