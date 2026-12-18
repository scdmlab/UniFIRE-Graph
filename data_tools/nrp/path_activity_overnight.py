"""How often can the path and terminal factors differ on fixed V8 outputs?"""
from hashlib import sha256
import json
import numpy as np
from report_fixed_state import FIRES,SEEDS,DAYS,ROOT,panel


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def table(lines,header,rows):
    for row in [header,["---"]*len(header),*rows]:
        assert len(row)==len(header)
        lines.append("| "+" | ".join(str(x) for x in row)+" |")
    lines.append("")


def pool(z):
    # Count, nonzero, >=0.05, sum of absolute changes.
    a,b,c,d=z.reshape(-1,4).sum(0)
    assert a>0 and a>=b>=c>=0 and 0<=d<=b+1.e-7
    return [int(a),f"{100*b/a:.3f}",f"{100*c/a:.3f}",f"{d/a:.6f}"]


def macro(z):
    # [seed,days,event,lead,stat]. Average over events with positive support.
    denom=z[...,0]
    assert np.all(denom==denom[:1,:1])
    good=denom[0,0].sum(-1)>0
    assert (denom[:,:,good]>0).all()
    data=z[...,3][:,:,good]/denom[:,:,good]
    independent=np.stack([z[:,:,i,:,3]/z[:,:,i,:,0] for i in np.flatnonzero(good)],axis=2)
    np.testing.assert_array_equal(data,independent)
    return data


def render(records):
    panel(records)
    top=ROOT.parent
    group=read(top/"nrp_unified_wildfire_v1/input/manifest.json")["val"]
    row_index={(r["seed"],r["days"],r["event"]):r for r in records}
    mat=np.zeros((3,6,7,5,6,4),np.float64)
    for si,s in enumerate(SEEDS):
        checkpoint=top/f"unified_wildfire_v6_review/weights/{s}_message.pt"
        digest=sha256(checkpoint.read_bytes()).hexdigest()
        for di,d in enumerate(DAYS):
            original=read(top/f"unified_wildfire_v8/val/{s}_message_{d:02d}.json")
            for j,e in enumerate(FIRES):
                r=row_index[s,d,e]
                assert r["counts"]["nrp"]==original["event_counts"][e]
                assert r["checkpoint_sha256"]==original["checkpoint_sha256"]==digest
                z=np.asarray(r["terminal_minus_path"])
                assert z.shape==(5,6,4) and np.isfinite(z).all() and (z>=0).all()
                truth=np.asarray(r["counts"]["nrp"])[3:]
                support=np.r_[len(group[e])*256*256,truth[:,0]+truth[:,2]]
                assert (z[...,0]==support[:,None]).all() and (z[:,:2,1:]==0).all()
                assert (z[...,0]>=z[...,1]).all() and (z[...,1]>=z[...,2]).all()
                assert (z[...,1]>=z[...,3]).all() and (z[...,2]*.049999<=z[...,3]).all()
                mat[si,di,j]=z
    lines=["# V28 算子在真实输入上的差异","",
           "这里检查的是两个算子在预测图上能产生多大差异，没有训练或选择新的预测头。"
           "只用 [V8 同权重诊断](FIXED_STATE.md) 的三个归档检查点，CPU float32，7 场验证火灾、73 个截止日、6 种时长。"
           "从 AF 与 BA 的预测概率分别发出消息，容量取 1 减预测 BA。terminal 只约束终点，path 还约束路径上的中间点。"
           "二者都保留本地来源分数。先生成两个算子的输出，再用未来每日增长真值标记汇总位置。","",
           "表中差值是 terminal 减 path，理论上非负。差值大表示考虑中间点后，传到当前位置的信号更弱。"
           "大于零一列包括极小浮点差，另列差值至少 0.05 的比例以区分幅度。0.05 只用于描述，不改变推理阈值。"
           "半径为像素数，并非天数。",""]
    rows=[]
    for j in range(6):
        source=["AF","BA"][j%2]
        radius=(1,4,15)[j//2]
        for name,idx in [("全图",slice(0,1)),("D2–D5 新增",slice(1,5))]:
            z=mat[:,:,:,idx,j,:]
            rows.append([source,radius,name,*pool(z),f"{macro(z).mean():.6f}"])
    table(lines,["来源","半径","位置","像素次数","差值>0（%）","差值≥0.05（%）","像素均差","火场均差"],rows)
    lines.extend(["像素次数包括同一位置跨截止日、种子和时长的重复观测。火场均差先在每场每个预测日对应位置上求均值，"
                  "再对有真值的场次、预测日、时长和种子等权，D2–D5 各有六个非空火场。",""])
    rows=[]
    for j in range(2,6):
        a=macro(mat[:,:,:,1:,j,:])
        assert a.shape==(3,6,6,4)
        rows.append([["AF","BA"][j%2],(1,4,15)[j//2],
                     *[f"{n:.6f}" for n in [*a.mean((0,1,2)),*a.mean((1,2,3))]]])
    table(lines,["来源","半径","D2","D3","D4","D5",*SEEDS],rows)
    lines+=["半径 1 时没有中间点，两算子在全部位置逐项相同。其他半径的差只反映算子可辨性。"
            "有差异并不保证学习后能改善预测，须看 [V28 预定配对对照](PATH_PROTOCOL.md)。","",
            "[原始计数与消息差](fixed_state_cpu.json) · [核查脚本](../../data_tools/nrp/path_activity_overnight.py)",""]
    return "\n".join(lines)


if __name__=="__main__":
    text=render(read(ROOT/"fixed_state_cpu.json"))
    (ROOT/"PATH_ACTIVITY.md").write_bytes(text.encode("utf8"))
    print("V8 matched all NRP checkpoint hashes and counts. Checked 126 CPU path summaries.")
