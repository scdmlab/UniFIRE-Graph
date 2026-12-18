"""Constructive check of the V30 attention operator's directionality."""
from pathlib import Path
import math
import torch
from universal_v30 import aggregate
from report_v24 import table


def example(radius,orientation,kind):
    # P_ij is the amount receiver i takes from source j.
    points=[(0,0),(0,radius),(radius,0)]
    v=torch.zeros(1,12,7,7)
    q=torch.zeros_like(v)
    p=torch.linspace(.05,.95,49).reshape(1,1,7,7)
    for i,(x,y) in enumerate(points):
        v[0,i,x,y]=1
        q[0,(i+orientation)%3,x,y]=1
    # Each selected value channel has a single source. Reading the output in
    # that channel therefore reveals its attention coefficient directly.
    result=aggregate(q,v,p,kind)[int(radius>1)]
    w=torch.stack([result[0,:3,x,y] for x,y in points]).double()
    assert w.diagonal().eq(0).all() and (w.sum(1)<=1+1.e-6).all()
    lr=sum(math.log(w[i,(i+1)%3])-math.log(w[i,(i-1)%3]) for i in range(3))
    theory=12*orientation if kind in ('content','coupled') else 0
    assert abs(lr-theory)<2.e-6
    return lr


def main():
    assert __debug__
    torch.set_num_threads(1)
    rows=[]
    for kind in ("uniform","source","content","coupled"):
        x=[example(d,turn,kind) for d in (1,2,3) for turn in (0,1,-1)]
        rows.append([kind,*["0" if abs(z)<2e-6 else f"{z:+.4f}" for z in x]])
    lines=["# V30 的双圈消息能否表达有方向的连接","",
           "这里验证算子的表达能力。使用合成输入，未读取训练结果。图块 i 从图块 j 接收的归一化权重记为 Pᵢⱼ。"
           "近圈和远圈单独考察，前者为切比雪夫距离 1，后者包含距离 2 和 3，均去除中心与边界外节点。","",
           "对互相邻接的三个块 0、1、2，考察正反两个环的权重乘积之比的自然对数。","",
           "    L = log[(P01 × P12 × P20) / (P02 × P21 × P10)]","",
           "若权重来源于一个对称矩阵的行归一化，则每行分母在比值中抵消，两条环的分子也相同，L 必定为零。"
           "仅依赖发送端 AF 峰值的加权也会抵消，因为每个发送端在每边各出现一次。"
           "因此，固定查询和键时，coupled 的 L 与 content 相同，虽然各自的归一化权重可以不同。"
           "如果查询和键来自不同投影，余弦相似度的矩阵不必对称，L 可以非零。","",
           "## 可复现实例","",
           "在 7×7 网格上取 (0,0)、(0,r)、(r,0)，分别令 r 为 1、2、3。"
           "三个块的值向量分别为前三个单位基向量，其他块为零。"
           "用同序、循环前移一位、循环后移一位的单位向量作为三个块的查询。"
           "AF 峰值在图上由 0.05 至 0.95 依序递增。直接调用与训练相同的聚合函数，从输出三个通道读取对应边权。"
           "同序时矩阵满足细致平衡。循环移位时一向的三个余弦为 1，反向为 0。"
           "由于余弦项系数为 4，理论对数比的绝对值为 12。",""]
    table(lines,["设置",*[f"r={d} {s}" for d in (1,2,3) for s in ("同序","前移","后移")]],rows)
    lines+=["这个例子说明算子能够表达在[原 V8 每日权重](DAILY_GEOMETRY.md)中无法出现的非零环对数比。"
            "它没有说明真实图像、学到的投影或实际火线具有这种行为。"
            "方向性不等同于物理传播方向。即便通过此检查，仍要与同参数的等权和单项打分模型比较。","",
            "[方案](AFFINITY_PROTOCOL.md) · [核对程序](../../data_tools/nrp/affinity_cycle.py) · [模型](../../data_tools/nrp/universal_v30.py)",""]
    root=Path(__file__).resolve().parents[2]/"outputs/wildfire_night_20261215"
    (root/"AFFINITY_CYCLE.md").write_bytes("\n".join(lines).encode("utf8"))
    print("All 36 near and far directional cycle checks passed.")


if __name__=="__main__":
    main()
