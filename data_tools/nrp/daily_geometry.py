"""Training-only V8 daily kernel properties. No learning or selected checkpoints."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from audit_overlap_overnight import DATA,OUT,get
from universal_v33 import weights,neighbors
from report_v24 import table,DAYS


ROOT=OUT/"wildfire_night_20261215"
REGIONS=("全部图块","当前有 AF","当前有 BA 无 AF","未来有新增且当前无 AF")


def check_reversible(features,original):
    # Check the row-normalized symmetric affinity directly in fp64.
    z,s,land,last,peak,mean=(x.double() for x in features)
    score=2*last+peak+mean-2*z
    z2,s2,l2,a2,ok=neighbors(torch.cat((z,s,land,score,torch.ones_like(z)),1)).split(1,1)
    distance=8*(z.unsqueeze(2)-z2).abs()+(s.unsqueeze(2)-s2).abs()+.5*(land.unsqueeze(2)!=l2)
    mat=(score.unsqueeze(2)+a2-distance).exp()*ok
    assert torch.isfinite(mat).all()
    norm=mat.sum(2,keepdim=True)
    w=mat/norm
    # Every edge is present in both directions, including boundary pixels.
    for k in (0,1,2,3):
        i,j=divmod(k,3)
        x,y=i-1,j-1
        a=mat[:,:,k]
        b=torch.roll(mat[:,:,8-k],(-x,-y),(-2,-1))
        assert torch.equal(a,b)
    error=(original.double()-w).abs().max().item()
    assert error<2.e-6
    return error


def event(e,anchors):
    x,t,lab,a=map(torch.from_numpy,get(e,"image","static","label","anchors"))
    assert a.tolist()==anchors and min(anchors)>=9 and max(anchors)+5<len(x)
    a=a.long()
    day,d5,night,n5=(x[:,i:i+1].float() for i in (3,4,6,7))
    dh=(14*(day-.78)).sigmoid()*(16*(day-d5-.28)).sigmoid()
    nh=(19*(night-.25)).sigmoid()*(22*(night-n5-.11)).sigmoid()
    heat=F.max_pool2d(1-(1-dh)*(1-nh),4)
    land=F.interpolate(t[None,2:3].float(),size=heat.shape[-2:],mode="nearest")
    topo=F.avg_pool2d(t[None,:2].float(),4)
    z,s,l=[v.expand(len(a),-1,-1,-1) for v in (*topo.split(1,1),land)]
    results=[]
    for d in DAYS:
        h=heat[a[:,None]+torch.arange(1-d,1)]
        features=(z,s,l,h[:,-1],h.amax(1),h.mean(1))
        w,u,thermal,terrain=[weights(*features,k) for k in ("message","uniform","thermal","terrain")]
        err=check_reversible(features,w)
        # Ground truth is used to annotate receiver locations only.
        af,ba,ok=lab.bool().split(1,1)
        assert ok[a[:,None]+torch.arange(6)].all()
        assert not (ba[a]&~ba[a+5]).any()
        def any_pixel(y):
            return F.max_pool2d(y.float(),4).bool()
        fire=any_pixel(af[a])
        regions=[torch.ones_like(fire),fire,any_pixel(ba[a])&~fire,any_pixel(ba[a+5]&~ba[a])&~fire]
        offsets=[.5*(w-r).abs().sum(2) for r in (u,terrain,thermal)]
        fields=offsets+[w[:,:,4],u[:,:,4]]
        assert all(torch.isfinite(q).all() and q.min()>=0 and q.max()<=1.00001 for q in fields)
        stats=[[int(mask.sum()),*[float(q[mask].double().sum()) for q in fields]] for mask in regions]
        results.append(dict(days=d,error=err,stats=stats))
    return dict(event=e,windows=len(a),results=results)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    train=json.loads((DATA/"manifest.json").read_text(encoding="utf8"))["train"]
    assert __debug__ and len(train)==40 and sum(map(len,train.values()))==419
    rows=[]
    for e,anchors in sorted(train.items()):
        rows.append(event(e,anchors))
        if len(rows)%10==0:
            print(len(rows),"training fires",flush=True)
    values=np.array([[d["stats"] for d in r["results"]] for r in rows])
    assert values.shape==(40,6,4,6) and np.all(values[...,0]==values[:,:1,:,0])
    assert values[:,0,0,0].sum()==419*64*64
    means=[]
    for n,region in enumerate(REGIONS):
        keep=values[:,0,n,0]>0
        data=values[keep,:,n]
        avg=(data[...,1:]/data[...,0:1]).mean(0)*100
        for day,m in zip(["平均",*DAYS],[avg.mean(0),*avg]):
            means.append([region,day,int(keep.sum()),int(data[:,0,0].sum()),*[f"{q:.3f}" for q in m]])
    error=max(d["error"] for r in rows for d in r["results"])
    lines=["# V8 每日图块权重的结构和变化范围","",
           "只用原 40 场训练火灾的 419 个截止日和六种历史长度，按原方向计算，未作训练增强。"
           "每个截止日产生 64×64 个接收图块。无需模型检查点，边权直接由历史光谱和静态输入确定。"
           "先算权重，标签只用于事后标注接收位置。","",
           "## 为什么行权重不对称，却可以用对称亲和矩阵表示","",
           "令 i 为接收块，j 为发送块。设 h 是每个 4×4 块内的日热异常代理最大值，z 和 s 是块平均的地形通道，"
           "地类沿用原网格采样。aᵢ 等于块 i 末日热度的两倍加上历史热度的最大值和均值，再减去 2zᵢ。令 "
           "Dᵢⱼ = 8|zᵢ−zⱼ| + |sᵢ−sⱼ| + 0.5 × 地类不一致指示量。","",
           "原始打分 aⱼ + 2zᵢ − Dᵢⱼ 中，2zᵢ 在一个接收块的 softmax 内抵消。"
           "在含自身的有效 3×3 邻域内令 Kᵢⱼ = exp(aᵢ + aⱼ − Dᵢⱼ)，其他位置置零。由于邻接与 D 对称，"
           "K 也对称。按行归一化得到原权重，因为新增的 aᵢ 也抵消。"
           "记行和为 dᵢ，归一化后的权重为 Pᵢⱼ。固定输入时 dᵢPᵢⱼ = Kᵢⱼ = Kⱼᵢ = dⱼPⱼᵢ。"
           "这叫细致平衡，对应可逆马尔可夫链，与矩阵是否存在逆矩阵无关。"
           "不能仅凭归一化后两个方向权重不同，就认为网络显式模拟了单向火线运动。"
           "此结论限于每日图块聚合，未涉及后续非线性变换或其他图分支。","",
           f"已逐边核验双精度 K 的对称性。归一化后与原单精度权重的最大绝对误差为 {error:.3g}。","",
           "## 改变打分时，有多少权重被重新分配","",
           "前三个数值列为原权重与对照的总变差距离，即各邻边绝对差之和的一半，按百分比表示。"
           "去热度只保留地形与地类分数，去地形只保留热度分数。后两列为自身所占比例。"
           "每场对符合条件的位置和截止日平均，再按火场等权。位置总数按一个时长计，含重复观测。"
           "接收块内只需一个像素满足条件，未来有新增指未来五天内至少一个像素由未烧变为已烧。类别可重叠。",""]
    table(lines,["位置","历史天数","场数","位置总数","换为等权","去热度","去地形","原自身权重","等权自身权重"],means)
    lines+=["各项总变差不能直接相加。权重变化幅度不等于模型得分收益，等权训练对照见 [V33 预案](DAILY_PROTOCOL.md)。","",
            "[逐场汇总](daily_geometry.json) · [核验程序](../../data_tools/nrp/daily_geometry.py)",""]
    (ROOT/"daily_geometry.json").write_bytes(json.dumps(rows,allow_nan=False).encode("utf8"))
    (ROOT/"DAILY_GEOMETRY.md").write_bytes("\n".join(lines).encode("utf8"))
    print("Verified",len(rows),"events. Max absolute weight error:",error)


if __name__=="__main__":
    main()
