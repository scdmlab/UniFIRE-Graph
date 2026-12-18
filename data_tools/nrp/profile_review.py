"""Paired single-tile inference timings for V6 unified versus independent models."""
import csv,platform,statistics
from time import perf_counter
import torch
from torch import nn
from launch_review import OUT,save
from report_windows import table
from controls_review import build
from universal_v6 import Universal


class Independent(nn.Module):
    def __init__(self):
        super().__init__()
        self.active,self.burned,self.growth=(build(arm) for arm in ("af","ba","front"))

    def forward(self,x,t):
        return torch.cat((self.active(x,t)[:,:1],self.burned(x,t)[:,1:2],self.growth(x,t)[:,2:]),1)


@torch.inference_mode()
def main():
    # V6 Space with and without the auxiliary loss share the same inference graph.
    torch.manual_seed(42)
    models={"Space":Universal("space"),"Separate":Independent()}
    device=torch.cuda.get_device_name()
    drivers=dict(torch=str(torch.__version__),cuda=torch.version.cuda,device=device,
                 platform=platform.platform(),seed=42,batch=1,precision="BF16 autocast",
                 warmup=12,rounds=10,repeats=10,input="synthetic",trained=False)
    save(OUT/"profile_environment.json",drivers)
    rows=[]
    for d in (10,8,5,3,2,1):
        x=torch.randn(1,d,8,256,256,device="cuda")
        t=torch.randn(1,3,256,256,device="cuda")
        by={k:[] for k in models}
        for k,net in models.items():
            net.cuda().eval()
        # Separately time both orders, same resident input. Include the three serial
        # specialists in one call and explicitly concatenate their valid channels.
        for k,net in models.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                for _ in range(drivers["warmup"]):
                    pred=net(x,t)
                assert pred.shape==(1,7,256,256) and torch.isfinite(pred).all()
                del pred
        torch.cuda.synchronize()
        for rr in range(drivers["rounds"]):
            order=list(models) if rr%2==0 else list(reversed(models))
            for k in order:
                net=models[k]
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    # Prime autocast inside each measurement block.
                    net(x,t)
                    torch.cuda.synchronize()
                    start=perf_counter()
                    for _ in range(drivers["repeats"]):
                        net(x,t)
                    torch.cuda.synchronize()
                    by[k].append(1000*(perf_counter()-start)/drivers["repeats"])
        for k,net in models.items():
            rows.append(dict(days=d,model=k,params=sum(p.numel() for p in net.parameters()),
                     median_ms=statistics.median(by[k]),**{f"block_{i}":v for i,v in enumerate(by[k])}))
        print(d,rows[-2]["median_ms"],rows[-1]["median_ms"],flush=True)
    with (OUT/"profile.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    lines=["# V6 联合与独立推理的成本","",f"本机 {device}，PyTorch {torch.__version__}，CUDA {torch.version.cuda}，BF16 autocast，批量 1。"
        "两种系统使用相同的合成影像和地表张量，单次输入为一块 256×256 瓦片。模型采用初始化参数，测量固定前向路径的执行成本，不评估预测表现。"
        "Space 加入或移除 arrival 时推理路径完全一致。","",
        "分别预热 12 次，两种运行顺序交替 10 组，每组 10 次推理前后同步 GPU。报告每组单瓦片耗时的中位数，含 Python 调用、模型前向和输出拼接。"
        "输入常驻显存，不含磁盘读取、投影配准、CPU 传输或部署开销。Separate 在同一张卡上顺序执行三个模型，不代表多卡并行延迟。","",
        f"统一模型有 {rows[0]['params']:,} 个参数，独立系统共 {rows[1]['params']:,} 个。按总存储参数计算，统一模型减少 {100*(1-rows[0]['params']/rows[1]['params']):.2f}%。",""]
    table(lines,["天数","Space 毫秒","Separate 毫秒","Separate / Space"],
             [[a["days"],f'{a["median_ms"]:.3f}',f'{b["median_ms"]:.3f}',f'{b["median_ms"]/a["median_ms"]:.2f}×']
              for a,b in zip(rows[::2],rows[1::2])])
    lines+=["[每组耗时](profile.csv) · [运行环境](profile_environment.json) · [计时实现](../../data_tools/nrp/profile_review.py)",""]
    (OUT/"profile_zh.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    main()

