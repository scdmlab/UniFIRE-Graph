"""Inference costs, same tensor shapes and timing scope for all backbones."""
import csv,statistics,platform,random
from time import perf_counter
from importlib.metadata import version

import torch
from launch_ts3d import OUT,save
from universal_v6 import Universal as V6
from universal_v8 import Universal as V8
from baselines_ts3d import Unified3D,KINDS
from report_windows import table

@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    models={"V6 Space":V6("space"),"V8 Message":V8("message"),
            **{kind:Unified3D(kind) for kind in KINDS}}
    drivers=dict(torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
                 monai=version("monai"),platform=platform.platform(),seed=42,batch=1,precision="BF16 autocast",
                 warmup=10,rounds=8,repeats=6,input="synthetic",trained=False)
    save(OUT/"profile_environment.json",drivers)
    for m in models.values():
        m.cuda().eval()
    rows=[]
    rng=random.Random(42)
    x=torch.randn(1,10,8,256,256,device="cuda")
    s=torch.randn(1,3,256,256,device="cuda")
    for d in (10,8,5,3,2,1):
        v=x[:,-d:].contiguous()
        samples={k:[] for k in models}
        for name,m in models.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                for _ in range(drivers["warmup"]):
                    z=m(v,s)
                assert z.shape==(1,7,256,256) and torch.isfinite(z).all()
                del z
        torch.cuda.synchronize()
        for _ in range(drivers["rounds"]):
            order=list(models)
            rng.shuffle(order)
            for k in order:
                m=models[k]
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    m(v,s)
                    torch.cuda.synchronize()
                    t=perf_counter()
                    for _ in range(drivers["repeats"]):
                        m(v,s)
                    torch.cuda.synchronize()
                    elapsed=(perf_counter()-t)*1000/drivers["repeats"]
                    samples[k].append(elapsed)
        for k,m in models.items():
            y=samples[k]
            rows.append(dict(name=k,days=d,params=sum(p.numel() for p in m.parameters()),
                             median=statistics.median(y),**{f"round{i}":val for i,val in enumerate(y)}))
        print(d,[(k,round(statistics.median(y),2)) for k,y in samples.items()],flush=True)
    with (OUT/"profile.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines=["# 同设备单瓦片推理时间","",
           f"使用 {drivers['device']}，PyTorch {drivers['torch']}，MONAI {drivers['monai']}，BF16，批量为 1。"
           "各模型接收同一份常驻显存的 256×256 合成序列和静态图层，输出七个通道。"
           "每个模型和输入长度预热 10 次，再按随机顺序计时 8 组，每组 6 次，每组前后同步 GPU。"
           "报告各组单次毫秒数的中位数。初始化权重用于计时，不衡量精度。"
           "含框架调用与前向传播，未计文件读写、数据准备和主机到显存传输。此测试与 NRP 上的训练耗时分开。",""]
    table(lines,["架构","参数量","10 天","8 天","5 天","3 天","2 天","1 天"],
           [[k,f"{sum(p.numel() for p in m.parameters()):,}"]+[f"{x['median']:.3f}" for x in rows if x["name"]==k]
            for k,m in models.items()])
    lines+=["[原始计时](profile.csv) · [环境](profile_environment.json) · [代码](../../data_tools/nrp/profile_ts3d.py)",""]
    (OUT/"profile_zh.md").write_text("\n".join(lines),encoding="utf8")

if __name__=="__main__":
    main()
