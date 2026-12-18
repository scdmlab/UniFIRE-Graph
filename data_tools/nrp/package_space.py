"""Make an inference-only bundle for the locked V6 model without NRP dependencies."""
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from export_universal import TARGET, OUT, read


LOADER = '''"""Load a single V6 Space checkpoint, independent of the number of observed dates."""
import hashlib
import json
from pathlib import Path
import torch
from universal_v6 import Universal


def load_model(seed=42, device="cpu"):
    folder = Path(__file__).resolve().parent
    m = json.loads((folder/"selection.json").read_text(encoding="utf8"))
    if seed not in m["seeds"]:
        raise ValueError("Expected 42, 43 or 45")
    ck = m["files"][str(seed)]
    path = folder/f"seed{seed}.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != ck["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["run_id"],state["protocol"],state["epoch"]) != (ck["run_id"],m["id"],ck["epoch"]):
        raise ValueError("Wrong checkpoint")
    model = Universal(m["kind"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()
'''

DOC = """# TS-SatFire · V6 Space

此包包含模型源码、固定的验证选择和三份独立训练的权重。每次只加载一个种子。论文表格使用三个种子得分的平均值。种子 42 是示例，不代表最佳成绩。实验使用 PyTorch 2.6.0。无需 Kubernetes 或原始训练目录。

## 推理示例

在解压目录运行。image 与 terrain 是已按下述方式预处理的 PyTorch 浮点张量。

~~~python
import torch
from inference import load_model
model = load_model(seed=42, device="cuda")
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    scores = model(image.cuda(), terrain.cuda())
    masks = scores >= 0
~~~

CPU 推理可使用默认的 load_model()、CPU 张量及 torch.inference_mode()。原报告采用 A100 上的 BF16 混合精度。硬件或精度变化可能使部分阈值附近的像素发生变化。

## 数据约定

* image 形状 [B,L,8,256,256]，日期从早到晚，L 取 1、2、3、5、8 或 10。传入真实影像，短时长由模型内部处理，不在外部补天。
* 使用 TS-SatFire 日间 VIIRS 地理栅格的居中 256×256 裁剪。前六通道按日间原波段 1–6 排列，后两通道来自对齐后的夜间波段（五波段文件取 4、5，双波段文件取 1、2）。不传入 af、first 或未来影像。
* 按零起始的通道编号，0、1、2、5 除以 100，3、4、6、7 减去 280 后除以 60。先归一化，再将缺失值置零并裁剪至 [-5,5]。原缓存以 float16 存储，读入后转 float32。
* terrain 形状 [B,3,256,256]，最近邻配准的 elevation、slope、LC_Type1 分别除以 3000、90、17，缺失值置零并裁剪至 [-2,2]。没有天气输入。
* 输出 [B,7,256,256] 依次为当日活动火、累计烧毁区，以及未来第 1 到第 5 天逐日新增烧毁区的 logits。原指标按有效观测区域统计。

图在空间相邻节点之间传递消息。时间信息也经过卷积堆叠和热源统计进入网络。1 天时没有跨日观测。训练使用三项任务、BCE、Dice 及首次到达约束。研究结果来自已用于开发的火场和筛选过的种子，尚未独立验证。
"""


def main():
    m = read(TARGET/"selection.json")
    assert (m["study"],m["kind"]) == ("V6","space")
    p = read(OUT/"plan.json")
    assert p["id"] == m["id"]
    sources = {n:Path(__file__).with_name(n) for n in ("graph_v2.py","universal_v6.py","evidence_v6.py")}
    for n,path in sources.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == p["files"][n]
    for seed in m["seeds"]:
        path = TARGET/f"seed{seed}.pt"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == m["files"][str(seed)]["sha256"]
        sources[path.name] = path
    file = OUT/"V6_Space.zip"
    with ZipFile(file,"w",compression=ZIP_DEFLATED) as z:
        for n,path in sources.items():
            z.write(path,n)
        z.write(TARGET/"selection.json","selection.json")
        z.writestr("inference.py",LOADER)
        z.writestr("README.md",DOC)
    with ZipFile(file) as z:
        assert z.testzip() is None
    print(file, file.stat().st_size)


if __name__ == "__main__":
    main()
