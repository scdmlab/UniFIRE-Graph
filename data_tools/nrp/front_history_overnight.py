"""Explain specialist checkpoint selection using only stored training histories."""
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from report_v24 import FIRES,DAYS,SEEDS

ROOT=Path(__file__).resolve().parents[2]/"outputs"
RUN=ROOT/"unified_wildfire_v6_review"
OUT=ROOT/"wildfire_night_20261215"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def main():
    plan=read(RUN/"plan.json")
    body={k:v for k,v in plan.items() if k not in ("id","plan_id")}
    assert plan["id"]==sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()[:16]=="54a173fa5fa91499"
    assert plan["days"]==DAYS and plan["seeds"]==SEEDS
    buf=io.StringIO(newline="")
    csvout=csv.writer(buf)
    csvout.writerow(["seed","epoch","days","ffpm_percent","selection_metric_percent",
                     "min_nonempty_predictions_among_four_empty_targets"])
    rows=[]
    bounds=np.zeros((3,21),int)
    for i,s in enumerate(SEEDS):
        rid=f"{s}_front"
        path=RUN/"last40/weights"/(rid+".pt")
        ck=torch.load(path,map_location="cpu",weights_only=True)
        assert ck["run_id"]==rid and ck["protocol"]==plan["id"] and ck["epoch"]==40
        assert [row["epoch"] for row in ck["history"]]==list(range(1,41))
        hist=[row for row in ck["history"] if "metric" in row]
        assert [r["epoch"] for r in hist]==[1,*range(2,41,2)]
        assert max(hist,key=lambda r:r["metric"])["epoch"]==1
        for d in DAYS:
            a=read(RUN/"val"/f"{rid}_{d:02d}.json")
            b=read(RUN/"last40/records/last40/val"/f"{rid}_{d:02d}.json")
            assert a["split"]==b["split"]=="val" and a["epoch"]==1 and b["epoch"]==40
            assert a["id"]==b["id"]==ck["protocol"] and b["checkpoint_sha256"]==sha256(path.read_bytes()).hexdigest()
            assert abs(a["selection_score"]-hist[0]["metric"])<1.e-8
            assert abs(a["task_score"]-hist[0]["scores"][d])<1.e-8
            arr=np.asarray([a["event_counts"][e][2:] for e in FIRES])
            assert not (arr[:,1:,0]+arr[:,1:,1]).any()
            expected=np.zeros((7,5),bool)
            expected[FIRES.index("21890502"),1:]=True
            assert np.array_equal((arr[...,0]+arr[...,2])==0,expected)
        for j,row in enumerate(hist):
            y=row["scores"]
            assert set(y)==set(DAYS)
            assert abs(.75*sum(y.values())/6+.25*y[10]-row["metric"])<1.e-8
            for d,z in y.items():
                # At most floor(35*FFPM) of the four empty targets can have a
                # perfect empty prediction. All other IoU terms are nonnegative.
                lower=max(0,4-math.floor(35*z+1.e-9))
                if j:
                    assert lower>=1
                bounds[i,j]+=lower
                csvout.writerow([s,row["epoch"],d,100*z,100*row["metric"],lower])
        after=max(hist[1:],key=lambda row:row["metric"])
        rows.append([s,*[f"{100*r['metric']:.4f}" for r in [hist[0],hist[1],hist[-1]]],
                     f"{100*after['metric']:.4f}",after["epoch"],bounds[i,1],bounds[i,1:].min()])
    assert not bounds[:,0].any() and buf.getvalue().count("\n")==379
    lines=["# 为什么三个蔓延专项都选了第 1 轮","",
           "复查 V6 Review 三份蔓延专项训练存档中的 40 轮历史。每个种子保存第 1 轮和此后各偶数轮的验证分数。"
           "逐一核对 3 个种子、21 个评估轮、6 个时长的 378 个 FFPM 分数及全部 63 个选模值。"
           "每次选模按六时长平均的 75% 加十天的 25%，因此下面的数值与等权论文主表略有不同。","",
           "| 种子 | 第 1 轮 % | 第 2 轮 % | 第 40 轮 % | 后续最高 % | 后续最高轮 | 第 2 轮误报组下界 | 后续各轮下界的最小值 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines+=["| "+" | ".join(map(str,x))+" |" for x in rows]
    lines+=["","## 空目标会改变选模方向","",
            "七个火场和五个预测日共有 35 项等权 IoU。21890502 的 D2–D5 没有增长。"
            "只要这四项都预测为空，就能得到 4/35，即 11.4286 个百分点，即使其他 31 项都未命中。"
            "第 1 轮三个专项都把所有场次的 D2–D5 预测为空，种子 45 在 D1 也没有命中。"
            "后续所有受评轮次、每种输入时长的五日平均都低于 4/35。"
            "因此仅第 1 轮的四个空对空奖励，就足以超过之后每个被评估的检查点。","",
            "设某个时长下原版 FFPM 的 0 到 1 分数为 s。四个空目标中最多有 floor(35s) 项空对空，"
            "其余每项都至少存在一个误报像素。逐时长累计上述误报组数下界，每轮一共有 24 个这样的组。"
            "由第 2 轮开始的每个受评轮次、每种时长至少有一项空目标发生误报。"
            "这已经排除了这些轮次在所有火场的 D2–D5 全部预测为空的可能性，仍不能推断有增长时真正命中了多少。","",
            "第 2 至 38 轮只有按时长汇总的验证数据，不能用它们追溯非空 IoU 或精确误报次数。"
            "三模型在第 40 轮的真实验证预测另见[同设备复核](SPECIALISTS_LASTVAL.md)。"
            "保留第 1 轮的原始选模结果和第 40 轮诊断，未重新选择检查点。"
            "如果未来采用排除空目标的选模规则，应同时单列误报，并在模型训练前统一规定。","",
            "[逐时长和轮次明细](front_history.csv) · [复现脚本](../../data_tools/nrp/front_history_overnight.py)",""]
    (OUT/"front_history.csv").write_bytes(buf.getvalue().encode("utf8"))
    (OUT/"FRONT_HISTORY.md").write_bytes("\n".join(lines).encode("utf8"))
    print("Verified specialist validation histories",rows)


if __name__=="__main__":
    main()
