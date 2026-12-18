"""Inventory completed overnight fits, checkpoint identities and time counters."""
from collections import Counter
import re
import numpy as np
from report_v24 import read,folder,identity,DAYS,SEEDS,table

ROOT=folder(8).parent/"wildfire_night_20261215"
EXPECTED={15:9,16:15,17:18,18:18,19:18,20:21,21:30,22:60,23:12,24:9,25:30,26:60,
          27:9,28:15,29:45,30:15,31:30,32:9,33:9,34:30}


def verify(v):
    origin=folder(v)
    d=folder("18_a100") if v==18 else origin
    p=read(d/"plan.json")
    assert read(origin/"submitted.json")["id"]==p["id"]==identity(p)
    assert p["version"]==v and p["days"]==DAYS and p["seeds"]==SEEDS
    assert len(p["rows"])==EXPECTED[v]
    assert (origin/"analysis_zh.md").read_text(encoding="utf8").strip()
    decision=read(d/"decision.json")
    assert decision["id"]==p["id"]
    folds="folds" in p
    assert folds==(v in (21,22,25,26,29,31,34))
    rows={row["run_id"]:row for row in p["rows"]}
    assert len(rows)==len(p["rows"])
    assert Counter(r["seed"] for r in rows.values())==dict.fromkeys(SEEDS,len(rows)//3)
    if v==18:
        device=read(d/"device_audit.json")
        repeat=set(device["rerun_ids"])
        assert len(repeat)==4 and device["protocol"]==p["id"]
    stamps={}
    seen=set()
    for sp in ("val","oof") if folds else ("val",):
        for f in (d/sp).glob("*.json"):
            r=read(f)
            rid,day=r["run_id"],r["days"]
            assert r["id"]==p["id"] and r["split"]==sp and day in DAYS and "A100" in r["gpu"]
            assert f.name==f"{rid}_{day:02d}.json" and all(r[k]==z for k,z in rows[rid].items())
            assert (rid,day,sp) not in seen
            seen.add((rid,day,sp))
            assert 1<=r["epoch"]<=p["epochs"] and re.fullmatch("[0-9a-f]{64}",r["checkpoint_sha256"])
            stamp=(r["checkpoint_sha256"],r["epoch"],r["lane"],r["gpu"],r["elapsed"])
            assert stamps.setdefault(rid,stamp)==stamp
            if v==18:
                old=read(origin/sp/f.name)
                assert old["run_id"]==rid and old["days"]==day
                if rid in repeat:
                    assert "3090" in old["gpu"]
                else:
                    assert old==r
    assert len(stamps)==len(rows) and len(seen)==decision["records"]==len(rows)*(12 if folds else 6)
    hashes={r[0] for r in stamps.values()}
    assert len(hashes)==len(stamps)
    durations=np.array([r[-1] for r in stamps.values()])
    assert np.isfinite(durations).all() and (durations>0).all()
    val=len(rows)*6
    return [f"[V{v}](../{origin.name}/analysis_zh.md)",p["epochs"],len(rows),val,len(seen)-val,
            f"{np.median(durations):.1f}",f"{durations.sum()/60:.2f}",f"[{p['id']}](../{d.name}/plan.json)"],hashes,durations.sum()


def main():
    assert __debug__
    entries=[]
    digests=set()
    total=0.
    for v in EXPECTED:
        if not (folder(v)/"analysis_zh.md").is_file():
            continue
        row,h,t=verify(v)
        assert not digests&h
        entries.append(row)
        digests|=h
        total+=t
    assert entries
    fits,dev,held=[sum(r[i] for r in entries) for i in (2,3,4)]
    assert fits==len(digests)
    lines=["# 夜间实验的训练与存档核对","",
           f"已完成 {len(entries)} 轮，正式统计 {fits} 次拟合，{dev:,} 份选模记录与 {held:,} 份折外记录，"
           f"共 {dev+held:,} 份。每次拟合的六种输入时长共用同一检查点。每个分折单独训练，"
           "每份记录包含同一输入时长下多个火场和全部七个输出。不能按时长或输出通道重复累计训练次数。","",
           f"训练计时器相加约 {total/3600:.2f} 小时。多个作业并行，且计时器不含全部排队、数据缓存和导出耗时。"
           "此值不能换算成实际墙钟时间、占卡时长或计费时间。每组按训练日志中的 elapsed 去重一次。",""]
    table(lines,["版本与分析","每次轮数","拟合","选模记录","折外记录","中位秒/拟合","累计分钟","计划"],entries)
    lines+=["## 口径","",
            "- 只统计本夜新训练且已分析完成的项目。历史参照、V11 的输出校准、CPU 干预和复用的 V6、V8 对照不计作新训练。",
            "- V18 原混合设备结果中有 4 次 RTX 3090 拟合的冻结通道与 A100 不同。正式统计采用 14 份原 A100 结果加 4 份同协议 A100 重训。"
            "4 次被替代的拟合与 24 份原验证记录另行保留，不计入上表。详见 [设备核查](../unified_wildfire_v18_a100/device_audit.json)。",
            "- 所列每次训练均核对了计划与提交标识、分组、种子、时长、检查点、设备与计时器。检查点文件摘要互异，"
            "部分模型在同一开发集给出完全相同的统计计数。见 [原七场总表](DEVELOPMENT_MATRIX.md)。不同权重文件和重复训练均不代表独立数据。",
            "- 选模记录指用于选定模型的验证分组最终记录。分折中的选模与折外记录严格分开，不能将两者合在一起做排名。","",
            "[存档核对程序](../../data_tools/nrp/night_archive.py)",""]
    dest=ROOT/"NIGHT_ARCHIVE.md"
    tmp=dest.with_suffix(".tmp")
    tmp.write_bytes("\n".join(lines).encode("utf8"))
    tmp.replace(dest)
    print("Completed studies",len(entries),"fits",fits,"dev",dev,"held",held,"sum of elapsed",round(total))


if __name__=="__main__":
    main()
