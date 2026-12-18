"""Check paired-history interpretation on the 47 archived development events."""
from collections import Counter
import hashlib
import json
import numpy as np
from audit_overlap_overnight import get,DATA,OUT
from report_v24 import read,folder,identity,table,DAYS


def check_code():
    base=read(folder(8)/"plan.json")
    assert base["id"]==identity(base)=="364a5abc868afca6"
    files=read(folder(8)/"val.json")["items"][0]["data"]
    source="unified_wildfire_a100.ipynb"
    for k in ("worker_v8.py","window_worker.py",source):
        assert hashlib.sha256(files[k].encode()).hexdigest()==base["files"][k]
    code="\n".join("".join(c["source"]) for c in json.loads(files[source])["cells"] if c["cell_type"]=="code")
    for s in ("range(T-1,len(days)-K)","i-T+1 >= terrain_start","flags[i-T+1:i+1,0].all()",
              "flags[i,1] and flags[i:i+K+1,2].all()","labels[i:i+K+1,2].any(axis=(1,2)).all()",
              "flags[i,1:] = np.isfinite(raw).any(axis=(1,2))","footprint |= np.isfinite(ba)",
              "observed = np.isfinite(image).any(axis=0)"):
        assert s in code,s
    assert "view.frame_ids = cache.frame_ids[:, -days:].contiguous()" in files["window_worker.py"]
    assert "logits = model(x[:, -length:].contiguous(), terrain)" in files["worker_v8.py"]
    assert "recent(data(part), days)" in files["worker_v8.py"]
    for v in (6,8,21,25,26):
        p=read(folder(v)/"plan.json")
        assert p["schedule"]==[10,10,8,5,3,2,1] and p["days"]==DAYS
        assert p["id"]==identity(p)
        assert all(p["files"][k]==base["files"][k] for k in (source,"window_worker.py"))
    return Counter(base["schedule"])


def audit(events):
    stats=[]
    for e,indices in sorted(events.items()):
        dates,anchors=get(e,"dates","anchors")
        n=len(dates)
        assert np.all(np.diff(dates)==1) and indices==anchors.tolist()
        assert len(indices)>0 and min(indices)>=9 and max(indices)<=n-6
        assert indices==sorted(set(indices))
        for a in indices:
            for d in DAYS:
                full=dates[a-9:a+1]
                assert len(full)==10 and np.array_equal(full[-d:],dates[a-d+1:a+1])
                assert len(dates[a+1:a+6])==5 and not set(full)&set(dates[a+1:a+6])
        stats.append(dict(e=e,n=n,k=len(indices),first=indices[0]+1,last=indices[-1]+1))
    return stats


def main():
    assert __debug__
    weights=check_code()
    m=read(DATA/"manifest.json")
    sets={key:audit(m[split]) for key,split in (("训练池","train"),("开发集","val"))}
    assert [sum(s["k"] for s in z) for z in sets.values()]==[419,73]
    lines=["# 六种输入长度到底比较了什么","",
        "**比较的是在相同的截止日，把已经可用的十天历史截短后的表现。** "
        "一天输入仍可比较空间图和当前影像，但没有跨观测日的信息。它也无法代表火灾刚发生的首日，因为所有截止日都已具备十天历史。","",
        "已从锁定的 V8 作业复核图像预处理与时间索引源码，并检查 V6、V8、V21、V25、V26 的缓存程序、取帧函数指纹与时长配置。"
        "逐一检查 47 场火的日期与清单，训练池和开发集共 492 个截止日，每个短时长都严格等于十天序列的连续后缀。"
        "各时长共用当日 AF、BA 以及下一日至第五日的新增区域目标。","",
        "## 只根据日期计算的窗口上限","",
        "若一个事件归档有 N 天，要求连续 L 天观测和 5 天后续，则仅从日期看可取 N−L−4 个截止日。"
        "这里已排除未纳入训练或开发集的原始事件，没有为新日期做推理或生成标签。"
        "下表是已有 47 个事件的日历上限。日历上限未包含数据质量、静态数据或标签可用性限制，不能当作实际可增训的样本数。",""]
    rows=[]
    for name,z in sets.items():
        used=sum(s["k"] for s in z)
        for d in DAYS:
            possible=sum(s["n"]-d-4 for s in z)
            early=len(z)*(10-d)
            assert possible-used-early==sum(s["n"]-14-s["k"] for s in z)
            rows.append([name,d,possible,used,early,possible-used-early,f"{100*used/possible:.1f}%"])
    table(lines,["集合","输入天数","日历上限","实际截止日","十天以前新增的日历位置","第十天起未入选","实际/上限"],rows)
    lines+=["## 七场开发事件","",
        "天数从每个归档首日算作 1。没有确认档案首日和点火时刻相同。",""]
    table(lines,["事件","日数","最早截止日","最晚截止日","入选数","十天日历上限","占开发截止日"],
          [[s["e"],s["n"],s["first"],s["last"],s["k"],s["n"]-14,f'{100*s["k"]/73:.1f}%'] for s in sets["开发集"]])
    lines+=["每场分别合并自己的截止日计数后求 IoU，再对火场等权。因此开发集中一个截止日的火场与几十个截止日的火场有相同的权重。","",
        "## 训练、选模与报告时长权重","",
        "输入时长按批混合训练。每七个批次的配额为两批十天、其余长度各一批，整轮打乱。"
        "原训练每轮 105 批，按空间分组训练每轮 63 批。最后一个批次有时少一个样本，批次数不等于样本数。"
        "选模时用六时长等权均值的 75% 加十天的 25%，与报告综合的六时长等权口径不同。",""]
    table(lines,["输入天数","原训练批数","分组训练批数","训练批次占比","选模占比","综合表占比"],
          [[d,15*weights[d],9*weights[d],f"{100*weights[d]/7:.2f}%",f"{12.5+25*(d==10):.2f}%","16.67%"] for d in DAYS])
    lines+=["## 样本可用性与时间方向","",
        "就已归档的预处理程序而言，日间影像需要达到基础观测条件，夜间与日间在十天内每天都须有可用值。"
        "地形必须在初始输入日或更早已取得。公开标签来自日间文件，程序先检查完整图幅上当日 AF 通道和截止日到 D5 的 BA 来源通道是否有有限值，"
        "并要求裁剪区在每个目标日有至少一个观测像素。AF 在裁剪区另按有限且大于零生成，BA 为截至当日 first 波段曾经有限的位置并集。"
        "整幅标签可用不保证中心裁剪区有 AF 正例。压缩缓存只存影像、地形、标签、日期和已筛选的索引，不能从中逐个恢复被排除的具体原因。","",
        "未来标签可用性参与回顾性样本筛选，网络的影像输入截至预测起点。"
        "这一筛选会影响样本代表性。现有证据支持一个检查点处理预定的六种历史长度，"
        "不能推广到任意长度、真实起火首日、存在缺测的窗口或前瞻部署的所有日期。","",
        "[标签支持核验](LABEL_AUDIT.md) · [复核脚本](../../data_tools/nrp/history_coverage.py)",""]
    dest=OUT/"wildfire_night_20261215"/"HISTORY_COVERAGE.md"
    dest.write_bytes("\n".join(lines).encode("utf8"))
    print(dest)


if __name__=="__main__":
    main()
