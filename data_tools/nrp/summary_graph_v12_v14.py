"""Cross-round audit of validation evidence. Never use the audit to reselect a candidate."""
import report_v12 as v12
import report_v13 as v13
import report_v14 as v14
from report_v12 import DAYS, table, pct, gain


def main():
    models = {}
    nets = {}
    cases = 0
    selected = []
    accepted = []
    for v, study in [(12,v12),(13,v13),(14,v14)]:
        folder=study.OUT
        plan, _, rows, choice, *_ = study.validation(folder)
        arms=plan["arms"]
        cases += len(plan["rows"])
        assert len(list((folder/"val").glob("*.json")))==len(plan["rows"])*len(DAYS)
        if choice:
            selected.append(study.label(choice))
            if (folder/"selection.json").exists() and (folder/"test").exists():
                study.main("test")
                accepted.append(study.label(choice))
        for k in (["message","local"] if v==12 else [])+arms:
            name=study.label(k)
            models[name]={d:rows[k,d] for d in (*DAYS,"mean")}
            if k not in ("message","local","node","uniform"):
                nets[name]=[study.label(x) for x in ("node","uniform")]
    assert cases==33
    out=["# V8 Message 后续图结构实验汇总", "",
         "以下均为同一批 7 场验证火灾的 IoU（%），不与 12 场测试火灾的成绩混排。"
         "本轮完成 33 次训练，共 198 份分时长验证记录。每个模型保留种子 42、43、45，"
         "每个种子用同一检查点评估 1、2、3、5、8、10 天。各场火、种子与时长等权。"
         "综合分为活动火、累计烧毁区和五日新增烧毁区平均 IoU 三者的等权平均。", "",
         ("通过各轮预定验证条件的模型为 "+"、".join(selected)+"。" if selected else
          "三轮均未通过各自预定的验证条件。未开启新模型的测试评估，保留 V8 Message 作为原有参考。"),
         ("测试已完成的模型为 "+"、".join(accepted)+"。对应报告单列测试结果。" if accepted else ""),
         "## 三轮实验的可比范围", "",
         "- [V12](unified_wildfire_v12/report_zh.md) 在 V8 结构上新增历史烧痕和近期火情两类消息，从头训练 40 轮。"
         "Affinity 由接收端选择来源，Transport 由发送端分配信号，Dual 让两类消息采用不同的归一化方向。",
         "- [V13](unified_wildfire_v13/report_zh.md) 固定同种子的 V8 权重，训练 12 轮像素级修正，作用于七个输出。"
         "Adaptive 在 3×3 和 11×11 内分别利用热异常和活动火预测调整邻居权重。",
         "- [V14](unified_wildfire_v14/report_zh.md) 只对烧毁区应用图修正，训练 12 轮。"
         "一天输入时修正量为零。逐场核对确认所有时长的 AF、D1–D5 和一天输入的 BA 计数均与 V8 相同。",
         "- 每一轮的 Node 和 Uniform 保留原有 V8 图及该轮所有新增投影。Node 仅使用自身，"
         "Uniform 使用等权邻域。只有同轮对照能直接检验新增边权的作用。V11 经过微调和远期校准。", "",
         "## 验证集结果", ""]
    table(out,["模型","综合","AF","BA","五日 FFPM","非空 FFPM","D1",*[f"{d} 天综合" for d in DAYS]],
          [[k,*[pct(a["mean"][m]) for m in ("iou","af","ba","front","positive_front","d1")],
            *[pct(a[d]["iou"]) for d in DAYS]] for k,a in models.items()])
    out.extend(["## 对照差值", "", "差值按未舍入数据计算，单位为百分点。末两列均与 V8 Message 比较。", ""])
    def diff(k,ref,d="mean",metric="iou"):
        return models[k][d][metric]-models[ref][d][metric]
    ref="V8 Message"
    table(out,["模型","对 V8","对 V11","对同轮 Node","对同轮 Uniform","10 天差","胜出时长"],
          [[k,*[gain(diff(k,u)) for u in (ref,"V11 Local",*controls)],gain(diff(k,ref,10)),
            f"{sum(diff(k,ref,d)>0 for d in DAYS)}/6"] for k,controls in nets.items()])
    out.extend(["## 为什么单独跟进 V12 Transport", "",
                "下表是事后诊断。8 天和 10 天时三个种子的综合差值均为正，长历史的收益主要来自 BA。"
                "短历史时两个种子出现回落。V14 用这一观察设计烧毁区分支，因此同一验证集上的复查属于探索性证据。", ""])
    k="V12 Transport"
    table(out,["输入历史","对 V8 综合差","种子 42","种子 43","种子 45","AF 差","BA 差","FFPM 差"],
          [[f"{d} 天",*[gain(diff(k,ref,d,m)) for m in ("iou","iou_42","iou_43","iou_45","af","ba","front")]]
           for d in DAYS])
    out.extend(["种子此前经过筛选。各轮只用验证集选模，开发阶段曾查看历史测试结果。"
                "避免将单一时长、单个种子或跨轮比较写成图模块的独立增益。", ""])
    dest=v12.OUT.parent/"graph_v12_v14_validation_zh.md"
    dest.write_text("\n".join(out),encoding="utf8")
    print(dest)


if __name__=="__main__":
    main()
