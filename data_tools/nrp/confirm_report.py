"""Full-grid reporting only. All metrics in percent, contrasts in percentage points."""
import csv
from functools import lru_cache
import numpy as np
from confirm_audit import TEST,SHORTIDS,GROUPS,audit,save,SEED_A,SINGLE
from confirm_stage import OLD,OUT
from five_common import DAYS,SEEDS,read
from five_report import Bootstrap,summary,variables,interval

KEYS=["legacy_af","legacy_ba","legacy_ffpm","legacy_composite","nonempty_af","nonempty_ba","nonempty_ffpm","nonempty_composite","alarm_rate"]+[
    f"nonempty_d{j}" for j in range(1,6)]+[f"d{j}_alarm_rate" for j in range(1,6)]
FAMILY=["P1","P2","P3","M1","M1b","M2"]
COLS="phase split model seed days".split()
CC="name phase split contrast metric resampling estimate low high valid_draws p holm".split()
def csv_rows(name):
    with (OUT/name).open(encoding="utf8") as f: return list(csv.DictReader(f))

def signed(x):
    return f"{x:+.3f}"

def ci(r):
    return signed(r["estimate"])+" ["+signed(r["low"])+", "+signed(r["high"])+"]"

def holm(records):
    if len(records)!=6: return
    high=0.
    for i,r in enumerate(sorted(records,key=lambda v:v["p"])):
        high=min(1.,max(high,(6-i)*r["p"]))
        r["holm"]=high

def record(name,phase,sp,contrast,key,resampling,value,draws):
    lo,hi,n=interval(draws)
    t=draws[np.isfinite(draws)]
    prob=min(1.,2*min((t<=0).mean(),(t>=0).mean())) if name in FAMILY else ""
    return dict(zip(CC,[name,phase,sp,contrast,key,resampling,value,lo,hi,n,prob,""]))

def collect(p,packets):
    hist,short=audit()
    ids=sum(p["folds"],[])
    cubes={("A","test"):hist,("A","short34"):short}
    for phase in ("A","B","C","E","diag"):
        seeds=SEED_A if phase=="A" else SEEDS
        for sp,events,folds in [("test",TEST,[-2]),("short34",SHORTIDS,[-2]),("oof",ids,range(5)),("val",p["dev"],[-1])]:
            source="short" if sp=="short34" else sp
            group=[q for q in packets.values() if q["row"]["phase"]==phase and q["row"]["fold"] in folds]
            if not group: continue
            if phase=="diag" and sp not in ("test","oof"): continue
            if phase!="diag" and source not in group[0]["output"]: continue
            cube=cubes.setdefault((phase,sp),{})
            models=list(group[0]["output"]) if phase=="diag" else sorted({q["row"]["model"] for q in group})
            for m in models:
                matched=[q for q in group if phase=="diag" or q["row"]["model"]==m]
                if len(matched)!=len(folds)*len(seeds): continue
                days=[5] if sp=="short34" else DAYS
                a=[]
                for seed in seeds:
                    g=[q["output"][m if phase=="diag" else source] for q in matched if q["row"]["seed"]==seed]
                    assert len(g)==len(folds)
                    block=[]
                    for d in days:
                        mapping={e:v for r in g for e,v in r[str(d)].items()}
                        assert sorted(mapping)==sorted(events)
                        block.append([mapping[e] for e in events])
                    a.append(block)
                cube[m]=np.array(a)
            if all("v35."+k in cube for k in SINGLE):
                cube["Separate-V35"]=np.concatenate([cube["v35."+k][...,sl,:] for k,sl in SINGLE.items()],-2)
            for k in SINGLE: cube.pop("v35."+k,None)
            if sp=="short34":
                for name,exclude in [("short32",p["exclude_a"]),("short30",p["exclude_b"])]:
                    ix=[j for j,e in enumerate(events) if e not in exclude]
                    assert len(ix)==int(name[-2:])
                    cubes[phase,name]={k:a[:,:,ix] for k,a in cube.items()}
    for phase in ("A","B"):
        cube=cubes.get((phase,"short34"),{})
        for name,exclude in [("short32",p["exclude_a"]),("short30",p["exclude_b"])]:
            ix=[j for j,e in enumerate(SHORTIDS) if e not in exclude]
            cubes[phase,name]={k:a[:,:,ix] for k,a in cube.items()}
    truth={}
    for (ph,sp),cube in cubes.items():
        for m,a in cube.items():
            actual=a[...,0]+a[...,2]
            assert (actual==truth.setdefault(sp,actual[0,0])).all(),(ph,sp,m)
    return cubes

def tables(cubes):
    overall,hist,seeds=[],[],[]
    for (phase,sp),cube in cubes.items():
        ss=SEED_A if phase=="A" else SEEDS
        days=[5] if sp.startswith("short") else DAYS
        for m,x in cube.items():
            for seed,s in [("all",slice(None))]+[(v,slice(i,i+1)) for i,v in enumerate(ss)]:
                for d,h in [("mean",slice(None))]+[(v,slice(i,i+1)) for i,v in enumerate(days)]:
                    z=summary(x[s,h])
                    row=dict(zip(COLS,[phase,sp,m,seed,d]))
                    row.update({k:z[k] for k in KEYS})
                    (seeds if seed!="all" else overall if d=="mean" else hist).append(row)
    for name,rows in [("overall",overall),("history_scores",hist),("seed_scores",seeds)]:
        save(name+".csv",rows,COLS+KEYS)
    return overall

@lru_cache(None)
def weights(n,blocked):
    rng=np.random.default_rng(20261216)
    groups=GROUPS if blocked else [[i] for i in range(n)]
    incidence=np.array([[int(e in g) for e in TEST] for g in groups]) if blocked else np.eye(n)
    draw=rng.integers(len(groups),size=(10000,len(groups)))
    w=incidence[draw].sum(1)
    return w/w.sum(1,keepdims=True)

def compare(p,cubes):
    rows=[]
    center="v35.center"
    for ph in ("A","B"):
        for sp in ("test","short34","short32","short30"):
            cube=cubes.get((ph,sp),{})
            if center not in cube: continue
            for ref,b in cube.items():
                if ref==center: continue
                delta=(variables(cube[center])[0]-variables(b)[0]).mean(0)
                for metric in ["composite","af","ba","ffpm"]+(["ba_1_2"] if sp=="test" else []):
                    means=delta.mean(0)
                    af,ba,ff=means[:,0],means[:,1],means[:,2:].mean(1)
                    diff=dict(af=af,ba=ba,ffpm=ff,composite=(af+ba+ff)/3,ba_1_2=delta[-2:,:,1].mean(0))[metric]
                    for block in ([False,True] if sp=="test" else [False]):
                        name="exploratory"
                        if ph=="B" and ref=="v6.space" and not block:
                            name={("test","composite"):"P1",("test","ba_1_2"):"P2",("short34","composite"):"P3"}.get((sp,metric),name)
                        rows.append(record(name,ph,sp,center+" - "+ref,metric,"7 groups" if block else "fires",diff.mean(),weights(len(diff),block)@diff))
    cube=cubes.get(("C","oof"),{})
    if cube:
        boot=Bootstrap(sum(p["folds"],[]),p["components"],draws=5000,random_seed=20261216)
        @lru_cache(None)
        def scores(m,key):
            a=cube[m]
            if key=="nonempty_ba_1_2":
                a=np.tile(a[:,-2:],(1,3,1,1,1))
                key="nonempty_ba"
            return summary(a)[key],boot.scores(a)[key]
        def contrast(label,terms,key="nonempty_composite"):
            if not all(m in cube for m in terms): return
            vals=[scores(m,key) for m in terms]
            value,draws=[sum((-1 if i in (1,2) else 1)*v[j] for i,v in enumerate(vals)) for j in range(2)]
            text=" - ".join(terms[:2])
            if len(terms)>2: text+=" - ("+" - ".join(terms[2:])+")"
            rows.append(record(label,"C","oof",text,key,"component/fire/seed",value,draws))
        point,uniform="v35.point","v35.uniform"
        contrast("M1",[center,point])
        contrast("M1b",[center,point],"nonempty_ba_1_2")
        contrast("M2",[center,uniform])
        for name,terms in [
            ("state_interaction",[center,point,"v8.message","v8.point"]),
            ("center_uniform",[uniform,point]),("both_uniform",["v33.uniform","v8.point"]),
            ("terrain",["v35.terrain",uniform]),("thermal",["v35.thermal",uniform]),
            ("terrain_given_thermal",[center,"v35.thermal"]),("thermal_given_terrain",[center,"v35.terrain"]),
            ("self_message",["v35.self_message","v35.self_point"]),("space_point",[point,"v35.self_point"]),
            ("space_message",[center,"v35.self_message"]),
            ("evidence_interaction",[center,point,"v35.self_message","v35.self_point"]),
            ("arrival",[center,"v35.noarrival"]),("unified",["v35.noarrival","Separate-V35"]),
            ("stop_ba",["v35.stop_ba",center]),("vs_v6",[center,"v6.space"]),
            ("both_message",["v8.message","v8.point"]),("state",[center,"v8.message"])]:
            for key in ["nonempty_composite","nonempty_af","nonempty_ba","nonempty_ffpm"]:
                contrast(name,terms,key)
    fam={r["name"]:r for r in rows if r["name"] in FAMILY}
    holm(list(fam.values()))
    save("comparisons.csv",rows,CC)
    return fam,rows

def consistency(p,packets):
    keys=["fold","seed","old_gpu","new_gpu","days","same_counts","max_count_difference"]+KEYS[:9]
    rows=[]
    for f in range(5):
        for s in SEEDS:
            rid=f"C_{f}_{s}_v35.center"
            if rid not in packets: continue
            q=packets[rid]
            old=read(OLD/"packets"/f"f{f}_{s}_v27.center.json")
            assert old["id"]==p["previous"]
            for d in ["mean",*DAYS]:
                def cube(g):
                    return np.asarray([[[g[str(t)][e] for e in p["folds"][f]] for t in (DAYS if d=="mean" else [d])]])
                a,b=cube(q["output"]["oof"]),cube(old["output"]["v27.center"])
                assert np.array_equal(a[...,0]+a[...,2],b[...,0]+b[...,2])
                sa,sb=summary(a),summary(b)
                rows.append(dict(zip(keys,[f,s,old["gpu"],q["gpu"],d,np.array_equal(a,b),np.abs(a-b).max(),
                                          *[sa[k]-sb[k] for k in KEYS[:9]]])))
    save("consistency.csv",rows,keys)
    save("consistency_3090.csv",[r for r in rows if "3090" in r["old_gpu"]],keys)
    beta=[]
    for model in ("v35.learned0","v35.learned_prior"):
        data=[q for q in packets.values() if q["row"]["model"]==model]
        for q in data: beta.append([model,q["row"]["fold"],q["row"]["seed"],*q["beta"]])
        if len(data)==25:
            a=np.asarray([q["beta"] for q in data])
            beta.extend([[model,"all","mean",*a.mean(0)],[model,"all","sd",*a.std(0,ddof=1)]])
    cols="model fold seed last peak mean rise abs_rise abs_slope land".split()
    save("beta.csv",[dict(zip(cols,b)) for b in beta],cols)

def render(p,status,overall,fam,rows,packets):
    stages=status["stages"]
    profile=csv_rows("profile.csv")
    assert len(profile)==24
    ratio=[float(profile[i+3]["median_ms"])/float(profile[i+1]["median_ms"]) for i in range(0,24,4)]
    L=["# V27 Center 对 V6 Space 的验证性检验","",
       f'计划 `{p["id"]}` · [预注册](PREREG.md) · [核查](cpu_checks.json) · [进度](status.json) · [缺项](incomplete.csv)',"",
       "## 1. 决策规则 A–E",""]
    decisions=[]
    if all(k in fam for k in FAMILY[:3]):
        a,b,c=[fam[k]["estimate"] for k in FAMILY[:3]]
        replace=a>=0 and b>0 and c>=-.5
        decisions.append("A　"+("替换为 v35.center。" if replace else "保留 v6.space，v35.center 仅作探索性发现。")+" ".join(k+" "+ci(fam[k]) for k in FAMILY[:3]))
    else: decisions.append("A　2B 配对未齐，暂不能判断是否替换。")
    if "M1" in fam:
        r=fam["M1"]
        msg="不得将增益归因于图块消息。" if r["estimate"]<=0 else ("等待 Holm 校正。" if r["holm"]=="" else
             "图块消息提升了非空综合分。" if r["holm"]<.05 else "方向一致，区间跨零。" if r["low"]<=0 else "方向一致，Holm 校正未达显著。")
        decisions.append("B　M1 "+ci(r)+"。"+msg)
    else: decisions.append("B　M1 待完成，暂不归因。")
    if "M2" in fam:
        r=fam["M2"]
        decisions.append("C　M2 "+ci(r)+"。"+("标题和摘要去掉 terrain-aware 和 directed，使用“图块级空间上下文聚合”。" if r["estimate"]<=0 else "未触发删词规则。"))
    else: decisions.append("C　M2 待完成，暂不作边权主张。")
    effects={r["name"]:r for r in rows if r["metric"]=="nonempty_composite"}
    decisions.append("D　v35.noarrival − Separate-V35 非空综合分 95% 区间"+
        (f' [{effects["unified"]["low"]:+.3f}, {effects["unified"]["high"]:+.3f}] 点。' if "unified" in effects else "待完成。")+
        f'四系统同会话实测，六种输入长度下 Separate-V35 的中位耗时为 v35.center 的 {min(ratio):.2f}–{max(ratio):.2f} 倍。')
    decisions.append("E　v35.center − v35.noarrival 非空综合分 "+(ci(effects["arrival"])+" 点。" if "arrival" in effects else "待完成。"))
    L.extend(["- "+v for v in decisions])
    L+=["","## 2. 预注册家族","","差值为百分点，括号内为配对百分位 95% 区间。P 按火场重抽 10,000 次，M 依次重抽地理分量、分量内火场及配对种子 5,000 次，随机种子均为 20261216。六项齐备后作 Holm 校正，显著性水平按 0.05。","",
        "|项|点估计及区间|双侧 p|Holm p|","|---|---:|---:|---:|"]
    for k in FAMILY:
        if k not in fam: L.append(f"|{k}|待齐|—|—|")
        else:
            r=fam[k]
            L.append(f'|{k}|{ci(r)}|{r["p"]:.5f}|'+(f'{r["holm"]:.5f}' if r["holm"]!="" else "待齐")+"|")
    prior=next(r for r in csv_rows_old() if r["split"]=="oof" and r["left"]=="v6.space" and r["right"]=="v6.self" and r["metric"]=="nonempty_ba")
    L+=["",f'旧计划原主比较 v6.space − v6.self 折外非空 BA 为 {float(prior["estimate"]):+.3f} [{float(prior["lo"]):+.3f}, {float(prior["hi"]):+.3f}] 点。它不进入新家族。',"",
        "## 3. 2A、2B","","[汇总](overall.csv) · [逐时长](history_scores.csv) · [逐种子及种子×时长](seed_scores.csv) · [火场及重叠组区间](comparisons.csv) · [基线核验](baseline_audit.csv)","",
        "分数为百分数。先在同一火场汇总全部时点，空并集计 100。非空指标逐通道排除真值为空的火场。空误报率为真值为空的火场与预报日组合中出现正预测的比例。只显示完整种子组。12 场与五天输入补充集分列，short32 排除与训练或验证相交的两场，short30 再排除两场 AZ。","",
        "已核验的存量对照沿用各自归档权重，按验证六时长均分 75% 和 10 天分数 25% 选点。专项仅按对应任务选点，三者合并有效通道。旧 34 场的 v6 推理使用 RTX 5070 Ti，单独标明硬件差异。未发现冻结记录的其他基线不补算。"]
    def table(phases):
        for ph in phases:
            for sp in ("test","short34","short32","short30","oof","val"):
                group=[r for r in overall if r["phase"]==ph and r["split"]==sp]
                if not group: continue
                L.extend(["",f"### {ph} · {sp}","","|内部编号|AF|BA|FFPM|综合|非空 AF|非空 BA|非空 FFPM|非空综合|空误报率|","|---|"+"---:|"*9])
                for r in group:
                    L.append("|"+r["model"]+"|"+"|".join(f"{r[k]:.3f}" if np.isfinite(r[k]) else "—" for k in KEYS[:9])+"|")
    table(["A","B"])
    L+=["","## 4. 2C","","40 场空间折外与 7 场诊断集分开。固定第 40 轮，阈值 0.5。采用非空综合分，六时长等权。空误报率无分母时记为缺失。","",
       "[逐折逐种子一致性](consistency.csv) · [旧 RTX 3090 子集](consistency_3090.csv) · [交互、边权、evidence、arrival、专项和 stop_ba 分解](comparisons.csv)"]
    table(["C"])
    for r in rows:
        if r["phase"]=="C" and r["metric"]=="nonempty_composite" and r["name"] not in FAMILY+["unified"]:
            L.extend(["",r["contrast"]+" 为 "+ci(r)+" 点。"])
    L+=["","## 5. 硬件、偏离之处与未完成项","",
        f'截至 {status.get("utc","本地记录")}，2A {stages["A"]}/24，2B {stages["B"]}/10，2C {stages["C"]}/480，E1–E2 {stages["E"]}/75，E3–E4 {stages["diag"]}/30。作业状态 {status.get("pods",{})}。仅申请 A100。详见 [逐次记录](fits.csv) 和 [案例检查点](checkpoints.csv)。',
        "",DEVIATION,"",
        f'E2 评估重算 {status.get("e2_rescored",0)}/25。启动后、E2 训练前发现掩膜批处理函数绑定了原十天缓存，短输入评估可能仍读取十天。原 E2 评估不进入表格。使用同一批第 40 轮权重，在建立各时长的输入后绑定掩膜，验证输入长度并核对十天计数。仅 E2 单独重算推理，不改训练和预注册检验。见 [补充推理记录](e2_rescore.json)。',
        "","### 2D 部署实测","",
        "本机 RTX 5070 Ti，BF16，批量 1，256×256 合成输入。复用原计时循环，扩展为四系统交替，预热 12 次，10 组各 10 次。峰值为 PyTorch 分配增量加单系统参数、缓冲和输入，不含其他常驻模型、CUDA 上下文及预留缓存。详见 [逐组计时](profile.csv)。","",
        "|天数|内部编号|参数|中位毫秒|峰值 MiB|","|---:|---|---:|---:|---:|"]
    L.extend(f'|{r["days"]}|{r["model"]}|{r["params"]}|{float(r["median_ms"]):.3f}|{float(r["peak_MiB"]):.2f}|' for r in profile)
    L+=["","## 6. 探索性，不用于选模","","[逐折系数、均值和样本标准差](beta.csv) · [逐日非空 FFPM 和空误报率](history_scores.csv)","",
        "E2 仅读取最后输入日影像的有限观测标记，在 4×4 发送图块上求有效比例。E3 使用方形膨胀，T3 使用最后输入日固定热信号。T0–T3 仅解释 FFPM 列，AF 和 BA 沿用源预测。E4 仅在推理时关闭发送。"]
    table(["E","diag"])
    L+=["","## 7. 投稿措辞","","- 可写进摘要的实测陈述可限于上述硬件、批量和时长下的部署耗时。"+
        (" 精度和机制按第 1 节 A、B、C 执行。" if len(fam)==6 else " 精度与机制待完整检验。"),
        "- 需要弱化的陈述包括事后筛选得到的短输入优势。需披露 117 系统筛选和原 12 场在 v6 开发中已被查看。",
        "- 不能声称两批火场独立合并、统一建模精度等效、存在跨日图边或探索性配置可用于本次选模。"]
    tmp=OUT/"REPORT.md.tmp"
    tmp.write_text("\n".join(L)+"\n",encoding="utf8")
    tmp.replace(OUT/"REPORT.md")

def csv_rows_old():
    with (OLD/"comparisons.csv").open(encoding="utf8") as f: return list(csv.DictReader(f))

def generate(p,packets,status):
    cubes=collect(p,packets)
    overall=tables(cubes)
    fam,rows=compare(p,cubes)
    consistency(p,packets)
    render(p,status,overall,fam,rows,packets)

DEVIATION="""### 偏离之处

首次 CPU 核查的参照对监督项和 arrival 分别调用 sigmoid，反传累加顺序与 loss_v2.objective 不同，导致 float32 舍入差异。按用户提供的 CPU 复现，在检查的第 1、3、40 轮中，仅第 3、40 轮出现差异，最大绝对差 2.9e-11，最大相对差 1.7e-7。arrival 生效后 center 与 noarrival 的梯度差为 5e-6 至 2e-5。训练前仅修正 check_v35.py 的参照，使两项共用同一个 sigmoid 节点，并显式核对 noarrival 梯度。完整重跑通过，center 梯度和修正参照逐位相等，noarrival 梯度和纯监督逐位相等。全程使用 torch.equal，无容差。此次修正未改模型、损失、预注册或任何选模规则。

[CPU 核查](cpu_checks.json)使用 PyTorch 2.9.0+cu128，种子 1001。非专项均为 327,971 参数。v35.af、v35.ba 各 306,261，v35.front 为 327,971，Separate-V35 共 940,493。"""
