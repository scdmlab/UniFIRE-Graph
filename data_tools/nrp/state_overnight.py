"""V27: change two message inputs in V8, preserving the original train function.

The check action is entirely in memory. The prepare action seals only local files.
Use overnight.py for guarded submission and validation-only collection.
"""
import argparse
from copy import deepcopy
import json
from arrival_overnight import source
from overnight import HERE,NS,output,read,sha,load_plan,immutable


def replace_once(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)


def restrict_worker(raw,v,arms):
    code=replace_once(raw,'from universal_v8 import Universal',
                      f'from universal_v{v} import Universal')
    code=replace_once(code,'root = ROOT / "study-v8"',f'root = ROOT / "study-v{v}"')
    code=replace_once(code,'assert phase in ("val","test")',
                      f'''assert phase == "val" and "A100" in torch.cuda.get_device_name()
    assert plan["version"]=={v} and plan["arms"]=={arms!r}
    assert all(r["physics"]=="arrival" and r["kind"] in plan["arms"] for r in plan["rows"])''')
    # Remove the evaluation-only paths inherited from the archived worker.
    start=code.index("    selected = {}")
    end=code.index('    for sub in ("runs", "locks", phase):')
    code=code[:start]+'    manifest = {k:manifest[k] for k in ("train","val")}\n'+code[end:]
    code=replace_once(code,'assert part in (("train","val") if phase == "val" else ("test",))',
                      'assert part in ("train","val")')
    code=replace_once(code,', test=(12,121)','')
    code=replace_once(code,'        if phase == "test" and rid not in selected:\n            continue\n','')
    start=code.index('            elapsed = 0.\n')
    end=code.index('            state = load(folder / "best.pt"',start)
    code=code[:start]+('            elapsed = train(c, plan, row, data("train"), '
                       'lambda m,d:evaluate("val",m,d), folder)\n')+code[end:]
    start=code.index('            model = None\n')
    end=code.index('            for split in (phase,):',start)
    code=code[:start]+code[end:]
    code=replace_once(code,' if split == "val" else evaluate(split, model, days)','')
    code=replace_once(code,'del state, model','del state')
    assert '"test"' not in code and 'study-v8' not in code
    def loop(s):
        return s[s.index("def train("):s.index("def worker(")]
    assert loop(code)==loop(raw)
    return code


def bundle_for(p,data):
    """Reuse a verified A100 manifest, no code or checkpoints from other runs."""
    old=load_plan(24)
    assert old["id"]=="71b90a978d49302e"
    bundle=read(output(24)/"val.json")
    cm,template,*_=bundle["items"]
    assert cm["immutable"] and json.loads(cm["data"]["plan.json"])==old
    v=p["version"]
    name=f"tang-wfv{v}-{p['id'][:10]}-val"
    common={"scdmlab/member":"tang","night":"wf-20261215","study":p["id"],
            "phase":"val","app.kubernetes.io/part-of":f"tang-wildfire-v{v}"}
    cm["metadata"]=dict(namespace=NS,name=name,labels=common)
    cm["data"]={**data,"plan.json":json.dumps(p)}
    bundle["items"]=[cm]
    for lane in range(p["lanes"]):
        j=deepcopy(template)
        labels=dict(common,lane=str(lane),pool="a100")
        j["metadata"]=dict(namespace=NS,name=f"{name}-{lane}",labels=labels)
        assert j["spec"]["activeDeadlineSeconds"]==2700
        t=j["spec"]["template"]
        t["metadata"]=dict(labels=labels)
        pod=t["spec"]
        assert not pod["automountServiceAccountToken"]
        project,code=pod["volumes"]
        assert project["persistentVolumeClaim"]["claimName"]=="tang-unified-wildfire-v1"
        code["configMap"]["name"]=name
        c,=pod["containers"]
        assert c["command"]==["python","-u","-B","/study/worker_v24.py"]
        c["command"][-1]=f"/study/worker_v{v}.py"
        env={e["name"]:e for e in c["env"]}
        assert env["PHASE"]["value"]=="val"
        env["LANE"]["value"]=str(lane)
        for kind in ("limits","requests"):
            assert {k:n for k,n in c["resources"][kind].items()
                    if k.startswith("nvidia.com/")}=={"nvidia.com/a100":"1"}
        bundle["items"].append(j)
    assert "tang-wfv24" not in json.dumps(bundle["items"][1:])
    return bundle


def build(lanes):
    assert __debug__ and 1<=lanes<=8
    base,data=source(8,"val.json")
    assert base["id"]=="364a5abc868afca6"
    arms=["center","active","burned"]
    p={k:base[k] for k in ("original","days","seeds","schedule","epochs","lr","validate_every")}
    rows=[]
    for seed in p["seeds"]:
        ref,=[r for r in base["rows"] if r["kind"]=="message" and r["seed"]==seed]
        assert ref==dict(seed=seed,run_id=f"{seed}_message",base="bce_dice",
                         aug="d4",physics="arrival",kind="message")
        for k in arms:
            rows.append(dict(ref,kind=k,run_id=f"{seed}_{k}"))
    assert len(rows)==9
    data["worker_v27.py"]=restrict_worker(data.pop("worker_v8.py"),27,arms)
    data["universal_v27.py"]=(HERE/"universal_v27.py").read_bytes().decode("utf8")
    for k,code in data.items():
        if k.endswith(".py"):
            compile(code,k,"exec")
    p.update(version=27,reference=base["id"],arms=arms,lanes=lanes,rows=rows,
             files={k:sha(code) for k,code in data.items()},
             train="Nine from-scratch V8 Message fits with the original 40 epochs, shared six-history selection score, three seeds, arrival and original development split. Reuse the original both condition and do not train it again.",
             hypothesis="Do neighboring AF and BA states improve prediction of new growth, beyond providing center predictions to the same 3x3 state convolution?",
             target="Primary: V8 Message (both) minus center on validation FFPM. Secondary: positive-only growth IoU, zero-target errors, AF and BA marginals, interaction, composite, per-fire, per-seed, per-duration and pooled sensitivity. Includes checkpoint selection effects, not a test of all graph edges.")
    p["id"]=p["plan_id"]=sha(json.dumps(p,sort_keys=True))[:16]
    return p,bundle_for(p,data)


def prepare(lanes,write):
    p,bundle=build(lanes)
    from check_v27 import check
    from report_v27 import validate_plans
    validate_plans({8:read(output(8)/"plan.json"),11:read(output(11)/"plan.json"),27:p})
    check()
    if write:
        assert read(output(26)/"decision.json")["id"]==load_plan(26)["id"]
        assert (output(26)/"analysis_zh.md").read_text(encoding="utf8").strip()
        assert not (output(27)/"submitted.json").exists()
        immutable(output(27)/"plan.json",p)
        immutable(output(27)/"val.json",bundle)
    print("V27",p["id"],len(p["rows"]),"fits,",p["lanes"],"lanes.",
          "Sealed locally." if write else "In-memory only.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["check","prepare"])
    cli.add_argument("--lanes",type=int,default=3)
    args=cli.parse_args()
    prepare(args.lanes,args.action=="prepare")
