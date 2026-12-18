"""Freeze the E2 inference-only command before E2 and protect the eight-GPU ceiling."""
import copy
import json
from confirm_stage import OUT,HERE,SELECT,PVC,LABEL,create,get,guard,sha
from five_common import write,read,digest,identity

def freeze():
    guard()
    study=read(OUT/"plan.json")
    assert study["id"]==identity(study)=="e9bbe2498c52ebbe"
    code=(HERE/"confirm_e2_eval.py").read_text(encoding="utf8")
    compile(code,"confirm_e2_eval.py","exec")
    job=copy.deepcopy(read(OUT/"bundle.json")["items"][1])
    tags=dict(LABEL,study=study["id"],pool="a100",role="e2-rescore")
    job["metadata"].update(name=PVC+"-e2-"+digest(code)[:10],labels=tags)
    template=job["spec"]["template"]
    template["metadata"]["labels"]=tags
    template["spec"]["containers"][0]["command"]=["python","-u","-B","-c",code]
    write(OUT/"e2_rescore.json",dict(job=job,sha256=digest(code),purpose="Only E2 inference, correct binding of history suffix"),True)

def launch():
    guard()
    doc=read(OUT/"e2_rescore.json")
    job=doc["job"]
    container=job["spec"]["template"]["spec"]["containers"][0]
    assert digest(container["command"][-1])==doc["sha256"]==digest((HERE/"confirm_e2_eval.py").read_text(encoding="utf8"))
    assert all(r["nvidia.com/a100"]=="1" for r in container["resources"].values())
    if (OUT/"e2_submitted.json").exists() or get("jobs","-l",SELECT+",role=e2-rescore")["items"]:
        return
    pods=get("pods","-l","scdmlab/member=tang","--field-selector=status.phase!=Succeeded,status.phase!=Failed")["items"]
    busy=sum(int(v) for pod in pods for c in pod["spec"]["containers"] for k,v in c["resources"].get("limits",{}).items() if k.startswith("nvidia.com/"))
    quota=get("resourcequota","a100-limit")["status"]
    k="requests.nvidia.com/a100"
    if busy>=8 or int(quota["used"].get(k,0))>=int(quota["hard"][k]): return
    create(job,True)
    create(job)
    write(OUT/"e2_submitted.json",dict(job=job["metadata"]["name"],sha256=doc["sha256"]),True)

if __name__=="__main__":
    freeze()
