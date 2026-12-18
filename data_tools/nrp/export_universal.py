"""Copy only the three validation-chosen checkpoints from the wildfire PVC."""
import hashlib
import json
import re
import subprocess
import time
from launch_v6 import V5, OUT, read, save

K = ["kubectl", "--context", "nautilus", "-n", "scdmlab"]
TARGET = OUT/"selected"


def validated_choice():
    import report_v6 as rep
    roots = {"V5": V5, "V6": OUT}
    plans, manifest = rep.protocols(rep.v5.V4)
    original = plans[rep.V2]["original"]
    expected = {"V5": rep.v5.design(V5, original),
                "V6": rep.design_v6(OUT, original, read(V5/"plan.json"))}
    panel = rep.analyze("val", roots, plans, manifest["val"], expected,
                        {"V5":{}, "V6":{}}, {})
    pick = rep.rank_validation(panel)[0]
    study, kind = pick["study"], pick["kind"]
    root = roots[study]
    p = read(root/"plan.json")
    assert re.fullmatch("[0-9a-f]{16}",p["id"]) and kind in rep.GRAPHS[study]
    m = dict(study=study, kind=kind, id=p["id"], seeds=p["seeds"], days=p["days"], files={})
    for seed in p["seeds"]:
        rid = f"{seed}_{kind}"
        v = read(root / "val" / (rid + "_10.json"))
        assert v["id"] == p["id"] and v["run_id"] == rid and seed in (42,43,45)
        m["files"][str(seed)] = dict(run_id=rid, epoch=v["epoch"], sha256=v["checkpoint_sha256"],
            path=f"/workspace/study-{study.lower()}/{p['id']}/runs/{rid}/best.pt")
    return m


def main():
    export_selected(validated_choice(), TARGET)


def export_selected(m, target):
    print("Validation choice", m["study"], m["kind"], flush=True)
    assert m["study"] in ("V5","V6","V7") and re.fullmatch("[0-9a-f]{16}",m["id"])
    assert re.fullmatch("[a-z]+", m["kind"]) and sorted(m["files"]) == ["42","43","45"]
    target.mkdir(exist_ok=True)
    if (target/"selection.json").exists():
        assert read(target/"selection.json") == m
    save(target/"selection.json", m)
    need = []
    for seed, info in m["files"].items():
        assert info["path"] == f"/workspace/study-{m['study'].lower()}/{m['id']}/runs/{seed}_{m['kind']}/best.pt"
        path = target / f"seed{seed}.pt"
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        else:
            need.append((path, info))
    if not need:
        return
    job = read(V5/"verify.json")
    name = "tang-wf-export-" + str(int(time.time()))
    job["metadata"]["name"] = name
    for meta in [job["metadata"], job["spec"]["template"]["metadata"]]:
        meta["labels"]["app.kubernetes.io/part-of"] = "tang-wildfire-" + m["study"].lower()
        meta["labels"]["phase"] = "export"
    template = job["spec"]["template"]["spec"]
    c = template["containers"][0]
    assert c["volumeMounts"][0]["readOnly"] and template["volumes"][0]["persistentVolumeClaim"][
        "claimName"] == "tang-unified-wildfire-v1"
    # Serve only the fixed read-only mount, no service or ingress, short automatic expiry.
    c["command"] = ["python","-B","-c","import time; time.sleep(100)"]
    subprocess.run(K+["create","-f","-"], input=json.dumps(job), encoding="utf8", check=True)
    for _ in range(38):
        pods = json.loads(subprocess.check_output(K+["get","pod","-l","job-name="+name,"-o","json"]))
        running = [x["metadata"]["name"] for x in pods["items"] if x["status"]["phase"] == "Running"]
        if running:
            break
        time.sleep(2)
    else:
        raise TimeoutError(name)
    for dest, info in need:
        data = subprocess.check_output(K+["exec",running[0],"--","cat",info["path"]],timeout=60)
        assert hashlib.sha256(data).hexdigest() == info["sha256"], dest
        dest.write_bytes(data)
        print("Verified",dest.name, len(data), flush=True)


if __name__ == "__main__":
    main()
