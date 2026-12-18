"""Three read-only lanes for the predeclared D4 sensitivity analysis."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from collect_windows import query, scan
from export_universal import validated_choice, OUT, read, save
from launch_v6 import HERE

ROOT = OUT / "d4"


def generate():
    m = validated_choice()
    assert m["study"] == "V6"
    spec = read(OUT/"a100.json")
    spec["items"] = spec["items"][:4]
    cm = spec["items"][0]
    checks = {}
    for seed in m["seeds"]:
        for kind in (m["kind"], "self", "plain"):
            rid = f"{seed}_{kind}"
            checks[rid] = read(OUT/"val"/(rid+"_10.json"))["checkpoint_sha256"]
    src = (HERE/"d4_universal.py").read_bytes()
    inf = dict(id=m["id"],kind=m["kind"],checkpoints=checks,source=hashlib.sha256(src).hexdigest(),
               rule="Average inverse-aligned sigmoid probabilities over all eight D4 actions, threshold >=0.5. "
                    "Supplementary only. No re-selection.")
    name = "tang-wf-d4-" + m["id"][:10]
    labels = {"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-d4",
              "paired-study":m["id"],"phase":"inference"}
    cm["metadata"] = dict(namespace="scdmlab",name=name,labels=labels)
    cm["data"]["inference.json"] = json.dumps(inf)
    cm["data"]["d4_universal.py"] = src.decode()
    for i,j in enumerate(spec["items"][1:]):
        label = dict(labels,lane=str(i))
        j["metadata"] = dict(namespace="scdmlab",name=name+"-"+str(i),labels=label)
        j["spec"]["activeDeadlineSeconds"] = 1500
        pod = j["spec"]["template"]
        pod["metadata"]["labels"] = label
        ps = pod["spec"]
        ps["volumes"][1]["configMap"]["name"] = name
        c = ps["containers"][0]
        assert c["volumeMounts"][0]["name"] == "project"
        c["volumeMounts"][0]["readOnly"] = True
        c["command"] = ["python","-B","-u","/study/d4_universal.py"]
    save(ROOT/"inference.json",inf)
    save(ROOT/"a100.json",spec)
    print("3 lanes",m["kind"],name)


def collect():
    inf = read(ROOT/"inference.json")
    selector = "paired-study="+inf["id"]+",app.kubernetes.io/part-of=tang-wildfire-d4"
    pods = json.loads(query("get","pods","-l",selector,"-o","json"))["items"]
    expected = {f"{rid}_{d:02d}" for rid in inf["checkpoints"] for d in (10,8,5,3,2,1)}
    with ThreadPoolExecutor(3) as pool:
        for status, results in pool.map(scan,pods):
            print(status["pod"],status["phase"],status.get("latest",""),len(results),flush=True)
            for r in results:
                assert r["id"] == inf["id"] and r["inference"] == "d4"
                assert r["checkpoint_sha256"] == inf["checkpoints"][r["run_id"]]
                key = f"{r['run_id']}_{r['days']:02d}"
                assert r["split"] in ("val","test") and key in expected
                path = ROOT/r["split"]/(key+".json")
                if path.exists():
                    assert read(path) == r
                else:
                    save(path,r)
    return all({f.stem for f in (ROOT/split).glob("*.json")} == expected for split in ("val","test"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    if parser.parse_args().watch:
        for _ in range(40):
            if collect():
                import report_d4_universal
                report_d4_universal.main()
                break
            time.sleep(20)
        else:
            raise TimeoutError("Check D4 lane states")
    else:
        generate()
