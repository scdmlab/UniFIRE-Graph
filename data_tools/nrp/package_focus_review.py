"""Offline inference bundle of the validation-selected V9 Focus and optional V11 correction."""
import hashlib,json
from zipfile import ZipFile,ZIP_DEFLATED
from launch_review import OUT,HERE,read
from export_review import TARGET
from package_space import LOADER

loader=LOADER.replace("a single V6 Space checkpoint","one V9 Focus checkpoint").replace(
    "from universal_v6 import Universal","from universal_v9 import Universal\nfrom support_v11 import Universal as Local"
).replace('device="cpu"):', 'device="cpu", use_local=False):').replace(
    'model = Universal(m["kind"])','model = Local("local") if use_local else Universal(m["kind"])')


def main():
    ref=read(TARGET/"selection.json")
    v9=OUT.parent/"unified_wildfire_v9"
    v11=OUT.parent/"unified_wildfire_v11"
    p=read(v9/"plan.json")
    config=read(v11/"plan.json")
    assert read(v9/"selection.json")["kind"]=="focus" and read(v11/"selection.json")["kind"]=="local"
    m=dict(study="V9",kind="focus",id=p["id"],seeds=p["seeds"],days=p["days"],files={},
           optional_correction="V11 local",correction_id=config["id"])
    sources=["graph_v2.py","evidence_v6.py","universal_v6.py","universal_v8.py","universal_v9.py","loss_v2.py","support_v11.py"]
    package=OUT/"V9_Focus_V11_Local.zip"
    with ZipFile(package,"w",compression=ZIP_DEFLATED) as z:
        z.writestr("inference.py",loader)
        for s in m["seeds"]:
            rid=f"{s}_focus"
            item=ref[rid+".pt"]
            assert item["id"]==p["id"] and item["sha256"]==config["initial"][str(s)]["sha256"]
            buff=(TARGET/(rid+".pt")).read_bytes()
            assert hashlib.sha256(buff).hexdigest()==item["sha256"]
            m["files"][str(s)]={k:item[k] for k in ["run_id","epoch","sha256"]}
            z.writestr(f"seed{s}.pt",buff)
        for n in sources:
            src=(HERE/n).read_bytes()
            assert hashlib.sha256(src).hexdigest()==config["files"][n]
            z.writestr(n,src)
        z.writestr("selection.json",json.dumps(m,indent=2))
    with ZipFile(package) as z:
        assert not z.testzip()
    print(package,package.stat().st_size)


if __name__=="__main__":
    main()

