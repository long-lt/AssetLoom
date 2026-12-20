"""Verify a chosen batch in exported Godot, then emit checksummed local deliverables."""
from pathlib import Path
import argparse,json,os,re,subprocess,sys,tempfile,zipfile
from svhk_bulk_pilot import technical,sha,read,write

def run(cmd,cwd,out):
    with out.open("wb") as f:
        subprocess.run(cmd,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,check=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--work",required=True,type=Path);p.add_argument("--pilot",required=True,type=Path)
    p.add_argument("--deliver",required=True,type=Path);p.add_argument("--label",required=True);p.add_argument("--ids",nargs="+",required=True)
    a=p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}",a.label):raise ValueError("unsafe filename label")
    if (a.work/"STOP").exists():return
    godot=os.environ.get("ASSETLOOM_GODOT","godot")
    stage=Path(__file__).with_name("stage_svhk_bulk_test.py")
    st=json.loads(subprocess.check_output([sys.executable,str(stage),"--work",str(a.work),"--pilot",str(a.pilot),"--ids",*a.ids],text=True))
    game=Path(st["game"]); logs=game/".bulk-logs"; logs.mkdir(exist_ok=True)
    a.deliver.mkdir(parents=True,exist_ok=True)
    run([sys.executable,"tools/build_asset_registry.py"],game,logs/"registry.log")
    run([godot,"--headless","--path",str(game),"--import"],game,logs/"import.log")
    pack=a.deliver/(a.label+".pck")
    if pack.exists():raise FileExistsError(pack)
    run([godot,"--headless","--path",str(game),"--export-pack","macOS",str(pack)],game,logs/"export.log")
    completed=set()
    with tempfile.TemporaryDirectory(prefix="svhk-pack-runtime-") as wd:
        for i,scene in enumerate(st["scenes"]):
            if (a.work/"STOP").exists():return
            log=logs/f"runtime-{i}.log"
            run([godot,"--headless","--main-pack",str(pack),"--fixed-fps","60","--quit-after","2600","res://"+scene],Path(wd),log)
            text=log.read_text()
            if "PILOT_BATCH_2D_PCK_PASS" not in text.splitlines():raise RuntimeError(log)
            completed.update(re.findall(r"^PILOT_BATCH_HERO (VN-\d{3}) 6_CLIPS 38_FRAMES 2_VFX$",text,re.M))
    if completed!=set(a.ids):raise RuntimeError((set(a.ids)-completed,completed))
    receipts={}
    for cid in a.ids:
        d=a.work/"bundles"/cid
        qa=technical(d,cid)
        receipts[cid]={"status":"desktop_packaged_qa","atlas_sha256":qa["atlas_sha256"],"manifest_sha256":sha(d/"art_source/characters"/cid/"manifest.json"),"pack_sha256":None}
    packhash=sha(pack)
    for r in receipts.values():r["pack_sha256"]=packhash
    allpath=a.work/"runtime_pass.json"
    hist=read(allpath) if allpath.exists() else {}
    hist.update(receipts);write(allpath,hist)
    # Group by actual observed source bytes so each ZIP fits <= 20 MiB. PCK stays local.
    volumes=[[]];total=0
    for cid in a.ids:
        root=a.work/"bundles"/cid
        files=[root/"art_source/characters"/cid/"manifest.json"]+sorted(f for f in (root/"assets/characters"/cid).rglob("*") if f.is_file() and f.suffix not in {".import",".uid"})
        size=sum(f.stat().st_size for f in files)
        if size>18*1024**2:raise RuntimeError("one hero too large for attachment: "+cid)
        if total+size>18*1024**2:volumes.append([]);total=0
        volumes[-1].append((cid,root,files));total+=size
    paths=[]
    for i,rows in enumerate(volumes,1):
        fp=a.deliver/f"{a.label}-{i:02d}.zip"
        with zipfile.ZipFile(fp,"x",zipfile.ZIP_DEFLATED,compresslevel=7) as z:
            for cid,root,files in rows:
                for file in files:z.write(file,file.relative_to(root).as_posix())
            z.writestr("QA/receipt.json",json.dumps({cid:receipts[cid] for cid,_,_ in rows},indent=2))
            qa_host = "Windows" if sys.platform == "win32" else "macOS" if sys.platform == "darwin" else sys.platform
            z.writestr("README.md",f"Bản QA, không ghi đè game chính. Đặt assets và art_source vào bản sao game, chạy python3 tools/build_asset_registry.py và import Godot. QA trên {qa_host}; chưa xác nhận di động hoặc duyệt phát hành.\n")
        with zipfile.ZipFile(fp) as z:
            if z.testzip() is not None:raise RuntimeError("bad archive")
        paths.append(str(fp))
    write(a.deliver/(a.label+"-receipt.json"),{"ids":a.ids,"outputs":paths,"pack_sha256":packhash})
    print("GODOT_PACKAGE_PASS",len(completed)," ".join(sorted(completed)))
if __name__=="__main__": main()
