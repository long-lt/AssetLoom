"""Durable input ledger and packer. Never deploy, approve art, or count pending inputs."""
from __future__ import annotations
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import build_svhk_hero_pilot as worker

FIRST=["VN-002","VN-029","VN-061","VN-003","VN-004","VN-038","VN-040","VN-126","VN-144","VN-001"]
COLORS={
 "VN-007":((132,101,61),(222,171,88),"drum"),
 "VN-008":((153,69,54),(241,146,88),"wave"),
 "VN-005":((210,141,53),(248,211,124),"drum"),
 "VN-006":((70,135,143),(174,211,208),"ink"),
 "VN-003":((108,108,183),(188,156,212),"wave"),
 "VN-004":((209,112,41),(255,221,127),"drum"),
 "VN-038":((119,181,200),(184,227,222),"wave"),
 "VN-040":((89,129,178),(205,202,239),"ink"),
 "VN-126":((111,157,177),(238,197,117),"wave"),
 "VN-144":((69,151,179),(159,218,224),"wave"),
 "VN-001":((168,127,63),(248,207,114),"drum"),
}
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def write(p, obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name("."+p.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def roster(game):
    rows=read(game/"data/character_roster.json")["characters"]
    d={r["id"]:r for r in rows}
    if len(rows)!=166 or set(d)!={f"VN-{i:03d}" for i in range(1,167)}:raise ValueError("expected exact canon VN-001..VN-166")
    skills={x["character_id"]:{s["slot"]:s["name"] for s in x["skills"]} for x in read(game/"data/character_skills.json")["characters"]}
    jobs=[]
    for cid in FIRST+sorted(set(d)-set(FIRST)):
        job=d[cid]; sk=skills[cid]
        assert "active" in sk and "ultimate" in sk, (cid,list(sk))
        jobs.append({"id":cid,"name":job["name"],"class":job.get("gameplay",{}).get("class_label",""),"vfx":{"active":sk["active"],"ultimate":sk["ultimate"]},"style":"SVHK_2D_MOBILE_V1"})
    return jobs
def technical(root,cid):
    asset=root/"assets/characters"/cid
    source=root/"art_source/characters"/cid/"manifest.json"
    j=read(source)
    if j["character_id"]!=cid or j["approvals"]:raise ValueError("ID mismatch or unexpected review state")
    for item in j["assets"]:
        f=root/item["path"]
        if not f.is_file() or sha(f)!=item["sha256"] or item["status"]!="QC_REQUIRED":raise ValueError("metadata mismatch: "+item["path"])
    atlas=asset/f"{cid}_battle_atlas_v001.png"
    m=read(atlas.with_suffix(".json")); im=Image.open(atlas)
    assert im.mode=="RGBA" and m["meta"]["pivot"]=={"x":.5,"y":.9375}
    assert set(m["animations"])==set(worker.POSE_PLANS) and len(m["frames"])==38
    occupied=set();counts={}
    for clip,desc in m["animations"].items():
        hashes=[]
        for fname in desc["frames"]:
            rr=m["frames"][fname]["frame"]; x,y=rr["x"],rr["y"]
            assert rr["w"]==rr["h"]==320
            assert (x,y) not in occupied and x+320<=im.width and y+320<=im.height
            occupied.add((x,y))
            rgba=np.asarray(im.crop((x,y,x+320,y+320)),dtype=np.int16)
            r,g,b,a=np.moveaxis(rgba,-1,0); ys,xs=np.where(a>0)
            assert len(xs)>500 and xs.min()>=4 and xs.max()<=315 and ys.max()==299
            if int(((g>r+55)&(g>b+55)&(g>170)&(a>127)).sum())>60:raise ValueError("visible key color in "+fname)
            hashes.append(hashlib.sha256(rgba.tobytes()).hexdigest())
        if len(set(hashes))<3:raise ValueError("clip lacks real frame differences: "+clip)
        counts[clip]=len(hashes)
    timing=read(asset/"vfx/timing.json")
    if set(timing)!={cid+"_ACTIVE",cid+"_ULTIMATE"}:raise ValueError("FX aliases missing")
    for v in timing.values():
        if not (asset/"vfx"/v["file"]).is_file():raise ValueError("FX asset missing")
    return {"frames":len(occupied),"animations":counts,"vfx_aliases":list(timing),"atlas_sha256":sha(atlas)}

def slug(text):
    import unicodedata
    norm=unicodedata.normalize("NFKD",text.replace("đ","d").replace("Đ","D"))
    norm="".join(c for c in norm if not unicodedata.combining(c)).lower()
    return re.sub("[^a-z0-9]+","_",norm).strip("_")[:48]

def main():
    p=argparse.ArgumentParser();p.add_argument("--work",required=True,type=Path);p.add_argument("--base",required=True,type=Path);p.add_argument("--pilot",required=True,type=Path);p.add_argument("--id");a=p.parse_args()
    # Advisory serialisation protects one bulk queue while image jobs may complete in parallel.
    a.work.mkdir(parents=True,exist_ok=True)
    with (a.work/"bulk.lock").open("a") as lock:
      if os.name == "nt":
          import msvcrt
          lock.seek(0)
          msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
      else:
          import fcntl
          fcntl.flock(lock, fcntl.LOCK_EX)
      jobs=roster(a.base)
      write(a.work/"queue.json",{"roster":166,"batches":[[j["id"] for j in jobs[k:k+10]] for k in range(0,166,10)],"jobs":jobs})
      if (a.work/"STOP").exists(): return
      archive=a.work/"runtime_pass.json"
      passes=read(archive) if archive.exists() else {}
      rows=[]
      for j in jobs:
        cid=j["id"]; dst=a.work/"bundles"/cid; src=a.work/"art"/cid; known=cid in FIRST[:3]
        valid=(dst/"art_source/characters"/cid/"manifest.json").exists()
        if (a.id is None or a.id==cid) and not valid and (known or ((src/"sheet.png").is_file() and (src/"card.png").is_file())):
          temp=Path(tempfile.mkdtemp(prefix=f"{cid}-",dir=a.work/"bundles"))
          try:
            if known:
              for parent in ("assets/characters","art_source/characters"):
                out=temp/parent/cid;out.parent.mkdir(parents=True,exist_ok=True)
                shutil.copytree(a.pilot/parent/cid,out,ignore=shutil.ignore_patterns("*.import","*.uid"))
            else:
              marker=src/"review.json"
              settings=read(marker) if marker.is_file() else {}
              face=settings.get("portrait_box",[197,85,827,715])
              shades=COLORS.get(cid,((111,158,190),(213,210,157),"wave"))
              worker.PROFILES[cid]=(j["name"],tuple(slug(j["vfx"][k]) for k in ("active","ultimate")),*shades)
              # Reference may be the actual adopted concept/card, not a falsely claimed approved master.
              reference=src/"reference.png" if (src/"reference.png").is_file() else src/"card.png"
              args=sys.argv
              try:
                sys.argv=[args[0],"--id",cid,"--sheet",str(src/"sheet.png"),"--card",str(src/"card.png"),"--reference",str(reference),"--game",str(temp),"--out",str(temp/"review"),"--portrait-box",*map(str,face)]
                worker.main()
              finally: sys.argv=args
            qa=technical(temp,cid)
            write(temp/"technical.json",qa)
            temp.rename(dst);valid=True
          except Exception as exc:
            write(a.work/"results"/(cid+".json"),{"id":cid,"state":"repair_required","detail":str(exc)})
            shutil.rmtree(temp) # exclusively the fresh mkdtemp created above
        if valid:
          qa=technical(dst,cid)
          # Never let packing imply that someone inspected visual quality or ran the game.
          proof=passes.get(cid,{})
          runtime_ok=known or (proof.get("atlas_sha256")==qa["atlas_sha256"] and proof.get("manifest_sha256")==sha(dst/"art_source/characters"/cid/"manifest.json"))
          row={"id":cid,"name":j["name"],"state":"technical_files_ready","technical":qa,"packaged_runtime_tested":runtime_ok,"visual_approved":False}
        elif (a.work/"results"/(cid+".json")).exists():row=read(a.work/"results"/(cid+".json"))
        else: row={"id":cid,"name":j["name"],"state":"partial_inputs" if (src/"sheet.png").exists() or (src/"card.png").exists() else "queued"}
        rows.append(row)
      write(a.work/"status.json",{"requested":166,"technical_files_ready":sum(r["state"]=="technical_files_ready" for r in rows),"packaged_runtime_tested":sum(bool(r.get("packaged_runtime_tested")) for r in rows),"visual_approved":0,"rows":rows})
      print("AssetLoom",len(jobs),"queued,",sum(r["state"]=="technical_files_ready" for r in rows),"asset-complete (runtime test tracked separately)")
if __name__=="__main__":main()
