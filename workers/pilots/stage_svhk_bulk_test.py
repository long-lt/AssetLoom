"""Assemble selected verified bundle IDs onto a disposable runtime and make 6v6 probes."""
from pathlib import Path
import argparse,json,shutil,tempfile,subprocess,sys

from svhk_bulk_pilot import technical

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--work",required=True,type=Path); p.add_argument("--pilot",required=True,type=Path);p.add_argument("--ids",nargs="+",required=True)
    a=p.parse_args()
    for cid in a.ids:technical(a.work/"bundles"/cid,cid)
    output=Path(tempfile.mkdtemp(prefix="svhk-cohort-",dir=a.work))
    # APFS clones keep the disposable test light and preserve the base's import cache.
    if sys.platform == "darwin":
        subprocess.run(["cp","-cR",str(a.pilot)+"/.",str(output)+"/"],check=True)
    else:
        shutil.copytree(a.pilot, output, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".git", ".godot", ".bulk-logs"))
    for cid in a.ids:
        for piece in ("assets/characters","art_source/characters"):
            dst=output/piece/cid
            if dst.exists():
                archive=output/".bulk-base"/piece/cid
                archive.parent.mkdir(parents=True,exist_ok=True)
                dst.rename(archive)
            shutil.copytree(a.work/"bundles"/cid/piece/cid,dst,dirs_exist_ok=False)
    tcfg=output/"project.godot";s=tcfg.read_text()
    tcfg.write_text(s.replace('AssetLoom-PilotBatch-20261219','AssetLoom-CohortBulkQA'))
    seed=(a.pilot/"scripts/pilot_batch_2d.gd").read_text()
    start=seed.index("const IDS")
    stop=seed.index("var errors")
    def emit(chunk, i):
        paths={cid:[v["file"] for v in json.loads((output/"assets/characters"/cid/"vfx/timing.json").read_text()).values()] for cid in chunk}
        p=seed[start:stop]
        aa="const IDS := "+json.dumps(chunk)+"\n"
        part=p[p.index("const LABELS"):p.index("const FX_FILES")]
        aa+=part+"const FX_FILES := "+json.dumps(paths,indent=2)+"\n"
        s=seed[:start]+aa+seed[stop:]
        team=list(dict.fromkeys(chunk+["VN-002","VN-029","VN-061","VN-038","VN-039","VN-040","VN-041","VN-042"]))[:6]
        line=next(l for l in s.splitlines() if "GameState.formation.assign" in l)
        s=s.replace(line,"\tGameState.formation.assign("+json.dumps(team)+")")
        gd=f"scripts/pilot_bulk_{i}.gd";ts=f"scenes/PilotBulk{i}.tscn"
        (output/gd).write_text(s)
        (output/ts).write_text(f'[gd_scene load_steps=2 format=3]\n[ext_resource type="Script" path="res://{gd}" id="1"]\n[node name="PilotBulk" type="Node"]\nscript = ExtResource("1")\n')
        return ts
    scenes=[emit(a.ids[i:i+6],i//6) for i in range(0,len(a.ids),6)]
    rec={"game":str(output),"scenes":scenes,"ids":a.ids}
    (a.work/"stage-latest.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2))
    print(json.dumps(rec,ensure_ascii=False))
if __name__=="__main__":main()
