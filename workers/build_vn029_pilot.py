"""Pack VN-029 pilot input artwork into a QC_REQUIRED Godot bundle; no live project writes."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy import ndimage

ID = "VN-029"
N = 320
PIVOT = {"x": .5, "y": .9375}
POSES = ("idle", "windup", "swing", "command", "recoil", "kneel")
R = Image.Resampling.LANCZOS
POSE_PLANS = {
    # (pose, x shift, squash, rotation °). Keyframes are combined with subtle secondary motion.
    "idle": (8, True, [("idle",0,1,0),("idle",0,1.008,0),("idle",0,1.016,.3),("idle",0,1.008,.15),("idle",0,1,0),("idle",0,.992,-.2)]),
    "attack": (20, False, [("idle",0,1,0),("windup",-5,.99,3),("windup",-9,.98,5),("swing",14,1,-4),("swing",22,.98,-7),("swing",12,.99,-3),("idle",3,1,0)]),
    "skill": (20, False, [("idle",0,1,0),("windup",-4,.975,2),("command",0,1,-3),("command",3,1.018,-1),("command",2,1.009,0),("command",1,1,1),("idle",0,1,0)]),
    "hit": (25, False, [("idle",0,1,0),("recoil",-11,.96,10),("recoil",-6,.98,6),("recoil",-3,1,3),("idle",0,1,0)]),
    "victory": (8, False, [("idle",0,1,0),("command",0,1,-3),("command",3,1.01,-1),("command",2,1.014,0),("command",1,1.008,1),("command",0,1,1)]),
    "death": (8, False, [("idle",0,1,0),("recoil",-8,.965,8),("recoil",-4,.94,15),("kneel",-6,.99,3),("kneel",-7,1,0),("kneel",-8,.985,-2),("kneel",-8,.97,-3)]),
}

def dump(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n",encoding="utf-8")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def extract(tile):
    rgb = np.asarray(tile.convert("RGB"), dtype=np.float32)
    r,g,b = np.moveaxis(rgb, -1, 0)
    green = g-np.maximum(r,b)
    # Key only bright saturated greens, not desaturated teal clothing.
    key = (green > 26) & (g > 100) & (g > r*1.23) & (g > b*1.15)
    clear = ndimage.binary_opening(key, iterations=1)
    fg = ~clear
    # Strip standalone noise; retain plausible weapon pieces.
    labels,n = ndimage.label(fg)
    cnt = np.bincount(labels.ravel())
    cnt[0] = 0
    largest = int(np.argmax(cnt))
    if not cnt[largest] > 0: raise ValueError("no foreground")
    main = labels == largest
    near = ndimage.distance_transform_edt(~main) < max(tile.size)*.065
    keep = main.copy()
    for k in range(1,n+1):
        if k != largest and cnt[k] >= 16:
            segment = labels == k
            if np.any(segment & near): keep |= segment
    if keep.mean() > .74: raise ValueError("key failed or background is not green")
    alpha = np.where(keep,255,0).astype(np.uint8)
    # Anti-alias clean foreground boundary without retaining green pixels.
    rim = keep & (ndimage.distance_transform_edt(keep) < 2.1) & (green > 11)
    rgb[:,:,1] = np.where(rim, np.maximum(r,b)+7, g)
    alpha = np.where(rim & key, np.minimum(alpha,120), alpha)
    rgba = Image.fromarray(np.dstack((rgb.clip(0,255).astype(np.uint8),alpha)), "RGBA")
    box = rgba.getbbox()
    if not box or box[0] < 2 or box[1] < 2 or box[2] > tile.width-2 or box[3] > tile.height-2:
        raise ValueError(f"pose touches cell boundary {box} in {tile.size}")
    return rgba.crop(box), list(box)

def on_canvas(src, scale, dx, sy, deg):
    src = src.resize((round(src.width*scale), round(src.height*scale*sy)), R)
    if deg: src = src.rotate(deg,resample=Image.Resampling.BICUBIC,expand=True)
    src = src.crop(src.getbbox())
    alpha = src.getchannel("A")
    # Feet, not sword tip/cape, determine horizontal grounding.
    bottom = alpha.crop((0,max(0,alpha.height-24),alpha.width,alpha.height)).getbbox()
    foot_x = (bottom[0]+bottom[2])/2 if bottom else alpha.width/2
    left = round(160+dx-foot_x)
    top = 300-src.height
    if src.width > 312 or top < 4: raise ValueError(f"pose clips at {(left,top)} for {src.size}")
    # Keep sword/cloth within cell at full common character scale.
    left=max(4,min(316-src.width,left))
    out=Image.new("RGBA",(N,N))
    out.alpha_composite(src,(left,top))
    return out

def glow_art(kind, dest):
    size=512
    base=Image.new("RGBA",(size,size))
    solid=Image.new("RGBA",base.size)
    draw=ImageDraw.Draw(solid)
    cx=260;cy=268; count=2 if kind=="active" else 4
    for i in range(count):
        w=125+16*i; h=48+21*i; ys=cy+(i-count/2)*17
        pts=[]
        for t in range(75):
            a=math.radians(192+t*3.35)
            pts.append((cx+w*math.cos(a),ys+h*math.sin(a)))
        draw.line(pts,fill=((101,196,197,175) if i%2==0 else (238,192,108,175)),width=5)
    for i in range(20):
        a=(i*2.399963); uv=64 + (i*23)%136
        x=cx+math.cos(a)*uv; y=cy+math.sin(a)*uv*.61
        r=2+(i%3)
        draw.polygon([(x,y-r*2),(x+r,y),(x,y+r*2),(x-r,y)],fill=(255,227,158,155-i*3))
    if kind=="ultimate":
        points=[(cx+30*math.cos(i*math.pi/4),cy+30*math.sin(i*math.pi/4)) for i in range(8)]
        draw.line(points+[points[0]], fill=(255,220,139,224),width=6)
        draw.ellipse((cx-11,cy-11,cx+11,cy+11),outline=(255,234,180,220),width=3)
    halo=solid.filter(ImageFilter.GaussianBlur(9))
    base.alpha_composite(halo);base.alpha_composite(solid);base.save(dest)

def main():
    parser=argparse.ArgumentParser()
    for k in ("sheet","card","reference","game","out"): parser.add_argument("--"+k,required=True,type=Path)
    a=parser.parse_args()
    sheet=Image.open(a.sheet).convert("RGB")
    target=a.game/"assets"/"characters"/ID
    if target.exists(): raise FileExistsError(f"refusing to overwrite {target}")
    a.out.mkdir(parents=True, exist_ok=True)
    srcdir=a.out/"sources";srcdir.mkdir(exist_ok=True)
    poses={}; boxes={}
    for i,name in enumerate(POSES):
        col,row=i%3,i//3
        bounds=(int(col*sheet.width/3),int(row*sheet.height/2),int((col+1)*sheet.width/3),int((row+1)*sheet.height/2))
        poses[name], boxes[name]=extract(sheet.crop(bounds))
        poses[name].save(srcdir/(name+".png"))
    initial = 248 / poses["idle"].height
    for scale in np.linspace(initial,initial*.65,40):
        try:
            work={key:[on_canvas(poses[p],scale,x,sy,d) for p,x,sy,d in records] for key,(_,_,records) in POSE_PLANS.items()}
        except ValueError: continue
        break
    else: raise ValueError("cannot find shared safe pose scale")
    if work["idle"][0].getbbox()[1] > 98: raise ValueError("idle too small after fitting")
    target.mkdir(parents=True)
    card=ImageOps.fit(Image.open(a.card).convert("RGB"),(1024,1536),R,centering=(.5,.5))
    card.save(target/f"{ID}_card_art_v001.png")
    # Portrait derives from same painted card. Subject is centered in source direction.
    portrait_side=630
    portrait=card.crop((197,85,197+portrait_side,85+portrait_side)).resize((1024,1024),R)
    portrait.save(target/f"{ID}_portrait_v001.png")
    # Separate review derivatives; wide art / avatar are explicitly not new drawn variants.
    backdrop=ImageOps.fit(card,(1920,1080),R,centering=(.5,.43)).filter(ImageFilter.GaussianBlur(23)).convert("RGBA")
    shade=Image.new("RGBA",backdrop.size,(10,22,29,95));backdrop.alpha_composite(shade)
    full=card.resize((720,1080),R).convert("RGBA")
    feather=Image.new("L",full.size)
    feather.paste(255,(75,0,645,1080));feather=feather.filter(ImageFilter.GaussianBlur(35))
    full.putalpha(feather);backdrop.alpha_composite(full,(590,0))
    backdrop.save(a.out/f"{ID}_detail_layout_study.png")
    face=poses["idle"].crop((0,0,poses["idle"].width,round(poses["idle"].height*.44)))
    icon=ImageOps.contain(face,(476,476),R);icon_canvas=Image.new("RGBA",(512,512))
    icon_canvas.alpha_composite(icon,((512-icon.width)//2,(512-icon.height)//2));icon_canvas.save(a.out/f"{ID}_avatar_study.png")
    work["idle"][0].save(a.out/f"{ID}_battle_master_review.png")
    cols=8; frame_count=sum(map(len,work.values()));rows=math.ceil(frame_count/cols)
    atlas=Image.new("RGBA",(N*cols,N*rows))
    frames={};anims={};index=0; stats={}
    for key,(fps,loop,records) in POSE_PLANS.items():
        frame_ids=[]
        for ii,im in enumerate(work[key]):
            x=index%cols*N;y=index//cols*N
            atlas.alpha_composite(im,(x,y));fid=f"{key}_{ii:02d}"
            frames[fid]={"frame":{"x":x,"y":y,"w":N,"h":N},"pivot":PIVOT}
            frame_ids.append(fid);index+=1
        anims[key]={"fps":fps,"loop":loop,"frames":frame_ids}
        stats[key]=len({hashlib.sha256(im.tobytes()).digest() for im in work[key]})
        if stats[key]<3: raise ValueError(f"insufficient unique frames {key}")
    anims["attack"]["event_frames"]={"impact":3}
    anims["skill"]["event_frames"]={"impact":3}
    atlas_path=target/f"{ID}_battle_atlas_v001.png"
    atlas.save(atlas_path)
    framepath=atlas_path.with_suffix(".json")
    dump(framepath,{"meta":{"image":atlas_path.name,"format":"RGBA PNG","size":{"w":atlas.width,"h":atlas.height},"cell":{"w":N,"h":N},"columns":cols,"rows":rows,"frame_count":frame_count,"pivot":PIVOT,"event_note":"cue index (zero-based), metadata only; existing BattleScreen coordinates effect by combat event"},"frames":frames,"animations":anims})
    vdir=target/"vfx";vdir.mkdir()
    timing={}
    for key,name,dur in (("active","tien_phat",.38),("ultimate","nam_quoc_son_ha",.55)):
        f=vdir/(name+".png");glow_art(key,f)
        timing[f"{ID}_{key.upper()}"]={"file":f.name,"duration_seconds":dur,"layer":"overlay"}
    dump(vdir/"timing.json",timing)
    assets=[]
    for f,kind in ((atlas_path,"animation_atlas"),(framepath,"animation_atlas"),(target/f"{ID}_portrait_v001.png","portrait"),(target/f"{ID}_card_art_v001.png","card_art"),(vdir/"tien_phat.png","vfx"),(vdir/"nam_quoc_son_ha.png","vfx")):
        ent={"asset_id":ID+"_"+(f.stem.removeprefix(ID+"_") if f.stem.startswith(ID+"_") else f.stem)+("_frame_map" if f==framepath else ""),"kind":kind,"path":f.relative_to(a.game).as_posix(),"status":"QC_REQUIRED","version":"v001","format":f.suffix[1:].upper(),"sha256":sha(f)}
        if f.suffix==".png":
            with Image.open(f) as im: ent.update(width=im.width,height=im.height,has_alpha=im.mode=="RGBA")
        assets.append(ent)
    manifest=a.game/"art_source"/"characters"/ID/"manifest.json"
    dump(manifest,{"schema_version":"1.0.0","character_id":ID,"character_name":"Lý Thường Kiệt","overall_status":"ASSET_IN_PROGRESS","art_bible_version":"SVHK_2D_MOBILE_V1","master_reference":None,"assets":assets,"approvals":{},"generation_log":[],"open_issues":["Technical pilot with generated key poses; art, reference and in-game review pending","No approval transfers from original project"]})
    dump(a.out/"receipt.json",{"character_id":ID,"approved":False,"status":"QC_REQUIRED","source":{"sheet":sha(a.sheet),"card":sha(a.card),"reference":sha(a.reference),"poses":boxes},"sprites":{"frame_count":frame_count,"unique_by_clip":stats,"shared_scale":float(scale),"pixels_per_cell":320,"anchor_px":[160,300]},"runtime_files":[{"path":x.relative_to(a.game).as_posix(),"sha256":sha(x)} for x in sorted(target.rglob("*")) if x.is_file()]})
    print(f"{target}: {frame_count} frames, unique-by-clip {stats}, scale {scale:.3f}")
if __name__=="__main__": main()
