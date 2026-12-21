"""Render side-by-side technical previews of atlas cells, with true 100/150px neutral silhouettes."""
import json, math, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

game=Path(sys.argv[1]); out=Path(sys.argv[2])
ids=["VN-002","VN-029","VN-061"]
names=["Trưng Trắc","Lý Thường Kiệt","Nguyễn Trãi"]
clips=["idle","attack","skill","hit","victory","death"]
clipnames=["Đứng nghỉ","Đánh thường","Thi triển kỹ năng","Trúng đòn","Thắng trận","Gục ngã"]
w,h=960,600
title=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf',36)
label=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf',20)
small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
pairs=[]
for cid in ids:
    folder=game/'assets/characters'/cid
    path=folder/f"{cid}_battle_atlas_v001.png"
    map=json.loads(path.with_suffix('.json').read_text())
    atlas=Image.open(path).convert('RGBA')
    pairs.append((map,atlas))
stage=Image.open(game/'assets/environments/ENV-BD-05.png').convert('RGB')
base=Image.new('RGB',(w,h),'#121d28')
d=ImageDraw.Draw(base)
d.text((33,28),"Sử Việt Hào Kiệt · Pilot 2D",font=title,fill='#f6eacb')
d.text((34,78),"Bản QA • Chuẩn nhận diện tại kích thước trong trận",font=small,fill='#a7bac7')
for i,name in enumerate(names):
    x=33+304*i
    panel=ImageOps.fit(stage,(286,228),centering=(.5,.65))
    base.paste(panel,(x,148))
    d.text((x,114),ids[i]+" · "+name,font=label,fill='#eec979')
    d.rounded_rectangle((x,387,x+285,532),radius=12,fill='#e4dcca')
    d.text((x+13,158),"150 px · nền trận",font=small,fill='white',stroke_width=2,stroke_fill='#2a3c47')
    d.text((x+13,397),"100 px · nền sáng",font=small,fill='#263941')
d.line((34,551,927,551),fill='#374954',width=2)
r=Image.Resampling.LANCZOS
def cell_at(i,key,t):
    m,atlas=pairs[i]
    anim=m['animations'][key]; fs=anim['frames']
    idx=int(t*anim['fps'])
    if not anim['loop'] and t>1.55:
        fs=m['animations']['idle']['frames']; idx=0
    at=fs[idx%len(fs)] if anim['loop'] else fs[min(idx,len(fs)-1)]
    f=m['frames'][at]['frame']
    return atlas.crop((f['x'],f['y'],f['x']+f['w'],f['y']+f['h']))

def fit_sprite(cell,height,i):
    # Use idle size for each, then keep a fixed scale across that character's actions.
    idle=cell_at(i,"idle",0)
    neutral_height=idle.getbbox()[3]-idle.getbbox()[1]
    n=round(320*height/neutral_height)
    return cell.resize((n,n),r)

def page(key,t):
    im=base.copy()
    draw=ImageDraw.Draw(im)
    for i in range(3):
        px=33+i*304
        cell=cell_at(i,key,t)
        for target,anchor in [(150,353),(100,512)]:
            used=fit_sprite(cell,target,i)
            im.paste(used,(px+(286-used.width)//2,anchor-round(300*used.height/320)),used)
    n=clips.index(key)
    draw.text((34,565),f"{n+1:02d}/06   {clipnames[n]}  ·  {key}",font=label,fill='#f6eacb')
    return im

page("idle",0).save(out/'SVHK-pilot-3-tuong-so-sanh.png')
enc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{w}x{h}','-framerate','30','-i','-','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'SVHK-pilot-3-tuong-sau-dong-tac.mp4')],stdin=subprocess.PIPE)
for key in clips:
    for n in range(60): enc.stdin.write(page(key,n/30).tobytes())
enc.stdin.close()
if enc.wait()!=0: raise RuntimeError("ffmpeg failed")
