"""Produce a draft comparison and alpha-checked RGBA assets from a verified pilot."""
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rembg import new_session, remove
from scipy import ndimage


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cutout(im, session, *, sleeve_cleanup=False):
    prob = np.asarray(remove(im, session=session, only_mask=True).convert("L"))
    labels, n = ndimage.label(prob >= 128)
    if n == 0:
        raise ValueError("No subject")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    body = labels == sizes.argmax()
    support = ndimage.binary_dilation(body, iterations=4)
    alpha = np.where(support & (prob >= 12), prob, 0).astype(np.uint8)
    alpha[alpha >= 249] = 255
    if sleeve_cleanup:
        # r1 idle inherits a visible slice of a different figure from the concept
        # board. Cut only behind the viewer-right sleeve, per inspected source pixels.
        rows=np.arange(196,377)
        edge=np.interp(rows,[196,220,240,260,280,300,320,340,360,376],
                       [425,426,430,434,437,439,441,444,445,451])
        x=np.arange(prob.shape[1])
        alpha[rows] = (alpha[rows] * np.clip((edge[:,None]+1-x)/2,0,1)).astype(np.uint8)
    rgba = im.convert("RGBA")
    rgba.putalpha(Image.fromarray(alpha))
    box = rgba.getchannel("A").getbbox()
    if not box or any(x <= 2 for x in box[:2]) or box[2] >= im.width-2 or box[3] >= im.height-2:
        raise ValueError("Crop or mask touches source edge")
    return rgba.crop(box), box


def main(root: Path):
    t=perf_counter()
    report = json.loads((root/"courier-pose-r1.json").read_text())
    drafts = report["drafts"]
    if report["status"] != "draft" or [i["file"] for i in drafts] != ["courier-idle-r1.png", "courier-step-r1.png"]:
        raise ValueError("Unexpected pilot receipt")
    if drafts[1]["source_sha256"] != drafts[0]["sha256"]:
        raise ValueError("Pose source does not match idle")
    session = new_session("u2netp", providers=["CPUExecutionProvider"])
    cutouts=[]
    for row in drafts:
        source = root/row["file"]
        if digest(source) != row["sha256"]:
            raise ValueError("GPU output checksum mismatch")
        with Image.open(source, formats=["PNG"]) as im:
            assert im.mode == "RGB" and im.size == (640,896)
            subject,box=cutout(im,session,sleeve_cleanup=(row["file"]=="courier-idle-r1.png"))
        cutouts.append((subject,box,row))
    scale=min(330/max(x[0].height for x in cutouts), 234/max(x[0].width for x in cutouts))
    cards=[]
    out=root/"alpha-review-v2"
    out.mkdir(exist_ok=False)
    manifest={"schema":"assetloom-draft-alpha-qa-v1","status":"draft","approved":False,
        "canvas":[256,384],"pivot_px":[128,357],"mask":"rembg u2netp / largest connected foreground / 4px soft support; idle-only reviewed sleeve fragment exclusion",
        "shared_scale":scale,"drafts":[]}
    for subject,box,row in cutouts:
        size=(round(subject.width*scale), round(subject.height*scale))
        sm=subject.resize(size,Image.Resampling.LANCZOS)
        sprite=Image.new("RGBA",(256,384),(0,0,0,0))
        sprite.paste(sm,((256-sm.width)//2,358-sm.height))
        dest=out/(Path(row["file"]).stem+"-rgba.png")
        with dest.open("xb") as f: sprite.save(f,format="PNG")
        with Image.open(dest) as chk:
            alpha=np.asarray(chk.getchannel("A"))
            assert chk.mode=="RGBA" and chk.size==(256,384)
            assert alpha.min()==0 and alpha.max()==255
            assert not (alpha[0,:].any() or alpha[-1,:].any() or alpha[:,0].any() or alpha[:,-1].any())
        manifest["drafts"].append({"file":dest.name,"sha256":digest(dest),"raw_sha256":row["sha256"],
          "source_sha256":row["source_sha256"],"source_bbox":box,"generation_s":row["generation_s"],
          "transparent_pixels":int((alpha==0).sum()),"opaque_pixels":int((alpha==255).sum()),"fringe_pixels":int(((alpha>0)&(alpha<255)).sum())})
        cards.append(sprite)
    art=Image.new("RGB",(864,530),"#20262d")
    d=ImageDraw.Draw(art)
    font_path="/System/Library/Fonts/Supplemental/Arial.ttf"
    font=ImageFont.truetype(font_path,24)
    small=ImageFont.truetype(font_path,15)
    d.text((30,18),"AssetLoom · Kiểm dáng liên lạc viên",font=font,fill="#f1f3f5")
    d.text((30,54),"Cùng khung 256×384 · Căn chân cùng cao độ · Hai ảnh nháp",font=small,fill="#b3bdc8")
    for i,(sp,label) in enumerate(zip(cards,("ĐỨNG · NHÁP","BƯỚC · THỬ POSE"))):
        x=30+i*420
        d.text((x,92),label,font=small,fill="#eef0f3")
        bg=Image.new("RGBA",(248,369),"#edf0f2")
        preview=sp.resize((246,369),Image.Resampling.LANCZOS)
        bg.alpha_composite(preview,(1,0))
        art.paste(bg.convert("RGB"),(x,120))
        mini=Image.new("RGBA",(137,184),"#222a37")
        little=sp.resize((122,183),Image.Resampling.LANCZOS)
        mini.alpha_composite(little,(7,0))
        art.paste(mini.convert("RGB"),(x+250,305))
        d.text((x+252,280),"Nền tối · 183 px",font=small,fill="#b3bdc8")
    art.save(out/"AssetLoom-doi-chieu-pose.png",format="PNG")
    manifest["matte_and_qa_s"]=round(perf_counter()-t,2)
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(manifest,ensure_ascii=False))

if __name__=="__main__":
    main(Path(sys.argv[1]))
