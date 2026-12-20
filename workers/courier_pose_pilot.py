"""Two bounded SDXL img2img runs from the verified courier concept, offline."""
import gc
from hashlib import sha256
import json
from os import environ
from pathlib import Path
from time import perf_counter
import torch
from PIL import Image
from diffusers import StableDiffusionXLImg2ImgPipeline

MODEL="stabilityai/stable-diffusion-xl-base-1.0"
REV="462165984030d82259a11f4367a4eed129e94a7b"
SOURCE_SHA="4aa5d9ffd79841ff1c4a0ff5f096c3512cedb2de14dd71773a69eb9ec73511af"
BG=(210,207,196)
SIZE=(640,896)
IDENTITY=("same young adult male Vietnamese fantasy mountain courier, dark hair tied back with short swept front, "
"blue-indigo sleeveless vest with bronze clasp and narrow gold trim, cream balloon sleeves, red cloth belt wrapped at the waist, "
"brown matte ankle boots, same face shape and garment construction, restrained stylized hand painted 2D game art, distinct clean edges.")
NEG=("multiple people, multiple poses, turnaround, character sheet, collage, side panels, author signature, letters, border, "
"foot crop, cropped head, extra hands, scenery, oversized weapon, photorealistic, 3d render, gray or white clothing replacing indigo")

def digest(p): return sha256(p.read_bytes()).hexdigest()

def save(im,p):
    with p.open("xb") as f: im.convert("RGB").save(f,format="PNG")

def input_canvas(im):
    im=im.convert("RGB")
    im.thumbnail((515,802), Image.Resampling.LANCZOS)
    canvas=Image.new("RGB",SIZE,BG)
    canvas.paste(im,((SIZE[0]-im.width)//2, (SIZE[1]-im.height)//2))
    return canvas

def main():
    if not torch.cuda.is_available() or "3060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("RTX 3060 unavailable; no fallback")
    source=Path(environ["AL_SOURCE"])
    if digest(source)!=SOURCE_SHA: raise RuntimeError("Unexpected concept file")
    out=Path(environ["AL_POSE_OUT"]); out.mkdir(parents=True,exist_ok=False)
    with Image.open(source) as im:
        crop=input_canvas(im.crop((4,41,283,865)))
    save(crop,out/"courier-anchor-input.png")
    p=StableDiffusionXLImg2ImgPipeline.from_pretrained(MODEL,revision=REV,variant="fp16",
        local_files_only=True,use_safetensors=True,torch_dtype=torch.float16)
    p.enable_model_cpu_offload()
    device=torch.cuda.get_device_name(0)
    notes=[]
    def run(name, img, source_path, prompt_tail, strength, seed):
        print("Running:",name,flush=True)
        t=perf_counter(); torch.cuda.reset_peak_memory_stats()
        prompt=IDENTITY+" Single character alone. Full body head to toe, both boots visible, centered on unbroken flat light warm gray with no cast shadow. "+prompt_tail
        with torch.inference_mode():
            result=p(prompt=prompt,negative_prompt=NEG,image=img,strength=strength,num_inference_steps=30,
                guidance_scale=5.5,generator=torch.Generator(device="cpu").manual_seed(seed)).images[0].convert("RGB")
        torch.cuda.synchronize()
        path=out/(name+".png")
        save(result,path)
        notes.append(dict(file=path.name,source_file=source_path.name,source_sha256=digest(source_path),
            sha256=digest(path),seed=seed,strength=strength,generation_s=round(perf_counter()-t,2),
            peak_cuda_allocated_mib=round(torch.cuda.max_memory_allocated()/1048576,1),prompt=prompt))
        return result,path
    idle,idle_p=run("courier-idle-r1",crop,out/"courier-anchor-input.png",
        "One relaxed standing 3/4 view, arms relaxed, nothing else in frame.", .30, 72432)
    run("courier-step-r1",idle,idle_p,
        "One walking step, left boot stepping clearly forward, torso slightly turned, left arm bent across the chest and right arm lowered. Keep the original head and the same clothing and colors.", .47, 72433)
    report=dict(schema="assetloom-pose-pilot-v1",model=MODEL,model_revision=REV,concept_source_sha256=SOURCE_SHA,
        device=device,status="draft",approval=None,kind="img2img_pilot",pose_control="prompt only; no skeleton conditioning",drafts=notes)
    (out/"courier-pose-r1.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({x["file"]:x["generation_s"] for x in notes}),flush=True)

if __name__=="__main__": main()
