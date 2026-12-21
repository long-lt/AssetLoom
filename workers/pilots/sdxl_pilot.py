"""Single local AssetLoom concept pilot; no API, no mock and no sprite approval."""
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from diffusers import StableDiffusionXLPipeline

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
REV = "462165984030d82259a11f4367a4eed129e94a7b"
SEED = 72431
W,H,STEPS = 640,896,25
PROMPT = ("Full-body original Vietnamese historical-fantasy game concept of a young adult mountain courier, "
          "standing three-quarter view, confident standing idle, light indigo cloth tunic, matte brown boots, "
          "warm antique bronze clasp, red woven sash, distinct small bamboo message case held at the hip. "
          "Stylized hand-painted 2D mobile game sprite concept, broad color blocks, thin colored outline, "
          "warm upper-left studio light, clean silhouette, whole figure and feet visible, centered full-length, "
          "plain solid neutral light gray background, no text or card, no floor shadow.")
NEG = ("photograph, 3D render, metallic armor, cinematic scenery, text, cropped feet, cropped head, duplicate person, "
       "extra limbs, malformed hands, blurry, excessive detail, watermark")

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback")
    dev = torch.cuda.get_device_name(0)
    if "3060" not in dev:
        raise RuntimeError("Expected the RTX 3060 for this pilot")
    print("GPU:",dev,"Torch:",torch.__version__,flush=True)
    out = Path(os.environ["ASSETLOOM_REAL_OUT"])
    out.mkdir(parents=True, exist_ok=False)
    print("Loading FP16 SDXL; first run downloads weights from Hugging Face.",flush=True)
    started=time.perf_counter()
    p=StableDiffusionXLPipeline.from_pretrained(MODEL, revision=REV, variant="fp16",
        torch_dtype=torch.float16,use_safetensors=True)
    p.enable_model_cpu_offload()
    loaded=time.perf_counter()
    print("Running one concept; no other generation scheduled.",flush=True)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        frame=p(prompt=PROMPT, negative_prompt=NEG, width=W,height=H,num_inference_steps=STEPS,
                guidance_scale=5.5, generator=torch.Generator(device="cpu").manual_seed(SEED)).images[0].convert("RGB")
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-loaded
    image=out/"courier-sdxl-draft.png"
    with image.open("xb") as f:
        frame.save(f,format="PNG")
    report=dict(schema="assetloom-real-draft-v1",model=MODEL,model_revision=REV,device=dev,provider="diffusers_cuda",
        width=W,height=H,steps=STEPS,seed=SEED,prompt=PROMPT,negative_prompt=NEG,load_s=round(loaded-started,2),
        generation_s=round(elapsed,2),peak_cuda_allocated_mib=round(torch.cuda.max_memory_allocated()/1048576,1),
        sha256=hashlib.sha256(image.read_bytes()).hexdigest(),file=image.name,
        status="draft",kind="concept",alpha="none")
    (out/"courier-sdxl-draft.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("device","load_s","generation_s","peak_cuda_allocated_mib","sha256")}),flush=True)

if __name__=="__main__":
    main()
