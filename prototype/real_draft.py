"""Validate the local worker's one-concept handoff before it enters preview."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import math
import re

from PIL import Image


@dataclass(frozen=True)
class RealDraft:
    metadata: dict
    png: bytes


def load_courier_draft(directory: Path) -> RealDraft:
    # Only a trusted launch argument chooses the directory. No HTTP path inputs.
    directory = Path(directory)
    with (directory / "courier-sdxl-draft.json").open("rb") as receipt:
        encoded = receipt.read(65_537)
    if len(encoded) > 65_536:
        raise ValueError("Draft receipt is too large")
    fields = json.loads(encoded)
    expected = dict(schema="assetloom-real-draft-v1", file="courier-sdxl-draft.png",
                    provider="diffusers_cuda", status="draft", kind="concept", alpha="none",
                    model="stabilityai/stable-diffusion-xl-base-1.0")
    if not isinstance(fields, dict) or any(fields.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected pilot receipt or approval state")
    rev = fields.get("model_revision", "")
    if not isinstance(rev, str) or not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise ValueError("Missing model revision")
    for key in ("width", "height", "seed", "steps"):
        value = fields.get(key)
        if type(value) is not int or not 0 <= value < 2**63:
            raise ValueError(f"Invalid {key}")
    w, h = fields["width"], fields["height"]
    if not (1 <= w <= 2048 and 1 <= h <= 2048):
        raise ValueError("Invalid image dimensions")
    for key in ("load_s", "generation_s", "peak_cuda_allocated_mib"):
        value = fields.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}")
    for key in ("prompt", "device"):
        if not isinstance(fields.get(key), str) or not 0 < len(fields[key]) < 4000:
            raise ValueError(f"Missing {key}")
    with (directory / expected["file"]).open("rb") as image:
        data = image.read(8_388_609)
    digest = sha256(data).hexdigest()
    if len(data) > 8_388_608 or digest != fields.get("sha256"):
        raise ValueError("Draft image hash or size mismatch")
    with Image.open(BytesIO(data), formats=["PNG"]) as image:
        if image.size != (w, h) or image.mode != "RGB":
            raise ValueError("Expected an RGB concept PNG with the declared dimensions")
        image.load()
    return RealDraft({k: fields[k] for k in (*expected, "model_revision", "device", "seed",
                                           "width", "height", "steps", "prompt", "load_s",
                                           "generation_s", "peak_cuda_allocated_mib", "sha256")}, data)
