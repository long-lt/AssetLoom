"""Built-in English prompt defaults/templates and safe verbatim prompt validation.

Policy:
- Built-in templates and default positive/negative prompts are authored in English.
- User prompts and negative prompts in ANY language pass through verbatim with
  no language detection, blocking, or translation (including create, regenerate,
  inpaint, pose, batch, and replay across ComfyUI and Diffusers).
- Ordinary type, size, and safety checks (string type, non-empty required prompt,
  maximum character length, and NUL-byte rejection) are still enforced.
- Original legacy PNG and JSON metadata remain untouched and readable.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


MAX_PROMPT_CHARS = 8000

ENGLISH_DEFAULT_POSITIVE_PROMPT = (
    "Vietnamese historical general in teal and bronze armor holding sword, "
    "full body, clean neutral background"
)

ENGLISH_DEFAULT_NEGATIVE_PROMPT = (
    "backdrop, ground shadow, cast shadow, card frame, border, UI frame, "
    "cropped legs, cut off feet, close up, portrait, multiple characters, "
    "text, watermark, signature, blurry, lowres, deformed, extra limbs"
)

ENGLISH_STYLE_TEMPLATES: Dict[str, str] = {
    "cel_shading": "2D mobile game sprite art, bold black ink outline, flat cel-shaded colors, clean readable silhouette",
    "painterly": "hand-painted painterly 2D game illustration, fine colored linework, soft studio lighting, readable silhouette",
    "chibi": "2-head chibi 2D game character sprite, oversized head, expressive eyes, clean readable silhouette",
    "pixel_art": "clean 2D retro pixel-art character concept, crisp edges, limited color palette, flat neutral background",
}

POSE_PROMPT_MARGIN_MARKER = "wide empty pure white margin around entire full-body figure"
POSE_PROMPT_IDENTITY_MARKER = "keep exact same character identity, colors and outfit"

ACTION_POSE_DESCRIPTORS: Dict[str, Tuple[str, str]] = {
    "idle": (
        "balanced alert combat-ready idle stance, subtle asymmetric weight shift, weapon or prop held naturally at side",
        "running, jumping, lying on ground, knocked down, lunging swing",
    ),
    "attack": (
        "dynamic mid-swing attack action pose, lunging forward with weapon striking, asymmetric bent legs and leaning torso",
        "standing still, static neutral pose, symmetrical standing stance",
    ),
    "slash": (
        "dynamic mid-swing slash action pose, lunging forward with weapon striking, asymmetric bent legs and leaning torso",
        "standing still, static neutral pose, symmetrical standing stance",
    ),
    "skill": (
        "dramatic signature skill activation pose, channeling power with raised arm or weapon held high, commanding stance",
        "standing still, passive neutral pose, slouched, knocked down",
    ),
    "cast": (
        "dramatic spellcasting skill pose, channeling energy with raised hands, commanding stance",
        "standing still, passive neutral pose, slouched, knocked down",
    ),
    "hit": (
        "recoiling backward hit reaction pose, defensive stagger from impact, leaning back with bent knees",
        "standing still, calm neutral stance, attacking forward",
    ),
    "hurt": (
        "recoiling backward hurt reaction pose, defensive stagger from impact, leaning back with bent knees",
        "standing still, calm neutral stance, attacking forward",
    ),
    "stagger": (
        "off-balance stagger reaction pose, leaning backward with defensive arms",
        "standing still, calm neutral stance, attacking forward",
    ),
    "victory": (
        "triumphant victory celebration pose, upright proud heroic posture, raising weapon or hand in salute",
        "defeated, lying on ground, recoiling, slouched",
    ),
    "death": (
        "defeated collapse pose, dropping to knees and slumping downward, fallen exhausted posture",
        "standing tall, upright idle stance, jumping, attacking forward",
    ),
}


def pose_action_descriptors(action: str) -> Tuple[str, str]:
    """Return (positive_descriptor, negative_descriptor) for a pose action."""
    act = action.lower().strip()
    return ACTION_POSE_DESCRIPTORS.get(
        act,
        (
            f"dynamic {action} action pose in motion, expressive readable 2D game silhouette",
            "static T-pose, frozen symmetrical stance",
        ),
    )


def is_pose_prompt_wrapped(action: str, prompt: str) -> bool:
    """Return True only when `prompt` is confirmed to already contain the pose action wrapper."""
    if not prompt or not prompt.strip():
        return False
    pos_desc, _ = pose_action_descriptors(action)
    low = prompt.lower()
    return (
        pos_desc.lower() in low
        and POSE_PROMPT_MARGIN_MARKER in low
        and POSE_PROMPT_IDENTITY_MARKER in low
    )


def is_pose_negative_wrapped(action: str, negative_prompt: str) -> bool:
    """Return True only when `negative_prompt` is confirmed to already contain the pose negative text."""
    if not negative_prompt or not negative_prompt.strip():
        return False
    _, neg_desc = pose_action_descriptors(action)
    return neg_desc.lower() in negative_prompt.lower()


def validate_prompt_text(
    text: Optional[str],
    *,
    field_name: str = "prompt",
    allow_empty: bool = False,
    max_chars: int = MAX_PROMPT_CHARS,
) -> str:
    """Validate ordinary type, size, and safety bounds and return text verbatim.

    Performs NO language detection, blocking, or translation.
    """
    if text is None:
        if allow_empty:
            return ""
        raise ValueError(f"{field_name} is required.")
    if not isinstance(text, str):
        raise ValueError(f"{field_name} must be a string.")
    if "\x00" in text:
        raise ValueError(f"{field_name} must not contain NUL bytes.")
    if len(text) > max_chars:
        raise ValueError(f"{field_name} exceeds maximum length of {max_chars} characters.")
    if not allow_empty and not text.strip():
        raise ValueError(f"{field_name} must not be empty.")
    return text


def validate_model_prompts(
    *,
    prompt: str,
    negative_prompt: Optional[str] = "",
    context: str = "generation",
) -> Tuple[str, str]:
    """Shared boundary for ordinary prompt type/size/safety checks; passes text verbatim."""
    del context
    valid_prompt = validate_prompt_text(prompt, field_name="prompt", allow_empty=False)
    valid_negative = validate_prompt_text(
        negative_prompt, field_name="negative_prompt", allow_empty=True
    )
    return valid_prompt, valid_negative


def prepare_replay_prompts(
    provenance: Dict[str, Any],
    *,
    prompt_override: Optional[str] = None,
    negative_prompt_override: Optional[str] = None,
) -> Tuple[str, str]:
    """Extract replay prompts from v1/v2 PNG or JSON provenance without mutating original metadata.

    Original prompts in any language pass through verbatim without requiring an override.
    """
    eff = provenance.get("effective_prompts") if isinstance(provenance.get("effective_prompts"), dict) else {}
    legacy_prov = provenance.get("provenance") if isinstance(provenance.get("provenance"), dict) else {}
    raw_prompt = (
        prompt_override
        if prompt_override is not None
        else (
            eff.get("prompt_sent")
            or eff.get("prompt_raw")
            or legacy_prov.get("prompt_sent")
            or legacy_prov.get("prompt_raw")
            or provenance.get("prompt_sent")
            or provenance.get("prompt_raw")
            or ""
        )
    )
    raw_neg = (
        negative_prompt_override
        if negative_prompt_override is not None
        else (
            eff.get("negative_prompt")
            or legacy_prov.get("negative_prompt")
            or provenance.get("negative_prompt")
            or ""
        )
    )
    return validate_model_prompts(
        prompt=raw_prompt,
        negative_prompt=raw_neg,
        context="replay",
    )
