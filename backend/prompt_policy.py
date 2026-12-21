"""Shared English-only prompt policy boundary for all AssetLoom image-model calls.

All prompts and negative prompts dispatched to image models (ComfyUI, Diffusers,
create, regenerate, inpaint, pose, batch, and replay) must pass through this
boundary.

Design guarantees:
- Zero external dependencies or translation APIs.
- Not an ASCII-only check: proper names with diacritics (e.g. "Lý Thường Kiệt",
  "Trưng Trắc", "Nguyễn Trãi", "Jeanne d'Arc", "José") are explicitly allowed.
- Never silently drops or mutates non-English user text; raises PromptLanguageError
  (subclass of ValueError) asking the caller for an English rewrite.
- Original legacy PNG and JSON metadata remain untouched and readable; replay
  requires an English rewrite only when dispatching to an image model.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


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


class PromptLanguageError(ValueError):
    """Raised when a prompt or negative_prompt sent to an image model is not written in English."""

    def __init__(self, message: str, *, field_name: str, reason: str, flagged_tokens: Optional[List[str]] = None) -> None:
        super().__init__(message)
        self.field_name = field_name
        self.reason = reason
        self.flagged_tokens = flagged_tokens or []


# Non-Latin script ranges that indicate non-English prompt text
_NON_LATIN_SCRIPT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("CJK", re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")),
    ("Japanese Kana", re.compile(r"[\u3040-\u30FF]")),
    ("Korean Hangul", re.compile(r"[\u1100-\u11FF\uAC00-\uD7AF]")),
    ("Cyrillic", re.compile(r"[\u0400-\u04FF]")),
    ("Arabic", re.compile(r"[\u0600-\u06FF]")),
    ("Devanagari", re.compile(r"[\u0900-\u097F]")),
    ("Thai", re.compile(r"[\u0E00-\u0E7F]")),
    ("Hebrew", re.compile(r"[\u0590-\u05FF]")),
    ("Greek", re.compile(r"[\u0370-\u03FF]")),
)

# Characters uniquely or strongly characteristic of Vietnamese orthography
_VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[ăâêôơưđĂÂÊÔƠƯĐ"
    r"ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỷỹỵ"
    r"ẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼẾỀỂỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỶỸỴ]"
)

# Common Vietnamese prose, art-direction, and negative-prompt words (all with diacritics
# to prevent collisions with English words; proper-name syllables are excluded).
_VIETNAMESE_PROSE_WORDS = {
    "tướng", "quân", "nhân", "vật", "cầm", "kiếm", "giáp", "áo", "nền", "trắng",
    "mờ", "nhòe", "mất", "chân", "chữ", "thừa", "không", "của", "với", "đang",
    "một", "người", "vũ", "khí", "màu", "đỏ", "vàng", "đồng", "bạc", "đứng",
    "đánh", "chém", "bắn", "đầu", "mặt", "mũ", "kiểu", "cách", "vẽ", "bóng",
    "viền", "dày", "mảnh", "ảnh", "hình", "chiến", "hiệp", "sĩ", "thủ", "phù",
    "hiệu", "ngực", "lưng", "cổ", "tạo", "sửa", "đổi", "thêm", "xóa", "bỏ",
    "xấu", "lỗi", "biến", "dạng", "dư", "thiếu", "nhiều", "toàn", "thân", "chỉ",
    "và", "hoặc", "nhưng", "trên", "dưới", "bên", "trái", "phải", "giữa", "trước",
    "đẹp", "sắc", "nét", "tiết", "tư", "thế", "hành", "động", "kỹ", "năng",
    "ứng", "rồng", "trống", "lục", "đen", "xám", "nâu", "tím", "hồng", "đội",
    "mặc", "đeo", "giương", "bị", "cắt", "bàn", "ngón", "biểu", "cảm", "giống",
    "như", "rất",
}

# Unaccented Vietnamese art/prompt phrases (require >= 2 distinct hits to avoid English collisions)
_UNACCENTED_VIETNAMESE_WORDS = {
    "tuong", "linh", "kiem", "giap", "nen", "trang", "khong", "nhan",
    "vat", "nhoe", "chan", "chu", "thua", "phong", "cach", "vien",
    "bong", "hinh", "anh", "toan", "than", "chien", "binh", "hiep", "cung",
    "tranh",
}

# High-signal non-English European art/prose words (excluding English words & common loanwords)
_EUROPEAN_STRONG_WORDS = {
    "guerrero", "guerreiro", "chevalier", "personaje", "personnage", "personagem",
    "armadura", "armure", "rüstung", "schwert", "hintergrund", "verschwommen",
    "borroso", "borrado", "flou", "espada", "dibujo", "krieger", "weiß",
    "schwarz", "vollkörper", "körper", "rostro", "visage", "pieds", "pies",
    "fondo", "fundo", "blanco", "branco", "blanc",
}

_EUROPEAN_FUNCTION_WORDS = {
    "avec", "sans", "dans", "pour", "une", "des", "les", "aux", "sur",
    "una", "los", "las", "para", "por",
    "mit", "ohne", "und", "der", "das", "ein", "eine", "auf",
    "sem", "com", "uma", "dos", "pelos",
}

# English loanwords with accents that are valid English text
_ALLOWED_ENGLISH_ACCENTED_WORDS = {
    "café", "naïve", "façade", "cliché", "résumé", "épée", "fiancé", "fiancée",
    "décor", "éclair", "protégé", "soignée", "tête", "vis-à-vis", "attaché",
    "matinée", "melee", "mêlée", "entrées", "entrée", "passé", "touché",
    "résumés", "clichés", "façades", "cafés", "épées", "doppelgänger",
    "über", "coöperate", "reënter",
}

_WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", re.UNICODE)


def _is_title_cased_proper_name(token: str) -> bool:
    """Return True if token looks like a capitalized proper name (e.g. 'Lý', 'Thường', 'José', "d'Arc")."""
    if not token:
        return False
    parts = re.split(r"['’-]", token)
    # e.g. "d'Arc" -> second part capitalized; "Lý" -> first char upper, rest lower
    for part in parts:
        if not part:
            continue
        if part[0].isupper() and (len(part) == 1 or part[1:].islower()):
            return True
    return False


def validate_english_model_prompt(
    text: Optional[str],
    *,
    field_name: str = "prompt",
    allow_empty: bool = False,
) -> str:
    """Validate that a prompt or negative_prompt sent to an image model is written in English.

    Proper names with diacritics are allowed. Known non-English text is rejected
    with a PromptLanguageError requesting an English rewrite (never silently dropped).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise PromptLanguageError(
            f"{field_name} is required and must be written in English.",
            field_name=field_name,
            reason="empty",
        )

    # 1. Reject non-Latin scripts immediately (CJK, Kana, Hangul, Cyrillic, Arabic, etc.)
    for script_name, pattern in _NON_LATIN_SCRIPT_PATTERNS:
        if pattern.search(cleaned):
            raise PromptLanguageError(
                f"{field_name} contains {script_name} text. All prompts sent to image models must be written in English "
                f"(proper names are allowed). Please rewrite {field_name} in English before generating.",
                field_name=field_name,
                reason=f"non_latin_script:{script_name}",
            )

    tokens = _WORD_RE.findall(cleaned)
    lower_tokens = [t.lower() for t in tokens]

    # 2. Detect Vietnamese prose while allowing Title-Cased proper names (e.g. "Lý Thường Kiệt")
    vn_flagged: List[str] = []
    for tok, low in zip(tokens, lower_tokens):
        if low in _ALLOWED_ENGLISH_ACCENTED_WORDS:
            continue
        if _VIETNAMESE_DIACRITIC_RE.search(tok):
            # Lowercase Vietnamese-diacritic words or known Vietnamese prose/stopwords are not proper names
            if low in _VIETNAMESE_PROSE_WORDS or not _is_title_cased_proper_name(tok):
                vn_flagged.append(tok)
        elif low in _VIETNAMESE_PROSE_WORDS and tok.islower():
            # Unaccented-looking token that still matched an exact Vietnamese word? (all entries above have accents or are Vietnamese-only)
            vn_flagged.append(tok)

    if vn_flagged:
        sample = ", ".join(vn_flagged[:5])
        raise PromptLanguageError(
            f"{field_name} appears to contain non-English (Vietnamese) instructions ({sample}). "
            f"All prompts sent to image models must be written in English (proper names like 'Lý Thường Kiệt' are allowed). "
            f"Please rewrite {field_name} in English before generating.",
            field_name=field_name,
            reason="vietnamese_prose",
            flagged_tokens=vn_flagged[:8],
        )

    # 2b. Unaccented Vietnamese prose (requires >= 2 Vietnamese-specific words to avoid English collisions)
    unaccented_vn_hits = [tok for tok, low in zip(tokens, lower_tokens) if low in _UNACCENTED_VIETNAMESE_WORDS]
    if len(set(t.lower() for t in unaccented_vn_hits)) >= 2:
        sample = ", ".join(unaccented_vn_hits[:5])
        raise PromptLanguageError(
            f"{field_name} appears to contain unaccented non-English (Vietnamese) text ({sample}). "
            f"All prompts sent to image models must be written in English (proper names are allowed). "
            f"Please rewrite {field_name} in English before generating.",
            field_name=field_name,
            reason="unaccented_vietnamese_prose",
            flagged_tokens=unaccented_vn_hits[:8],
        )

    # 3. Detect European non-English prose (Spanish, French, German, Portuguese)
    euro_strong = [
        tok for tok, low in zip(tokens, lower_tokens)
        if low in _EUROPEAN_STRONG_WORDS and low not in _ALLOWED_ENGLISH_ACCENTED_WORDS
    ]
    euro_func = [tok for tok, low in zip(tokens, lower_tokens) if low in _EUROPEAN_FUNCTION_WORDS]
    if euro_strong or len(set(t.lower() for t in euro_func)) >= 2:
        flagged = euro_strong or euro_func
        sample = ", ".join(flagged[:5])
        raise PromptLanguageError(
            f"{field_name} appears to contain non-English text ({sample}). "
            f"All prompts sent to image models must be written in English (proper names are allowed). "
            f"Please rewrite {field_name} in English before generating.",
            field_name=field_name,
            reason="non_english_latin_prose",
            flagged_tokens=flagged[:8],
        )

    return cleaned


def enforce_english_model_prompts(
    *,
    prompt: str,
    negative_prompt: str = "",
    context: str = "generation",
) -> Tuple[str, str]:
    """Shared boundary enforcing English-only prompts & negative prompts before image-model dispatch."""
    del context
    valid_prompt = validate_english_model_prompt(prompt, field_name="prompt", allow_empty=False)
    valid_negative = validate_english_model_prompt(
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

    If original legacy metadata contained non-English prompts and no English override
    is provided, raises PromptLanguageError asking for an English rewrite instead of
    silently dropping text.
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
            or ""
        )
    )
    raw_neg = (
        negative_prompt_override
        if negative_prompt_override is not None
        else (eff.get("negative_prompt") or legacy_prov.get("negative_prompt") or "")
    )
    return enforce_english_model_prompts(
        prompt=str(raw_prompt),
        negative_prompt=str(raw_neg),
        context="replay",
    )
