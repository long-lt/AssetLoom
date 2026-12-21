"""Configurable local-only automatic English prompt translation adapter.

Policy & guarantees:
- Built-in defaults and templates remain English.
- Original user positive and negative prompts are preserved untouched; effective
  prompts sent to image models are stored separately.
- Clear English input is left unchanged (0 translator calls).
- Protected tokens — prompt syntax (`<lora:...>`, `embedding:...`, `BREAK`,
  `#RRGGBB`, weighted `(phrase:1.2)` weights) and accented/Title-Cased proper
  names (`Lý Thường Kiệt`, `Trưng Trắc`, `Nguyễn Trãi`, `Jeanne d'Arc`, `José`)
  — are shielded across translation and restored verbatim.
- Fail-open: when no local translator is configured, or on timeout/error/corrupted
  placeholder, the original text is sent and the job is NEVER blocked.
- Loopback-only HTTP adapter: refuses non-loopback URLs so prompts are never
  dispatched to any external vendor, credentialed API, or paid service.
- Zero external dependencies and zero automatic downloads.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import socket
from typing import Any, Dict, List, Optional, Protocol, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from backend.prompt_policy import validate_model_prompts

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class TranslatorError(RuntimeError):
    """Raised when a local translator fails to return a valid translation."""


class TranslatorTimeoutError(TranslatorError):
    """Raised when a local translator exceeds its configured timeout."""


class PromptTranslator(Protocol):
    """Protocol for a local prompt translator adapter."""

    name: str

    def translate_to_english(self, text: str) -> str:
        """Translate `text` into English and return the translated string."""


@dataclass(frozen=True)
class TranslationOutcome:
    original_text: str
    effective_text: str
    translated: bool
    status: str
    protected_tokens: List[str] = field(default_factory=list)
    adapter: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original": self.original_text,
            "effective": self.effective_text,
            "translated": self.translated,
            "status": self.status,
            "protected_tokens": list(self.protected_tokens),
            "adapter": self.adapter,
            "error": self.error,
        }


# Non-Latin script ranges that clearly indicate non-English input
_NON_LATIN_RE = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF"  # CJK
    r"\u3040-\u30FF"  # Japanese Kana
    r"\u1100-\u11FF\uAC00-\uD7AF"  # Korean Hangul
    r"\u0400-\u04FF"  # Cyrillic
    r"\u0600-\u06FF"  # Arabic
    r"\u0900-\u097F"  # Devanagari
    r"\u0E00-\u0E7F"  # Thai
    r"\u0590-\u05FF"  # Hebrew
    r"\u0370-\u03FF]"  # Greek
)

_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")

_ALLOWED_ENGLISH_ACCENTED_WORDS = {
    "café", "naïve", "façade", "cliché", "résumé", "épée", "fiancé", "fiancée",
    "décor", "éclair", "protégé", "soignée", "tête", "vis-à-vis", "attaché",
    "matinée", "melee", "mêlée", "entrées", "entrée", "passé", "touché",
    "résumés", "clichés", "façades", "cafés", "épées", "doppelgänger",
    "über", "coöperate", "reënter",
}

_VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[ăâêôơưđĂÂÊÔƠƯĐ"
    r"ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỷỹỵ"
    r"ẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼẾỀỂỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỶỸỴ]"
)

_NON_ENGLISH_STRONG_WORDS = {
    # Vietnamese (accented prose)
    "tướng", "quân", "nhân", "vật", "cầm", "kiếm", "giáp", "áo", "nền", "trắng",
    "mờ", "nhòe", "mất", "chân", "chữ", "thừa", "không", "của", "với", "đang",
    "một", "người", "vũ", "khí", "màu", "đỏ", "vàng", "đồng", "bạc", "đứng",
    "đánh", "chém", "bắn", "đầu", "mặt", "mũ", "kiểu", "cách", "vẽ", "bóng",
    "viền", "dày", "mảnh", "ảnh", "hình", "chiến", "hiệp", "sĩ", "mặc", "cưỡi",
    "ngựa", "trường", "lụa", "xanh", "lục",
    # ES / FR / DE / PT / IT / NL strong words
    "guerrero", "guerreiro", "guerriero", "chevalier", "cavaliere", "ridder",
    "personaje", "personnage", "personagem", "personaggio",
    "armadura", "armure", "armatura", "rüstung", "harnas",
    "schwert", "espada", "spada", "zwaard",
    "hintergrund", "achtergrond", "sfondo", "fondo", "fundo",
    "verschwommen", "borroso", "borrado", "flou", "sfocato", "wazig",
    "dibujo", "krieger", "weiß", "schwarz", "vollkörper", "körper",
    "rostro", "visage", "pieds", "pies", "piedi", "voeten",
    "blanco", "branco", "blanc", "bianco", "witte", "zonder", "senza",
    "schaduw", "ombra", "tagliati", "afgesneden", "kwaliteit", "resolutie",
    "gouden", "zilveren", "figuur", "volledige", "complesso", "medievale",
    "emblema", "dorato", "petto", "cresta",
}

_NON_ENGLISH_FUNCTION_WORDS = {
    "avec", "sans", "dans", "pour", "une", "des", "les", "aux", "sur",
    "una", "los", "las", "para", "por", "con", "sin",
    "mit", "ohne", "und", "der", "das", "ein", "eine", "auf",
    "sem", "com", "uma", "dos", "pelos",
    "degli", "della", "dello", "delle", "nel", "nella", "sul", "sulla", "senza",
    "het", "een", "van", "met", "voor", "zonder", "naar", "uit", "op",
}

_UNACCENTED_VN_WORDS = {
    "tuong", "linh", "kiem", "giap", "nen", "trang", "khong", "nhan",
    "vat", "nhoe", "chan", "chu", "thua", "phong", "cach", "vien",
    "bong", "hinh", "anh", "toan", "than", "chien", "binh", "hiep",
}

_WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", re.UNICODE)

# Prompt syntax tokens that must never be altered by a translator
_SYNTAX_TOKEN_RE = re.compile(
    r"<[^<>]+>"  # <lora:name:0.8>, <hypernet:...>
    r"|embedding:[^\s,()\[\]]+"  # embedding:easynegative
    r"|\bBREAK\b"  # SDXL/ComfyUI BREAK keyword
    r"|#[0-9A-Fa-f]{6}\b"  # hex color codes
)

# Weighted prompt syntax: (inner phrase:1.25) -> translate inner, keep parentheses & weight
_WEIGHTED_GROUP_RE = re.compile(r"\(([^()]+?)(:\s*\d+(?:\.\d+)?)\)")

# Match candidate word spans (checked with exact Python `.isupper()` instead of broad Unicode ranges)
_CANDIDATE_SPAN_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*(?:\s+[^\W\d_]+(?:['’-][^\W\d_]+)*)*", re.UNICODE)

# Common English Title-Case words that should NOT be locked as proper names when starting a sentence
_COMMON_SENTENCE_STARTERS = {
    "Vietnamese", "Chinese", "Japanese", "Korean", "European", "General", "Knight",
    "Warrior", "Hero", "Heroine", "Archer", "Mage", "Scholar", "King", "Queen",
    "Full", "Wide", "Clean", "Flat", "Bold", "Soft", "Dark", "Light", "Bright",
    "No", "Not", "High", "Low", "Small", "Large", "Dynamic", "Static", "Triumphant",
    "Tướng", "Nhân", "Chiến", "Hiệp", "Cavaliere", "Guerriero", "Ridder", "Guerrero",
    "Chevalier", "Krieger",
}


def _is_title_cased(token: str) -> bool:
    if not token:
        return False
    for part in re.split(r"['’-]", token):
        if part and part[0].isupper() and (len(part) == 1 or part[1:].islower()):
            return True
    return False


def is_probably_english(text: str) -> bool:
    """Return True if `text` is already English (including English + accented proper names).

    Used to leave English prompts completely untouched without invoking any translator.
    """
    cleaned = text.strip()
    if not cleaned:
        return True
    # Strip prompt syntax tags before checking language
    probe = _SYNTAX_TOKEN_RE.sub(" ", cleaned)
    if _NON_LATIN_RE.search(probe):
        return False

    tokens = _WORD_RE.findall(probe)
    if not tokens:
        return True
    lower_tokens = [t.lower() for t in tokens]

    for tok, low in zip(tokens, lower_tokens):
        if low in _ALLOWED_ENGLISH_ACCENTED_WORDS:
            continue
        if low in _NON_ENGLISH_STRONG_WORDS:
            return False
        if _NON_ASCII_RE.search(tok) and not _is_title_cased(tok):
            return False
        if _VIETNAMESE_DIACRITIC_RE.search(tok) and low in _NON_ENGLISH_STRONG_WORDS:
            return False

    if len({low for low in lower_tokens if low in _UNACCENTED_VN_WORDS}) >= 2:
        return False
    if len({low for low in lower_tokens if low in _NON_ENGLISH_FUNCTION_WORDS}) >= 2:
        return False
    return True


def _should_protect_proper_name_span(span: str) -> bool:
    words = span.split()
    if not words:
        return False
    # If the span contains any non-ASCII character (e.g. "Lý Thường Kiệt", "José", "Trưng Trắc"),
    # strip a leading title/prose word like "General" or "Tướng" if present (handled separately).
    if len(words) == 1:
        return bool(_NON_ASCII_RE.search(words[0])) and words[0] not in _COMMON_SENTENCE_STARTERS
    # Multi-word span: protect if it has non-ASCII diacritics or "d'" (e.g. "Jeanne d'Arc")
    # and does not start with a generic prose starter.
    if words[0] in _COMMON_SENTENCE_STARTERS:
        return False
    if any(_NON_ASCII_RE.search(w) or "d'" in w or "d’" in w for w in words):
        return True
    return False


def _is_proper_name_word(word: str) -> bool:
    """Return True if a single word is Title-Cased (e.g. 'Lý', 'Thường', 'José', "d'Arc") using exact Unicode case."""
    if not word:
        return False
    parts = re.split(r"['’-]", word)
    if len(parts) == 2 and parts[0].lower() == "d" and parts[1] and parts[1][0].isupper():
        return True
    return word[0].isupper() and (len(word) == 1 or word[1:].islower())


def protect_prompt_tokens(text: str) -> Tuple[str, Dict[str, str]]:
    """Replace prompt syntax tokens and proper names with opaque placeholders before translation."""
    placeholders: Dict[str, str] = {}

    def _stash(raw: str) -> str:
        key = f"__ALTOK{len(placeholders)}__"
        placeholders[key] = raw
        return key

    masked = _SYNTAX_TOKEN_RE.sub(lambda m: _stash(m.group(0)), text)

    def _protect_names_in_run(match: re.Match[str]) -> str:
        words = match.group(0).split()
        out: List[str] = []
        i = 0
        while i < len(words):
            w = words[i]
            if w.startswith("__ALTOK") or not _is_proper_name_word(w) or w in _COMMON_SENTENCE_STARTERS:
                out.append(w)
                i += 1
                continue
            j = i + 1
            while j < len(words) and not words[j].startswith("__ALTOK") and _is_proper_name_word(words[j]):
                j += 1
            span_words = words[i:j]
            span = " ".join(span_words)
            if _should_protect_proper_name_span(span):
                out.append(_stash(span))
            else:
                out.extend(span_words)
            i = j
        return " ".join(out)

    masked = _CANDIDATE_SPAN_RE.sub(_protect_names_in_run, masked)
    return masked, placeholders


def restore_prompt_tokens(translated_text: str, placeholders: Dict[str, str]) -> Optional[str]:
    """Restore protected tokens verbatim. Returns None if any placeholder was lost/corrupted."""
    out = translated_text
    for key, original in placeholders.items():
        if key not in out:
            return None
        out = out.replace(key, original, 1)
    return out


class LocalHttpPromptTranslator:
    """Configurable loopback-only HTTP JSON adapter for a local translator service.

    Supports three common local HTTP protocols automatically (based on URL path
    or explicit `protocol`):
    - `translate`: POST {"text": ..., "source": "auto", "target": "en"}
                   -> {"translated_text": ...} or {"translation": ...}
    - `openai`:    POST /v1/chat/completions (OpenAI-compatible local LLM server)
    - `ollama`:    POST /api/generate (local Ollama server)

    Strict safety: refuses any non-loopback hostname so prompts never leave the machine.
    """

    def __init__(
        self,
        url: str,
        *,
        timeout_s: float = 5.0,
        model: Optional[str] = None,
        protocol: str = "auto",
    ) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError(f"Unsupported translator URL scheme: {parsed.scheme!r}")
        if (parsed.hostname or "").lower() not in LOOPBACK_HOSTS:
            raise ValueError(
                f"Refusing non-loopback translator URL host: {parsed.hostname!r}. "
                "Only local loopback translators are permitted."
            )
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        self.url = url
        self.timeout_s = float(timeout_s)
        self.model = model
        self.protocol = self._resolve_protocol(protocol, parsed.path)
        self.name = f"local_http_{self.protocol}"

    @staticmethod
    def _resolve_protocol(protocol: str, path: str) -> str:
        if protocol != "auto":
            return protocol
        low = path.lower()
        if low.endswith("/chat/completions"):
            return "openai"
        if low.endswith("/api/generate"):
            return "ollama"
        return "translate"

    @classmethod
    def from_env(cls) -> Optional["LocalHttpPromptTranslator"]:
        url = (os.environ.get("ASSETLOOM_TRANSLATOR_URL") or "").strip()
        if not url:
            return None
        raw_timeout = (os.environ.get("ASSETLOOM_TRANSLATOR_TIMEOUT_S") or "5.0").strip()
        try:
            timeout_s = float(raw_timeout)
        except ValueError:
            timeout_s = 5.0
        model = (os.environ.get("ASSETLOOM_TRANSLATOR_MODEL") or "").strip() or None
        protocol = (os.environ.get("ASSETLOOM_TRANSLATOR_PROTOCOL") or "auto").strip().lower() or "auto"
        return cls(url=url, timeout_s=timeout_s, model=model, protocol=protocol)

    def translate_to_english(self, text: str) -> str:
        if self.protocol == "openai":
            payload: Dict[str, Any] = {
                "model": self.model or "local-translator",
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Translate the image-generation prompt into concise English. "
                            "Preserve all __ALTOK...__ placeholders, punctuation, and comma structure verbatim. "
                            "Output only the English translation."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
            }
        elif self.protocol == "ollama":
            payload = {
                "model": self.model or "local-translator",
                "stream": False,
                "prompt": (
                    "Translate the following image prompt to concise English. "
                    "Keep all __ALTOK...__ placeholders verbatim and output only the translation:\n"
                    f"{text}"
                ),
            }
        else:
            payload = {"text": text, "source": "auto", "target": "en"}
            if self.model:
                payload["model"] = self.model

        req = Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except (TimeoutError, socket.timeout) as exc:
            raise TranslatorTimeoutError(f"Local translator timed out after {self.timeout_s}s") from exc
        except HTTPError as exc:
            raise TranslatorError(f"Local translator HTTP {exc.code}") from exc
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise TranslatorTimeoutError(f"Local translator timed out after {self.timeout_s}s") from exc
            raise TranslatorError(f"Local translator unreachable: {exc.reason}") from exc
        except OSError as exc:
            raise TranslatorError(f"Local translator network error: {exc}") from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TranslatorError("Local translator returned invalid JSON") from exc

        translated = self._extract_text(data)
        if not isinstance(translated, str) or not translated.strip():
            raise TranslatorError("Local translator returned empty translation")
        return translated.strip()

    def _extract_text(self, data: Dict[str, Any]) -> Optional[str]:
        if self.protocol == "openai":
            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                msg = choices[0].get("message") if isinstance(choices[0], dict) else None
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    return msg["content"]
            return None
        if self.protocol == "ollama":
            val = data.get("response")
            return val if isinstance(val, str) else None
        for key in ("translated_text", "translation", "text"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val
        return None


def _translate_single_text(
    text: str,
    *,
    translator: Optional[PromptTranslator],
    skip_translation: bool = False,
) -> TranslationOutcome:
    if not text.strip():
        return TranslationOutcome(
            original_text=text,
            effective_text=text,
            translated=False,
            status="empty",
        )
    if skip_translation:
        return TranslationOutcome(
            original_text=text,
            effective_text=text,
            translated=False,
            status="skipped_already_effective",
        )
    if is_probably_english(text):
        return TranslationOutcome(
            original_text=text,
            effective_text=text,
            translated=False,
            status="unchanged_english",
        )
    if translator is None:
        return TranslationOutcome(
            original_text=text,
            effective_text=text,
            translated=False,
            status="fallback_no_translator",
        )

    adapter_name = getattr(translator, "name", type(translator).__name__)
    protected_all: List[str] = []

    def _translate_fragment(fragment: str) -> str:
        masked, placeholders = protect_prompt_tokens(fragment)
        protected_all.extend(placeholders.values())
        translated_masked = translator.translate_to_english(masked)
        restored = restore_prompt_tokens(translated_masked, placeholders)
        if restored is None:
            raise TranslatorError("Translator dropped or altered a protected token placeholder")
        return restored

    try:
        # Handle weighted groups `(inner:1.2)` by preserving exact weight syntax while translating `inner`
        if _WEIGHTED_GROUP_RE.search(text):
            weight_placeholders: Dict[str, Tuple[str, str]] = {}

            def _stash_weight(match: re.Match[str]) -> str:
                key = f"__ALWGT{len(weight_placeholders)}__"
                inner = match.group(1)
                weight = match.group(2)
                inner_out = inner if is_probably_english(inner) else _translate_fragment(inner)
                weight_placeholders[key] = (inner_out, weight)
                protected_all.append(f"({weight})")
                return key

            with_w_tokens = _WEIGHTED_GROUP_RE.sub(_stash_weight, text)
            # Protect the weight placeholders as well when translating outer text
            if is_probably_english(re.sub(r"__ALWGT\d+__", " ", with_w_tokens)):
                translated_outer = with_w_tokens
            else:
                outer_placeholders: Dict[str, str] = {}
                for k in weight_placeholders:
                    outer_placeholders[k] = k
                masked, inner_ph = protect_prompt_tokens(with_w_tokens)
                protected_all.extend(inner_ph.values())
                translated_masked = translator.translate_to_english(masked)
                restored_outer = restore_prompt_tokens(translated_masked, {**inner_ph, **outer_placeholders})
                if restored_outer is None:
                    raise TranslatorError("Translator dropped a protected placeholder in weighted prompt")
                translated_outer = restored_outer
            for key, (inner_out, weight) in weight_placeholders.items():
                translated_outer = translated_outer.replace(key, f"({inner_out}{weight})", 1)
            effective = translated_outer
        else:
            effective = _translate_fragment(text)
    except TranslatorTimeoutError as exc:
        return TranslationOutcome(
            original_text=text,
            effective_text=text,
            translated=False,
            status="fallback_timeout",
            protected_tokens=protected_all,
            adapter=adapter_name,
            error=str(exc),
        )
    except Exception as exc:
        return TranslationOutcome(
            original_text=text,
            effective_text=text,
            translated=False,
            status="fallback_error",
            protected_tokens=protected_all,
            adapter=adapter_name,
            error=str(exc),
        )

    return TranslationOutcome(
        original_text=text,
        effective_text=effective,
        translated=(effective != text),
        status="translated" if effective != text else "unchanged_english",
        protected_tokens=protected_all,
        adapter=adapter_name,
    )


def translate_model_prompts(
    *,
    prompt: str,
    negative_prompt: Optional[str] = "",
    translator: Optional[PromptTranslator] = None,
    skip_prompt_translation: bool = False,
    skip_negative_translation: bool = False,
    context: str = "generation",
) -> Tuple[str, str, Dict[str, Any]]:
    """Validate ordinary bounds and automatically translate non-English prompts to English.

    Leaves English prompts unchanged and fails open (returns original text) on
    missing translator, timeout, or translator error.
    """
    valid_prompt, valid_neg = validate_model_prompts(
        prompt=prompt,
        negative_prompt=negative_prompt,
        context=context,
    )
    pos_res = _translate_single_text(
        valid_prompt,
        translator=translator,
        skip_translation=skip_prompt_translation,
    )
    neg_res = _translate_single_text(
        valid_neg,
        translator=translator,
        skip_translation=skip_negative_translation,
    )
    meta: Dict[str, Any] = {
        "applied": bool(pos_res.translated or neg_res.translated),
        "adapter": pos_res.adapter or neg_res.adapter,
        "prompt_status": pos_res.status,
        "negative_prompt_status": neg_res.status,
        "prompt_translated": pos_res.translated,
        "negative_prompt_translated": neg_res.translated,
        "protected_tokens": list(dict.fromkeys(pos_res.protected_tokens + neg_res.protected_tokens)),
    }
    if pos_res.error:
        meta["prompt_error"] = pos_res.error
    if neg_res.error:
        meta["negative_prompt_error"] = neg_res.error
    return pos_res.effective_text, neg_res.effective_text, meta
