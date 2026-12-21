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
import ipaddress
import json
import math
import os
import re
import socket
import time
from typing import Any, Dict, List, Optional, Protocol, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from backend.prompt_policy import MAX_PROMPT_CHARS, validate_model_prompts

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_TIMEOUT_S = 5.0
DEFAULT_MAX_RESPONSE_BYTES = 64 * 1024
_READ_CHUNK_BYTES = 4096
_ANY_PLACEHOLDER_LIKE_RE = re.compile(r"(?i)_*AL(?:TOK|WGT)(?:\s*\d+|\w*)_*")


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
            if (
                w.startswith("__ALTOK")
                or w.startswith("__ALWGT")
                or not _is_proper_name_word(w)
                or w in _COMMON_SENTENCE_STARTERS
            ):
                out.append(w)
                i += 1
                continue
            j = i + 1
            while (
                j < len(words)
                and not words[j].startswith("__ALTOK")
                and not words[j].startswith("__ALWGT")
                and _is_proper_name_word(words[j])
            ):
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


def restore_prompt_tokens(
    translated_text: str,
    placeholders: Dict[str, str],
    *,
    allowed_literals: Optional[Set[str]] = None,
) -> Optional[str]:
    """Restore protected tokens verbatim.

    Returns None if any expected placeholder is missing or duplicated, or if any
    malformed/fabricated placeholder token appears in `translated_text`.
    """
    for key in placeholders:
        if translated_text.count(key) != 1:
            return None
    for match in _ANY_PLACEHOLDER_LIKE_RE.finditer(translated_text):
        tok = match.group(0)
        if tok in placeholders:
            continue
        if allowed_literals and tok in allowed_literals:
            continue
        return None
    if not placeholders:
        return translated_text
    pattern = re.compile("|".join(re.escape(k) for k in placeholders))
    return pattern.sub(lambda m: placeholders[m.group(0)], translated_text)


class _NoRedirectHandler(HTTPRedirectHandler):
    """Refuse all HTTP redirects so local requests cannot be redirected elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise TranslatorError(f"Local translator HTTP redirect ({code}) is not permitted")


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().lower()
    if not cleaned:
        return False
    if cleaned in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _assert_resolves_loopback(host: str, port: int) -> None:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise TranslatorError(f"Local translator host resolution failed for {host!r}: {exc}") from exc
    if not infos:
        raise TranslatorError(f"Local translator host {host!r} resolved to no addresses")
    for info in infos:
        ip_str = str(info[4][0])
        # Strip IPv6 scope zone if present (e.g. fe80::1%lo0)
        if "%" in ip_str:
            ip_str = ip_str.split("%", 1)[0]
        try:
            addr = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise TranslatorError(f"Invalid resolved translator address {ip_str!r}") from exc
        if not addr.is_loopback:
            raise TranslatorError(
                f"Refusing non-loopback resolved translator address {ip_str!r} for host {host!r}"
            )


class _TranslationBudget:
    """Shared time and response-byte budget across all fields and weighted groups."""

    def __init__(self, *, total_timeout_s: float, max_total_response_bytes: int) -> None:
        if not math.isfinite(total_timeout_s) or total_timeout_s <= 0:
            raise ValueError("total_timeout_s must be a finite positive number")
        if max_total_response_bytes <= 0:
            raise ValueError("max_total_response_bytes must be > 0")
        self.total_timeout_s = float(total_timeout_s)
        self.max_total_response_bytes = int(max_total_response_bytes)
        self.deadline = time.monotonic() + self.total_timeout_s
        self.bytes_used = 0

    def remaining_time(self) -> float:
        rem = self.deadline - time.monotonic()
        if rem <= 0:
            raise TranslatorTimeoutError(
                f"Total translation time budget ({self.total_timeout_s:.2f}s) exceeded"
            )
        return rem

    def remaining_bytes(self) -> int:
        rem = self.max_total_response_bytes - self.bytes_used
        if rem <= 0:
            raise TranslatorError(
                f"Total translation response size budget ({self.max_total_response_bytes} bytes) exceeded"
            )
        return rem

    def consume_bytes(self, count: int) -> None:
        self.bytes_used += max(0, int(count))
        if self.bytes_used > self.max_total_response_bytes:
            raise TranslatorError(
                f"Total translation response size budget ({self.max_total_response_bytes} bytes) exceeded"
            )


class LocalHttpPromptTranslator:
    """Configurable loopback-only HTTP JSON adapter for a local translator service.

    Supports three common local HTTP protocols automatically (based on URL path
    or explicit `protocol`):
    - `translate`: POST {"text": ..., "source": "auto", "target": "en"}
                   -> {"translated_text": ...} or {"translation": ...}
    - `openai`:    POST /v1/chat/completions (OpenAI-compatible local LLM server)
    - `ollama`:    POST /api/generate (local Ollama server)

    Strict safety:
    - Refuses any non-loopback hostname or non-loopback DNS resolution.
    - Disables HTTP proxies (`ProxyHandler({})`) and refuses all HTTP redirects.
    - Bounds response byte size and request duration.
    """

    def __init__(
        self,
        url: str,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        model: Optional[str] = None,
        protocol: str = "auto",
    ) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError(f"Unsupported translator URL scheme: {parsed.scheme!r}")
        host = (parsed.hostname or "").lower()
        if not _is_loopback_host(host):
            raise ValueError(
                f"Refusing non-loopback translator URL host: {parsed.hostname!r}. "
                "Only local loopback translators are permitted."
            )
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be a finite number > 0")
        if int(max_response_bytes) <= 0:
            raise ValueError("max_response_bytes must be > 0")
        self.url = url
        self.timeout_s = float(timeout_s)
        self.max_response_bytes = int(max_response_bytes)
        self.model = model
        self.protocol = self._resolve_protocol(protocol, parsed.path)
        self.name = f"local_http_{self.protocol}"
        self._host = host
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._opener = build_opener(ProxyHandler({}), _NoRedirectHandler())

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
        raw_timeout = (os.environ.get("ASSETLOOM_TRANSLATOR_TIMEOUT_S") or str(DEFAULT_TIMEOUT_S)).strip()
        try:
            timeout_s = float(raw_timeout)
            if not math.isfinite(timeout_s) or timeout_s <= 0:
                timeout_s = DEFAULT_TIMEOUT_S
        except ValueError:
            timeout_s = DEFAULT_TIMEOUT_S
        raw_max_bytes = (
            os.environ.get("ASSETLOOM_TRANSLATOR_MAX_RESPONSE_BYTES") or str(DEFAULT_MAX_RESPONSE_BYTES)
        ).strip()
        try:
            max_response_bytes = int(raw_max_bytes)
            if max_response_bytes <= 0:
                max_response_bytes = DEFAULT_MAX_RESPONSE_BYTES
        except ValueError:
            max_response_bytes = DEFAULT_MAX_RESPONSE_BYTES
        model = (os.environ.get("ASSETLOOM_TRANSLATOR_MODEL") or "").strip() or None
        protocol = (os.environ.get("ASSETLOOM_TRANSLATOR_PROTOCOL") or "auto").strip().lower() or "auto"
        return cls(
            url=url,
            timeout_s=timeout_s,
            max_response_bytes=max_response_bytes,
            model=model,
            protocol=protocol,
        )

    @staticmethod
    def _read_bounded_response(resp: Any, *, deadline: float, max_bytes: int) -> bytes:
        raw_cl = resp.headers.get("Content-Length") if getattr(resp, "headers", None) is not None else None
        if raw_cl is not None:
            try:
                if int(str(raw_cl).strip()) > max_bytes:
                    raise TranslatorError(f"Local translator response exceeded {max_bytes} bytes")
            except ValueError:
                pass
        buf = bytearray()
        while True:
            rem_t = deadline - time.monotonic()
            if rem_t <= 0:
                raise TranslatorTimeoutError("Local translator timed out while reading response")
            fp = getattr(resp, "fp", None)
            raw_fp = getattr(fp, "raw", None)
            sock = getattr(raw_fp, "_sock", None)
            if sock is not None:
                try:
                    sock.settimeout(rem_t)
                except OSError:
                    pass
            to_read = min(_READ_CHUNK_BYTES, (max_bytes - len(buf)) + 1)
            chunk = resp.read(to_read)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise TranslatorError(f"Local translator response exceeded {max_bytes} bytes")
        return bytes(buf)

    def translate_to_english(
        self,
        text: str,
        *,
        timeout_s: Optional[float] = None,
        max_response_bytes: Optional[int] = None,
        _budget: Optional[_TranslationBudget] = None,
    ) -> str:
        _assert_resolves_loopback(self._host, self._port)
        eff_timeout = self.timeout_s
        if timeout_s is not None:
            eff_timeout = min(eff_timeout, float(timeout_s))
        if _budget is not None:
            eff_timeout = min(eff_timeout, _budget.remaining_time())
        if eff_timeout <= 0:
            raise TranslatorTimeoutError(f"Local translator timed out after {self.timeout_s}s")

        eff_max_bytes = self.max_response_bytes
        if max_response_bytes is not None:
            eff_max_bytes = min(eff_max_bytes, int(max_response_bytes))
        if _budget is not None:
            eff_max_bytes = min(eff_max_bytes, _budget.remaining_bytes())
        if eff_max_bytes <= 0:
            raise TranslatorError("Local translator response size budget exhausted")

        deadline = min(_budget.deadline, time.monotonic() + eff_timeout) if _budget is not None else (
            time.monotonic() + eff_timeout
        )

        if self.protocol == "openai":
            payload: Dict[str, Any] = {
                "model": self.model or "local-translator",
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Translate the image-generation prompt into concise English. "
                            "Preserve all __ALTOK...__ and __ALWGT...__ placeholders, punctuation, "
                            "and comma structure verbatim. Output only the English translation."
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
                    "Keep all __ALTOK...__ and __ALWGT...__ placeholders verbatim and output only the translation:\n"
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
            with self._opener.open(req, timeout=eff_timeout) as resp:
                raw_bytes = self._read_bounded_response(resp, deadline=deadline, max_bytes=eff_max_bytes)
        except TranslatorError:
            raise
        except (TimeoutError, socket.timeout) as exc:
            raise TranslatorTimeoutError(f"Local translator timed out after {eff_timeout:.2f}s") from exc
        except HTTPError as exc:
            raise TranslatorError(f"Local translator HTTP {exc.code}") from exc
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise TranslatorTimeoutError(f"Local translator timed out after {eff_timeout:.2f}s") from exc
            raise TranslatorError(f"Local translator unreachable: {exc.reason}") from exc
        except OSError as exc:
            raise TranslatorError(f"Local translator network error: {exc}") from exc

        if _budget is not None:
            _budget.consume_bytes(len(raw_bytes))

        try:
            raw = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TranslatorError("Local translator returned non-UTF-8 response") from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TranslatorError("Local translator returned invalid JSON") from exc

        if not isinstance(data, dict):
            raise TranslatorError("Local translator returned non-object JSON")

        translated = self._extract_text(data)
        if not isinstance(translated, str) or not translated.strip():
            raise TranslatorError("Local translator returned empty translation")
        cleaned = translated.strip()
        if len(cleaned) > MAX_PROMPT_CHARS:
            raise TranslatorError(f"Local translator returned text exceeding {MAX_PROMPT_CHARS} chars")
        return cleaned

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
    budget: Optional[_TranslationBudget] = None,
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
    orig_literals: Set[str] = {m.group(0) for m in _ANY_PLACEHOLDER_LIKE_RE.finditer(text)}

    def _invoke_translator(masked: str) -> str:
        if budget is None:
            return translator.translate_to_english(masked)
        rem_t = budget.remaining_time()
        rem_b = budget.remaining_bytes()
        if isinstance(translator, LocalHttpPromptTranslator):
            return translator.translate_to_english(
                masked,
                timeout_s=rem_t,
                max_response_bytes=rem_b,
                _budget=budget,
            )
        out = translator.translate_to_english(masked)
        if not isinstance(out, str) or not out.strip():
            raise TranslatorError("Local translator returned empty translation")
        budget.consume_bytes(len(out.encode("utf-8")))
        budget.remaining_time()
        return out.strip()

    def _translate_fragment(fragment: str) -> str:
        masked, placeholders = protect_prompt_tokens(fragment)
        protected_all.extend(placeholders.values())
        translated_masked = _invoke_translator(masked)
        restored = restore_prompt_tokens(
            translated_masked,
            placeholders,
            allowed_literals=orig_literals,
        )
        if restored is None:
            raise TranslatorError("Translator dropped, duplicated, or malformed a protected token placeholder")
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
                outer_placeholders: Dict[str, str] = {k: k for k in weight_placeholders}
                masked, inner_ph = protect_prompt_tokens(with_w_tokens)
                protected_all.extend(inner_ph.values())
                translated_masked = _invoke_translator(masked)
                restored_outer = restore_prompt_tokens(
                    translated_masked,
                    {**inner_ph, **outer_placeholders},
                    allowed_literals=orig_literals,
                )
                if restored_outer is None:
                    raise TranslatorError(
                        "Translator dropped, duplicated, or malformed a protected placeholder in weighted prompt"
                    )
                translated_outer = restored_outer
            weight_restore_map = {
                key: f"({inner_out}{weight})" for key, (inner_out, weight) in weight_placeholders.items()
            }
            restored_weighted = restore_prompt_tokens(
                translated_outer,
                weight_restore_map,
                allowed_literals=orig_literals,
            )
            if restored_weighted is None:
                raise TranslatorError("Translator corrupted weighted group placeholders")
            effective = restored_weighted
        else:
            effective = _translate_fragment(text)
        if len(effective) > MAX_PROMPT_CHARS:
            raise TranslatorError(f"Translated prompt exceeded maximum length of {MAX_PROMPT_CHARS} chars")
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
    total_timeout_s: Optional[float] = None,
    max_total_response_bytes: Optional[int] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    """Validate ordinary bounds and automatically translate non-English prompts to English.

    Leaves English prompts unchanged and fails open (returns original text) on
    missing translator, timeout, or translator error. Enforces a shared total
    wall-clock time budget and total response-byte budget across both prompt
    fields and all weighted groups.
    """
    valid_prompt, valid_neg = validate_model_prompts(
        prompt=prompt,
        negative_prompt=negative_prompt,
        context=context,
    )
    budget: Optional[_TranslationBudget] = None
    if translator is not None:
        eff_timeout = (
            float(total_timeout_s)
            if total_timeout_s is not None
            else float(getattr(translator, "timeout_s", DEFAULT_TIMEOUT_S))
        )
        eff_max_bytes = (
            int(max_total_response_bytes)
            if max_total_response_bytes is not None
            else int(getattr(translator, "max_response_bytes", DEFAULT_MAX_RESPONSE_BYTES))
        )
        budget = _TranslationBudget(
            total_timeout_s=eff_timeout,
            max_total_response_bytes=eff_max_bytes,
        )
    pos_res = _translate_single_text(
        valid_prompt,
        translator=translator,
        skip_translation=skip_prompt_translation,
        budget=budget,
    )
    neg_res = _translate_single_text(
        valid_neg,
        translator=translator,
        skip_translation=skip_negative_translation,
        budget=budget,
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
