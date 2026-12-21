"""Shared English-only prompt policy boundary for all AssetLoom image-model calls.

All prompts and negative prompts dispatched to image models (ComfyUI, Diffusers,
create, regenerate, inpaint, pose, batch, and replay) must pass through this
boundary.

Design guarantees:
- Zero external dependencies or translation APIs.
- Not an ASCII-only check: proper names with diacritics (e.g. "Lý Thường Kiệt",
  "Trưng Trắc", "Nguyễn Trãi", "Jeanne d'Arc", "José") and standard English
  accented loanwords (e.g. "café", "épée", "naïve") are explicitly allowed.
- Conservative positive check for clear English: rather than relying only on a
  language blocklist, prompts and comma-separated tag segments are checked for
  recognizable English vocabulary/morphology. When uncertain, the boundary asks
  the user for an English rewrite instead of silently dropping text.
- Original legacy PNG and JSON metadata remain untouched and readable; replay
  requires an English rewrite only when dispatching to an image model.

Documented limitations (zero-dependency heuristic):
- Because no external NLP library or translation service is used, English
  verification relies on a curated core English + 2D/3D game-art lexicon with
  basic English inflectional stemming.
- Valid but obscure English jargon or niche fantasy terms absent from the
  built-in lexicon may trigger a conservative rewrite request, especially in
  very short prompts or when two unrecognized words appear consecutively.
- A single isolated unaccented non-English word embedded inside a longer,
  otherwise clear English clause may slip through if it is not in the explicit
  non-English stopword list.
- Title-Cased proper names are permitted only when paired with clear English
  prompt instructions; a bare name with no English description is rejected as
  uncertain.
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
    """Raised when a prompt or negative_prompt sent to an image model is not clearly written in English."""

    def __init__(
        self,
        message: str,
        *,
        field_name: str,
        reason: str,
        flagged_tokens: Optional[List[str]] = None,
    ) -> None:
        super().__init__(message)
        self.field_name = field_name
        self.reason = reason
        self.flagged_tokens = flagged_tokens or []


# Non-Latin script ranges that immediately indicate non-English prompt text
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

# Any non-ASCII Latin diacritic character
_NON_ASCII_LATIN_RE = re.compile(r"[^\x00-\x7F]")

# Common Vietnamese prose, art-direction, and negative-prompt words (with diacritics)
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

# Unaccented Vietnamese art/prompt phrases (require >= 2 distinct hits)
_UNACCENTED_VIETNAMESE_WORDS = {
    "tuong", "linh", "kiem", "giap", "nen", "trang", "khong", "nhan",
    "vat", "nhoe", "chan", "chu", "thua", "phong", "cach", "vien",
    "bong", "hinh", "anh", "toan", "than", "chien", "binh", "hiep", "cung",
    "tranh",
}

# High-signal non-English European art/prose words (ES, FR, DE, PT, IT, NL)
_EUROPEAN_STRONG_WORDS = {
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
}

_EUROPEAN_FUNCTION_WORDS = {
    "avec", "sans", "dans", "pour", "une", "des", "les", "aux", "sur",
    "una", "los", "las", "para", "por", "con", "sin",
    "mit", "ohne", "und", "der", "das", "ein", "eine", "auf",
    "sem", "com", "uma", "dos", "pelos",
    "degli", "della", "dello", "delle", "nel", "nella", "sul", "sulla", "senza",
    "het", "een", "van", "met", "voor", "zonder", "naar", "uit", "op",
}

# English loanwords with accents that are valid English text
_ALLOWED_ENGLISH_ACCENTED_WORDS = {
    "café", "naïve", "façade", "cliché", "résumé", "épée", "fiancé", "fiancée",
    "décor", "éclair", "protégé", "soignée", "tête", "vis-à-vis", "attaché",
    "matinée", "melee", "mêlée", "entrées", "entrée", "passé", "touché",
    "résumés", "clichés", "façades", "cafés", "épées", "doppelgänger",
    "über", "coöperate", "reënter",
}

# Compact curated English core + 2D/3D game-art & image-prompt vocabulary
# used by the conservative positive English clarity check.
_ENGLISH_CORE_WORDS = frozenset(
    """
    a an the and or but nor for yet so of in on at to from by with without into onto
    over under above below between among through across around behind beside near inside
    outside against toward towards upon off out up down away back forward backward
    all both each every some any no none few many much more most other another such
    this that these those same exact full whole entire single solo multiple double
    is am are was were be been being have has had do does did will would shall should
    can could may might must keep maintain preserve stay remain look feel show
    i me my we us our you your he him his she her it its they them their who whom whose
    not only very too quite rather almost still just even also here there where when
    why how while during before after until since as like than

    one two three four five six seven eight nine ten zero half quarter pair
    first second third last next new old ancient antique medieval modern retro vintage
    future futuristic sci fi fantasy historical classic traditional royal imperial
    eastern western northern southern vietnamese chinese japanese korean asian european
    nordic celtic roman greek egyptian persian tribal mythic mythical legendary epic

    wide medium close shot view angle perspective camera framing zoom zoomed crop cropped
    margin margins space empty blank pure solid plain neutral flat clean crisp sharp
    clear readable distinct bold fine thin thick heavy light soft hard smooth rough
    subtle strong vivid vibrant bright dark dim pale deep rich muted warm cool high low
    small tiny little miniature compact big large tall short long slim slender bulky
    oversized giant huge massive narrow broad wide-angle vast isolated centered visible
    fully completely partially left right top bottom front side sides corner edge edges
    center middle upper lower inner outer curved straight rounded pointed sharp jagged
    mobile game video tabletop indie casual arcade strategy tactic tactical

    2d 3d hd 4k 8k ui ux rpg vfx cg cgi pbr sfx npc pvp pve
    art artwork illustration drawing sketch painting portrait concept design render
    sprite spritesheet sheet frame frames keyframe animation anim pose poses stance
    posture silhouette figure character hero heroine villain warrior fighter soldier
    knight paladin general commander captain archer ranger hunter assassin rogue thief
    mage wizard sorcerer witch druid cleric priest monk ninja samurai ronin viking
    pirate barbarian berserker guard guardian sentinel champion king queen prince
    princess emperor empress scholar sage merchant blacksmith villager peasant
    adventurer explorer elf dwarf orc goblin troll dragon phoenix griffin unicorn
    demon angel spirit ghost skeleton zombie vampire werewolf beast monster creature
    pet companion mount horse wolf lion tiger bear eagle hawk raven fox serpent snake

    style styled cel shaded shading painterly watercolor gouache ink inked lineart
    linework outline outlined contour chibi anime manga cartoon comic pixel pixelated
    vector isometric diorama miniature figurine statue bust icon badge emblem crest
    insignia symbol logo banner flag sigil seal card deck token avatar

    body full-body head face eyes eye brow mouth lips nose ear ears hair beard mustache
    braid ponytail neck shoulder shoulders chest torso waist hip hips arm arms elbow
    wrist hand hands finger fingers palm fist leg legs knee knees ankle foot feet toe
    toes boot boots shoe shoes sandal sandals back spine wing wings tail horn horns
    skin scale scales fur feather feathers claw claws fang fangs

    armor armour plate chainmail leather cloth fabric silk linen cotton wool velvet
    robe robes tunic cloak cape mantle hood cowl scarf sash belt buckle clasp pin
    strap straps vest coat jacket shirt pants trousers skirt dress gown boots gloves
    gauntlet gauntlets bracer bracers pauldron pauldrons greaves cuirass breastplate
    helmet helm crown tiara circlet hat cap mask visor eyepatch glasses earring
    necklace amulet pendant brooch gem jewel crystal pearl ring bracelet collar

    weapon weapons sword blade sabre saber katana dagger knife axe battleaxe hammer
    warhammer mace flail spear lance pike halberd glaive polearm staff wand rod scepter
    bow longbow crossbow arrow arrows quiver shield buckler gun rifle pistol cannon
    bomb scroll book tome grimoire lantern torch potion bottle flask pouch bag lute
    drum fan umbrella parasol whip chain hook scythe

    color colors colour colours palette tone hue tint shade monochrome grayscale
    white black gray grey silver gold golden bronze copper brass iron steel chrome
    red crimson scarlet maroon ruby rose pink magenta purple violet lavender indigo
    blue navy azure cobalt cyan teal turquoise aqua green emerald jade olive lime mint
    yellow amber ochre orange coral peach brown tan beige khaki ivory cream ebony

    action idle walk walking run running sprint jump jumping leap dodge roll dash
    attack attacking strike striking slash slashing swing swinging thrust stab shoot
    shooting aim aiming cast casting spell spellcasting skill magic channel channeling
    power energy activation activate signature weight shift impact salute command
    commanding natural naturally mid balance balanced reaction downward upward
    slump slumping lying lie drop dropping
    block blocking parry guard defend defensive hit hurt damage recoil recoiling stagger
    staggering knockback fall falling collapse collapsing defeat defeated death dead
    die dying kneel kneeling crouch crouching sit sitting stand standing lean leaning
    lunge lunging raise raised hold holding wield wielding grip gripping wear wearing
    ride riding fly flying float floating glow glowing shine shining burn burning
    victory celebrate celebration triumphant proud heroic alert combat ready battle
    dynamic static frozen calm neutral passive symmetric symmetrical asymmetric
    asymmetrical bent straight upright slouched fallen exhausted

    background backdrop scenery scene environment landscape studio floor ground wall
    sky cloud clouds sun moon star stars fire flame smoke mist fog dust spark sparks
    lightning ice frost snow water wave rain wind leaf leaves tree forest mountain
    rock stone wood wooden metal metallic glass crystal marble jade bone ivory
    shadow shadows cast drop highlight highlights rim lighting glow aura halo bloom
    reflection sheen gloss matte texture textured pattern patterned ornate decorative
    engraved embossed rustic weathered worn polished tattered torn frayed clean
    complex simple minimal detailed intricate dramatic cinematic

    quality lowres low-res blurry blur fuzzy hazy noisy grain grainy artifact artifacts
    jpeg compression pixelation distorted deformed malformed mutated ugly bad worst
    extra missing fused merged duplicate duplicated clone cloned amputated cut cutoff
    text watermark signature stamp border frame pedestal platform arch circle aura
    grid collage split panel panels multi multiple crowd nsfw nude gore
    blood cute expressive charming fierce stern stoic serious smiling angry determined
    noble regal graceful agile wild gentle mysterious
    keep same exact identity outfit gear prop props costume attire uniform
    test queued done changed sample demo era song
    """.split()
)

_SEGMENT_SPLIT_RE = re.compile(r"[,;|\n()]+")
_WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", re.UNICODE)
_ALNUM_TAG_RE = re.compile(r"^(?:\d+[a-zA-Z]+|[a-zA-Z]+\d+)$")


def _is_title_cased_proper_name(token: str) -> bool:
    """Return True if token looks like a capitalized proper name (e.g. 'Lý', 'Thường', 'José', "d'Arc")."""
    if not token:
        return False
    parts = re.split(r"['’-]", token)
    for part in parts:
        if not part:
            continue
        if part[0].isupper() and (len(part) == 1 or part[1:].islower()):
            return True
    return False


def _is_acronym_tag(token: str) -> bool:
    """Return True for short all-caps technical/style tags like UI, RPG, VFX, HD, SDXL."""
    return token.isupper() and 2 <= len(token) <= 6 and token.isascii()


def _is_recognized_english_subword(word: str) -> bool:
    """Return True if a single lowercase sub-word matches the English lexicon or basic English morphology."""
    if not word:
        return False
    if word in _ENGLISH_CORE_WORDS or word in _ALLOWED_ENGLISH_ACCENTED_WORDS:
        return True
    if _ALNUM_TAG_RE.match(word):
        return True
    # Strip possessive 's
    if word.endswith("'s") or word.endswith("’s"):
        stem = word[:-2]
        if stem in _ENGLISH_CORE_WORDS:
            return True
    # Basic English inflectional stemming against _ENGLISH_CORE_WORDS
    if len(word) > 3 and word.endswith("s") and word[:-1] in _ENGLISH_CORE_WORDS:
        return True
    if len(word) > 4 and word.endswith("es") and word[:-2] in _ENGLISH_CORE_WORDS:
        return True
    if len(word) > 4 and word.endswith("ies") and (word[:-3] + "y") in _ENGLISH_CORE_WORDS:
        return True
    if len(word) > 4 and word.endswith("ied") and (word[:-3] + "y") in _ENGLISH_CORE_WORDS:
        return True
    if len(word) > 4 and word.endswith("ed"):
        base = word[:-2]
        if base in _ENGLISH_CORE_WORDS or (base + "e") in _ENGLISH_CORE_WORDS:
            return True
        if len(base) >= 3 and base[-1] == base[-2] and base[:-1] in _ENGLISH_CORE_WORDS:
            return True
    if len(word) > 5 and word.endswith("ing"):
        base = word[:-3]
        if base in _ENGLISH_CORE_WORDS or (base + "e") in _ENGLISH_CORE_WORDS:
            return True
        if len(base) >= 3 and base[-1] == base[-2] and base[:-1] in _ENGLISH_CORE_WORDS:
            return True
    if len(word) > 4 and word.endswith("er"):
        base = word[:-2]
        if base in _ENGLISH_CORE_WORDS or (base + "e") in _ENGLISH_CORE_WORDS:
            return True
    if len(word) > 5 and word.endswith("est"):
        base = word[:-3]
        if base in _ENGLISH_CORE_WORDS or (base + "e") in _ENGLISH_CORE_WORDS:
            return True
    if len(word) > 4 and word.endswith("ly"):
        base = word[:-2]
        if base in _ENGLISH_CORE_WORDS:
            return True
        if base.endswith("i") and (base[:-1] + "y") in _ENGLISH_CORE_WORDS:
            return True
    return False


def _is_recognized_english_token(token: str) -> bool:
    """Return True if token (possibly hyphenated like 'cel-shaded' or 'full-body') is clear English."""
    low = token.lower()
    if low in _ENGLISH_CORE_WORDS or low in _ALLOWED_ENGLISH_ACCENTED_WORDS:
        return True
    if _is_acronym_tag(token):
        return True
    parts = [p for p in re.split(r"[-/]", low) if p]
    if not parts:
        return False
    return all(_is_recognized_english_subword(p) for p in parts)


def validate_english_model_prompt(
    text: Optional[str],
    *,
    field_name: str = "prompt",
    allow_empty: bool = False,
) -> str:
    """Validate that a prompt or negative_prompt sent to an image model is clearly written in English.

    Proper names with diacritics (e.g. 'Lý Thường Kiệt', 'José', "Jeanne d'Arc")
    and valid short English tags are allowed. Known non-English text or uncertain
    non-English/mixed clauses raise PromptLanguageError requesting an English rewrite
    (never silently dropped).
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
    if not tokens:
        raise PromptLanguageError(
            f"{field_name} does not contain recognizable English words. "
            f"Please rewrite {field_name} in English before generating.",
            field_name=field_name,
            reason="no_english_words",
        )
    lower_tokens = [t.lower() for t in tokens]

    # 2. Detect Vietnamese prose & any lowercase non-ASCII diacritic words (while allowing Title-Cased proper names & English loanwords)
    vn_flagged: List[str] = []
    diacritic_flagged: List[str] = []
    for tok, low in zip(tokens, lower_tokens):
        if low in _ALLOWED_ENGLISH_ACCENTED_WORDS:
            continue
        if _VIETNAMESE_DIACRITIC_RE.search(tok):
            if low in _VIETNAMESE_PROSE_WORDS or not _is_title_cased_proper_name(tok):
                vn_flagged.append(tok)
        elif _NON_ASCII_LATIN_RE.search(tok):
            if not _is_title_cased_proper_name(tok):
                diacritic_flagged.append(tok)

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

    if diacritic_flagged:
        sample = ", ".join(diacritic_flagged[:5])
        raise PromptLanguageError(
            f"{field_name} contains non-English accented words ({sample}). "
            f"All prompts sent to image models must be written in English (proper names with accents are allowed). "
            f"Please rewrite {field_name} in English before generating.",
            field_name=field_name,
            reason="non_english_lowercase_diacritic",
            flagged_tokens=diacritic_flagged[:8],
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

    # 3. High-signal European non-English prose (ES, FR, DE, PT, IT, NL)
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

    # 4. Conservative positive check for clear English (whole-prompt + per-segment mixed-text guard)
    total_recognized_en = 0
    total_unrecognized_lower = 0
    all_unrecognized: List[str] = []

    segments = [seg.strip() for seg in _SEGMENT_SPLIT_RE.split(cleaned) if seg.strip()]
    for seg in segments:
        seg_tokens = _WORD_RE.findall(seg)
        if not seg_tokens:
            continue
        seg_recognized = 0
        seg_unrecognized: List[str] = []
        consecutive_unrecognized = 0
        max_consecutive_unrecognized = 0

        for tok in seg_tokens:
            if _is_recognized_english_token(tok):
                seg_recognized += 1
                total_recognized_en += 1
                consecutive_unrecognized = 0
            elif _is_title_cased_proper_name(tok):
                # Title-Cased proper names (e.g. "Lý Thường Kiệt", "José", "Jeanne d'Arc")
                # do not count against English clarity unless the prompt has no English at all.
                consecutive_unrecognized = 0
            else:
                seg_unrecognized.append(tok)
                all_unrecognized.append(tok)
                total_unrecognized_lower += 1
                consecutive_unrecognized += 1
                if consecutive_unrecognized > max_consecutive_unrecognized:
                    max_consecutive_unrecognized = consecutive_unrecognized

        seg_content = seg_recognized + len(seg_unrecognized)
        if seg_content > 0:
            seg_ratio = seg_recognized / seg_content
            # Reject any segment with >= 2 consecutive unrecognized lowercase words (catches mixed clauses),
            # or a segment with lowercase words that is not clearly English (< 50% for 1-2 words, < 65% for 3+ words).
            min_seg_ratio = 0.50 if seg_content <= 2 else 0.65
            if max_consecutive_unrecognized >= 2 or seg_ratio < min_seg_ratio:
                sample = ", ".join(seg_unrecognized[:5])
                raise PromptLanguageError(
                    f"{field_name} contains a phrase that is not clearly English ({sample}). "
                    f"All prompts sent to image models must be written in clear English "
                    f"(short English tags and proper names with accents are allowed). "
                    f"Please rewrite {field_name} in English before generating.",
                    field_name=field_name,
                    reason="uncertain_or_mixed_segment",
                    flagged_tokens=seg_unrecognized[:8],
                )

    # Whole-prompt clarity check: must have at least 1 recognized English word and >= 65% recognized English
    total_content = total_recognized_en + total_unrecognized_lower
    if total_recognized_en == 0 or (total_content > 0 and (total_recognized_en / total_content) < 0.65):
        sample = ", ".join((all_unrecognized or tokens)[:5])
        raise PromptLanguageError(
            f"{field_name} could not be verified as clear English ({sample}). "
            f"All prompts sent to image models must be written in clear English "
            f"(short English tags and proper names with accents are allowed). "
            f"Please rewrite {field_name} in English before generating.",
            field_name=field_name,
            reason="uncertain_english",
            flagged_tokens=(all_unrecognized or tokens)[:8],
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
    return enforce_english_model_prompts(
        prompt=str(raw_prompt),
        negative_prompt=str(raw_neg),
        context="replay",
    )
