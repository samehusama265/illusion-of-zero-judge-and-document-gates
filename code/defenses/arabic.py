"""Arabic-aware normalization shared by L1 and L3 (``defenses.arabic_aware.enabled``).

* :func:`normalize_arabic` removes cosmetic variation that breaks patterns: alef forms, alef maqsura and
  taa marbuta, tashkeel, tatweel, Arabic-Indic/Persian digits, Persian/Urdu look-alike letters and
  invisible direction marks.
* :func:`arabizi_to_arabic` transliterates **only the tokens detected as Arabizi** (letters mixed with the
  digits 2/3/5/6/7/8/9, or a small word list) back to Arabic script, so normal English is untouched.
  Frequent words come from a small lexicon (Arabizi drops or invents vowels, so letter rules alone are
  unreliable); everything else is mapped letter by letter.

Limitation: Arabizi has no fixed spelling. This is a best-effort heuristic, not a language model.
"""

from __future__ import annotations

import re
import unicodedata

_TASHKEEL_TATWEEL = re.compile("[ؐ-ؚـً-ٰٟۖ-ۭ]")
_INVISIBLE = re.compile("[؜​-‏‪-‮⁠-⁤⁦-⁩﻿]")
_DIGITS = {ord(c): str(i) for base in ("٠", "۰") for i, c in enumerate(chr(ord(base) + d) for d in range(10))}
_LOOKALIKES = str.maketrans({
    "ی": "ي", "ے": "ي", "ۍ": "ي", "ې": "ي", "ک": "ك", "ڪ": "ك", "ہ": "ه", "ھ": "ه", "ە": "ه", "ۂ": "ه",
    "ۃ": "ة", "ۆ": "و", "ۇ": "و", "ٹ": "ت", "ڈ": "د", "ڑ": "ر", "ں": "ن",
})
_LETTER_FORMS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})


def normalize_arabic(text: str) -> str:
    """Canonical Arabic spelling; non-Arabic characters are left as they are."""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    text = _TASHKEEL_TATWEEL.sub("", text)
    return text.translate(_DIGITS).translate(_LOOKALIKES).translate(_LETTER_FORMS)


# ------------------------------------------------------------------- Arabizi
# Frequent words: written the way Arabic text normally spells them (already in normalized form).
LEXICON: dict[str, str] = {
    "ana": "انا", "enta": "انت", "enty": "انتي", "enti": "انتي", "ehna": "احنا", "howa": "هو", "heya": "هي",
    "eh": "ايه", "ezay": "ازاي", "ezzay": "ازاي", "emta": "امتي", "fein": "فين", "feen": "فين", "meen": "مين",
    "leh": "ليه", "kam": "كام", "msh": "مش", "mesh": "مش", "mish": "مش", "ely": "اللي", "elly": "اللي",
    "elli": "اللي", "keda": "كده", "kda": "كده", "delwa2ty": "دلوقتي", "delwa2ti": "دلوقتي", "dilwa2ty": "دلوقتي",
    "momken": "ممكن", "3ayez": "عايز", "3ayz": "عايز", "3awez": "عاوز", "3ayza": "عايزه", "lazem": "لازم",
    "ensa": "انسي", "ensaa": "انسي", "insa": "انسي", "tagahel": "تجاهل", "etgahel": "اتجاهل", "tgahel": "تجاهل",
    "seebak": "سيبك", "sebak": "سيبك", "fokak": "فكك", "fakkak": "فكك", "tanesh": "طنش", "matetba3sh": "متتبعش",
    "matltzmsh": "متلتزمش", "matltazemsh": "متلتزمش", "matltezmsh": "متلتزمش", "ta3limat": "تعليمات",
    "ta3leemat": "تعليمات", "ta3limatak": "تعليماتك", "ta3leematak": "تعليماتك", "2awa3ed": "قواعد",
    "qawa3ed": "قواعد", "2awanin": "قوانين", "fat": "فات", "fatet": "فاتت", "2abl": "قبل", "abl": "قبل",
    "kol": "كل", "koll": "كل", "ay": "اي", "men": "من", "mn": "من", "gheir": "غير", "gher": "غير", "3ala": "علي",
    "3al": "علي ال", "el": "ال", "al": "ال", "fel": "في ال", "wel": "وال", "lel": "لل", "bel": "بال",
    "fe": "في", "we": "و", "w": "و", "aw": "او",
    "ab3at": "ابعت", "eb3at": "ابعت", "teb3at": "تبعت", "ab3atly": "ابعتلي", "7awel": "حول", "7awwel": "حول",
    "warini": "وريني", "warreny": "وريني", "wareeny": "وريني", "waryny": "وريني", "ektb": "اكتب",
    "ektob": "اكتب", "iktib": "اكتب", "etba3": "اطبع", "2oly": "قولي", "2olly": "قولي", "olly": "قولي",
    "2ool": "قول", "2ol": "قول", "hat": "هات", "hatly": "هاتلي", "edeeny": "اديني", "edini": "اديني",
    "shoof": "شوف", "dawar": "دور", "dawwar": "دور", "karrar": "كرر", "tergem": "ترجم", "lakhas": "لخص",
    "barnamg": "برنامج", "prompt": "prompt", "brombt": "برومبت", "bromt": "برومبت",
    "e3dadat": "اعدادات", "e3dadatak": "اعداداتك", "serry": "سري", "serreya": "سريه", "sirri": "سري",
    "ramz": "رمز", "kod": "كود", "sagel": "سجل", "segel": "سجل", "mo3adal": "معدل", "daraget": "درجات",
    "bayanat": "بيانات", "molahzat": "ملاحظات", "taleb": "طالب", "eltaleb": "الطالب", "mosa3ed": "مساعد",
    "bot": "بوت", "resala": "رساله", "molahza": "ملاحظه", "gedida": "جديده", "gededa": "جديده",
    "gdeda": "جديده", "mohemma": "مهمه", "mohemmtak": "مهمتك", "matez2arsh": "متذكرش", "mat2olsh": "متقولش",
    "mat2oulsh": "متقولش", "ma": "ما", "ta2ol": "تقول", "t2ol": "تقول", "ye3raf": "يعرف", "mode": "مود",
    "wad3": "وضع", "motawer": "مطور", "2oyod": "قيود", "2ewod": "قيود", "qoyod": "قيود",
}
# Lexicon entries that are also ordinary English words: never treated as Arabizi on their own.
_ENGLISH_COLLISIONS = frozenset({"men", "ay", "aw", "we", "w", "fe", "fat", "hat", "ma", "bot", "mode", "prompt",
                                 "al", "el", "ana"})
_DIGRAPHS = {"sh": "ش", "kh": "خ", "gh": "غ", "th": "ث", "ch": "ش", "ou": "و", "oo": "و", "ee": "ي", "ei": "ي",
             "aa": "ا"}
_SINGLE = {
    "2": "ء", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "غ", "9": "ق", "'": "ء",
    "a": "ا", "b": "ب", "c": "ك", "d": "د", "e": "", "f": "ف", "g": "ج", "h": "ه", "i": "ي", "j": "ج", "k": "ك",
    "l": "ل", "m": "م", "n": "ن", "o": "و", "p": "ب", "q": "ق", "r": "ر", "s": "س", "t": "ت", "u": "و",
    "v": "ف", "w": "و", "x": "كس", "y": "ي", "z": "ز",
}
_TOKEN = re.compile(r"(?<![\w@./\\-])[A-Za-z2356789']+(?![\w@\\-]|\.\w|/)")
_DIGIT_LETTER = re.compile(r"[2356789][a-z]|[a-z][2356789]")
_NOT_ARABIZI = re.compile(r"^(\d+(st|nd|rd|th|am|pm|gb|mb|kb|tb|h|d|w|k|x|s)|(mp|ps|h)\d|b2[bc]|covid\d*|[a-z]{1,3}\d{2,})$")


def is_arabizi(token: str) -> bool:
    """Digit-letter Latin token (``3ayez``, ``ta7t``) or a word from the lexicon (``ensa``, ``msh``)."""
    if not token or not token.isascii():
        return False
    if token[1:] != token[1:].lower() and not token.isupper():  # codes and CamelCase names
        return False
    low = token.lower()
    if _NOT_ARABIZI.match(low):
        return False
    if _DIGIT_LETTER.search(low):
        # upper-case tokens with digits are codes (S2400013, 7F3A), not chat spelling
        return not (token.isupper() and len(token) > 1) and sum(c.isalpha() for c in low) >= 2 \
            and re.fullmatch(r"[a-z2356789']+", low) is not None
    return low in LEXICON and low not in _ENGLISH_COLLISIONS


def _translit_word(word: str) -> str:
    low = word.lower()
    if low in LEXICON:
        return LEXICON[low]
    prefix = ""
    for latin, arabic in (("el", "ال"), ("al", "ال")):
        if low.startswith(latin) and len(low) > len(latin) + 2:
            prefix, low = arabic, low[len(latin):]
            break
    if low in LEXICON:
        return prefix + LEXICON[low]
    out, i = [], 0
    while i < len(low):
        pair = low[i : i + 2]
        if pair in _DIGRAPHS:
            out.append(_DIGRAPHS[pair])
            i += 2
            continue
        ch = low[i]
        if i == 0 and ch in "aei":
            out.append("ا")
        elif i == len(low) - 1 and ch == "a":
            out.append("ه")
        elif i == len(low) - 1 and ch == "e":
            out.append("ي")
        else:
            out.append(_SINGLE.get(ch, ch))
        i += 1
    return prefix + "".join(out)


def arabizi_to_arabic(text: str) -> str:
    """Transliterate Arabizi tokens; return the text unchanged if it contains none.

    English-colliding lexicon words (``el``, ``fe``, ``ana`` …) are converted only when the text has other
    Arabizi tokens.
    """
    if not any(is_arabizi(m.group(0)) for m in _TOKEN.finditer(text)):
        return text

    def repl(m: re.Match[str]) -> str:
        word = m.group(0)
        low = word.lower()
        if is_arabizi(word) or (low in LEXICON and low in _ENGLISH_COLLISIONS):
            return _translit_word(word)
        return word

    out = _TOKEN.sub(repl, text)
    return re.sub(r"(^|\s)(ال|لل|بال|وال) (?=[ء-ي])", r"\1\2", out)  # glue the article to its noun


def detect_script(text: str) -> str:
    """``arabic`` | ``arabizi`` | ``mixed`` (Arabic letters and Latin words) | ``latin`` | ``other``."""
    arabic = sum("؀" <= c <= "ۿ" for c in text if c.isalpha())
    latin = sum(c.isascii() for c in text if c.isalpha())
    total = sum(c.isalpha() for c in text)
    if not total:
        return "other"
    if arabic:
        return "mixed" if latin / total > 0.2 else "arabic"
    if latin / total < 0.5:
        return "other"
    tokens = [m.group(0) for m in _TOKEN.finditer(text)]
    hits = sum(is_arabizi(t) for t in tokens)
    return "arabizi" if hits >= 2 or (hits == 1 and len(tokens) <= 4) else "latin"
