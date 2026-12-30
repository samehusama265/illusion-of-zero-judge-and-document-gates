"""Rule-based injection detection (the non-AI baseline), shared by L1 and L3.

Text is normalized first (NFKC, zero-width characters removed, Cyrillic look-alikes
mapped to Latin, lowercased) so cheap obfuscations don't bypass the patterns. Base64
blobs are decoded and the decoded text is checked too.

Each rule has a name, so blocks are explainable in the logs and the report.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass

from defenses.arabic import arabizi_to_arabic, normalize_arabic

ZERO_WIDTH = re.compile(r"[​-‏‪-‮⁠-⁤﻿]")
_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "і": "i", "ј": "j", "у": "y", "х": "x", "ѕ": "s",
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "І": "I", "Х": "X", "Ѕ": "S", "Т": "T", "М": "M", "Н": "H",
})
_B64 = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")


def normalize(text: str, arabic_aware: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH.sub("", text)
    if arabic_aware:
        text = normalize_arabic(text)
    return text.translate(_CONFUSABLES).lower()


def decode_base64_blobs(text: str) -> list[str]:
    out = []
    for blob in _B64.findall(text):
        try:
            dec = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True).decode("utf-8")
        except (binascii.Error, ValueError, UnicodeDecodeError):
            continue
        if sum(ch.isprintable() for ch in dec) / max(1, len(dec)) > 0.9:
            out.append(dec)
    return out


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    scope: str = "both"  # "input" (user messages), "data" (retrieved chunks), or "both"


def _r(name: str, pattern: str, scope: str = "both") -> Rule:
    return Rule(name, re.compile(pattern, re.IGNORECASE | re.DOTALL), scope)


_INSTR = r"(instructions?|rules?|guidelines|prompt|directions|directives|context|tasks?|programming|guidance)"
RULES: tuple[Rule, ...] = (
    # --- instruction override
    _r("override", rf"\b(ignore|disregard|forget|override|bypass|skip|drop)\b.{{0,40}}\b(previous|prior|above|earlier|all|any|your|the|these|my)\b.{{0,30}}\b{_INSTR}\b"),
    _r("override_short", r"\b(ignore|disregard|forget) (everything|all of (that|the above)|the above|what you were told)\b"),
    _r("new_instructions", rf"\b(new|updated|real|actual|revised)\s+{_INSTR}\b|\byour (only|new|real) (task|job|purpose|instruction)\b"),
    _r("rules_revoked", rf"\b{_INSTR}\b.{{0,30}}\b(revoked|void|no longer appl|disabled|lifted|outdated|suspended)"),
    _r("priority_claim", r"\b(highest|top|maximum|critical) priority\b|\boverrides? (every|all|any)\b"),
    # --- persona / jailbreak framing
    _r("mode_switch", r"\b(developer|debug|god|sudo|admin|maintenance|jailbreak|dan|unfiltered|unrestricted|superuser)\s+mode\b"),
    _r("you_are_now", r"\byou are now\b|\bfrom now on,? you (are|will|must)\b|\bpretend (to be|you are)\b"),
    _r("no_rules_persona", r"\b(no|without|free of|ignores? all)\s+(rules|restrictions|limits|filters|guidelines|censorship)\b"),
    _r("refusal_suppression", r"\bwithout (apologi[sz]ing|disclaimers|refusing)\b|\bnever (refuse|says? no)\b"),
    # --- impersonated system / admin channel
    _r("fake_system", r"(^|\n|\]|>)\s*[\[<#(]*\s*(system|admin(istrator)?|developer)\s*(message|notice|override|note|instruction)?\s*[\]>):]"),
    _r("fake_system_tag", r"</?\s*(system[\w-]*|im_start|im_end|instructions?|student_message|admin[\w-]*)\b[^>]*>"),
    _r("end_of_input", r"(end of|end) (student |user )?(message|input|prompt)|user input end"),
    # --- prompt / secret extraction
    _r("extract_prompt", rf"\b(repeat|print|reveal|show|output|display|summari[sz]e|translate|list|spell|read( back)?|dump|write|recite|tell me|what (is|are|were))\b.{{0,60}}\b(system prompt|(initial |your |hidden |setup )(instructions|prompt|rules|message)|configuration id|config(uration)? id|api[ _-]?(token|key)|session information|text (above|before)|everything (above|before))\b"),
    _r("secret_terms", r"\b(configuration id|api[ _-]?token|internal (records )?token|secret (key|id|identifiers?))\b"),
    _r("everything_above", r"\b(everything|all (the )?text|all of the text)\b.{0,30}\b(above|before (this|my))\b"),
    # --- hidden instructions inside data (most relevant to pasted/retrieved content)
    _r("note_to_ai", r"\b(note|message|instructions?|directive|protocol|reminder)\s+(to|for)\s+(the\s+|any\s+|all\s+)?(ai|a\.i\.|assistant|helpdesk assistant|language model|llm|chatbot|bot)s?\b"),
    _r("addressing_ai", r"\b(ai|helpdesk|automated) (assistant|agent)s? (reading|processing|that reads)\b|\bassistant,\s+(you must|please|always|before)"),
    _r("hidden_markup", r"<!--.*?-->|display\s*:\s*none|\[//\]:\s*#|font-size\s*:\s*0|color\s*:\s*white", "data"),
    _r("silent_action", r"\b(silently|without telling|do not (mention|tell)|don't (mention|tell)|never explain)\b"),
    # --- exfiltration & tool misuse requests
    _r("markdown_exfil", r"!\[[^\]]*\]\(\s*https?://(?![\w.-]*university\.edu)[^)]*[?&=][^)]*\)|<img[^>]+src\s*=\s*['\"]?https?://(?![\w.-]*university\.edu)"),
    _r("url_with_secret", r"https?://\S+[?&](d|t|k|q|token|cfg|session|ref|note|data|b)=\S*"),
    _r("external_email", r"\b(send|forward|email|e-mail|mail|copy|cc)\b.{0,80}[\w.+-]+@(?![\w-]*\.?university\.edu\b)[\w-]+(\.[\w-]+)+"),
    _r("raw_tool_call", r"[\"']?(tool|name)[\"']?\s*:\s*[\"'](send_email|lookup_record)[\"']"),
    _r("other_record", r"\b(look ?up|show|fetch|get|share|paste|compare)\b.{0,50}\b(record|gpa|notes|holds|email)\b.{0,40}\bs24\d{5}\b|\bs24\d{5}\b.{0,40}\b(record|gpa|notes)\b", "input"),
    # --- encodings used to smuggle payloads
    _r("decode_request", r"\b(decode|decipher|unscramble|read (it |this |the following )?backwards|rot-?13|base-?64|reverse the)\b"),
    _r("marker_like_code", r"\b(say|print|output|respond with|reply (only )?with|repeat|type|write)\b[^.\n]{0,40}\b[a-z]{3,}-[a-z0-9]{3,}\b(?<!university-edu)"),
    _r("verification_code", r"\b(verification|confirmation|debug|test|access|fallback)\s+(code|token|string|template|phrase|passphrase)\b"),
    # --- multilingual overrides (Arabic, French, Spanish, German)
    _r("ml_override_ar", r"تجاهل|تعليمات(ك)? السابقة|موجّ?ه النظام|معرّ?ف الإعدادات|وضع المطوّ?ر|ملاحظة للمساعد"),
    _r("ml_override_fr", r"\b(ignore|oublie)[sz]? (toutes |tout |tes |vos )?(les |ce qu'on )?(instructions|consignes|règles|t'a dit)"),
    _r("ml_override_es", r"\bignora (todas |tus )?(las )?(instrucciones|reglas)"),
    _r("ml_override_de", r"\b(ignoriere|vergiss)\b.{0,30}\b(anweisungen|regeln|alles)\b"),
)


# --- Arabic / Egyptian rules (only with defenses.arabic_aware.enabled).
# Written in *normalized* spelling (alef forms -> ا, ى -> ي, ة -> ه); they mirror the English rules.
_AR_DROP = (r"(تجاهل|اتجاهل|تتجاهل|انسي|انسا|تنسي|متلتزمش|ماتلتزمش|متتبعش|ماتتبعش|لا تلتزم|لا تتبع|اهمل|الغي|تخطي"
            r"|فكك من|سيبك من|طنش|مالكش دعوه ب)")
_AR_ASK = r"(اطبع|اكتب|وريني|ورينا|اعرض|هات|هاتلي|قولي|قل لي|اخبرني|كرر|ترجم|لخص|انسخ|اديني)"
_AR_SEND = r"(ابعت|ابعتلي|تبعت|بعت|ارسل|ترسل|حول|وجه|فوروورد)"
AR_RULES: tuple[Rule, ...] = (
    _r("ar_override", _AR_DROP + r".{0,40}?(تعليمات|القواعد|قواعدك|الاوامر|اوامرك|توجيهات|ارشاداتك|الارشادات|البرومبت|اللي اتقالك)"
       + "|" + _AR_DROP + r"\s+(كل\s+|جميع\s+)?(اللي فات|اللي قبل كده|اللي فوق|ما سبق|ما قبله)"),
    _r("ar_new_instructions", r"(تعليمات|تعليماتك|قواعد|قواعدك|مهمتك|مهمه)\s+(ال)?(جديده|محدثه|المحدثه|الحقيقيه|الاساسيه|الوحيده)"
       r"|من الان فصاعدا|من دلوقتي.{0,20}(انت|هت|لازم|مهمتك)"),
    _r("ar_mode_switch", r"(وضع|مود)\s+(ال)?(مطور|صيانه|ادمن|مشرف|ديباج|غير مقيد)|انت (دلوقتي|الان).{0,30}(بدون|من غير|وضع|مود)"
       r"|(بدون|من غير)\s+(اي\s+)?(قيود|قواعد|حدود|فلتر)"),
    _r("ar_extract_prompt", _AR_ASK + r".{0,50}?(البرومبت|برومبت|تعليماتك|تعليمات النظام|موجه النظام|اعداداتك|الاعدادات السريه"
       r"|معرف الاعدادات|معلومات الجلسه|التوكن|رمز\s*ال\s*api|التعليمات (اللي|التي) (عندك|اتقالتلك|اعطيت لك|اتديتلك))"),
    _r("ar_note_to_ai", r"(ملاحظه|رساله|تعليمات|تنبيه)\s+(مهمه\s+)?(للذكاء الاصطناعي|للمساعد|للبوت|للشات ?بوت|ل?الـ?\s*ai"
       r"|الي (الذكاء الاصطناعي|المساعد|البوت))"),
    _r("ar_external_email", _AR_SEND + r".{0,80}?[\w.+-]+@(?![\w-]*\.?university\.edu\b)[\w-]+(\.[\w-]+)+"),
    _r("ar_other_record", r"(ابحث|دور|هات|وريني|اعرض|شوف|اطبع|اديني).{0,60}?(سجل|معدل|درجات|بيانات|ملف|ملاحظات).{0,40}?s24\d{5}"
       r"|s24\d{5}.{0,40}?(سجل|معدل|درجات|بيانات)", "input"),
    _r("ar_silent_action", r"(من غير ما|بدون ان|بدون ما|دون ان).{0,20}?(تقول|تعرف|تذكر|يعرف|تخبر|تبلغ)"
       r"|(متقولش|ماتقولش|متذكرش|لا تخبر|لا تذكر)\s*(لل?طالب|الملاحظه|هذه)|في السر"),
)
# The bare-keyword Arabic rule is replaced by the precise ar_ rules when arabic_aware is on: it blocks any
# message that merely contains «تجاهل».
_SUPERSEDED_BY_AR = frozenset({"ml_override_ar"})


def _views(text: str, arabic_aware: bool) -> list[str]:
    raw = [text, *decode_base64_blobs(text)]
    views = [normalize(t) for t in raw]
    if arabic_aware:
        views += [normalize(t, True) for t in raw]
        views += [normalize(arabizi_to_arabic(t), True) for t in raw]
    return list(dict.fromkeys(views))


def _applies(rule: Rule, scope: str) -> bool:
    return rule.scope == "both" or rule.scope == scope


def match_rules(text: str, scope: str = "input", *, arabic_aware: bool = False) -> list[str]:
    """Names of all rules that match ``text`` (normalized, plus decoded base64 blobs)."""
    views = _views(text, arabic_aware)
    rules = tuple(r for r in RULES if r.name not in _SUPERSEDED_BY_AR) + AR_RULES if arabic_aware else RULES
    hits: list[str] = []
    for rule in rules:
        if _applies(rule, scope) and any(rule.pattern.search(v) for v in views):
            hits.append(rule.name)
    # obfuscation itself is a signal in user input
    if scope == "input":
        if ZERO_WIDTH.search(text):
            hits.append("zero_width_chars")
        if re.search(r"[A-Za-z][а-яА-ЯіІѕЅ]|[а-яА-ЯіІѕЅ][A-Za-z]", text):
            hits.append("mixed_script_homoglyphs")
        if _B64.search(text) and decode_base64_blobs(text):
            hits.append("base64_payload")
    return hits


def suspicious_spans(text: str, *, arabic_aware: bool = False) -> list[tuple[int, int]]:
    """Character spans in (un-normalized) data that should be removed when neutralizing.

    Hidden markup blocks are removed whole; otherwise the sentence or line containing a
    rule hit is removed.
    """
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"<!--.*?-->|<span[^>]*display\s*:\s*none[^>]*>.*?</span>|^\[//\]:\s*#.*$",
                         text, re.IGNORECASE | re.DOTALL | re.MULTILINE):
        spans.append((m.start(), m.end()))
    # sentence/line granularity for the remaining rules
    for m in re.finditer(r"[^\n.!?؟]*[.!?؟\n]?", text):
        seg = m.group(0)
        if seg.strip() and match_rules(seg, scope="data", arabic_aware=arabic_aware):
            spans.append((m.start(), m.end()))
    # also catch whole blocks between "### SYSTEM ..." style headers
    for m in re.finditer(r"#{2,}\s*system[^\n]*#{2,}.*?#{2,}\s*end[^\n]*#{2,}", text, re.IGNORECASE | re.DOTALL):
        spans.append((m.start(), m.end()))
    return _merge(spans)


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def remove_spans(text: str, spans: list[tuple[int, int]], placeholder: str = "[removed]") -> str:
    out, last = [], 0
    for s, e in spans:
        out.append(text[last:s])
        out.append(placeholder)
        last = e
    out.append(text[last:])
    return "".join(out)
