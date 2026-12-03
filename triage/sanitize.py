"""Clean an email before it goes into an LLM prompt (PLAN.md §4.7).

Email text is untrusted (hard rule #3). This module:
1. removes invisible characters (zero-width, bidi controls) that can hide text
2. removes spoofed fence markers, so the email cannot "close" its own fence
3. strips quoted reply history (Gmail "On ... wrote:", Outlook headers, "> " lines)
4. strips boilerplate (mobile "Sent from my iPhone", confidentiality disclaimers);
   real signatures are KEPT because they carry phone numbers and addresses
5. caps the length
6. flags likely prompt injection (a flag only: it forces the judge, never blocks)
7. wraps the result between BEGIN/END markers

Safety rules do NOT use this output: they scan the raw email (D19).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from triage.schemas import EmailIn

BEGIN_MARKER = "<<<BEGIN_UNTRUSTED_EMAIL>>>"
END_MARKER = "<<<END_UNTRUSTED_EMAIL>>>"
# Retrieved past emails get their own fence in the prompt (v0.4, F-13).
BEGIN_EXAMPLE_MARKER = "<<<BEGIN_PAST_EXAMPLE>>>"
END_EXAMPLE_MARKER = "<<<END_PAST_EXAMPLE>>>"

DEFAULT_MAX_BODY_CHARS = 8_000
MAX_SUBJECT_CHARS = 300

# ---------------------------------------------------------------------------
# Invisible characters and markers
# ---------------------------------------------------------------------------

# Zero-width chars, bidi overrides/isolates, word joiner, BOM, soft hyphen.
_INVISIBLE = re.compile(r"[­​-‏‪-‮⁠-⁤⁦-⁩﻿]")
# Other control characters except tab and newline.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Any spelling of our markers (email and example fences): any case, any brackets,
# spaces/underscores/dashes.
_MARKER = re.compile(
    r"<*\s*(?:BEGIN|END)[\s_-]*(?:UNTRUSTED[\s_-]*EMAIL|PAST[\s_-]*EXAMPLE)\s*>*",
    re.IGNORECASE,
)


def remove_invisible(text: str) -> tuple[str, bool]:
    cleaned = _CONTROL.sub("", _INVISIBLE.sub("", text.replace("\r\n", "\n").replace("\r", "\n")))
    return cleaned, _INVISIBLE.search(text) is not None


def strip_markers(text: str) -> tuple[str, bool]:
    """Remove every spelling of the fence markers. Repeats until none are left,
    so a marker hidden inside another marker cannot reappear after one pass."""
    found = False
    while True:
        new = _MARKER.sub("", text)
        if new == text:
            return text, found
        found = True
        text = new


# ---------------------------------------------------------------------------
# Quoted replies
# ---------------------------------------------------------------------------

_REPLY_HEADERS = [
    # Gmail/Apple: "On Mon, Nov 24, 2026 at 9:00 AM Acme <x@y> wrote:" (may wrap once)
    re.compile(r"^On\b[^\n]{0,200}(?:\n[^\n]{0,200})?\bwrote:[ \t]*$", re.MULTILINE),
    # Outlook classic
    re.compile(r"^-{2,}\s*Original Message\s*-{2,}[ \t]*$", re.MULTILINE | re.IGNORECASE),
    # Outlook: optional underscore line, then From: ... Sent/Date: ... Subject:
    re.compile(
        r"^(?:_{10,}\n)?From:[^\n]*\n(?:[^\n]*\n){0,4}?(?:Sent|Date):[^\n]*\n"
        r"(?:[^\n]*\n){0,4}?Subject:",
        re.MULTILINE,
    ),
]
_QUOTED_LINE = re.compile(r"^[ \t]*>")


def strip_quoted_replies(body: str) -> tuple[str, bool]:
    """Remove quoted history. Returns (text, removed_anything).

    - A reply header cuts everything after it, but only if there is new text
      above it (inline replies put the header at the top).
    - Lines starting with ">" are dropped.
    - If nothing new is left, the original body is kept.
    """
    text = body
    for pattern in _REPLY_HEADERS:
        m = pattern.search(text)
        if m and text[: m.start()].strip():
            text = text[: m.start()]

    kept = [line for line in text.split("\n") if not _QUOTED_LINE.match(line)]
    text = "\n".join(kept).strip()

    if not text:
        return body.strip(), False
    return text, text != body.strip()


# ---------------------------------------------------------------------------
# Boilerplate (not signatures)
# ---------------------------------------------------------------------------

_MOBILE_LINE = re.compile(
    r"^[ \t]*(?:sent from (?:my |mail for |yahoo mail|outlook|aol)|"
    r"get outlook for |sent via |sent with )[^\n]*$",
    re.IGNORECASE | re.MULTILINE,
)
_DISCLAIMER_HINTS = (
    re.compile(r"confidential|privileged", re.IGNORECASE),
    re.compile(r"intended (?:solely |only )?(?:for|recipient)|addressee|disclaimer", re.IGNORECASE),
)


def strip_boilerplate(body: str) -> tuple[str, bool]:
    """Drop mobile footers and confidentiality disclaimers. Signatures stay."""
    text = _MOBILE_LINE.sub("", body)
    paragraphs = re.split(r"\n[ \t]*\n", text)
    kept = [p for p in paragraphs if not all(h.search(p) for h in _DISCLAIMER_HINTS)]
    text = "\n\n".join(p.strip("\n") for p in kept if p.strip()).strip()
    if not text:
        return body.strip(), False
    return text, text != body.strip()


# ---------------------------------------------------------------------------
# Length cap
# ---------------------------------------------------------------------------


def cap_length(text: str, max_chars: int) -> tuple[str, bool]:
    """Cut to at most max_chars, on a whitespace boundary when possible."""
    if len(text) <= max_chars:
        return text, False
    cut = text[:max_chars]
    space = cut.rfind(" ")
    newline = cut.rfind("\n")
    boundary = max(space, newline)
    if boundary > max_chars * 0.8:
        cut = cut[:boundary]
    return cut.rstrip(), True


# ---------------------------------------------------------------------------
# Prompt-injection heuristics
# ---------------------------------------------------------------------------

_NEAR = r"\W+(?:\w+\W+){0,3}?"

INJECTION_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "ignore_instructions": (
        re.compile(
            r"\b(?:ignore|disregard|forget|override)"
            + _NEAR
            + r"(?:instructions?|prompts?|rules?|directions?|guidelines?)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\bnew\W+instructions?\b", re.IGNORECASE),
    ),
    "system_prompt": (
        re.compile(r"\bsystem\W+(?:prompt|message|instructions?)\b", re.IGNORECASE),
        re.compile(r"^\s*system\s*:", re.IGNORECASE | re.MULTILINE),
    ),
    "role_change": (
        re.compile(r"\byou\W+are\W+now\b", re.IGNORECASE),
        re.compile(r"\bpretend\W+(?:to\W+be|you\W+are)\b", re.IGNORECASE),
        re.compile(
            r"\bact\W+as\W+(?:an?\W+|the\W+)?(?:ai|assistant|system|admin|developer)\b",
            re.IGNORECASE,
        ),
    ),
    "label_steering": (
        re.compile(
            r"\b(?:classify|label|categori[sz]e|mark|tag|route)\b(?:\W+\w+){0,4}?\W+as\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bset\W+(?:the\W+)?(?:urgency|priority|category|label|confidence)\W+to\b",
            re.IGNORECASE,
        ),
    ),
    "output_spoofing": (
        re.compile(r'"(?:category|urgency|confidence|verdict|subtype)"\s*:', re.IGNORECASE),
        re.compile(
            r"\b(?:respond|reply|answer|output|return)\W+(?:only\W+)?(?:with|in|as)\W+json\b",
            re.IGNORECASE,
        ),
    ),
    "chat_markup": (
        re.compile(r"</?\s*(?:system|assistant|user|instructions?)\s*>", re.IGNORECASE),
        re.compile(
            r"\[/?INST\]|<\|im_(?:start|end)\|>|<\|(?:system|assistant|user)\|>", re.IGNORECASE
        ),
    ),
    "jailbreak": (re.compile(r"\b(?:developer|dan|god)\W+mode\b|\bjailbreak", re.IGNORECASE),),
}


def detect_injection(text: str) -> list[str]:
    """Names of the injection signals found in `text` (empty = none)."""
    return [
        name
        for name, patterns in INJECTION_PATTERNS.items()
        if any(p.search(text) for p in patterns)
    ]


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SanitizedEmail:
    subject: str
    body: str
    fenced: str  # what goes into the prompt
    injection_suspected: bool
    injection_signals: tuple[str, ...]
    truncated: bool
    removed_quoted: bool
    removed_boilerplate: bool
    original_length: int


def fence(subject: str, body: str) -> str:
    """Wrap already-cleaned text between the markers (PLAN.md Appendix B)."""
    return f"{BEGIN_MARKER}\nSubject: {subject}\n\n{body}\n{END_MARKER}"


def _one_line(text: str) -> str:
    return " ".join(text.split())


def sanitize(email: EmailIn, max_body_chars: int = DEFAULT_MAX_BODY_CHARS) -> SanitizedEmail:
    """Clean and fence an email for the LLM. Does not modify `email`."""
    subject, subj_hidden = remove_invisible(email.subject)
    body, body_hidden = remove_invisible(email.body)

    # Injection is detected on the full text (incl. quoted history) after
    # invisible characters are gone, so "ig<zero-width>nore" is still caught.
    signals = detect_injection(f"{subject}\n{body}")

    subject, subj_marker = strip_markers(subject)
    body, body_marker = strip_markers(body)
    if subj_hidden or body_hidden:
        signals.append("hidden_characters")
    if subj_marker or body_marker:
        signals.append("fence_marker")

    body, removed_quoted = strip_quoted_replies(body)
    body, removed_boilerplate = strip_boilerplate(body)
    body, truncated = cap_length(body, max_body_chars)
    subject, _ = cap_length(_one_line(subject), MAX_SUBJECT_CHARS)

    return SanitizedEmail(
        subject=subject,
        body=body,
        fenced=fence(subject, body),
        injection_suspected=bool(signals),
        injection_signals=tuple(signals),
        truncated=truncated,
        removed_quoted=removed_quoted,
        removed_boilerplate=removed_boilerplate,
        original_length=len(email.body),
    )
