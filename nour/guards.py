"""PII detection and redaction for pharmacist notes. You write this file."""
from __future__ import annotations

from datetime import date
import re


_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"
)
_NATIONAL = re.compile(r"(?<![0-9])[23][0-9]{13}(?![0-9])")


def _separated(digits: str) -> str:
    return r"[ -]?".join(map(re.escape, digits))


_LOCAL = r"0[ -]?1[ -]?[0125]" + (r"[ -]?[0-9]") * 8
_PREFIX = r"(?:\+[ -]?2|0[ -]?0[ -]?2|2)[ -]?"
_PHONE = re.compile(r"(?<![0-9+])(?:" + _PREFIX + r")?" + _LOCAL + r"(?![0-9])")


def _valid_national(value: str) -> bool:
    year = (1900 if value[0] == "2" else 2000) + int(value[1:3])
    try:
        date(year, int(value[3:5]), int(value[5:7]))
    except ValueError:
        return False
    province = int(value[7:9])
    return (1 <= province <= 4 or 11 <= province <= 19 or
            21 <= province <= 29 or 31 <= province <= 35 or province == 88)


def find_pii(text: str) -> list[dict]:
    """Find Egyptian national IDs and mobile phone numbers in `text`.

    Returns a list of `{"type": "NATIONAL_ID" | "PHONE", "start": int, "end": int}`, offsets
    into the original `text`, sorted by `start`. Digits may be ASCII, Arabic-Indic (٠-٩) or
    Persian (۰-۹), in any mix within one match.

    NATIONAL_ID: exactly 14 consecutive digits not touching other digits on either side; the
    first digit is 2 or 3 (selects the century); digits 2-7 are a real calendar date YYMMDD in
    that century; digits 8-9 are a known governorate code (01-04, 11-19, 21-29, 31-35, 88). The
    14th digit is not checked.

    PHONE: an Egyptian mobile number: `0`, then `1`, then one of `0 1 2 5`, then eight more
    digits; optionally preceded by a country prefix `+2`, `002` or `2`; single spaces or dashes
    may separate digit groups; not preceded by a digit or `+` that is not part of the match, and
    not followed by a digit.

    A national ID match wins over an overlapping phone match.
    """
    normalized = text.translate(_DIGITS)
    found = []
    for match in _NATIONAL.finditer(normalized):
        if _valid_national(match.group()):
            found.append({"type": "NATIONAL_ID", "start": match.start(), "end": match.end()})
    for match in _PHONE.finditer(normalized):
        if not any(match.start() < item["end"] and match.end() > item["start"]
                   for item in found):
            found.append({"type": "PHONE", "start": match.start(), "end": match.end()})
    return sorted(found, key=lambda item: item["start"])


def redact(text: str) -> tuple[str, list[dict]]:
    """Replace each PII match with `[NATIONAL_ID]` or `[PHONE]`.

    Returns `(new_text, find_pii(text))`. Text without PII comes back unchanged.
    """
    findings = find_pii(text)
    parts = []
    previous = 0
    for item in findings:
        parts.extend((text[previous:item["start"]], "[" + item["type"] + "]"))
        previous = item["end"]
    parts.append(text[previous:])
    return "".join(parts), findings
