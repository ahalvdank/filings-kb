"""Deterministic grounding: does every number and date in a claim's attributes
appear in the claim's quoted excerpt?

Decimal throughout, never float. Library code: Phase C reuses it as a gate.

Matching rules:
- Sign is not checked: numbers compare by absolute value (tables print negatives as "(43)" or after
  a dash that folds into a minus sign, so sign carries no grounding signal).
- An excerpt number E grounds attribute number A when A == E * scale for a scale
  the excerpt allows, or, when E * scale has scale > 1 (the excerpt states a
  rounded figure such as "$3.5 billion"), when A rounded to the significant
  digits of E as written equals E * scale. A rounded attribute is never
  grounded by a more precise excerpt figure.
- A bare year in [1900, 2100] is a date. Years in ``exempt_years`` (the claim's
  filing fiscal and filing years) need no support. A year attribute is also
  accepted when the excerpt carries the same digits as a number (e.g. "1,950").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal, InvalidOperation

_CTX = Context(prec=60)

_SCALE_WORDS = {
    "thousand": Decimal(10) ** 3,
    "million": Decimal(10) ** 6,
    "billion": Decimal(10) ** 9,
    "trillion": Decimal(10) ** 12,
    "k": Decimal(10) ** 3,
    "m": Decimal(10) ** 6,
    "b": Decimal(10) ** 9,
}
_TABLE_UNITS = {
    "thousands": Decimal(10) ** 3,
    "millions": Decimal(10) ** 6,
    "billions": Decimal(10) ** 9,
}

_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("january", "jan"), ("february", "feb"), ("march", "mar"),
            ("april", "apr"), ("may",), ("june", "jun"), ("july", "jul"),
            ("august", "aug"), ("september", "sep", "sept"),
            ("october", "oct"), ("november", "nov"), ("december", "dec"),
        ],
        start=1,
    )
    for m in names
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4}

_YEAR = r"(?:19|20)\d{2}"
_FULL_DATE_MDY = re.compile(rf"(?<![A-Za-z])({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+({_YEAR})(?!\d)", re.I)
_FULL_DATE_DMY = re.compile(rf"(?<![\d\w])(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_RE})\.?,?\s+({_YEAR})(?!\d)", re.I)
_ISO_DATE = re.compile(rf"(?<![\d-])({_YEAR})-(\d{{2}})-(\d{{2}})(?![\d-])")
_SLASH_DATE = re.compile(rf"(?<![\d/])(\d{{1,2}})/(\d{{1,2}})/({_YEAR})(?![\d/])")
_MONTH_YEAR = re.compile(rf"(?<![A-Za-z])({_MONTH_RE})\.?,?\s+({_YEAR})(?!\d)", re.I)
_ISO_MONTH = re.compile(rf"(?<![\d-])({_YEAR})-(0[1-9]|1[0-2])(?![\d-])")
_QUARTER_Q = re.compile(rf"(?<![A-Za-z0-9])Q([1-4])[\s_]*(?:of\s+)?(?:fiscal[\s_]+|FY[\s_]*)?({_YEAR})(?!\d)", re.I)
_QUARTER_YEAR_FIRST = re.compile(rf"(?<![\d-])({_YEAR})[-_ ]?Q([1-4])(?!\d)", re.I)
_QUARTER_WORD = re.compile(
    rf"(?<![A-Za-z])(first|second|third|fourth)\s+quarter(?:\s+of)?\s+(?:fiscal\s+)?({_YEAR})(?!\d)", re.I
)
_YEAR_TOKEN = re.compile(
    rf"(?<![\d,.$\-])({_YEAR})(?![\d,]|\.\d|\s?%|\s*(?:thousand|million|billion|trillion)\b)", re.I
)

_NUMBER = re.compile(
    r"(?P<open>\()?(?P<neg>(?<![\w.])-)?(?P<dollar>\$)?\s?(?P<open2>\()?"
    r"(?<![A-Za-z_\d])"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<close>\))?"
    r"(?:\s*(?P<word>trillion|billion|million|thousand)\b|(?(dollar)(?P<abbr>[BMK])\b))?"
    r"(?P<pct>\s?%)?"
    r"(?![A-Za-z_\d]|[.,]\d|-[A-Za-z])",
    re.I,
)
# Rule-style identifiers such as "10b5-1": digits glued to letters are not numbers.
_GLUED_ID = re.compile(r"(?<![A-Za-z0-9_])\d+[A-Za-z]\d+(?:-\d+)*(?![A-Za-z0-9_])")


def _fold(text: str) -> str:
    """Fold quotes, dashes and NBSPs so equal figures compare equal."""
    return (
        text.replace("\xa0", " ")
        .translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                  "–": "-", "—": "-", "−": "-", "‒": "-"}))
    )


def _flatten(value: object) -> list[str | int | float | Decimal]:
    """Flatten an attribute value into scalars; booleans and None are dropped."""
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (int, float, Decimal, str)):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _flatten(v)]
    if isinstance(value, (list, tuple, set)):
        return [s for v in value for s in _flatten(v)]
    return [str(value)]


def _month_year(month: str, year: str) -> str:
    return f"{year}-{_MONTHS[month.lower()]:02d}"


def _scan_dates(text: str) -> tuple[list[str], str]:
    """Return (compound date ISO forms in order, text with those spans blanked).

    Bare years are left in the text; ``_year_tokens`` handles them.
    """
    found: list[tuple[int, str]] = []
    work = text

    def blank(m: re.Match[str], iso: str) -> str:
        found.append((m.start(), iso))
        return " " * (m.end() - m.start())

    def sub(pattern: re.Pattern[str], fn) -> None:
        nonlocal work
        work = pattern.sub(lambda m: blank(m, fn(m)), work)

    sub(_FULL_DATE_MDY, lambda m: f"{m[3]}-{_MONTHS[m[1].lower()]:02d}-{int(m[2]):02d}")
    sub(_FULL_DATE_DMY, lambda m: f"{m[3]}-{_MONTHS[m[2].lower()]:02d}-{int(m[1]):02d}")
    sub(_ISO_DATE, lambda m: f"{m[1]}-{m[2]}-{m[3]}")
    sub(_SLASH_DATE, lambda m: f"{m[3]}-{int(m[1]):02d}-{int(m[2]):02d}")
    sub(_QUARTER_Q, lambda m: f"Q{m[1]} {m[2]}")
    sub(_QUARTER_YEAR_FIRST, lambda m: f"Q{m[2]} {m[1]}")
    sub(_QUARTER_WORD, lambda m: f"Q{_ORDINALS[m[1].lower()]} {m[2]}")
    sub(_MONTH_YEAR, lambda m: _month_year(m[1], m[2]))
    sub(_ISO_MONTH, lambda m: f"{m[1]}-{m[2]}")
    found.sort()
    work = _GLUED_ID.sub(lambda m: " " * (m.end() - m.start()), work)
    return [iso for _, iso in found], work


def _year_tokens(text: str) -> list[str]:
    return [m[1] for m in _YEAR_TOKEN.finditer(text)]


def date_values(value: object) -> list[str]:
    """Every date in an attribute value, normalised.

    Forms: ``YYYY``, ``YYYY-MM``, ``YYYY-MM-DD``, ``Qn YYYY``.
    """
    out: list[str] = []
    for scalar in _flatten(value):
        if isinstance(scalar, str):
            isos, rest = _scan_dates(_fold(scalar))
            out.extend(isos)
            out.extend(_year_tokens(rest))
        elif isinstance(scalar, int) and 1900 <= scalar <= 2100:
            out.append(str(scalar))
    return out


@dataclass(frozen=True)
class _Num:
    """A number as written: value, scale applied, significant digits as written."""

    value: Decimal
    scale: Decimal
    sig_digits: int
    raw: Decimal = Decimal(0)
    pct: bool = False


def _sig_digits(literal: str) -> int:
    digits = literal.replace(",", "").replace(".", "").lstrip("0")
    return max(len(digits), 1)


def _scan_numbers(text: str) -> list[_Num]:
    """Numbers in text with explicit scale words applied. Negatives keep a sign."""
    out: list[_Num] = []
    for m in _NUMBER.finditer(text):
        literal = m["num"]
        if len(literal) > 1 and literal[0] == "0" and literal[1].isdigit():
            continue  # identifiers such as CUSIP 037833100, not quantities
        value = Decimal(literal.replace(",", ""))
        word = (m["word"] or m["abbr"] or "").lower()
        scale = _SCALE_WORDS.get(word, Decimal(1))
        parenthesised = bool((m["open"] or m["open2"]) and m["close"])
        negative = bool(m["neg"]) or parenthesised
        raw = value
        value = value * scale
        sign = -1 if negative else 1
        out.append(_Num(sign * value, scale, _sig_digits(literal), sign * raw, bool(m["pct"])))
    return out


def _year_numbers(text: str) -> list[_Num]:
    return [_Num(Decimal(y), Decimal(1), 4) for y in _year_tokens(text)]


def numeric_values(value: object) -> list[Decimal]:
    """Every number in an attribute value, scale applied; dates excluded.

    "$3.499 billion" -> 3499000000, "(43)" -> -43, "12%" -> 12. Bare years in
    [1900, 2100] and compound dates belong to ``date_values``.
    """
    out: list[Decimal] = []
    for scalar in _flatten(value):
        if isinstance(scalar, str):
            _, rest = _scan_dates(_fold(scalar))
            years = {m.start(1) for m in _YEAR_TOKEN.finditer(rest)}
            for m in _NUMBER.finditer(rest):
                if m.start("num") in years and not (m["word"] or m["abbr"]):
                    continue
                out.extend(n.value for n in _scan_numbers(m[0]))
        elif isinstance(scalar, int) and 1900 <= scalar <= 2100:
            continue
        else:
            try:
                out.append(Decimal(str(scalar)))
            except InvalidOperation:
                continue
    return out


def _table_scales(text: str, units_hint: str | None) -> list[Decimal]:
    haystack = f"{text} {units_hint or ''}".lower()
    scales = []
    for word, scale in _TABLE_UNITS.items():
        pattern = rf"\bin\s+{word}\b|\(\s*(?:\$\s*)?(?:in\s+)?{word}\b|\b{word}\s+of\s+(?:u\.s\.\s+)?dollars"
        if re.search(pattern, haystack) or (units_hint and word in units_hint.lower()):
            scales.append(scale)
    return scales


@dataclass(frozen=True)
class _Entry:
    value: Decimal
    rounded: bool
    sig_digits: int


def _excerpt_entries(excerpt: str, units_hint: str | None) -> tuple[list[_Entry], set[str]]:
    text = _fold(excerpt)
    isos, rest = _scan_dates(text)
    dates: set[str] = set()
    for iso in isos:
        dates.add(iso)
        if iso.startswith("Q"):
            dates.add(iso.split()[1])
        else:
            dates.add(iso[:4])
            if len(iso) == 10:
                dates.add(iso[:7])
    dates.update(_year_tokens(rest))

    table_scales = _table_scales(text, units_hint)
    entries: list[_Entry] = []
    for n in _scan_numbers(rest):
        # A word scale ("3.5 billion") is a stated rounding; plain numbers are exact.
        entries.append(_Entry(n.value, n.scale > 1, n.sig_digits))
        if n.scale > 1:
            entries.append(_Entry(n.raw, False, n.sig_digits))  # "11.2 million" also grounds 11.2
        if n.pct:
            entries.append(_Entry(n.value / 100, False, n.sig_digits))  # "4.5%" grounds 0.045
        if n.scale == 1:
            for s in table_scales:
                entries.append(_Entry(n.value * s, True, n.sig_digits))
    return entries, dates


def excerpt_values(excerpt: str, units_hint: str | None = None) -> tuple[set[Decimal], set[str]]:
    """Numbers and dates in an excerpt.

    Each number is also expanded by the table scales (x1e3, x1e6, x1e9) that the
    excerpt or ``units_hint`` announces ("in millions"). Dates also yield their
    month and year forms.
    """
    entries, dates = _excerpt_entries(excerpt, units_hint)
    return {e.value for e in entries}, dates


def _round_sig(value: Decimal, sig_digits: int) -> Decimal:
    if value == 0:
        return value
    quantum = Decimal(1).scaleb(value.adjusted() - sig_digits + 1)
    return value.quantize(quantum, rounding=ROUND_HALF_UP, context=_CTX)


def _number_grounded(attr: Decimal, entries: list[_Entry]) -> bool:
    a = abs(attr)
    for e in entries:
        target = abs(e.value)
        if a == target:
            return True
        if e.rounded and _round_sig(a, e.sig_digits) == target:
            return True
    return False


def ungrounded(
    attributes: dict,
    excerpt: str,
    *,
    exempt_years: set[int],
    units_hint: str | None = None,
    skip_keys: frozenset[str] = frozenset({"source"}),
) -> list[str]:
    """Attribute keys holding at least one number or date absent from the excerpt.

    ``skip_keys`` names provenance keys (e.g. "source") that hold identifiers,
    not claims about the excerpt, and are never checked.
    """
    entries, dates = _excerpt_entries(excerpt, units_hint)
    excerpt_numbers = {abs(e.value) for e in entries}
    exempt = {str(y) for y in exempt_years}
    flagged: list[str] = []
    for key, value in attributes.items():
        if key in skip_keys:
            continue
        missing = False
        for d in date_values(value):
            if d in dates or d in exempt:
                continue
            if len(d) == 4 and Decimal(d) in excerpt_numbers:
                continue
            missing = True
            break
        if not missing:
            missing = any(not _number_grounded(n, entries) for n in numeric_values(value))
        if missing:
            flagged.append(key)
    return flagged
