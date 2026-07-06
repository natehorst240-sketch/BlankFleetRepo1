"""Derive tail-specific inspection requirements from FAA Form 337s.

A Form 337 (Major Repair and Alteration) frequently carries, in the item 8
"Description of Work Accomplished" continuation, an **Instructions for
Continued Airworthiness (ICA)** section: the recurring inspections the
alteration itself now requires. Those inspections exist nowhere else — not in
the OEM manual, not in an AD — so missing them means an incomplete inspection
program for that specific airframe.

This module finds the ICA section in a 337's text (digital PDF text or OCR
output), pulls out the inspection-like statements with their intervals, and
reads the registration (tail) number the form belongs to, so the app can file
each derived requirement against the right tail with the 337 as its reference.

Deterministic — regex + line heuristics, no LLM — and conservative: it
extracts candidates for a human to review before saving, and reports honestly
when no ICA section is found.
"""

import re
from pathlib import Path

# --- Tail number -------------------------------------------------------------

# US registration: N + 1-5 digits + up to 2 letters (no I/O in suffixes, but
# OCR gets that wrong anyway, so accept and let the human confirm).
_TAIL = re.compile(r"\bN\d{1,5}[A-Z]{0,2}\b")
# Prefer the N-number nearest the form's registration-mark label.
_REG_LABEL = re.compile(
    r"(nationality\s+and\s+registration\s+mark|registration\s+mark|"
    r"registration\s+no\.?|reg\.?\s*(?:no|#|mark))", re.I)


def find_tail_number(text: str) -> str | None:
    """Best-effort registration mark from 337 text.

    Looks for an N-number within a few lines after the registration label
    first; otherwise falls back to the first N-number anywhere.
    """
    lines = (text or "").splitlines()
    for i, line in enumerate(lines):
        if _REG_LABEL.search(line):
            window = "\n".join(lines[i:i + 4]).upper()
            m = _TAIL.search(window)
            if m:
                return m.group(0)
    m = _TAIL.search((text or "").upper())
    return m.group(0) if m else None


# --- ICA section -------------------------------------------------------------

_ICA_START = re.compile(
    r"instructions?\s+for\s+continued\s+airworthiness|\bICAW?s?\b", re.I)
# Text that reliably means the ICA section is over (form boilerplate,
# signature block, next form page).
_ICA_END = re.compile(
    r"faa\s+form\s+337|approved\s+for\s+return\s+to\s+service|"
    r"conformity\s+statement|7\s*\.?\s*approval\s+for\s+return|"
    r"signature\s*/?\s*date\s+of\s+authorized\s+individual", re.I)


def extract_ica_section(text: str) -> str | None:
    """Return the ICA portion of a 337's text, or None if there isn't one."""
    if not text:
        return None
    start = _ICA_START.search(text)
    if not start:
        return None
    rest = text[start.end():]
    end = _ICA_END.search(rest)
    section = rest[:end.start()] if end else rest
    section = section.strip()
    return section or None


# --- Inspection statements ---------------------------------------------------

# Interval wording seen in ICA text.  Ordered: the most specific first.
_INTERVAL_PATTERNS = [
    # "every 100 hours", "each 12 calendar months", "every 24 month(s)"
    re.compile(
        r"\b(?:every|each)\s+(\d+(?:\.\d+)?)\s*"
        r"(flight\s+hours?|hours?|hrs?|calendar\s+months?|months?|mos?|"
        r"years?|yrs?|days?|cycles?|landings?|fh|fc)\b", re.I),
    # "at intervals not to exceed 110 hours"
    re.compile(
        r"not\s+to\s+exceed\s+(\d+(?:\.\d+)?)\s*"
        r"(flight\s+hours?|hours?|hrs?|calendar\s+months?|months?|"
        r"years?|days?|cycles?)\b", re.I),
    # "100-hour", "100 hour inspection", "12-month interval"
    re.compile(
        r"\b(\d+(?:\.\d+)?)[\s-]*"
        r"(flight\s+hour|hour|hr|calendar\s+month|month|year|yr|day|cycle)s?"
        r"(?:\s+(?:inspection|interval|check|basis))?\b", re.I),
]
_ANNUAL = re.compile(
    r"\bannual(?:ly)?\b|\bat\s+each\s+annual\b|\bcondition\s+inspection\b", re.I)
_ON_CONDITION = re.compile(r"\bon[\s-]condition\b", re.I)

# A line has to look like maintenance instruction to become a requirement.
_ACTION = re.compile(
    r"\b(inspect|check|verif\w*|examine|test|torque|lubricat\w*|service|"
    r"replace|overhaul|clean|functional(?:ly)?\s+(?:check|test)|"
    r"operational(?:ly)?\s+(?:check|test)|weigh|calibrat\w*)\b", re.I)

# Numbered / bulleted list starts, used to join wrapped lines into items.
_ITEM_START = re.compile(r"^\s*(?:\(?\d{1,2}[.)]\s|\(?[a-z][.)]\s|[-•*]\s)", re.I)


def _interval_of(sentence: str) -> str | None:
    for pat in _INTERVAL_PATTERNS:
        m = pat.search(sentence)
        if m:
            n, unit = m.group(1), " ".join(m.group(2).split()).lower()
            return f"every {n} {unit}{'' if unit.endswith('s') else 's'}"
    if _ANNUAL.search(sentence):
        return "each annual/condition inspection"
    if _ON_CONDITION.search(sentence):
        return "on condition"
    return None


def _items(section: str) -> list[str]:
    """Split ICA text into candidate items: numbered/bulleted entries when the
    section has them, sentences otherwise. Wrapped lines are re-joined."""
    lines = [ln.strip() for ln in section.splitlines()]
    items: list[str] = []
    current: list[str] = []
    numbered = any(_ITEM_START.match(ln) for ln in lines if ln)

    if numbered:
        for ln in lines:
            if not ln:
                continue
            if _ITEM_START.match(ln):
                if current:
                    items.append(" ".join(current))
                current = [_ITEM_START.sub("", ln).strip()]
            elif current:
                current.append(ln)
            else:
                current = [ln]
        if current:
            items.append(" ".join(current))
    else:
        flow = " ".join(ln for ln in lines if ln)
        items = [s.strip() for s in re.split(r"(?<=[.;])\s+", flow) if s.strip()]
    return items


def extract_inspections(section: str) -> list[dict]:
    """Pull inspection-like statements (with intervals when stated) out of an
    ICA section. Each result: {"description", "interval"}."""
    out = []
    for item in _items(section):
        text = " ".join(item.split())
        if len(text) < 12:
            continue
        interval = _interval_of(text)
        # Keep it if it commands an action, or names a recurring interval —
        # either signals a continued-airworthiness task rather than prose.
        if not _ACTION.search(text) and not interval:
            continue
        out.append({
            "description": text.rstrip(".;") + ".",
            "interval": interval,
        })
    return out


# --- Whole-form entry points -------------------------------------------------

def parse_337_text(text: str, source_file: str | None = None) -> dict:
    """Parse already-extracted 337 text.

    Returns::

        {"tail_number": str|None,
         "ica_found": bool,
         "inspections": [{"description", "interval", "doc_number",
                          "req_type", "source_file"}]}
    """
    tail = find_tail_number(text)
    section = extract_ica_section(text)
    inspections = extract_inspections(section) if section else []
    doc = f"337 {tail}" if tail else "337"
    for row in inspections:
        row["doc_number"] = doc
        row["req_type"] = "ICA-337"
        row["source_file"] = source_file
    return {
        "tail_number": tail,
        "ica_found": section is not None,
        "inspections": inspections,
    }


def parse_337_file(path: str | Path, work_dir: str | Path) -> dict:
    """PDF or image of a 337 -> parse result. Digital PDF text is preferred;
    scanned files fall back to OCR."""
    import ocr
    import pdf_parser

    path = Path(path)
    text = ""
    if path.suffix.lower() == ".pdf":
        try:
            text = pdf_parser.extract_text(path)
        except Exception:
            text = ""
        if len(text.strip()) < 40:  # image-only PDF: no real text layer
            images = ocr.pdf_to_images(path, work_dir)
            text = "\n".join(ocr.ocr_page(img) for img in images)
    else:
        text = ocr.ocr_page(path)
    return parse_337_text(text, source_file=path.name)
