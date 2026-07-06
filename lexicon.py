"""Domain memory that makes OCR output smarter the longer the app is used.

The recognizer reads characters; this module supplies the *context* a human
mechanic brings: it knows the fleet's tail numbers, the part numbers off the
hardcards, the AD/task numbers in the requirement library, standard logbook
shorthand — and every correction a person has ever made. Raw OCR tokens are
snapped onto that vocabulary with an edit distance that charges classic OCR
confusions (0/O, 1/I, 5/S, 8/B...) almost nothing, so "N123A8" becomes
"N123AB" when N123AB is a tail we operate, while genuinely unknown strings are
left untouched.

Two kinds of memory, both already persistent in the database:

  * the **vocabulary** grows as aircraft, hardcard equipment, requirements and
    Veryon tasks are added — no training step, it is simply read at use time;
  * the **correction memory** (``ocr_corrections``) grows every time a human
    accepts a fixed transcription — the same misread is auto-suggested next
    time, before any fuzzy matching runs.

Pure standard library; deterministic; suggestions only. The human still
accepts the text — this narrows what they have to fix, it never overrules them.
"""

import re

import database

# Logbook / maintenance shorthand worth knowing even on an empty database.
AVIATION_TERMS = {
    "RTS", "IAW", "AD", "SB", "ASB", "ICA", "STC", "TCDS", "ATA", "AMM",
    "MSM", "SRM", "MEL", "MMEL", "INSP", "INSPECTED", "INSPECTION", "REPL",
    "REPLACED", "REMOVED", "INSTALLED", "OVERHAUL", "OVH", "REPAIRED",
    "SERVICED", "TESTED", "OPS", "CHECK", "CHECKED", "COMPLIED", "CW",
    "TSN", "TSO", "SMOH", "SNEW", "TT", "TTAF", "TACH", "HOBBS", "ACTT",
    "ANNUAL", "100HR", "HRS", "HOURS", "CYCLES", "LDG", "MO", "YR",
    "TORQUED", "SAFETIED", "LUBED", "LUBRICATED", "PN", "SN", "WO", "REF",
}

# Character pairs the per-glyph classifier genuinely struggles to tell apart.
# Substituting within a pair is nearly free, so distance reflects how likely a
# reading is to be *that* known word, not raw string difference.
_CONFUSABLE = (
    "0OQD", "1IL7", "2Z", "5S", "8B", "6G", "9g", "UV", "MN", "KX", "CG",
)
_CONFUSION_COST = 0.15


def _confusion_sets() -> dict:
    out: dict[str, set[str]] = {}
    for group in _CONFUSABLE:
        for ch in group:
            out.setdefault(ch.upper(), set()).update(group.upper())
    return out


_CONFUSIONS = _confusion_sets()


def _sub_cost(a: str, b: str) -> float:
    a, b = a.upper(), b.upper()
    if a == b:
        return 0.0
    if b in _CONFUSIONS.get(a, ()):
        return _CONFUSION_COST
    return 1.0


def distance(a: str, b: str, conf_a: list[float] | None = None) -> float:
    """Levenshtein distance with cheap substitutions for OCR confusables.

    ``conf_a`` optionally gives the recognizer's per-character confidence for
    ``a``: replacing or deleting a character the net was *unsure* about is
    nearly free, while overriding a confident read costs full price. That is
    what lets "N1Z3AB at 40% on the Z" reach N123AB while an identical string
    read confidently stays put.
    """
    if a == b:
        return 0.0

    def char_conf(i: int) -> float:
        if conf_a is None or i >= len(conf_a):
            return 1.0
        return max(0.0, min(1.0, conf_a[i]))

    la, lb = len(a), len(b)
    prev = [float(j) for j in range(lb + 1)]
    for i in range(1, la + 1):
        conf = char_conf(i - 1)
        del_cost = max(0.3, conf)
        cur = [prev[0] + del_cost] + [0.0] * lb
        for j in range(1, lb + 1):
            sub = _sub_cost(a[i - 1], b[j - 1])
            if sub > 0:
                # An uncertain read is easy to override, a confident one hard.
                sub = min(sub, max(_CONFUSION_COST, conf))
            cur[j] = min(
                prev[j] + del_cost,        # delete (drop a low-trust char)
                cur[j - 1] + 0.9,          # insert (segmentation missed one)
                prev[j - 1] + sub,         # substitute
            )
        prev = cur
    return prev[lb]


_TOKEN = re.compile(r"[A-Za-z0-9&/-]+")


def _tokens_of(text: str | None) -> list[str]:
    return _TOKEN.findall(text or "")


def build_vocabulary(db_path=database.DB_PATH) -> set[str]:
    """Everything the database currently knows that could appear in a logbook
    entry, uppercased: tails, serials, models, part numbers, equipment names,
    requirement/doc numbers, Veryon task codes, plus standard shorthand."""
    vocab = set(AVIATION_TERMS)

    def add(text):
        for t in _tokens_of(text):
            if len(t) >= 2:
                vocab.add(t.upper())

    for a in database.fetch_all("aircraft", db_path):
        add(a["tail_number"])
        add(a["serial_number"])
        add(a["model"])
        add(a["optional_equipment"])
        add(a["installed_parts"])
    for e in database.fetch_all("equipment_items", db_path):
        add(e["name"])
        add(e["part_number"])
    for r in database.fetch_all("requirements", db_path):
        add(r["doc_number"])
    for t in database.fetch_all("veryon_tasks", db_path):
        add(t["task_code"])
    for corrected in database.ocr_correction_map(db_path).values():
        add(corrected)
    return vocab


def snap_token(token: str, vocab: set[str],
               corrections: dict | None = None,
               max_rel: float = 0.15,
               confidences: list[float] | None = None) -> str:
    """Return the best correction for one OCR token, or the token unchanged.

    Order of authority: exact correction memory > already-known token >
    nearest vocabulary word within a length-relative distance budget.

    The budget (0.15/char) is deliberately only wide enough for *plausible
    misreads*: confusable substitutions (0/O, 5/S, ...) and characters the
    recognizer itself flagged as uncertain. A confidently-read, non-confusable
    character costs full price and will not fit — a confident "N123AX" stays
    "N123AX" even with N123AB in the fleet, because overriding a clear read is
    how silent errors get made. Short tokens (<3 chars) are never snapped.
    """
    corrections = corrections or {}
    if token in corrections:
        return corrections[token]
    up = token.upper()
    if up in vocab or len(token) < 3:
        return token

    budget = max(_CONFUSION_COST + 0.01, max_rel * len(token))
    best, best_d = None, budget
    for word in vocab:
        if abs(len(word) - len(token)) > 2:  # cheap pre-filter
            continue
        d = distance(up, word, conf_a=confidences)
        if d < best_d:
            best, best_d = word, d
    return best if best is not None else token


def suggest(text: str, db_path=database.DB_PATH) -> tuple[str, list[dict]]:
    """Apply memory + vocabulary snapping to a whole transcription.

    Returns the suggested text and the list of changes
    ``[{"from", "to"}, ...]`` so the UI can show its work. Whitespace and
    punctuation layout are preserved.
    """
    vocab = build_vocabulary(db_path)
    corrections = database.ocr_correction_map(db_path)
    changes: list[dict] = []

    def fix(match: re.Match) -> str:
        token = match.group(0)
        snapped = snap_token(token, vocab, corrections)
        if snapped != token:
            changes.append({"from": token, "to": snapped})
        return snapped

    return _TOKEN.sub(fix, text or ""), changes


def unmask(result: dict) -> str:
    """Rebuild a read's text using the recognizer's true best guesses.

    ``read -minconf`` masks low-confidence characters with '·' in the text
    view; the per-glyph list still carries the actual guess. The non-space
    characters of each line align 1:1 with that line's glyph entries, so this
    swaps every mask back for the model's best guess — a much better starting
    point for lexicon snapping and correction learning.
    """
    lines_out = []
    glyph_lines = result.get("glyphs") or []
    for li, line in enumerate(result.get("lines") or []):
        glyphs = glyph_lines[li] if li < len(glyph_lines) else []
        chars, gi = [], 0
        for ch in line:
            if ch.isspace():
                chars.append(ch)
                continue
            if gi < len(glyphs):
                chars.append(glyphs[gi].get("char") or ch)
            else:
                chars.append(ch)
            gi += 1
        lines_out.append("".join(chars))
    return "\n".join(lines_out)


def suggest_result(result: dict, db_path=database.DB_PATH) -> tuple[str, list[dict]]:
    """Confidence-aware version of :func:`suggest` for a full read result.

    Uses the recognizer's per-glyph confidences so snapping bends the
    characters the net was unsure of and respects the ones it was sure of.
    Falls back to plain text snapping when glyph data is missing.
    """
    glyph_lines = result.get("glyphs") or []
    if not glyph_lines:
        return suggest(result.get("text", ""), db_path)

    vocab = build_vocabulary(db_path)
    corrections = database.ocr_correction_map(db_path)
    changes: list[dict] = []
    out_lines = []
    for li, line in enumerate(unmask(result).split("\n")):
        glyphs = glyph_lines[li] if li < len(glyph_lines) else []
        # Confidence of the k-th non-space character of the line.
        confs = [float(g.get("confidence", 1.0)) for g in glyphs]

        # Walk tokens, tracking how many non-space chars precede each so the
        # token's confidence slice lines up with its characters.
        pos = 0          # index into confs (non-space chars so far)
        pieces = []
        last_end = 0
        for m in _TOKEN.finditer(line):
            gap = line[last_end:m.start()]
            pos += sum(1 for c in gap if not c.isspace())
            token = m.group(0)
            token_confs = confs[pos:pos + len(token)]
            snapped = snap_token(token, vocab, corrections,
                                 confidences=token_confs)
            if snapped != token:
                changes.append({"from": token, "to": snapped})
            pieces.append(gap)
            pieces.append(snapped)
            pos += len(token)
            last_end = m.end()
        pieces.append(line[last_end:])
        out_lines.append("".join(pieces))
    return "\n".join(out_lines), changes


def learn(raw_text: str, corrected_text: str,
          db_path=database.DB_PATH) -> int:
    """Mine an accepted human correction for token-level fixes and remember
    them. Returns how many token pairs were recorded.

    Tokens are aligned with difflib on the token sequences, so insertions and
    deletions don't shift every following pair onto the wrong partner.
    """
    import difflib

    raw_tokens = _tokens_of(raw_text)
    fixed_tokens = _tokens_of(corrected_text)
    if not raw_tokens or not fixed_tokens:
        return 0

    learned = 0
    matcher = difflib.SequenceMatcher(a=raw_tokens, b=fixed_tokens,
                                      autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op != "replace" or (a1 - a0) != (b1 - b0):
            continue  # only unambiguous 1:1 replacements are safe to learn
        for raw, fixed in zip(raw_tokens[a0:a1], fixed_tokens[b0:b1]):
            if (raw != fixed and len(raw) >= 2 and len(fixed) >= 2
                    and _plausible_correction(raw, fixed)):
                database.record_ocr_correction(raw, fixed, db_path)
                learned += 1
    return learned


def _plausible_correction(raw: str, fixed: str) -> bool:
    """True when raw -> fixed looks like an OCR misread, not a rewrite.

    A reviewer sometimes rewrites a whole phrase with the same token count;
    difflib then pairs unrelated words, and remembering those pairs would
    poison future suggestions. A genuine misread stays close under the
    confusion-weighted distance (swapped confusables and the odd dropped or
    doubled character), so anything further than ~40% of the token's length
    is treated as a rewrite and not learned.
    """
    budget = max(1.0, 0.4 * max(len(raw), len(fixed)))
    return distance(raw.upper(), fixed.upper()) <= budget
