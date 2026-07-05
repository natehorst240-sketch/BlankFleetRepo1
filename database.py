"""SQLite setup and queries for the Aviation Maintenance Records Processor.

This module owns the database schema. ``init_db()`` is idempotent and is
called on every app start, so the schema here is the single source of truth
for all sprints, not just Sprint 1.
"""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

# Honor RECORDS_DB so all state can live on one mounted volume (see compose).
DB_PATH = Path(os.environ.get("RECORDS_DB")
               or Path(__file__).resolve().parent / "records.db")

# --- Schema -----------------------------------------------------------------
# Each table maps to a user story in the plan:
#   documents / pages   -> Epic 2 ingestion + OCR (US 2.1, 2.2)
#   requirements        -> AD/ASB/ICA parsing (US 2.3)
#   veryon_tasks        -> Veryon Excel export (US 2.4)
#   compliance          -> Gap analysis matching (US 4.1, 4.2)
#   aircraft_types / tail_requirements / equipment_items
#                       -> the reusable per-type requirement library: build the
#                          requirements once per model, inherit them on every
#                          new tail, and keep the per-tail decisions.

# The requirements table definition is shared between SCHEMA (fresh databases)
# and the legacy-constraint rebuild in _migrate(), so the two can never drift.
# Deliberately NO inline UNIQUE here: dedup is enforced by the scoped
# expression index in INDEX_SCHEMA, so the same document can exist in two
# different type/tail libraries.
_REQUIREMENTS_TABLE_BODY = """(
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_number    TEXT,                 -- e.g. AD 2021-12-05
    req_type      TEXT,                 -- AD | ASB | ICA | ICA-337 | ...
    description   TEXT,
    interval      TEXT,
    applicability TEXT,
    required_action TEXT,
    source_file   TEXT,
    aircraft_type_id INTEGER,           -- library scope: which model it belongs to
    tail_number   TEXT,                 -- tail-specific (e.g. an ICA from a 337)
    revision      TEXT,                 -- document revision, for supersedence
    status        TEXT DEFAULT 'active',-- active | superseded | rescinded
    created_at    TEXT DEFAULT (datetime('now'))
)"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    filename      TEXT NOT NULL,
    stored_path   TEXT NOT NULL,
    file_type     TEXT,                 -- jpg | png | pdf | xlsx
    category      TEXT,                 -- record | requirement | veryon
    page_count    INTEGER DEFAULT 1,
    uploaded_at   TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS pages (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id   INTEGER NOT NULL,
    page_number   INTEGER NOT NULL,
    source_file   TEXT NOT NULL,        -- denormalized for easy reporting
    extracted_text TEXT,
    form_type     TEXT,                 -- detected form type (Epic 3)
    created_at    TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS requirements """ + _REQUIREMENTS_TABLE_BODY + """;

CREATE TABLE IF NOT EXISTS veryon_tasks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    task_code     TEXT,
    description   TEXT,
    interval      TEXT,
    last_compliance_date TEXT,
    last_compliance_hours TEXT,
    source_file   TEXT,
    created_at    TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS compliance (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    requirement_id INTEGER,
    page_id        INTEGER,
    status         TEXT,                -- complied | outstanding | needs_review
    confidence     REAL,
    compliance_date TEXT,
    compliance_hours TEXT,
    notes          TEXT,
    created_at     TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (requirement_id) REFERENCES requirements(id) ON DELETE CASCADE,
    FOREIGN KEY (page_id) REFERENCES pages(id) ON DELETE SET NULL
);

-- One row per tail: the configuration that drives applicability decisions.
CREATE TABLE IF NOT EXISTS aircraft (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    tail_number        TEXT NOT NULL UNIQUE,
    serial_number      TEXT,
    model              TEXT,
    aircraft_type_id   INTEGER,   -- links the tail to its type's requirement library
    optional_equipment TEXT,   -- one item per line: installed optional kits
    installed_parts    TEXT,   -- one item per line: installed part numbers
    notes              TEXT,
    created_at         TEXT DEFAULT (datetime('now'))
);

-- One row per model you operate: the key the requirement library hangs off.
CREATE TABLE IF NOT EXISTS aircraft_types (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    manufacturer  TEXT,
    model         TEXT NOT NULL,
    notes         TEXT,
    created_at    TEXT DEFAULT (datetime('now'))
);

-- Installed equipment per tail, sourced from uploaded hardcards (or entered by
-- hand). This is what equipment-conditional inspections cross-reference.
CREATE TABLE IF NOT EXISTS equipment_items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    aircraft_id   INTEGER NOT NULL,
    name          TEXT,               -- e.g. "Emergency float kit"
    part_number   TEXT,
    source        TEXT,               -- hardcard | manual
    source_file   TEXT,               -- which upload it came from (the reference)
    created_at    TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (aircraft_id) REFERENCES aircraft(id) ON DELETE CASCADE
);

-- Token-level OCR correction memory: every time a human fixes a transcription,
-- the (raw -> corrected) token pairs are remembered here, so the same misread
-- is auto-suggested (and eventually auto-fixed) the next time it appears.
CREATE TABLE IF NOT EXISTS ocr_corrections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    raw         TEXT NOT NULL,       -- what the recognizer read
    corrected   TEXT NOT NULL,       -- what the human said it actually is
    count       INTEGER DEFAULT 1,   -- how many times this fix has been made
    updated_at  TEXT DEFAULT (datetime('now')),
    UNIQUE (raw, corrected)
);

-- Human QA verdicts on requirement<->record matches. run_matching() honors
-- these: a confirmed pair is pinned as complied, a rejected pair is never
-- proposed again — so every QA review permanently improves future matching.
CREATE TABLE IF NOT EXISTS match_feedback (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    requirement_id INTEGER NOT NULL,
    page_id        INTEGER NOT NULL,
    verdict        TEXT NOT NULL,     -- confirmed | rejected
    notes          TEXT,
    created_at     TEXT DEFAULT (datetime('now')),
    UNIQUE (requirement_id, page_id),
    FOREIGN KEY (requirement_id) REFERENCES requirements(id) ON DELETE CASCADE,
    FOREIGN KEY (page_id) REFERENCES pages(id) ON DELETE CASCADE
);

-- The stored per-tail decision for each library requirement: applies / not
-- applicable / review, with the reason and whether a human confirmed it.
-- This is what turns onboarding a new tail into reviewing exceptions instead
-- of rebuilding the list.
CREATE TABLE IF NOT EXISTS tail_requirements (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    aircraft_id    INTEGER NOT NULL,
    requirement_id INTEGER NOT NULL,
    applicability  TEXT,              -- applies | not_applicable | review
    reason         TEXT,
    decided_by     TEXT DEFAULT 'auto',  -- auto | human
    decided_at     TEXT DEFAULT (datetime('now')),
    UNIQUE (aircraft_id, requirement_id),
    FOREIGN KEY (aircraft_id) REFERENCES aircraft(id) ON DELETE CASCADE,
    FOREIGN KEY (requirement_id) REFERENCES requirements(id) ON DELETE CASCADE
);
"""

# Columns added after the tables first shipped. init_db() applies these to
# databases created before the column existed (SQLite has no IF NOT EXISTS for
# columns, so we check PRAGMA table_info ourselves).
MIGRATIONS = [
    ("requirements", "aircraft_type_id", "INTEGER"),
    ("requirements", "tail_number", "TEXT"),
    ("requirements", "revision", "TEXT"),
    ("requirements", "status", "TEXT DEFAULT 'active'"),
    ("aircraft", "aircraft_type_id", "INTEGER"),
]

# Indexes live outside SCHEMA because the dedup index references migrated
# columns — it must be (re)created only after MIGRATIONS have run.
# SQLite treats NULLs as distinct in UNIQUE constraints, so COALESCE normalizes
# them; the type/tail scope is part of the key so the same ICA text on two
# different tails stays two rows.
INDEX_SCHEMA = """
DROP INDEX IF EXISTS idx_requirements_dedup;
CREATE UNIQUE INDEX IF NOT EXISTS idx_requirements_dedup2 ON requirements (
    COALESCE(doc_number, ''), COALESCE(req_type, ''), COALESCE(description, ''),
    COALESCE(aircraft_type_id, -1), COALESCE(tail_number, '')
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_aircraft_types_dedup ON aircraft_types (
    COALESCE(manufacturer, ''), model
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_equipment_dedup ON equipment_items (
    aircraft_id, COALESCE(name, ''), COALESCE(part_number, '')
);
"""

# Tables the app is allowed to address by name. Keeps the dynamic-table helpers
# below safe from SQL injection even though all current callers pass literals.
VALID_TABLES = frozenset({
    "documents", "pages", "requirements", "veryon_tasks", "compliance",
    "aircraft", "aircraft_types", "equipment_items", "tail_requirements",
    "ocr_corrections", "match_feedback"})


def _check_table(table: str) -> str:
    if table not in VALID_TABLES:
        raise ValueError(f"Unknown table: {table!r}")
    return table


@contextmanager
def get_connection(db_path: Path = DB_PATH):
    """Yield a SQLite connection with row access by column name."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns that postdate an existing database file."""
    for table, column, decl in MIGRATIONS:
        cols = {row["name"] for row in
                conn.execute(f"PRAGMA table_info({_check_table(table)})")}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
    _rebuild_requirements_if_legacy(conn)


def _rebuild_requirements_if_legacy(conn: sqlite3.Connection) -> None:
    """Rebuild the requirements table if it still carries the original inline
    UNIQUE(doc_number, req_type, description) constraint.

    That constraint predates type/tail scoping and lives in a SQLite
    autoindex that DROP INDEX cannot remove — left in place, it silently
    swallows the same document saved into a second type or tail library. The
    only fix is the standard table rebuild: copy into a fresh table (same
    definition as new databases get, ids preserved so child foreign keys stay
    valid), drop the old one, rename. Runs once; rebuilt tables no longer
    match the legacy detection.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='requirements'"
    ).fetchone()
    if not row or "UNIQUE" not in (row["sql"] or "").upper():
        return

    # PRAGMA foreign_keys is a no-op inside a transaction, so commit first;
    # with it OFF, dropping the old table can't cascade or complain while the
    # child tables (compliance, tail_requirements, match_feedback) briefly
    # point at nothing. Ids are copied verbatim, so they stay consistent.
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    columns = ("id, doc_number, req_type, description, interval, "
               "applicability, required_action, source_file, "
               "aircraft_type_id, tail_number, revision, status, created_at")
    conn.executescript(f"""
CREATE TABLE requirements_rebuild {_REQUIREMENTS_TABLE_BODY};
INSERT INTO requirements_rebuild ({columns})
    SELECT {columns} FROM requirements;
DROP TABLE requirements;
ALTER TABLE requirements_rebuild RENAME TO requirements;
""")
    conn.execute("PRAGMA foreign_keys = ON")


def init_db(db_path: Path = DB_PATH) -> Path:
    """Create the database file and all tables if they do not exist, and bring
    older database files up to the current schema."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)
        conn.executescript(INDEX_SCHEMA)
    return db_path


def table_counts(db_path: Path = DB_PATH) -> dict:
    """Return row counts per table, for the dashboard / status display."""
    counts = {}
    with get_connection(db_path) as conn:
        for table in sorted(VALID_TABLES):
            row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
            counts[table] = row["n"]
    return counts


# --- Insert / update helpers ------------------------------------------------

def add_document(filename: str, stored_path: str, file_type: str | None,
                 category: str, page_count: int = 1,
                 db_path: Path = DB_PATH) -> int:
    """Record an uploaded document and return its id."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO documents (filename, stored_path, file_type, "
            "category, page_count) VALUES (?, ?, ?, ?, ?)",
            (filename, stored_path, file_type, category, page_count),
        )
        return cur.lastrowid


def add_page(document_id: int, page_number: int, source_file: str,
             extracted_text: str | None = None, form_type: str | None = None,
             db_path: Path = DB_PATH) -> int:
    """Record one page of a document and return its id."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO pages (document_id, page_number, source_file, "
            "extracted_text, form_type) VALUES (?, ?, ?, ?, ?)",
            (document_id, page_number, source_file, extracted_text, form_type),
        )
        return cur.lastrowid


def update_page_text(page_id: int, extracted_text: str,
                     db_path: Path = DB_PATH) -> None:
    """Attach OCR text to an existing page row."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE pages SET extracted_text = ? WHERE id = ?",
            (extracted_text, page_id),
        )


def add_requirement(doc_number: str | None, req_type: str | None,
                    description: str | None, interval: str | None = None,
                    applicability: str | None = None,
                    required_action: str | None = None,
                    source_file: str | None = None,
                    aircraft_type_id: int | None = None,
                    tail_number: str | None = None,
                    revision: str | None = None,
                    db_path: Path = DB_PATH) -> int | None:
    """Insert a requirement, skipping duplicates.

    ``aircraft_type_id`` scopes it to one model's library; ``tail_number``
    scopes it to a single airframe (e.g. an ICA out of that tail's 337).
    Leaving both None keeps the requirement global, as before.

    Returns the new row id, or ``None`` if it was a duplicate (the UNIQUE
    dedup index on doc/type/description/scope satisfies US 2.3 dedup).
    """
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO requirements (doc_number, req_type, "
            "description, interval, applicability, required_action, "
            "source_file, aircraft_type_id, tail_number, revision) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (doc_number, req_type, description, interval, applicability,
             required_action, source_file, aircraft_type_id, tail_number,
             revision),
        )
        return cur.lastrowid if cur.rowcount else None


def add_veryon_task(task_code: str | None, description: str | None,
                    interval: str | None = None,
                    last_compliance_date: str | None = None,
                    last_compliance_hours: str | None = None,
                    source_file: str | None = None,
                    db_path: Path = DB_PATH) -> int:
    """Insert one Veryon task row and return its id."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO veryon_tasks (task_code, description, interval, "
            "last_compliance_date, last_compliance_hours, source_file) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (task_code, description, interval, last_compliance_date,
             last_compliance_hours, source_file),
        )
        return cur.lastrowid


def add_compliance(requirement_id: int, page_id: int | None, status: str,
                   confidence: float | None = None,
                   compliance_date: str | None = None,
                   compliance_hours: str | None = None,
                   notes: str | None = None,
                   db_path: Path = DB_PATH) -> int:
    """Record one compliance result for a requirement (US 4.1)."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO compliance (requirement_id, page_id, status, "
            "confidence, compliance_date, compliance_hours, notes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (requirement_id, page_id, status, confidence, compliance_date,
             compliance_hours, notes),
        )
        return cur.lastrowid


def save_aircraft(tail_number: str, serial_number: str | None = None,
                  model: str | None = None,
                  optional_equipment: str | None = None,
                  installed_parts: str | None = None, notes: str | None = None,
                  aircraft_type_id: int | None = None,
                  db_path: Path = DB_PATH) -> int:
    """Insert or update an aircraft's configuration, keyed by tail number."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO aircraft (tail_number, serial_number, model, "
            "optional_equipment, installed_parts, notes, aircraft_type_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(tail_number) DO UPDATE SET "
            "serial_number=excluded.serial_number, model=excluded.model, "
            "optional_equipment=excluded.optional_equipment, "
            "installed_parts=excluded.installed_parts, notes=excluded.notes, "
            "aircraft_type_id=COALESCE(excluded.aircraft_type_id, "
            "aircraft.aircraft_type_id)",
            (tail_number, serial_number, model, optional_equipment,
             installed_parts, notes, aircraft_type_id),
        )
        return cur.lastrowid


# --- Requirement library: types, equipment, per-tail decisions ---------------

def get_or_create_aircraft_type(model: str, manufacturer: str | None = None,
                                db_path: Path = DB_PATH) -> int:
    """Return the id of the aircraft type, creating it on first sight."""
    model = " ".join(model.split())
    manufacturer = " ".join((manufacturer or "").split()) or None
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO aircraft_types (manufacturer, model) "
            "VALUES (?, ?)", (manufacturer, model))
        row = conn.execute(
            "SELECT id FROM aircraft_types "
            "WHERE COALESCE(manufacturer, '') = COALESCE(?, '') AND model = ?",
            (manufacturer, model)).fetchone()
        return row["id"]


def get_aircraft(tail_number: str, db_path: Path = DB_PATH) -> sqlite3.Row | None:
    """Fetch one aircraft row by tail number."""
    with get_connection(db_path) as conn:
        return conn.execute(
            "SELECT * FROM aircraft WHERE tail_number = ?",
            (tail_number,)).fetchone()


def save_equipment_items(aircraft_id: int, items: list[dict],
                         source: str = "hardcard",
                         source_file: str | None = None,
                         db_path: Path = DB_PATH) -> int:
    """Store installed-equipment rows for a tail (deduped); returns how many
    were new. Each item: {"name": ..., "part_number": ...} (either optional)."""
    added = 0
    with get_connection(db_path) as conn:
        for item in items:
            name = " ".join(str(item.get("name") or "").split()) or None
            part = " ".join(str(item.get("part_number") or "").split()) or None
            if not name and not part:
                continue
            cur = conn.execute(
                "INSERT OR IGNORE INTO equipment_items "
                "(aircraft_id, name, part_number, source, source_file) "
                "VALUES (?, ?, ?, ?, ?)",
                (aircraft_id, name, part, source, source_file))
            added += cur.rowcount
    return added


def equipment_for(aircraft_id: int, db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """All installed-equipment rows recorded for a tail."""
    with get_connection(db_path) as conn:
        return conn.execute(
            "SELECT * FROM equipment_items WHERE aircraft_id = ? ORDER BY id",
            (aircraft_id,)).fetchall()


def delete_equipment_item(item_id: int, db_path: Path = DB_PATH) -> None:
    """Remove one equipment row (a hardcard mis-read the user rejected)."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM equipment_items WHERE id = ?", (item_id,))


def requirements_for_aircraft(aircraft: dict,
                              db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """The active requirement set for one tail: its type's library, its own
    tail-specific requirements (337 ICAs etc.), and legacy/global rows that
    predate type scoping."""
    with get_connection(db_path) as conn:
        return conn.execute(
            "SELECT * FROM requirements "
            "WHERE COALESCE(status, 'active') = 'active' AND ("
            "  (aircraft_type_id IS NULL AND tail_number IS NULL)"
            "  OR aircraft_type_id = ?"
            "  OR tail_number = ?"
            ") ORDER BY id",
            (aircraft.get("aircraft_type_id"), aircraft.get("tail_number")),
        ).fetchall()


def set_tail_requirement(aircraft_id: int, requirement_id: int,
                         applicability: str, reason: str | None = None,
                         decided_by: str = "auto",
                         db_path: Path = DB_PATH) -> None:
    """Upsert one per-tail applicability decision.

    An automatic re-run never overwrites a human decision: 'auto' only updates
    rows still owned by 'auto'; a 'human' write always wins.
    """
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO tail_requirements "
            "(aircraft_id, requirement_id, applicability, reason, decided_by, "
            "decided_at) VALUES (?, ?, ?, ?, ?, datetime('now')) "
            "ON CONFLICT(aircraft_id, requirement_id) DO UPDATE SET "
            "applicability=excluded.applicability, reason=excluded.reason, "
            "decided_by=excluded.decided_by, decided_at=excluded.decided_at "
            "WHERE NOT (tail_requirements.decided_by = 'human' "
            "           AND excluded.decided_by = 'auto')",
            (aircraft_id, requirement_id, applicability, reason, decided_by))


def record_match_feedback(requirement_id: int, page_id: int, verdict: str,
                          notes: str | None = None,
                          db_path: Path = DB_PATH) -> None:
    """Store one human QA verdict on a requirement<->record-page match."""
    if verdict not in ("confirmed", "rejected"):
        raise ValueError(f"verdict must be confirmed|rejected, got {verdict!r}")
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO match_feedback (requirement_id, page_id, verdict, "
            "notes) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(requirement_id, page_id) DO UPDATE SET "
            "verdict=excluded.verdict, notes=excluded.notes, "
            "created_at=datetime('now')",
            (requirement_id, page_id, verdict, notes))


def match_feedback_map(db_path: Path = DB_PATH) -> dict:
    """(requirement_id, page_id) -> 'confirmed' | 'rejected'."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT requirement_id, page_id, verdict FROM match_feedback"
        ).fetchall()
    return {(r["requirement_id"], r["page_id"]): r["verdict"] for r in rows}


def page_row(page_id: int, db_path: Path = DB_PATH) -> sqlite3.Row | None:
    """Fetch one record page (for the evidence viewer)."""
    with get_connection(db_path) as conn:
        return conn.execute(
            "SELECT * FROM pages WHERE id = ?", (page_id,)).fetchone()


def record_ocr_correction(raw: str, corrected: str,
                          db_path: Path = DB_PATH) -> None:
    """Remember one token-level fix a human made to an OCR reading."""
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO ocr_corrections (raw, corrected) VALUES (?, ?) "
            "ON CONFLICT(raw, corrected) DO UPDATE SET "
            "count = count + 1, updated_at = datetime('now')",
            (raw, corrected))


def ocr_correction_map(db_path: Path = DB_PATH) -> dict:
    """raw token -> most-frequently-chosen correction (ties: most recent)."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT raw, corrected FROM ocr_corrections "
            "ORDER BY count ASC, updated_at ASC").fetchall()
    # Later rows have higher count/recency, so the final write per raw wins.
    return {r["raw"]: r["corrected"] for r in rows}


def applicability_precedents(aircraft_id: int, aircraft_type_id: int | None,
                             db_path: Path = DB_PATH) -> dict:
    """What humans decided about each requirement on the *other* tails of the
    same type: requirement_id -> {"applies": n, "not_applicable": n, ...}.

    This is the fleet's institutional memory for onboarding: if an IA already
    judged a requirement on two sister ships, the third tail should start from
    that knowledge instead of a blank 'review'.
    """
    if aircraft_type_id is None:
        return {}
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT t.requirement_id, t.applicability, COUNT(*) AS n "
            "FROM tail_requirements t "
            "JOIN aircraft a ON a.id = t.aircraft_id "
            "WHERE t.decided_by = 'human' AND a.aircraft_type_id = ? "
            "  AND t.aircraft_id != ? "
            "GROUP BY t.requirement_id, t.applicability",
            (aircraft_type_id, aircraft_id)).fetchall()
    out: dict[int, dict[str, int]] = {}
    for r in rows:
        out.setdefault(r["requirement_id"], {})[r["applicability"]] = r["n"]
    return out


def tail_requirement_report(aircraft_id: int,
                            db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Join a tail's stored decisions onto the requirement details, for the
    onboarding/review UI and reports."""
    with get_connection(db_path) as conn:
        return conn.execute(
            "SELECT r.id AS requirement_id, r.doc_number, r.req_type, "
            "r.description, r.interval, r.applicability AS applicability_text, "
            "r.revision, r.source_file, r.tail_number AS req_tail, "
            "t.applicability, t.reason, t.decided_by, t.decided_at "
            "FROM tail_requirements t "
            "JOIN requirements r ON r.id = t.requirement_id "
            "WHERE t.aircraft_id = ? AND COALESCE(r.status,'active') = 'active' "
            "ORDER BY t.applicability, r.doc_number",
            (aircraft_id,)).fetchall()


# --- Read helpers -----------------------------------------------------------

def clear_table(table: str, db_path: Path = DB_PATH) -> None:
    """Delete all rows from a table (used to re-run matching cleanly)."""
    table = _check_table(table)
    with get_connection(db_path) as conn:
        conn.execute(f"DELETE FROM {table}")


def fetch_all(table: str, db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Return all rows from a table, newest first where an id exists."""
    table = _check_table(table)
    with get_connection(db_path) as conn:
        return conn.execute(
            f"SELECT * FROM {table} ORDER BY id DESC"
        ).fetchall()


def compliance_report(db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Join requirements to their compliance result and source page (US 4.3)."""
    with get_connection(db_path) as conn:
        return conn.execute(
            "SELECT r.id AS requirement_id, r.doc_number, r.req_type, "
            "r.description, r.interval, r.source_file AS requirement_source, "
            "c.status, c.confidence, c.compliance_date, c.compliance_hours, "
            "c.notes, c.page_id, p.source_file AS record_source, p.page_number "
            "FROM requirements r "
            "LEFT JOIN compliance c ON c.requirement_id = r.id "
            "LEFT JOIN pages p ON c.page_id = p.id "
            "WHERE COALESCE(r.status, 'active') = 'active' "
            "ORDER BY r.id"
        ).fetchall()


if __name__ == "__main__":
    path = init_db()
    print(f"Initialized database at {path}")
    print("Table counts:", table_counts())
