"""SQLite connection management and schema migrations for the AllerScan reporting store."""
from __future__ import annotations

import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_REPORT_DB_REL = Path("data/reports.sqlite3")
REPORT_DB_ENV_VAR = "ALLERSCAN_REPORT_DB"
MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_MIGRATION_RE = re.compile(r"^(\d+)_(.+)\.sql$")

PRAGMAS = (
    "PRAGMA foreign_keys = ON;",
    "PRAGMA journal_mode = WAL;",
    "PRAGMA synchronous = NORMAL;",
    "PRAGMA busy_timeout = 5000;",
)


def utc_now_iso() -> str:
    """Return the current UTC timestamp as ISO-8601 ending in 'Z'."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_report_db_path(db_path: Optional[Path | str] = None) -> Path:
    """Resolve report DB path from explicit argument, ALLERSCAN_REPORT_DB, or default."""
    if db_path is not None:
        raw = Path(db_path)
    else:
        env_val = os.environ.get(REPORT_DB_ENV_VAR, "").strip()
        raw = Path(env_val) if env_val else DEFAULT_REPORT_DB_REL
    if not raw.is_absolute():
        raw = REPO_ROOT / raw
    return raw.resolve()


def _discover_migrations() -> List[Tuple[int, str, Path]]:
    found: List[Tuple[int, str, Path]] = []
    if not MIGRATIONS_DIR.is_dir():
        return found
    for entry in sorted(MIGRATIONS_DIR.iterdir()):
        match = _MIGRATION_RE.match(entry.name)
        if match and entry.is_file():
            found.append((int(match.group(1)), entry.name, entry))
    found.sort(key=lambda item: item[0])
    return found


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    for stmt in PRAGMAS:
        conn.execute(stmt)


def _split_sql_statements(sql_text: str) -> List[str]:
    """Split a SQL migration script safely on statement boundaries."""
    stmts: List[str] = []
    buf: List[str] = []
    for line in sql_text.splitlines():
        buf.append(line)
        joined = "\n".join(buf)
        if sqlite3.complete_statement(joined):
            cleaned = joined.strip()
            if cleaned:
                stmts.append(cleaned)
            buf = []
    tail = "\n".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def apply_migrations(conn: sqlite3.Connection) -> List[str]:
    """Apply pending numeric SQL migrations idempotently inside transactions."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    applied_versions = {
        int(row[0])
        for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
    }
    newly_applied: List[str] = []
    for version, name, path in _discover_migrations():
        if version in applied_versions:
            continue
        sql_text = path.read_text(encoding="utf-8")
        try:
            conn.execute("BEGIN")
            for stmt in _split_sql_statements(sql_text):
                conn.execute(stmt)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (version, name, utc_now_iso()),
            )
            conn.commit()
            newly_applied.append(name)
        except Exception:
            conn.rollback()
            raise
    return newly_applied


def get_connection(
    db_path: Optional[Path | str] = None,
    *,
    auto_migrate: bool = True,
) -> sqlite3.Connection:
    """Open a configured SQLite connection to the reporting store."""
    resolved = resolve_report_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        _apply_pragmas(conn)
        if auto_migrate:
            apply_migrations(conn)
    except Exception:
        conn.close()
        raise
    return conn


def REPORT_DB_PATH() -> Path:
    """Return the active resolved reporting DB path."""
    return resolve_report_db_path()


def init_db(db_path: Optional[Path | str] = None) -> Path:
    """Ensure the reporting SQLite DB exists and all migrations are applied."""
    resolved = resolve_report_db_path(db_path)
    conn = get_connection(resolved, auto_migrate=True)
    try:
        pass
    finally:
        conn.close()
    return resolved


def check_db(db_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Run SQLite integrity, foreign-key, and migration status checks."""
    resolved = resolve_report_db_path(db_path)
    conn = get_connection(resolved, auto_migrate=False)
    try:
        has_migrations = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        ).fetchone() is not None
        applied_rows = (
            conn.execute(
                "SELECT version, name, applied_at FROM schema_migrations ORDER BY version"
            ).fetchall()
            if has_migrations
            else []
        )
        applied_versions = {int(r["version"]) for r in applied_rows}
        discovered = _discover_migrations()
        pending = [name for ver, name, _ in discovered if ver not in applied_versions]
        integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        fk_violations = [dict(r) for r in conn.execute("PRAGMA foreign_key_check").fetchall()]
        fk_enabled = int(conn.execute("PRAGMA foreign_keys").fetchone()[0])
        journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0])
        busy_timeout = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
        ok = (
            integrity == ["ok"]
            and len(fk_violations) == 0
            and len(pending) == 0
            and fk_enabled == 1
        )
        return {
            "ok": ok,
            "db_path": str(resolved),
            "schema_version": max(applied_versions) if applied_versions else 0,
            "applied_migrations": [dict(r) for r in applied_rows],
            "pending_migrations": pending,
            "integrity_check": integrity,
            "foreign_key_violations": fk_violations,
            "foreign_keys_enabled": bool(fk_enabled),
            "journal_mode": journal_mode,
            "busy_timeout_ms": busy_timeout,
        }
    finally:
        conn.close()
