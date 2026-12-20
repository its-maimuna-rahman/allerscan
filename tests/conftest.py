"""Shared test helpers for AllerScan tests (temp user DB auth support)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from accounts import USER_DB_ENV_VAR, create_user  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_default_user_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any test from touching the real data/users.sqlite3 database."""
    if USER_DB_ENV_VAR not in __import__("os").environ:
        monkeypatch.setenv(USER_DB_ENV_VAR, str(tmp_path / "_isolated_users.sqlite3"))


def seed_test_user(
    db_path: Path,
    *,
    username: str = "tester",
    name: str = "Test User",
    password: str = "testpass123",
    profile: Optional[dict] = None,
) -> int:
    """Create a fresh account in an isolated temp user DB and return its user_id."""
    prof = {
        "age": 25,
        "sex": "Not specified",
        "asthma_level": 0.0,
        "eczema": 0,
        "family_history_allergy": 0,
        "show_additive_notes": 1,
        "show_weak_additives": 0,
        "check_spelling": 1,
    }
    if profile:
        prof.update(profile)
    return create_user(username, name, password, prof, db_path=db_path)


def open_authed_app(
    app_path: str | Path | None = None,
    *,
    db_path: Optional[Path] = None,
    username: str = "tester",
    profile: Optional[dict] = None,
    default_timeout: int = 30,
) -> Any:
    """Return a Streamlit AppTest instance already logged into a seeded test account."""
    import os

    from streamlit.testing.v1 import AppTest

    if db_path is not None:
        os.environ[USER_DB_ENV_VAR] = str(db_path)
    target_db = Path(os.environ[USER_DB_ENV_VAR])
    from accounts import authenticate_user

    uid = authenticate_user(username, "testpass123", db_path=target_db) if target_db.exists() else None
    if uid is None:
        uid = seed_test_user(target_db, username=username, profile=profile)
    at = AppTest.from_file(str(app_path or (ROOT / "app.py")), default_timeout=default_timeout)
    at.session_state["auth_user_id"] = uid
    at.run()
    return at
