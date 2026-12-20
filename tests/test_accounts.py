"""Tests for the separate SQLite user account store, auth security, sidebar Edit, and isolation."""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from accounts import (
    USER_DB_ENV_VAR,
    AccountValidationError,
    DuplicateUsernameError,
    authenticate_user,
    change_password,
    check_user_db,
    create_user,
    get_user_connection,
    hash_password,
    init_user_db,
    load_user_account,
    update_user_account,
    verify_password,
)

APP_PATH = str(ROOT / "app.py")


@pytest.fixture
def temp_user_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "users.sqlite3"
    report_db = tmp_path / "reports_must_not_exist.sqlite3"
    monkeypatch.setenv(USER_DB_ENV_VAR, str(db_path))
    monkeypatch.setenv("ALLERSCAN_REPORT_DB", str(report_db))
    return db_path


def _sample_profile() -> dict:
    return {
        "age": 31,
        "sex": "Female",
        "asthma_level": 2.0,
        "eczema": 1,
        "family_history_allergy": 1,
        "show_additive_notes": 1,
        "show_weak_additives": 1,
        "check_spelling": 1,
    }


def test_account_schema_init_idempotent_and_separated(temp_user_db: Path):
    p1 = init_user_db()
    p2 = init_user_db()
    assert p1 == p2 == temp_user_db.resolve()
    chk = check_user_db()
    assert chk["ok"] is True
    assert chk["schema_version"] == 1
    assert chk["foreign_keys_enabled"] is True
    assert chk["journal_mode"].lower() == "wal"
    assert chk["busy_timeout_ms"] == 5000
    assert chk["integrity_check"] == ["ok"]
    assert chk["foreign_key_violations"] == []
    # Report DB must never be touched by account DB init
    assert not Path(os.environ["ALLERSCAN_REPORT_DB"]).exists()


def test_password_hashing_uses_salted_pbkdf2():
    h1 = hash_password("secret-pw-1")
    h2 = hash_password("secret-pw-1")
    assert h1["password_algo"] == "pbkdf2_sha256"
    assert h1["password_iterations"] == 600_000
    assert h1["password_salt"] != h2["password_salt"]
    assert h1["password_hash"] != h2["password_hash"]
    assert "secret-pw-1" not in str(h1)
    assert verify_password("secret-pw-1", **h1) is True
    assert verify_password("wrong-pw", **h1) is False


def test_fixed_user_ids_round_trip_isolation_and_atomic_rollback(temp_user_db: Path):
    u1 = create_user(
        "maya_r",
        "Maya Rahman",
        "pass1234",
        _sample_profile(),
        allergens=[
            {"allergen_key": "peanut", "display_name": "Peanut", "rating": 3, "source": "known"},
            {"allergen_key": "sesame_seed", "display_name": "Sesame seed", "rating": 2, "source": "other"},
        ],
        groups=[{
            "group_key": "Tree nuts",
            "display_name": "Tree nuts",
            "rating": 2,
            "message": "2 active",
            "all_members": ["almond", "cashew", "walnut"],
            "members": ["almond", "cashew"],
        }],
        custom_allergens=[{"custom_key": "custom_jackfruit", "display_name": "Jackfruit", "clean_term": "jackfruit", "rating": 2}],
        additive_sensitivities=[{"additive_id": "sulfite", "additive_name": "Sulfites", "clean_term": "sulfite"}],
    )
    u2 = create_user("alex_k", "Alex Kim", "pass5678", {"age": 40, "sex": "Male", "asthma_level": 0.0})
    assert u1 > 0 and u2 > 0 and u1 != u2

    # Duplicate username rejected (case-insensitive)
    with pytest.raises(DuplicateUsernameError):
        create_user("MAYA_R", "Other Maya", "pass9999", _sample_profile())

    # Invalid rating rolls back user + profile atomically
    with pytest.raises(AccountValidationError):
        create_user(
            "bad_user", "Bad", "pass9999", _sample_profile(),
            allergens=[{"allergen_key": "peanut", "display_name": "Peanut", "rating": 9, "source": "known"}],
        )
    conn = get_user_connection()
    try:
        assert conn.execute("SELECT COUNT(*) FROM users WHERE username = 'bad_user'").fetchone()[0] == 0
        raw_row = conn.execute("SELECT password_hash, password_salt FROM users WHERE user_id = ?", (u1,)).fetchone()
        assert raw_row["password_hash"] != "pass1234"
    finally:
        conn.close()

    # Load never exposes password fields
    acct1 = load_user_account(u1)
    assert acct1 is not None
    assert "password_hash" not in acct1 and "password_salt" not in acct1
    assert acct1["user_id"] == u1
    assert acct1["name"] == "Maya Rahman"
    assert acct1["profile"]["asthma_level"] == 2.0
    assert acct1["groups"][0]["all_members"] == ["almond", "cashew", "walnut"]
    assert acct1["groups"][0]["members"] == ["almond", "cashew"]
    assert acct1["custom_allergens"][0]["custom_key"] == "custom_jackfruit"
    assert acct1["additive_sensitivities"][0]["additive_id"] == "sulfite"

    # Authenticate checks & last_login_at update
    assert authenticate_user("maya_r", "wrong") is None
    assert authenticate_user("nobody", "pass1234") is None
    assert authenticate_user("MAYA_R", "pass1234") == u1

    # Update keeps user_id, username, created_at fixed & isolates u2
    update_user_account(
        u1,
        name="Maya R. Updated",
        profile={**_sample_profile(), "age": 32, "asthma_level": None},
        allergens=[{"allergen_key": "cow_milk", "display_name": "Cow milk", "rating": 1, "source": "known"}],
        groups=[],
        custom_allergens=[],
        additive_sensitivities=[],
    )
    acct1_after = load_user_account(u1)
    assert acct1_after["user_id"] == u1
    assert acct1_after["username"] == "maya_r"
    assert acct1_after["created_at"] == acct1["created_at"]
    assert acct1_after["name"] == "Maya R. Updated"
    assert acct1_after["profile"]["age"] == 32
    assert acct1_after["profile"]["asthma_level"] is None
    assert [a["allergen_key"] for a in acct1_after["allergens"]] == ["cow_milk"]

    acct2 = load_user_account(u2)
    assert acct2["name"] == "Alex Kim" and acct2["profile"]["age"] == 40

    # Password change works and invalidates old password
    change_password(u1, "pass1234", "newpass999")
    assert authenticate_user("maya_r", "pass1234") is None
    assert authenticate_user("maya_r", "newpass999") == u1
    assert not Path(os.environ["ALLERSCAN_REPORT_DB"]).exists()


def test_apptest_login_gate_create_edit_cancel_logout_and_separation(temp_user_db: Path):
    # 1. Unauthenticated view shows Login / Create new account and blocks main app
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    assert not any(k == "btn_check_food" for b in at.button for k in [b.key])
    assert any(t.label == "Login" for t in at.tabs)
    assert any(t.label == "Create new account" for t in at.tabs)

    # Bad login -> generic error, no user created
    at.text_input(key="login_username").set_value("ghost")
    at.text_input(key="login_password").set_value("nope")
    next(b for b in at.button if b.label == "Log in").click()
    at.run()
    assert any("Invalid username or password" in str(e.value) for e in at.error)

    # 2. Create account via form -> auto-login into main app
    at.text_input(key="signup_name").set_value("Nadia Islam")
    at.text_input(key="signup_username").set_value("nadia")
    at.text_input(key="signup_password").set_value("strongpw")
    at.text_input(key="signup_password_confirm").set_value("strongpw")
    at.number_input(key="signup_age").set_value(28)
    at.selectbox(key="signup_asthma").set_value("Mild")
    at.multiselect(key="signup_known_allergens").set_value(["peanut"])
    next(b for b in at.button if b.label == "Create account").click()
    at.run()
    assert not at.exception
    uid = at.session_state["auth_user_id"]
    assert isinstance(uid, int) and uid > 0
    assert any(b.key == "sidebar_edit_profile" for b in at.button)
    assert any(b.key == "btn_check_food" for b in at.button)
    assert at.session_state["profile_age"] == 28
    assert at.session_state["profile_asthma"] == "Mild"

    # 3. Sidebar Edit -> Cancel discards changes
    next(b for b in at.button if b.key == "sidebar_edit_profile").click()
    at.run()
    at.text_input(key="edit_name").set_value("Should Discard")
    next(b for b in at.button if b.label == "Cancel").click()
    at.run()
    assert load_user_account(uid)["name"] == "Nadia Islam"

    # 4. Sidebar Edit -> Save persists name & profile without changing user_id
    next(b for b in at.button if b.key == "sidebar_edit_profile").click()
    at.run()
    at.text_input(key="edit_name").set_value("Nadia Rahman")
    at.number_input(key="edit_age").set_value(29)
    at.selectbox(key="edit_asthma").set_value("Severe")
    next(b for b in at.button if b.label == "Save").click()
    at.run()
    saved = load_user_account(uid)
    assert saved["user_id"] == uid
    assert saved["name"] == "Nadia Rahman"
    assert saved["profile"]["age"] == 29
    assert saved["profile"]["asthma_level"] == 3.0

    # 5. Logout -> Login restores exact same user_id and saved data
    next(b for b in at.button if b.key == "sidebar_logout").click()
    at.run()
    assert "auth_user_id" not in at.session_state
    at.text_input(key="login_username").set_value("nadia")
    at.text_input(key="login_password").set_value("strongpw")
    next(b for b in at.button if b.label == "Log in").click()
    at.run()
    assert at.session_state["auth_user_id"] == uid
    assert at.session_state["profile_age"] == 29
    assert at.session_state["profile_asthma"] == "Severe"

    # Report DB must never be touched by account/app flows
    assert not Path(os.environ["ALLERSCAN_REPORT_DB"]).exists()


def test_signup_and_sidebar_separate_per_allergen_severity(temp_user_db: Path):
    """Every known, matched, group, and custom allergen gets its own separate 1-3 severity slider."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # No single shared default_rating slider anywhere on signup
    assert not any(s.key == "signup_default_rating" for s in at.slider)

    # Fill account details
    at.text_input(key="signup_name").set_value("Tariq Hasan")
    at.text_input(key="signup_username").set_value("tariq")
    at.text_input(key="signup_password").set_value("strongpw")
    at.text_input(key="signup_password_confirm").set_value("strongpw")

    # Select 3 known allergens -> 3 separate severity sliders appear immediately
    at.multiselect(key="signup_known_allergens").set_value(["cow_milk", "chicken_egg", "peanut"])
    at.run()
    assert not at.exception
    at.slider(key="signup_sev_cow_milk").set_value(1)
    at.slider(key="signup_sev_chicken_egg").set_value(2)
    at.slider(key="signup_sev_peanut").set_value(3)
    at.run()

    # Typing other allergens without clicking Add blocks silent creation
    at.text_input(key="signup_other_allergens").set_value("sesame, tree nuts, jackfruit")
    at.run()
    next(b for b in at.button if b.label == "Create account").click()
    at.run()
    assert any("Click 'Add'" in str(e.value) for e in at.error)

    # Click Add -> separate sliders appear for matched, group, and custom
    at.button(key="signup_add_other").click()
    at.run()
    assert not at.exception
    assert at.text_input(key="signup_other_allergens").value == ""
    at.slider(key="signup_sev_other_sesame_seed").set_value(3)
    at.slider(key="signup_sev_group_Tree nuts").set_value(1)
    at.slider(key="signup_sev_custom_custom_jackfruit").set_value(2)
    at.run()

    # Create account & verify every individual rating persisted to SQLite
    next(b for b in at.button if b.label == "Create account").click()
    at.run()
    assert not at.exception
    uid = at.session_state["auth_user_id"]
    acct = load_user_account(uid)
    assert acct is not None

    by_key = {r["allergen_key"]: int(r["rating"]) for r in acct["allergens"]}
    assert by_key["cow_milk"] == 1
    assert by_key["chicken_egg"] == 2
    assert by_key["peanut"] == 3
    assert by_key["sesame_seed"] == 3
    assert acct["groups"][0]["group_key"] == "Tree nuts"
    assert int(acct["groups"][0]["rating"]) == 1
    assert acct["custom_allergens"][0]["custom_key"] == "custom_jackfruit"
    assert int(acct["custom_allergens"][0]["rating"]) == 2

    # In the live sidebar after signup, ALL 3 known allergens have their OWN separate sliders!
    assert int(at.slider(key="sev_cow_milk").value) == 1
    assert int(at.slider(key="sev_chicken_egg").value) == 2
    assert int(at.slider(key="sev_peanut").value) == 3
    assert int(at.slider(key="sev_sesame_seed").value) == 3
    assert int(at.slider(key="sev_group_Tree nuts").value) == 1
    assert int(at.slider(key="sev_custom_jackfruit").value) == 2

    # Change individual rating live in sidebar (chicken_egg: 2 -> 3) and confirm SQLite updates
    at.slider(key="sev_chicken_egg").set_value(3)
    at.run()
    acct_after = load_user_account(uid)
    by_key_after = {r["allergen_key"]: int(r["rating"]) for r in acct_after["allergens"]}
    assert by_key_after["cow_milk"] == 1
    assert by_key_after["chicken_egg"] == 3
    assert by_key_after["peanut"] == 3

    # Open Edit panel -> each allergen also has its own separate slider, live edits save cleanly
    at.button(key="sidebar_edit_profile").click()
    at.run()
    assert int(at.slider(key="edit_sev_cow_milk").value) == 1
    assert int(at.slider(key="edit_sev_chicken_egg").value) == 3
    assert int(at.slider(key="edit_sev_peanut").value) == 3
    at.slider(key="edit_sev_cow_milk").set_value(2)
    at.button(key="edit_save_btn").click()
    at.run()
    acct_edited = load_user_account(uid)
    by_key_edited = {r["allergen_key"]: int(r["rating"]) for r in acct_edited["allergens"]}
    assert by_key_edited["cow_milk"] == 2
    assert by_key_edited["chicken_egg"] == 3
    assert by_key_edited["peanut"] == 3
    assert by_key_edited["sesame_seed"] == 3
    assert not Path(os.environ["ALLERSCAN_REPORT_DB"]).exists()
