"""Account management, password hashing, and atomic profile persistence."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .db import get_user_connection, utc_now_iso

ALLOWED_SEX = ("Female", "Male", "Not specified")
ALLOWED_ASTHMA_LEVELS = (None, 0.0, 1.0, 2.0, 3.0)
ALLOWED_ALLERGEN_SOURCES = ("known", "other", "group_member")
MAX_CUSTOM_ALLERGENS = 15
DEFAULT_PASSWORD_ITERATIONS = 600_000
MIN_PASSWORD_LENGTH = 6

ASTHMA_LABEL_TO_LEVEL: Dict[str, Optional[float]] = {
    "No": 0.0,
    "Mild": 1.0,
    "Moderate": 2.0,
    "Severe": 3.0,
    "Not sure": None,
}
ASTHMA_LEVEL_TO_LABEL: Dict[Optional[float], str] = {
    0.0: "No",
    1.0: "Mild",
    2.0: "Moderate",
    3.0: "Severe",
    None: "Not sure",
}


class AccountValidationError(ValueError):
    """Raised when account or profile fields fail validation."""


class DuplicateUsernameError(AccountValidationError):
    """Raised when attempting to register an already-taken username."""


def hash_password(
    password: str,
    *,
    salt: Optional[bytes] = None,
    iterations: int = DEFAULT_PASSWORD_ITERATIONS,
) -> Dict[str, Any]:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random per-user salt."""
    if not isinstance(password, str) or not password:
        raise AccountValidationError("Please enter a password.")
    if iterations < 100_000:
        raise AccountValidationError("Password iteration count is too low.")
    actual_salt = secrets.token_bytes(16) if salt is None else bytes(salt)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        actual_salt,
        int(iterations),
    )
    return {
        "password_hash": digest.hex(),
        "password_salt": actual_salt.hex(),
        "password_algo": "pbkdf2_sha256",
        "password_iterations": int(iterations),
    }


def verify_password(
    password: str,
    password_hash: str,
    password_salt: str,
    password_algo: str,
    password_iterations: int,
) -> bool:
    """Verify a password in constant time against a stored PBKDF2 hash."""
    if not isinstance(password, str) or not password:
        return False
    if password_algo != "pbkdf2_sha256":
        return False
    try:
        salt_bytes = bytes.fromhex(password_salt)
        expected_bytes = bytes.fromhex(password_hash)
        iters = int(password_iterations)
    except (TypeError, ValueError):
        return False
    if iters < 100_000:
        return False
    actual_bytes = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_bytes,
        iters,
    )
    return hmac.compare_digest(actual_bytes, expected_bytes)


def _validate_username(username: str) -> str:
    clean = (username or "").strip()
    if len(clean) < 3 or len(clean) > 64:
        raise AccountValidationError("Username must be between 3 and 64 characters.")
    if any(ch.isspace() for ch in clean):
        raise AccountValidationError("Username cannot contain spaces.")
    return clean


def _validate_name(name: str) -> str:
    clean = (name or "").strip()
    if len(clean) < 1 or len(clean) > 120:
        raise AccountValidationError("Please enter your name (1 to 120 characters).")
    return clean


def _validate_rating(rating: Any, label: str = "Allergen rating") -> int:
    if isinstance(rating, bool):
        raise AccountValidationError(f"{label} must be 1, 2, or 3.")
    try:
        val = int(rating)
    except (TypeError, ValueError) as exc:
        raise AccountValidationError(f"{label} must be 1, 2, or 3.") from exc
    if val not in (1, 2, 3):
        raise AccountValidationError(f"{label} must be 1, 2, or 3.")
    return val


def _validate_bool01(val: Any, field: str) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int) and val in (0, 1):
        return int(val)
    raise AccountValidationError(f"{field} must be true/false or 0/1.")


def _validate_profile(profile: Mapping[str, Any]) -> Dict[str, Any]:
    raw_age = profile.get("age", 25)
    if isinstance(raw_age, bool):
        raise AccountValidationError("Age must be a whole number between 0 and 110.")
    try:
        age = int(raw_age)
    except (TypeError, ValueError) as exc:
        raise AccountValidationError("Age must be a whole number between 0 and 110.") from exc
    if not (0 <= age <= 110):
        raise AccountValidationError("Age must be between 0 and 110.")

    sex = str(profile.get("sex", "Not specified"))
    if sex not in ALLOWED_SEX:
        raise AccountValidationError(f"Sex must be one of: {', '.join(ALLOWED_SEX)}.")

    raw_asthma = profile.get("asthma_level", 0.0)
    if raw_asthma is None or raw_asthma == "Not sure":
        asthma_level: Optional[float] = None
    elif isinstance(raw_asthma, str) and raw_asthma in ASTHMA_LABEL_TO_LEVEL:
        asthma_level = ASTHMA_LABEL_TO_LEVEL[raw_asthma]
    elif isinstance(raw_asthma, bool):
        raise AccountValidationError("Asthma level must be No, Mild, Moderate, Severe, or Not sure.")
    else:
        try:
            asthma_level = float(raw_asthma)
        except (TypeError, ValueError) as exc:
            raise AccountValidationError("Asthma level must be No, Mild, Moderate, Severe, or Not sure.") from exc
        if asthma_level not in (0.0, 1.0, 2.0, 3.0):
            raise AccountValidationError("Asthma level must be 0, 1, 2, 3, or Not sure.")

    return {
        "age": age,
        "sex": sex,
        "asthma_level": asthma_level,
        "eczema": _validate_bool01(profile.get("eczema", 0), "eczema"),
        "family_history_allergy": _validate_bool01(
            profile.get("family_history_allergy", 0), "family_history_allergy"
        ),
        "show_additive_notes": _validate_bool01(
            profile.get("show_additive_notes", 1), "show_additive_notes"
        ),
        "show_weak_additives": _validate_bool01(
            profile.get("show_weak_additives", 0), "show_weak_additives"
        ),
        "check_spelling": _validate_bool01(
            profile.get("check_spelling", 1), "check_spelling"
        ),
    }


def _normalize_allergens(allergens: Optional[Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for item in allergens or []:
        key = str(item.get("allergen_key") or "").strip()
        disp = str(item.get("display_name") or "").strip()
        if not key or not disp:
            raise AccountValidationError("Allergen entries need a key and display name.")
        rating = _validate_rating(item.get("rating", 2), f"Rating for {disp}")
        source = str(item.get("source", "known"))
        if source not in ALLOWED_ALLERGEN_SOURCES:
            raise AccountValidationError(f"Unknown allergen source: {source!r}.")
        seen[key] = {
            "allergen_key": key,
            "display_name": disp,
            "rating": rating,
            "source": source,
        }
    return list(seen.values())


def _normalize_groups(groups: Optional[Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen_keys = set()
    for item in groups or []:
        g_key = str(item.get("group_key") or "").strip()
        disp = str(item.get("display_name") or "").strip()
        if not g_key or not disp:
            raise AccountValidationError("Allergen groups need a key and display name.")
        if g_key in seen_keys:
            continue
        seen_keys.add(g_key)
        rating = _validate_rating(item.get("rating", 2), f"Rating for {disp}")
        message = str(item.get("message") or "")
        active_set = {str(m).strip() for m in (item.get("members") or []) if str(m).strip()}
        raw_all = [str(m).strip() for m in (item.get("all_members") or []) if str(m).strip()]
        all_members: List[str] = []
        seen_mem = set()
        for mk in raw_all + sorted(active_set):
            if mk not in seen_mem:
                seen_mem.add(mk)
                all_members.append(mk)
        members = [mk for mk in all_members if mk in active_set]
        out.append({
            "group_key": g_key,
            "display_name": disp,
            "rating": rating,
            "message": message,
            "all_members": all_members,
            "members": members,
        })
    return out


def _normalize_custom_allergens(
    custom_allergens: Optional[Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for item in custom_allergens or []:
        ck = str(item.get("custom_key") or item.get("key") or "").strip()
        disp = str(item.get("display_name") or "").strip()
        clean = str(item.get("clean_term") or disp.lower()).strip()
        if not ck or not disp or not clean:
            raise AccountValidationError("Custom allergens need a key, name, and search term.")
        rating = _validate_rating(item.get("rating", 2), f"Rating for {disp}")
        seen[ck] = {
            "custom_key": ck,
            "display_name": disp,
            "clean_term": clean,
            "rating": rating,
        }
    if len(seen) > MAX_CUSTOM_ALLERGENS:
        raise AccountValidationError(f"You can add up to {MAX_CUSTOM_ALLERGENS} custom allergens.")
    return list(seen.values())


def _normalize_additives(
    additives: Optional[Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for item in additives or []:
        aid = str(item.get("additive_id") or item.get("id") or "").strip()
        name = str(item.get("additive_name") or item.get("name") or "").strip()
        clean = str(item.get("clean_term") or name.lower()).strip()
        if not aid or not name or not clean:
            raise AccountValidationError("Additive sensitivities need an id, name, and term.")
        seen[aid] = {
            "additive_id": aid,
            "additive_name": name,
            "clean_term": clean,
        }
    return list(seen.values())


def _replace_allergens(
    conn: sqlite3.Connection,
    user_id: int,
    rows: Sequence[Mapping[str, Any]],
    now: str,
) -> None:
    conn.execute("DELETE FROM user_allergens WHERE user_id = ?", (user_id,))
    conn.executemany(
        """
        INSERT INTO user_allergens
            (user_id, allergen_key, display_name, rating, source, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (user_id, r["allergen_key"], r["display_name"], r["rating"], r["source"], now, now)
            for r in rows
        ],
    )


def _replace_groups(
    conn: sqlite3.Connection,
    user_id: int,
    groups: Sequence[Mapping[str, Any]],
    now: str,
) -> None:
    conn.execute("DELETE FROM user_allergen_group_members WHERE user_id = ?", (user_id,))
    conn.execute("DELETE FROM user_allergen_groups WHERE user_id = ?", (user_id,))
    for g in groups:
        conn.execute(
            """
            INSERT INTO user_allergen_groups
                (user_id, group_key, display_name, rating, message, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, g["group_key"], g["display_name"], g["rating"], g["message"], now, now),
        )
        active = set(g["members"])
        conn.executemany(
            """
            INSERT INTO user_allergen_group_members
                (user_id, group_key, member_key, ordinal, is_active)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (user_id, g["group_key"], mk, idx, 1 if mk in active else 0)
                for idx, mk in enumerate(g["all_members"], start=1)
            ],
        )


def _replace_custom_allergens(
    conn: sqlite3.Connection,
    user_id: int,
    rows: Sequence[Mapping[str, Any]],
    now: str,
) -> None:
    conn.execute("DELETE FROM user_custom_allergens WHERE user_id = ?", (user_id,))
    conn.executemany(
        """
        INSERT INTO user_custom_allergens
            (user_id, custom_key, display_name, clean_term, rating, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (user_id, r["custom_key"], r["display_name"], r["clean_term"], r["rating"], now, now)
            for r in rows
        ],
    )


def _replace_additives(
    conn: sqlite3.Connection,
    user_id: int,
    rows: Sequence[Mapping[str, Any]],
    now: str,
) -> None:
    conn.execute("DELETE FROM user_additive_sensitivities WHERE user_id = ?", (user_id,))
    conn.executemany(
        """
        INSERT INTO user_additive_sensitivities
            (user_id, additive_id, additive_name, clean_term, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (user_id, r["additive_id"], r["additive_name"], r["clean_term"], now, now)
            for r in rows
        ],
    )


def _merge_group_members_into_allergens(
    allergens: List[Dict[str, Any]],
    groups: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    by_key = {a["allergen_key"]: dict(a) for a in allergens}
    for g in groups:
        for mk in g["members"]:
            if mk not in by_key:
                by_key[mk] = {
                    "allergen_key": mk,
                    "display_name": mk.replace("_", " ").title(),
                    "rating": g["rating"],
                    "source": "group_member",
                }
    return list(by_key.values())


def create_user(
    username: str,
    name: str,
    password: str,
    profile: Mapping[str, Any],
    *,
    allergens: Optional[Sequence[Mapping[str, Any]]] = None,
    groups: Optional[Sequence[Mapping[str, Any]]] = None,
    custom_allergens: Optional[Sequence[Mapping[str, Any]]] = None,
    additive_sensitivities: Optional[Sequence[Mapping[str, Any]]] = None,
    db_path: Optional[Path | str] = None,
) -> int:
    """Create a user, profile, and all sidebar rows in one atomic transaction."""
    clean_username = _validate_username(username)
    clean_name = _validate_name(name)
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise AccountValidationError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    prof = _validate_profile(profile)
    norm_groups = _normalize_groups(groups)
    norm_allergens = _merge_group_members_into_allergens(_normalize_allergens(allergens), norm_groups)
    norm_custom = _normalize_custom_allergens(custom_allergens)
    norm_additives = _normalize_additives(additive_sensitivities)
    pw = hash_password(password)
    now = utc_now_iso()

    conn = get_user_connection(db_path, auto_migrate=True)
    try:
        conn.execute("BEGIN")
        try:
            cur = conn.execute(
                """
                INSERT INTO users (
                    username, name, password_hash, password_salt,
                    password_algo, password_iterations, created_at, updated_at, last_login_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_username,
                    clean_name,
                    pw["password_hash"],
                    pw["password_salt"],
                    pw["password_algo"],
                    pw["password_iterations"],
                    now,
                    now,
                    now,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise DuplicateUsernameError("That username is already taken.") from exc

        user_id = int(cur.lastrowid)
        conn.execute(
            """
            INSERT INTO user_profiles (
                user_id, age, sex, asthma_level, eczema, family_history_allergy,
                show_additive_notes, show_weak_additives, check_spelling,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                prof["age"],
                prof["sex"],
                prof["asthma_level"],
                prof["eczema"],
                prof["family_history_allergy"],
                prof["show_additive_notes"],
                prof["show_weak_additives"],
                prof["check_spelling"],
                now,
                now,
            ),
        )
        _replace_allergens(conn, user_id, norm_allergens, now)
        _replace_groups(conn, user_id, norm_groups, now)
        _replace_custom_allergens(conn, user_id, norm_custom, now)
        _replace_additives(conn, user_id, norm_additives, now)
        conn.commit()
        return user_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def authenticate_user(
    username: str,
    password: str,
    *,
    db_path: Optional[Path | str] = None,
) -> Optional[int]:
    """Authenticate a user by username and password. Updates last_login_at on success."""
    clean_username = (username or "").strip()
    if not clean_username or not password:
        return None
    conn = get_user_connection(db_path, auto_migrate=True)
    try:
        row = conn.execute(
            """
            SELECT user_id, password_hash, password_salt, password_algo, password_iterations
            FROM users
            WHERE username = ?
            """,
            (clean_username,),
        ).fetchone()
        if row is None:
            return None
        if not verify_password(
            password,
            row["password_hash"],
            row["password_salt"],
            row["password_algo"],
            int(row["password_iterations"]),
        ):
            return None
        uid = int(row["user_id"])
        conn.execute("BEGIN")
        conn.execute("UPDATE users SET last_login_at = ? WHERE user_id = ?", (utc_now_iso(), uid))
        conn.commit()
        return uid
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise
    finally:
        conn.close()


def load_user_account(
    user_id: int,
    *,
    db_path: Optional[Path | str] = None,
) -> Optional[Dict[str, Any]]:
    """Load an account and all sidebar rows by fixed user_id. Never exposes password fields."""
    if isinstance(user_id, bool):
        return None
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        return None
    conn = get_user_connection(db_path, auto_migrate=True)
    try:
        u_row = conn.execute(
            """
            SELECT user_id, username, name, created_at, updated_at, last_login_at
            FROM users
            WHERE user_id = ?
            """,
            (uid,),
        ).fetchone()
        if u_row is None:
            return None
        p_row = conn.execute(
            """
            SELECT age, sex, asthma_level, eczema, family_history_allergy,
                   show_additive_notes, show_weak_additives, check_spelling
            FROM user_profiles
            WHERE user_id = ?
            """,
            (uid,),
        ).fetchone()
        allergens = [
            dict(r)
            for r in conn.execute(
                """
                SELECT allergen_key, display_name, rating, source
                FROM user_allergens
                WHERE user_id = ?
                ORDER BY allergen_key
                """,
                (uid,),
            ).fetchall()
        ]
        g_rows = conn.execute(
            """
            SELECT group_key, display_name, rating, message
            FROM user_allergen_groups
            WHERE user_id = ?
            ORDER BY group_key
            """,
            (uid,),
        ).fetchall()
        groups: List[Dict[str, Any]] = []
        for g in g_rows:
            mem_rows = conn.execute(
                """
                SELECT member_key, ordinal, is_active
                FROM user_allergen_group_members
                WHERE user_id = ? AND group_key = ?
                ORDER BY ordinal
                """,
                (uid, g["group_key"]),
            ).fetchall()
            all_members = [m["member_key"] for m in mem_rows]
            members = [m["member_key"] for m in mem_rows if int(m["is_active"]) == 1]
            groups.append({
                "group_key": g["group_key"],
                "display_name": g["display_name"],
                "rating": int(g["rating"]),
                "message": g["message"],
                "all_members": all_members,
                "members": members,
            })
        custom_allergens = [
            dict(r)
            for r in conn.execute(
                """
                SELECT custom_key, display_name, clean_term, rating
                FROM user_custom_allergens
                WHERE user_id = ?
                ORDER BY custom_key
                """,
                (uid,),
            ).fetchall()
        ]
        additive_sensitivities = [
            dict(r)
            for r in conn.execute(
                """
                SELECT additive_id, additive_name, clean_term
                FROM user_additive_sensitivities
                WHERE user_id = ?
                ORDER BY additive_id
                """,
                (uid,),
            ).fetchall()
        ]
        return {
            "user_id": int(u_row["user_id"]),
            "username": u_row["username"],
            "name": u_row["name"],
            "profile": dict(p_row) if p_row is not None else {},
            "allergens": allergens,
            "groups": groups,
            "custom_allergens": custom_allergens,
            "additive_sensitivities": additive_sensitivities,
            "created_at": u_row["created_at"],
            "updated_at": u_row["updated_at"],
            "last_login_at": u_row["last_login_at"],
        }
    finally:
        conn.close()


def update_user_account(
    user_id: int,
    *,
    name: Optional[str] = None,
    profile: Optional[Mapping[str, Any]] = None,
    allergens: Optional[Sequence[Mapping[str, Any]]] = None,
    groups: Optional[Sequence[Mapping[str, Any]]] = None,
    custom_allergens: Optional[Sequence[Mapping[str, Any]]] = None,
    additive_sensitivities: Optional[Sequence[Mapping[str, Any]]] = None,
    db_path: Optional[Path | str] = None,
) -> None:
    """Atomically update an account's name, profile, and sidebar rows for one user_id."""
    uid = int(user_id)
    clean_name = _validate_name(name) if name is not None else None
    norm_prof = _validate_profile(profile) if profile is not None else None
    norm_groups = _normalize_groups(groups) if groups is not None else None
    norm_allergens = _normalize_allergens(allergens) if allergens is not None else None
    if norm_allergens is not None and norm_groups is not None:
        norm_allergens = _merge_group_members_into_allergens(norm_allergens, norm_groups)
    norm_custom = _normalize_custom_allergens(custom_allergens) if custom_allergens is not None else None
    norm_additives = _normalize_additives(additive_sensitivities) if additive_sensitivities is not None else None
    now = utc_now_iso()

    conn = get_user_connection(db_path, auto_migrate=True)
    try:
        conn.execute("BEGIN")
        exists = conn.execute("SELECT 1 FROM users WHERE user_id = ?", (uid,)).fetchone()
        if exists is None:
            raise LookupError(f"User not found: user_id={uid}")
        if clean_name is not None:
            conn.execute(
                "UPDATE users SET name = ?, updated_at = ? WHERE user_id = ?",
                (clean_name, now, uid),
            )
        else:
            conn.execute("UPDATE users SET updated_at = ? WHERE user_id = ?", (now, uid))

        if norm_prof is not None:
            conn.execute(
                """
                UPDATE user_profiles
                SET age = ?, sex = ?, asthma_level = ?, eczema = ?,
                    family_history_allergy = ?, show_additive_notes = ?,
                    show_weak_additives = ?, check_spelling = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (
                    norm_prof["age"],
                    norm_prof["sex"],
                    norm_prof["asthma_level"],
                    norm_prof["eczema"],
                    norm_prof["family_history_allergy"],
                    norm_prof["show_additive_notes"],
                    norm_prof["show_weak_additives"],
                    norm_prof["check_spelling"],
                    now,
                    uid,
                ),
            )
        if norm_allergens is not None:
            _replace_allergens(conn, uid, norm_allergens, now)
        if norm_groups is not None:
            _replace_groups(conn, uid, norm_groups, now)
        if norm_custom is not None:
            _replace_custom_allergens(conn, uid, norm_custom, now)
        if norm_additives is not None:
            _replace_additives(conn, uid, norm_additives, now)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def change_password(
    user_id: int,
    current_password: str,
    new_password: str,
    *,
    db_path: Optional[Path | str] = None,
) -> None:
    """Verify the current password and store a fresh salted PBKDF2 hash."""
    uid = int(user_id)
    if not isinstance(new_password, str) or len(new_password) < MIN_PASSWORD_LENGTH:
        raise AccountValidationError(f"New password must be at least {MIN_PASSWORD_LENGTH} characters.")
    conn = get_user_connection(db_path, auto_migrate=True)
    try:
        row = conn.execute(
            """
            SELECT password_hash, password_salt, password_algo, password_iterations
            FROM users WHERE user_id = ?
            """,
            (uid,),
        ).fetchone()
        if row is None:
            raise LookupError(f"User not found: user_id={uid}")
        if not verify_password(
            current_password,
            row["password_hash"],
            row["password_salt"],
            row["password_algo"],
            int(row["password_iterations"]),
        ):
            raise AccountValidationError("Current password is incorrect.")
        pw = hash_password(new_password)
        conn.execute("BEGIN")
        conn.execute(
            """
            UPDATE users
            SET password_hash = ?, password_salt = ?, password_algo = ?,
                password_iterations = ?, updated_at = ?
            WHERE user_id = ?
            """,
            (
                pw["password_hash"],
                pw["password_salt"],
                pw["password_algo"],
                pw["password_iterations"],
                utc_now_iso(),
                uid,
            ),
        )
        conn.commit()
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise
    finally:
        conn.close()
