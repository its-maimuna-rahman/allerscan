CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL COLLATE NOCASE UNIQUE
        CHECK (length(trim(username)) BETWEEN 3 AND 64),
    name TEXT NOT NULL
        CHECK (length(trim(name)) BETWEEN 1 AND 120),
    password_hash TEXT NOT NULL,
    password_salt TEXT NOT NULL,
    password_algo TEXT NOT NULL DEFAULT 'pbkdf2_sha256'
        CHECK (password_algo = 'pbkdf2_sha256'),
    password_iterations INTEGER NOT NULL DEFAULT 600000
        CHECK (password_iterations >= 100000),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id INTEGER PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
    age INTEGER NOT NULL DEFAULT 25 CHECK (age BETWEEN 0 AND 110),
    sex TEXT NOT NULL DEFAULT 'Not specified'
        CHECK (sex IN ('Female', 'Male', 'Not specified')),
    asthma_level REAL CHECK (
        asthma_level IS NULL OR asthma_level IN (0.0, 1.0, 2.0, 3.0)
    ),
    eczema INTEGER NOT NULL DEFAULT 0 CHECK (eczema IN (0, 1)),
    family_history_allergy INTEGER NOT NULL DEFAULT 0
        CHECK (family_history_allergy IN (0, 1)),
    show_additive_notes INTEGER NOT NULL DEFAULT 1
        CHECK (show_additive_notes IN (0, 1)),
    show_weak_additives INTEGER NOT NULL DEFAULT 0
        CHECK (show_weak_additives IN (0, 1)),
    check_spelling INTEGER NOT NULL DEFAULT 1
        CHECK (check_spelling IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_allergens (
    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    allergen_key TEXT NOT NULL CHECK (length(trim(allergen_key)) > 0),
    display_name TEXT NOT NULL CHECK (length(trim(display_name)) > 0),
    rating INTEGER NOT NULL DEFAULT 2 CHECK (rating BETWEEN 1 AND 3),
    source TEXT NOT NULL DEFAULT 'known'
        CHECK (source IN ('known', 'other', 'group_member')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, allergen_key)
);

CREATE INDEX IF NOT EXISTS idx_user_allergens_user
    ON user_allergens(user_id);

CREATE TABLE IF NOT EXISTS user_allergen_groups (
    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    group_key TEXT NOT NULL CHECK (length(trim(group_key)) > 0),
    display_name TEXT NOT NULL CHECK (length(trim(display_name)) > 0),
    rating INTEGER NOT NULL DEFAULT 2 CHECK (rating BETWEEN 1 AND 3),
    message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, group_key)
);

CREATE TABLE IF NOT EXISTS user_allergen_group_members (
    user_id INTEGER NOT NULL,
    group_key TEXT NOT NULL,
    member_key TEXT NOT NULL CHECK (length(trim(member_key)) > 0),
    ordinal INTEGER NOT NULL CHECK (ordinal >= 1),
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    PRIMARY KEY (user_id, group_key, member_key),
    FOREIGN KEY (user_id, group_key)
        REFERENCES user_allergen_groups(user_id, group_key) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS user_custom_allergens (
    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    custom_key TEXT NOT NULL CHECK (length(trim(custom_key)) > 0),
    display_name TEXT NOT NULL CHECK (length(trim(display_name)) > 0),
    clean_term TEXT NOT NULL CHECK (length(trim(clean_term)) > 0),
    rating INTEGER NOT NULL DEFAULT 2 CHECK (rating BETWEEN 1 AND 3),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, custom_key)
);

CREATE INDEX IF NOT EXISTS idx_user_custom_allergens_user
    ON user_custom_allergens(user_id);

CREATE TABLE IF NOT EXISTS user_additive_sensitivities (
    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    additive_id TEXT NOT NULL CHECK (length(trim(additive_id)) > 0),
    additive_name TEXT NOT NULL CHECK (length(trim(additive_name)) > 0),
    clean_term TEXT NOT NULL CHECK (length(trim(clean_term)) > 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, additive_id)
);

CREATE INDEX IF NOT EXISTS idx_user_additive_sensitivities_user
    ON user_additive_sensitivities(user_id);
