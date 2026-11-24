"""
db.py - SQLite database management and password hashing for RagaPlayer.
"""

import os
import sqlite3
import hashlib
import secrets
import re
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

USERNAME_REGEX = re.compile(r"^[A-Za-z0-9_]{3,32}$")

def get_db_path() -> str:
    """Returns the database file path from RAGA_DB or default raga_users.db."""
    return os.environ.get("RAGA_DB", "raga_users.db")

def get_connection() -> sqlite3.Connection:
    """Returns an open sqlite3 connection with Row factory."""
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    return conn

def init_db(db_path: Optional[str] = None):
    """Initializes tables if missing."""
    target_path = db_path or get_db_path()
    conn = sqlite3.connect(target_path)
    try:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS favorites (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    prompt TEXT NOT NULL,
                    raga TEXT NOT NULL,
                    emotion TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    prompt TEXT NOT NULL,
                    raga TEXT NOT NULL,
                    emotion TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                );
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_favorites_user ON favorites(user_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_history_user ON history(user_id);")
    finally:
        conn.close()

def hash_password(password: str) -> str:
    """Hashes a password using hashlib.scrypt with a random 16-byte salt."""
    salt = secrets.token_hex(16)
    key = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt.encode("utf-8"),
        n=16384,
        r=8,
        p=1
    )
    return f"{salt}:{key.hex()}"

def verify_password(password: str, stored_hash: str) -> bool:
    """Verifies a password against the stored salt:hash."""
    try:
        salt, key_hex = stored_hash.split(":", 1)
        key = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt.encode("utf-8"),
            n=16384,
            r=8,
            p=1
        )
        return secrets.compare_digest(key.hex(), key_hex)
    except Exception:
        return False

def validate_credentials(username: str, password: str) -> Optional[str]:
    """Validates username and password constraints. Returns error message or None."""
    if not username or not isinstance(username, str) or not USERNAME_REGEX.match(username):
        return "Username must be 3-32 characters and contain only letters, numbers, or underscores"
    if not password or not isinstance(password, str) or len(password) < 6:
        return "Password must be at least 6 characters long"
    return None

def create_user(username: str, password: str) -> Dict[str, Any]:
    """Creates a new user and returns their row dict. Raises sqlite3.IntegrityError if username exists."""
    pwd_hash = hash_password(password)
    now = datetime.now(timezone.utc).isoformat()
    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, pwd_hash, now)
            )
            user_id = cursor.lastrowid
            return {"id": user_id, "username": username, "created_at": now}
    finally:
        conn.close()

def get_user_by_username(username: str) -> Optional[Dict[str, Any]]:
    """Fetches user by username."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT id, username, password_hash, created_at FROM users WHERE username = ?", (username,))
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Fetches user by id."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT id, username, created_at FROM users WHERE id = ?", (user_id,))
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

def get_favorite_by_attributes(user_id: int, prompt: str, raga: str, emotion: str) -> Optional[Dict[str, Any]]:
    """Checks if a favorite exists for user_id, prompt, raga, and emotion."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, user_id, prompt, raga, emotion, created_at FROM favorites WHERE user_id = ? AND prompt = ? AND raga = ? AND emotion = ?",
            (user_id, prompt, raga, emotion)
        )
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

def add_favorite(user_id: int, prompt: str, raga: str, emotion: str) -> Dict[str, Any]:
    """Adds a favorite item for the user, or returns existing row if duplicate."""
    existing = get_favorite_by_attributes(user_id, prompt, raga, emotion)
    if existing:
        return existing
    now = datetime.now(timezone.utc).isoformat()
    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO favorites (user_id, prompt, raga, emotion, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, prompt, raga, emotion, now)
            )
            fav_id = cursor.lastrowid
            return {"id": fav_id, "user_id": user_id, "prompt": prompt, "raga": raga, "emotion": emotion, "created_at": now}
    finally:
        conn.close()

def get_favorites(user_id: int) -> List[Dict[str, Any]]:
    """Returns all favorites for a user, newest first."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, prompt, raga, emotion, created_at FROM favorites WHERE user_id = ? ORDER BY id DESC",
            (user_id,)
        )
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()

def get_favorite_by_id(fav_id: int) -> Optional[Dict[str, Any]]:
    """Fetches a favorite by its id."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT id, user_id, prompt, raga, emotion, created_at FROM favorites WHERE id = ?", (fav_id,))
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

def delete_favorite(fav_id: int, user_id: int) -> bool:
    """Deletes a favorite owned by user_id. Returns True if deleted, False otherwise."""
    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM favorites WHERE id = ? AND user_id = ?", (fav_id, user_id))
            return cursor.rowcount > 0
    finally:
        conn.close()

def add_history(user_id: int, prompt: str, raga: str, emotion: str) -> Dict[str, Any]:
    """Adds a history entry for the user."""
    now = datetime.now(timezone.utc).isoformat()
    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO history (user_id, prompt, raga, emotion, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, prompt, raga, emotion, now)
            )
            hist_id = cursor.lastrowid
            return {"id": hist_id, "user_id": user_id, "prompt": prompt, "raga": raga, "emotion": emotion, "created_at": now}
    finally:
        conn.close()

def get_history(user_id: int, limit: int = 50) -> List[Dict[str, Any]]:
    """Returns the user's history up to limit entries, newest first."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, prompt, raga, emotion, created_at FROM history WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit)
        )
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()
