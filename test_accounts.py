"""
test_accounts.py - Pytest suite for accounts, authentication, page routes, and playback.
Uses a temporary SQLite database for test isolation, never touching production databases.
"""

import os
import pytest
from starlette.testclient import TestClient
from main import app
from db import init_db

@pytest.fixture(autouse=True)
def setup_test_db(tmp_path, monkeypatch):
    """Configures a temporary database path for each test."""
    temp_db = str(tmp_path / "test_accounts.db")
    monkeypatch.setenv("RAGA_DB", temp_db)
    init_db(temp_db)
    yield temp_db
    if os.path.exists(temp_db):
        try:
            os.remove(temp_db)
        except Exception:
            pass

@pytest.fixture
def client():
    """Returns a TestClient with redirect following enabled."""
    return TestClient(app, follow_redirects=True)

def test_page_routes_return_200(client):
    """Verify /login, /app, and / return 200."""
    res_login = client.get("/login")
    assert res_login.status_code == 200
    assert "Log in" in res_login.text or "RagaPrompt" in res_login.text

    res_app = client.get("/app")
    assert res_app.status_code == 200
    assert "RagaPrompt" in res_app.text

    res_root = client.get("/")
    assert res_root.status_code == 200
    assert "Log in" in res_root.text or "RagaPrompt" in res_root.text

def test_signup_success(client):
    """Verify signup creates a new user and signs them in."""
    res = client.post("/api/signup", json={"username": "valid_user", "password": "password123"})
    assert res.status_code == 200
    data = res.json()
    assert data["username"] == "valid_user"

    # Verify session cookie was set and /api/me works
    me_res = client.get("/api/me")
    assert me_res.status_code == 200
    assert me_res.json()["username"] == "valid_user"

def test_duplicate_signup_returns_409(client):
    """Verify duplicate username signup returns 409."""
    res1 = client.post("/api/signup", json={"username": "alice", "password": "password123"})
    assert res1.status_code == 200

    res2 = client.post("/api/signup", json={"username": "alice", "password": "anotherpassword"})
    assert res2.status_code == 409
    assert "Username already taken" in res2.json()["detail"]

def test_wrong_password_returns_401(client):
    """Verify login with wrong password returns 401."""
    # First sign up
    client.post("/api/signup", json={"username": "bob", "password": "correct_password"})

    # Try login with bad password in new client session
    new_client = TestClient(app)
    res = new_client.post("/api/login", json={"username": "bob", "password": "wrong_password"})
    assert res.status_code == 401
    assert res.json()["detail"] == "Wrong username or password"

def test_login_then_api_me_succeeds(client):
    """Verify login followed by GET /api/me succeeds."""
    # Create user
    client.post("/api/signup", json={"username": "charlie", "password": "mypassword123"})
    client.post("/api/logout")

    # Login in a clean client session
    auth_client = TestClient(app)
    login_res = auth_client.post("/api/login", json={"username": "charlie", "password": "mypassword123"})
    assert login_res.status_code == 200
    assert login_res.json()["username"] == "charlie"

    me_res = auth_client.get("/api/me")
    assert me_res.status_code == 200
    assert me_res.json() == {"username": "charlie"}

def test_logout_then_api_me_returns_401(client):
    """Verify logout clears session and subsequent /api/me returns 401."""
    client.post("/api/signup", json={"username": "diana", "password": "password123"})
    assert client.get("/api/me").status_code == 200

    logout_res = client.post("/api/logout")
    assert logout_res.status_code == 200

    me_res = client.get("/api/me")
    assert me_res.status_code == 401
    assert "detail" in me_res.json()

def test_favorites_add_list_delete(client):
    """Verify adding, listing, and deleting favorites for authenticated user."""
    client.post("/api/signup", json={"username": "edward", "password": "password123"})

    # Add favorite
    add_res = client.post("/api/favorites", json={
        "prompt": "I am stressed, play raga Yaman to feel calm",
        "raga": "Yaman",
        "emotion": "peaceful"
    })
    assert add_res.status_code == 200
    fav = add_res.json()
    assert fav["raga"] == "Yaman"
    fav_id = fav["id"]

    # List favorites
    list_res = client.get("/api/favorites")
    assert list_res.status_code == 200
    favs = list_res.json()
    assert len(favs) == 1
    assert favs[0]["id"] == fav_id
    assert favs[0]["prompt"] == "I am stressed, play raga Yaman to feel calm"

    # Delete favorite
    del_res = client.delete(f"/api/favorites/{fav_id}")
    assert del_res.status_code == 200

    # List again -> empty
    list_after = client.get("/api/favorites")
    assert list_after.status_code == 200
    assert len(list_after.json()) == 0

def test_user_cannot_delete_another_users_favorite(client):
    """Verify a user cannot delete another user's favorite (returns 403)."""
    # User 1 creates favorite
    client1 = TestClient(app)
    client1.post("/api/signup", json={"username": "user1", "password": "password123"})
    fav_res = client1.post("/api/favorites", json={
        "prompt": "Feeling happy with Bhoop",
        "raga": "Bhupali",
        "emotion": "happy"
    })
    fav_id = fav_res.json()["id"]

    # User 2 tries to delete user 1's favorite
    client2 = TestClient(app)
    client2.post("/api/signup", json={"username": "user2", "password": "password123"})
    del_res = client2.delete(f"/api/favorites/{fav_id}")
    assert del_res.status_code == 403
    assert "Forbidden" in del_res.json()["detail"]

    # Verify favorite still exists for user 1
    list_res = client1.get("/api/favorites")
    assert len(list_res.json()) == 1

def test_app_generation_works_without_login(client):
    """Verify /app generation works without login (guest user)."""
    guest_client = TestClient(app)
    # Ensure guest is not authenticated
    assert guest_client.get("/api/me").status_code == 401

    res = guest_client.post("/api/generate", json={"prompt": "I am stressed, play raga Yaman to feel calm"})
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["detected_raga"] == "yaman"
    assert data["target_emotion"] == "peaceful"
    assert data["clip_file"] is not None
    assert data["is_real_recording"] is True

def test_generation_records_history_for_logged_in_user(client):
    """Verify generating audio records an entry in history when logged in."""
    client.post("/api/signup", json={"username": "hist_user", "password": "password123"})

    gen_res = client.post("/api/generate", json={"prompt": "I am stressed, play raga Yaman to feel calm"})
    assert gen_res.status_code == 200
    assert gen_res.json()["success"] is True

    hist_res = client.get("/api/history")
    assert hist_res.status_code == 200
    history = hist_res.json()
    assert len(history) >= 1
    assert history[0]["raga"] == "Yaman"
    assert history[0]["emotion"] == "peaceful"
