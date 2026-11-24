"""
test_accounts.py - Pytest suite for accounts, authentication, page routes, favorites, and playback.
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

def test_signup_does_not_set_session(client):
    """Verify signup creates user without setting session, and /api/me returns 401 until login."""
    res = client.post("/api/signup", json={"username": "valid_user", "password": "password123"})
    assert res.status_code == 200
    assert res.json()["username"] == "valid_user"

    # Verify session is NOT set; /api/me returns 401
    me_res = client.get("/api/me")
    assert me_res.status_code == 401

    # After explicit login, /api/me returns 200
    login_res = client.post("/api/login", json={"username": "valid_user", "password": "password123"})
    assert login_res.status_code == 200
    me_logged_in = client.get("/api/me")
    assert me_logged_in.status_code == 200
    assert me_logged_in.json()["username"] == "valid_user"

def test_duplicate_signup_returns_409(client):
    """Verify duplicate username signup returns 409."""
    res1 = client.post("/api/signup", json={"username": "alice", "password": "password123"})
    assert res1.status_code == 200

    res2 = client.post("/api/signup", json={"username": "alice", "password": "anotherpassword"})
    assert res2.status_code == 409
    assert "Username already taken" in res2.json()["detail"]

def test_wrong_password_returns_401(client):
    """Verify login with wrong password returns 401."""
    client.post("/api/signup", json={"username": "bob", "password": "correct_password"})

    new_client = TestClient(app)
    res = new_client.post("/api/login", json={"username": "bob", "password": "wrong_password"})
    assert res.status_code == 401
    assert res.json()["detail"] == "Wrong username or password"

def test_login_then_api_me_succeeds(client):
    """Verify login followed by GET /api/me succeeds."""
    client.post("/api/signup", json={"username": "charlie", "password": "mypassword123"})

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
    client.post("/api/login", json={"username": "diana", "password": "password123"})
    assert client.get("/api/me").status_code == 200

    logout_res = client.post("/api/logout")
    assert logout_res.status_code == 200

    me_res = client.get("/api/me")
    assert me_res.status_code == 401
    assert "detail" in me_res.json()

def test_favorites_add_list_delete(client):
    """Verify adding, listing, and deleting favorites for authenticated user."""
    client.post("/api/signup", json={"username": "edward", "password": "password123"})
    client.post("/api/login", json={"username": "edward", "password": "password123"})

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

def test_duplicate_favorite_returns_same_row(client):
    """Verify adding a duplicate favorite returns the existing row without adding duplicate."""
    client.post("/api/signup", json={"username": "dup_user", "password": "password123"})
    client.post("/api/login", json={"username": "dup_user", "password": "password123"})

    payload = {
        "prompt": "I am sad, make me romantic using Madhuvanti",
        "raga": "Madhuvanti",
        "emotion": "romantic"
    }

    res1 = client.post("/api/favorites", json=payload)
    assert res1.status_code == 200
    fav1 = res1.json()

    # Second call with identical payload
    res2 = client.post("/api/favorites", json=payload)
    assert res2.status_code == 200
    fav2 = res2.json()

    # Must return the same row (same id)
    assert fav1["id"] == fav2["id"]

    # Total favorites list must only have 1 item
    list_res = client.get("/api/favorites")
    assert list_res.status_code == 200
    assert len(list_res.json()) == 1

def test_user_only_sees_their_own_favorites(client):
    """Verify users only see their own favorites."""
    client_a = TestClient(app)
    client_a.post("/api/signup", json={"username": "user_a", "password": "password123"})
    client_a.post("/api/login", json={"username": "user_a", "password": "password123"})
    fav_a = client_a.post("/api/favorites", json={
        "prompt": "Prompt for A",
        "raga": "Yaman",
        "emotion": "peaceful"
    }).json()

    client_b = TestClient(app)
    client_b.post("/api/signup", json={"username": "user_b", "password": "password123"})
    client_b.post("/api/login", json={"username": "user_b", "password": "password123"})
    fav_b = client_b.post("/api/favorites", json={
        "prompt": "Prompt for B",
        "raga": "Bhupali",
        "emotion": "happy"
    }).json()

    list_a = client_a.get("/api/favorites").json()
    assert len(list_a) == 1
    assert list_a[0]["id"] == fav_a["id"]
    assert list_a[0]["prompt"] == "Prompt for A"

    list_b = client_b.get("/api/favorites").json()
    assert len(list_b) == 1
    assert list_b[0]["id"] == fav_b["id"]
    assert list_b[0]["prompt"] == "Prompt for B"

def test_user_cannot_delete_another_users_favorite(client):
    """Verify a user cannot delete another user's favorite (returns 403)."""
    client1 = TestClient(app)
    client1.post("/api/signup", json={"username": "user1", "password": "password123"})
    client1.post("/api/login", json={"username": "user1", "password": "password123"})
    fav_res = client1.post("/api/favorites", json={
        "prompt": "Feeling happy with Bhoop",
        "raga": "Bhupali",
        "emotion": "happy"
    })
    fav_id = fav_res.json()["id"]

    client2 = TestClient(app)
    client2.post("/api/signup", json={"username": "user2", "password": "password123"})
    client2.post("/api/login", json={"username": "user2", "password": "password123"})
    del_res = client2.delete(f"/api/favorites/{fav_id}")
    assert del_res.status_code == 403
    assert "Forbidden" in del_res.json()["detail"]

    # Verify favorite still exists for user 1
    list_res = client1.get("/api/favorites")
    assert len(list_res.json()) == 1

def test_app_generation_works_without_login(client):
    """Verify /app generation works without login (guest user)."""
    guest_client = TestClient(app)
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
    client.post("/api/login", json={"username": "hist_user", "password": "password123"})

    gen_res = client.post("/api/generate", json={"prompt": "I am stressed, play raga Yaman to feel calm"})
    assert gen_res.status_code == 200
    assert gen_res.json()["success"] is True

    hist_res = client.get("/api/history")
    assert hist_res.status_code == 200
    history = hist_res.json()
    assert len(history) >= 1
    assert history[0]["raga"] == "Yaman"
    assert history[0]["emotion"] == "peaceful"
