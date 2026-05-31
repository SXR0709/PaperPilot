from __future__ import annotations

from backend.harness.models import Message


def test_list_sessions_sorted(client, api_runtime):
    api_runtime.session_store.create_session("s1", "old")
    api_runtime.session_store.create_session("s2", "new")
    api_runtime.session_store.append_message("s2", Message(role="user", content="touch"))

    response = client.get("/sessions")

    assert response.status_code == 200
    sessions = response.json()["sessions"]
    assert sessions[0]["session_id"] == "s2"


def test_delete_session(client, api_runtime):
    api_runtime.session_store.create_session("s1", "name")
    api_runtime.session_store.append_message("s1", Message(role="user", content="hello"))
    api_runtime.session_store.save_state("s1", {"reading_in_progress": {"paper_id": "p1"}})

    response = client.delete("/sessions/s1")

    assert response.status_code == 200
    assert not api_runtime.session_store.session_exists("s1")
    assert not (api_runtime.sessions_dir / "s1.jsonl").exists()
    assert not (api_runtime.sessions_dir / "s1_state.json").exists()


def test_delete_session_not_found(client):
    response = client.delete("/sessions/missing")

    assert response.status_code == 404
    assert response.json()["detail"]["error_code"] == "SESSION_NOT_FOUND"
