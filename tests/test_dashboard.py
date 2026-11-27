"""Dashboard API smoke test: start an episode, inject faults, read state (no browser needed)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from signalsense.dashboard.app import app, session

pytestmark = pytest.mark.sumo


def test_dashboard_end_to_end():
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        opts = client.get("/api/options").json()
        assert "ua_mp_pcu" in {c["id"] for c in opts["controllers"]}
        assert client.post("/api/fault", json={"approach": "E", "kind": "blackout"}).status_code == 409
        r = client.post("/api/start", json={"controller": "ua_actuated", "scenario": "moderate", "seed": 1})
        assert r.status_code == 200 and r.json()["geometry"]["lanes"]
        client.post("/api/pause")  # stop the background clock; step by hand for determinism
        for _ in range(30):
            session.advance()
        assert (
            client.post("/api/fault", json={"approach": "E", "kind": "blackout", "duration_s": 60}).status_code == 200
        )
        assert client.post("/api/surge", json={"approach": "N", "vehicles": 10}).status_code == 200
        assert client.post("/api/ped/S").status_code == 200
        assert client.post("/api/crash/5").status_code == 200
        for _ in range(10):
            session.advance()
        state = client.get("/api/state").json()
        assert state["type"] == "state" and state["t"] == 41
        assert {a["name"] for a in state["approaches"]} == {"N", "E", "S", "W"}
        assert next(a for a in state["approaches"] if a["name"] == "E")["health"] == "failed"
        assert state["stats"]["conflicts"] == 0
        kinds = {e["kind"] for e in state["log"]}
        assert {"fault", "camera"} <= kinds
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "state"
        assert client.post("/api/start", json={"controller": "nope"}).status_code == 400
    session.stop()
