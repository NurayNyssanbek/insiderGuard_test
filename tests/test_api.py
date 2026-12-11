import pytest
from fastapi.testclient import TestClient

from insiderguard.web.app import create_app


@pytest.fixture(scope="module")
def client(exported):
    settings, _ = exported
    return TestClient(create_app(settings))


@pytest.mark.parametrize("path", ["/", "/alerts", "/alerts?k=5&status=New", "/users", "/users?show=all",
                                  "/metrics", "/health", "/api/meta", "/api/metrics", "/api/users"])
def test_pages_and_endpoints_respond(client, path):
    assert client.get(path).status_code == 200


def test_alert_queue_and_detail(client):
    q = client.get("/api/alerts?k=5").json()
    assert 0 < len(q["alerts"]) <= 5
    assert [a["rank"] for a in q["alerts"]] == sorted(a["rank"] for a in q["alerts"])
    aid = q["alerts"][0]["alert_id"]
    detail = client.get(f"/api/alerts/{aid}").json()
    assert len(detail["reasons"]) == 3
    assert client.get(f"/alerts/{aid}").status_code == 200
    user = q["alerts"][0]["user"]
    assert client.get(f"/users/{user}").status_code == 200
    assert client.get(f"/api/users/{user}").json()["user"]["user"] == user


def test_verdict_roundtrip(client):
    aid = client.get("/api/alerts").json()["alerts"][0]["alert_id"]
    r = client.post(f"/api/alerts/{aid}/verdict", json={"verdict": "benign", "comment": "backup job"})
    assert r.status_code == 200 and r.json()["status"] == "Benign"
    assert client.get("/api/alerts").json()["alerts"][0]["status"] == "Benign"
    r = client.post(f"/alerts/{aid}/verdict", data={"verdict": "confirmed"}, follow_redirects=False)
    assert r.status_code == 303
    assert client.get(f"/api/alerts/{aid}").json()["status"] == "Confirmed"


def test_invalid_input(client):
    aid = client.get("/api/alerts").json()["alerts"][0]["alert_id"]
    assert client.post(f"/api/alerts/{aid}/verdict", json={"verdict": "delete"}).status_code == 422
    assert client.get("/api/alerts/A-0-0000").status_code == 404
    assert client.get("/users/NOBODY").status_code == 404


def test_not_ready(tmp_path):
    from insiderguard.config import load_settings
    s = load_settings(dataset="demo")
    s.paths.outputs = str(tmp_path)
    c = TestClient(create_app(s))
    assert c.get("/").status_code == 503
    assert c.get("/api/alerts").status_code == 503
