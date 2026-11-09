import json

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import get_settings
from app.db.models import LLMProvider
from app.db.session import SessionLocal
from app.main import app, current_llm
from tests.conftest import AUTH, FIXTURES


def test_every_page_renders():
    mini = (FIXTURES / "mini_episode.txt").read_bytes()
    with TestClient(app) as c:
        sid = c.post("/shows", headers=AUTH, files={"files": ("e7.txt", mini, "text/plain")}, data={"name": "ui"}).json()["show_id"]
        rid = c.post(f"/shows/{sid}/runs", headers=AUTH, json={}).json()["run_id"]
        for _ in range(100):
            if c.get(f"/runs/{rid}").json()["status"] in ("done", "failed"):
                break
        assert c.get(f"/runs/{rid}").json()["config"]["llm"]["kind"] == "fake"
        pages = ["/", f"/shows/{sid}/view", f"/r/{rid}", f"/r/{rid}/promos", f"/r/{rid}/candidates",
                 "/new", f"/new?show={sid}", "/settings", "/about"]
        for path in pages:
            r = c.get(path)
            assert r.status_code == 200, path
            assert "Models &amp; keys" in r.text  # shared nav
        if c.get(f"/runs/{rid}/promos").json()["count"]:
            assert c.get(f"/r/{rid}/p/1").status_code == 200
        assert c.get(f"/runs/{rid}/view").url.path == f"/r/{rid}"  # old link redirects
        assert c.get("/r/999999").status_code == 404


def test_settings_keys_are_encrypted_masked_and_switch_provider(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "llm_provider", "gemini")
    monkeypatch.setattr(s, "gemini_api_keys", "")
    with TestClient(app) as c:
        assert c.get("/settings/llm").status_code == 200
        assert c.get("/settings/llm", headers=AUTH).json()["effective"]["ready"] is False

        r = c.put("/settings/llm/openai", headers=AUTH, json={
            "label": "Kuku model", "base_url": "https://llm.kuku.example/v1/", "models": "kuku-drama-1\nkuku-drama-mini",
            "add_keys": ["sk-kuku-secret-123456"]})
        assert r.status_code == 200
        body = r.json()
        p = body["providers"]["openai"]
        assert p["models"] == ["kuku-drama-1", "kuku-drama-mini"] and p["base_url"] == "https://llm.kuku.example/v1"
        assert p["keys"][0]["mask"] == "sk-k…3456" and p["keys"][0]["readable"]
        assert "sk-kuku-secret-123456" not in json.dumps(body)
        with SessionLocal() as db:
            row = db.scalar(select(LLMProvider).where(LLMProvider.kind == "openai"))
            assert "secret" not in json.dumps(row.keys)  # stored encrypted

        assert c.post("/settings/llm/huggingface/activate", headers=AUTH).status_code == 422  # no key yet
        eff = c.post("/settings/llm/openai/activate", headers=AUTH).json()["effective"]
        assert eff["kind"] == "openai" and eff["label"] == "Kuku model" and eff["source"] == "settings"
        cfg = current_llm()
        assert cfg.keys == ["sk-kuku-secret-123456"] and cfg.models[0] == "kuku-drama-1"

        c.put("/settings/llm/openai", headers=AUTH, json={"add_keys": ["sk-new-key-abcdef"]})
        assert current_llm().keys == ["sk-new-key-abcdef"]  # one key for OpenAI-compatible: replaced

        assert c.put("/settings/llm/openai", headers=AUTH, json={"base_url": "ftp://x"}).status_code == 422
        assert c.post("/settings/llm/use-env", headers=AUTH).json()["effective"] is None or \
            current_llm().source == "env"
    with SessionLocal() as db:
        db.query(LLMProvider).delete()
        db.commit()
