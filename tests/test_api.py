import io
import time
import zipfile

from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import AUTH, SAMPLE_DIR


def wait_done(client, run_id, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(f"/runs/{run_id}").json()
        if r["status"] in ("done", "failed"):
            return r
        time.sleep(0.2)
    raise AssertionError("run did not finish")


def sample_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for p in sorted(SAMPLE_DIR.glob("*.txt")):
            zf.write(p, f"show/{p.name}")
        zf.writestr("__MACOSX/show/._junk.txt", "junk")
    return buf.getvalue()


def test_health():
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["database"] == "ok"


def test_write_endpoints_need_token():
    with TestClient(app) as c:
        files = {"files": ("e.txt", b"x", "text/plain")}
        assert c.post("/shows", files=files).status_code == 401
        assert c.post("/shows", files=files, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.post("/shows/1/runs", json={}).status_code == 401


def test_upload_run_and_export(sample_files):
    with TestClient(app) as c:
        r = c.post("/shows", files={"files": ("duke.zip", sample_zip(), "application/zip")}, headers=AUTH)
        assert r.status_code == 201, r.text
        show = r.json()
        assert show["episode_count"] == 50 and show["event_count"] == 3727
        assert c.get(f"/shows/{show['show_id']}").json()["parse_warnings"] == []

        r = c.post(f"/shows/{show['show_id']}/runs", json={}, headers=AUTH)
        assert r.status_code == 202
        run = r.json()
        assert run["config"]["prompt_versions"]["judge"] == "v2"
        assert c.post(f"/shows/{show['show_id']}/runs", json={}, headers=AUTH).status_code in (202, 409)

        done = wait_done(c, run["run_id"])
        assert done["status"] == "done", done["error"]

        promos = c.get(f"/runs/{run['run_id']}/promos").json()
        assert promos["count"] == 30
        p = promos["promos"][0]
        assert p["rank"] == 1 and 20 <= p["duration_s"] <= 60
        assert set(p["scores"]) == {"hook", "cliffhanger", "standalone", "final"}
        assert p["segments"][0]["start"].count(":") == 1

        csv = c.get(f"/runs/{run['run_id']}/promos?format=csv")
        assert csv.headers["content-type"].startswith("text/csv")
        assert len(csv.text.strip().splitlines()) == 31

        cands = c.get(f"/runs/{run['run_id']}/candidates").json()
        assert cands["count"] >= 30
        judged = [x for x in cands["candidates"] if x["judgment"]]
        assert judged and set(judged[0]["detail"]) >= {"hook", "cliffhanger", "standalone", "checks", "signals"}

        one = c.get(f"/promos/{p['promo_id']}").json()
        assert one["transcript"][0]["lines"]


def test_rejects_bad_upload():
    with TestClient(app) as c:
        r = c.post("/shows", files={"files": ("x.pdf", b"%PDF", "application/pdf")}, headers=AUTH)
        assert r.status_code == 422


def test_results_page_renders(sample_files):
    with TestClient(app) as c:
        r = c.get("/")
        assert r.status_code == 200 and "Promo Finder" in r.text
        run_id = c.get("/runs/1").json().get("run_id")
        if run_id:
            v = c.get(f"/runs/{run_id}/view")
            assert v.status_code == 200
        assert c.get("/runs/999999/view").status_code == 404


def test_upload_page_renders():
    with TestClient(app) as c:
        r = c.get("/new")
        assert r.status_code == 200 and "Upload &amp; run full pipeline" in r.text


def test_add_episodes_to_show():
    from tests.conftest import FIXTURES
    mini = (FIXTURES / "mini_episode.txt").read_bytes()  # episode 7
    with TestClient(app) as c:
        show = c.post("/shows", headers=AUTH, files={"files": ("ep7.txt", mini, "text/plain")},
                      data={"name": "grow"}).json()
        sid = show["show_id"]
        ep8 = mini.replace(b"EPISODE NUMBER: Episode 7", b"EPISODE NUMBER: Episode 8")
        assert c.post(f"/shows/{sid}/episodes", files={"files": ("e.txt", ep8, "text/plain")}).status_code == 401
        r = c.post(f"/shows/{sid}/episodes", headers=AUTH,
                   files=[("files", ("ep7.txt", mini, "text/plain")), ("files", ("ep8.txt", ep8, "text/plain"))])
        body = r.json()
        assert r.status_code == 201 and body["added"] == [8] and body["skipped"] == [7]
        assert [e["number"] for e in body["show"]["episodes"]] == [7, 8]
        r = c.post(f"/shows/{sid}/episodes", headers=AUTH, data={"replace": "true"},
                   files={"files": ("ep7.txt", mini, "text/plain")}).json()
        assert r["replaced"] == [7] and r["show"]["episode_count"] == 2
        run = c.post(f"/shows/{sid}/runs", headers=AUTH, json={"episodes": [8]}).json()
        assert wait_done(c, run["run_id"])["status"] == "done"
        assert c.get(f"/new?show={sid}").status_code == 200
