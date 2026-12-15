import tempfile
from fastapi.testclient import TestClient

import app.main as main_mod
from app.schemas import ChatResponse, Source
from app.storage import JsonStore


def test_fastapi_upload_and_list(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        test_store = JsonStore(d)
        monkeypatch.setattr(main_mod, "store", test_store)
        monkeypatch.setattr(main_mod, "UPLOAD_DIR", f"{d}/uploads")
        monkeypatch.setattr("app.ingest.service.probe_duration", lambda p: 10.0)
        # Ensure main_mod uses patched probe_duration via ingest_many default or monkeypatch:
        monkeypatch.setattr(
            main_mod,
            "ingest_many",
            lambda payload, st, up: __import__("app.ingest.service", fromlist=["ingest_many"]).ingest_many(
                payload, st, up, probe=lambda p: 10.0
            ),
        )

        client = TestClient(main_mod.app)
        resp = client.post(
            "/upload",
            files=[("files", ("clip.mp4", b"fakevideo", "video/mp4"))],
        )
        assert resp.status_code == 200
        vids = resp.json()
        assert len(vids) == 1
        assert vids[0]["status"] == "uploaded"

        list_resp = client.get("/videos")
        assert list_resp.status_code == 200
        assert len(list_resp.json()) == 1

        status_resp = client.get("/analyze/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["status"] in {"idle", "running", "done", "error"}

        vid_id = vids[0]["id"]
        del_resp = client.delete(f"/videos/{vid_id}")
        assert del_resp.status_code == 200
        assert client.get("/videos").json() == []


def test_fastapi_chat_endpoint(monkeypatch):
    monkeypatch.setattr(
        main_mod,
        "answer_question",
        lambda req, store, work_dir: ChatResponse(
            answer="FastAPI is installed [v1, 0.0-5.0]",
            standalone_question=req.question,
            citations=[Source(video_id="v1", start=0.0, end=5.0, modality="audio")],
            found_evidence=True,
        ),
    )
    client = TestClient(main_mod.app)
    resp = client.post("/chat", json={"question": "How is FastAPI installed?", "scope": "all"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["found_evidence"] is True
    assert body["citations"][0]["video_id"] == "v1"

