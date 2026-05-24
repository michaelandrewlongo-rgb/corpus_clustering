import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def client(fake_viz3d_dir, fake_clusters_json, fake_db, monkeypatch):
    import serve_viz
    monkeypatch.setattr(serve_viz, "VIZ_DIR", fake_viz3d_dir)
    monkeypatch.setattr(serve_viz, "CLUSTERS_JSON", fake_clusters_json)
    monkeypatch.setattr(serve_viz, "_require_frontend", lambda: None)
    app = serve_viz.make_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_points_bin_content_length(client, fake_viz3d_dir):
    r = client.get("/points.bin")
    assert r.status_code == 200
    expected = (fake_viz3d_dir / "points.bin").stat().st_size
    assert int(r.headers["Content-Length"]) == expected
    assert r.headers["Content-Type"] == "application/octet-stream"


def test_clusters_json_served(client):
    r = client.get("/clusters.json")
    assert r.status_code == 200
    data = r.get_json()
    assert data["meta"]["n_clusters"] == 3
    assert "0" in data["clusters"]


def test_paper_known_id(client):
    r = client.get("/paper/W001")
    assert r.status_code == 200
    data = r.get_json()
    assert data["title"] == "Lumbar fusion outcomes"
    assert data["primary_domain"] == "spine"


def test_paper_unknown_id_returns_404(client):
    r = client.get("/paper/W999")
    assert r.status_code == 404


def test_search_returns_matches(client):
    r = client.get("/search?q=thrombectomy")
    assert r.status_code == 200
    data = r.get_json()
    assert len(data) >= 1
    assert any(item["id"] == "W002" for item in data)


@pytest.fixture
def client_with_ids(fake_viz3d_dir, fake_clusters_json, fake_db, fake_ids_npy, monkeypatch):
    import serve_viz
    monkeypatch.setattr(serve_viz, "VIZ_DIR", fake_viz3d_dir)
    monkeypatch.setattr(serve_viz, "CLUSTERS_JSON", fake_clusters_json)
    monkeypatch.setattr(serve_viz, "IDS_NPY", fake_ids_npy)
    monkeypatch.setattr(serve_viz, "_require_frontend", lambda: None)
    app = serve_viz.make_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_paper_at_index_returns_paper(client_with_ids):
    r = client_with_ids.get("/paper_at_index/0")
    assert r.status_code == 200
    assert r.get_json()["id"] == "W001"


def test_paper_at_index_out_of_range(client_with_ids):
    r = client_with_ids.get("/paper_at_index/9999")
    assert r.status_code == 404
