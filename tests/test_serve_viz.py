import json
import re
import sys
import types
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


def test_locate_bad_k_returns_400_without_model_load(client, monkeypatch):
    loaded = {"value": False}

    class ExplodingSentenceTransformer:
        def __init__(self, *_args, **_kwargs):
            loaded["value"] = True
            raise AssertionError("/locate should reject bad k before loading model")

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(SentenceTransformer=ExplodingSentenceTransformer),
    )

    r = client.get("/locate?q=aneurysm&k=bad")
    assert r.status_code == 400
    assert r.is_json
    assert r.get_json()["error"] == "bad_k"
    assert loaded["value"] is False


def test_search_bad_limit_returns_400_json(client):
    r = client.get("/search?q=thrombectomy&limit=bad")
    assert r.status_code == 400
    assert r.is_json
    assert r.get_json()["error"] == "bad_limit"


def test_search_large_limit_is_capped(client, fake_db):
    r = client.get("/search?q=thrombectomy&limit=999")
    assert r.status_code == 200

    search_queries = [
        params for sql, params in fake_db["executed_queries"]
        if "ILIKE" in sql
    ]
    assert search_queries
    assert search_queries[-1] == ("%thrombectomy%", 50)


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


@pytest.fixture
def client_sector(fake_viz3d_dir, fake_clusters_json, monkeypatch):
    import serve_viz
    monkeypatch.setattr(serve_viz, "VIZ_DIR", fake_viz3d_dir)
    monkeypatch.setattr(serve_viz, "CLUSTERS_JSON", fake_clusters_json)
    monkeypatch.setattr(serve_viz, "CENTROIDS_3D_NPY", fake_viz3d_dir / "cluster_centroids_3d.npy")
    monkeypatch.setattr(serve_viz, "_require_frontend", lambda: None)
    app = serve_viz.make_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_sector_at_returns_nearest_centroid(client_sector):
    r = client_sector.get("/sector_at?x=1.1&y=1.0&z=1.0")
    assert r.status_code == 200
    data = r.get_json()
    assert data["nearest"]["cluster_id"] == 1
    assert data["is_deep_space"] is False
    assert len(data["nearby"]) >= 1
    distances = [n["distance_3d"] for n in data["nearby"]]
    assert distances == sorted(distances)


def test_sector_at_deep_space_flag(client_sector):
    r = client_sector.get("/sector_at?x=1000&y=1000&z=1000")
    assert r.status_code == 200
    assert r.get_json()["is_deep_space"] is True


def test_sector_at_bad_coords_400(client_sector):
    r = client_sector.get("/sector_at?x=foo&y=1&z=1")
    assert r.status_code == 400


@pytest.fixture
def client_neighbors_cluster(fake_viz3d_dir, fake_clusters_json, fake_centroids_768d, monkeypatch):
    import serve_viz
    monkeypatch.setattr(serve_viz, "VIZ_DIR", fake_viz3d_dir)
    monkeypatch.setattr(serve_viz, "CLUSTERS_JSON", fake_clusters_json)
    monkeypatch.setattr(serve_viz, "CENTROIDS_768D_NPY", fake_centroids_768d)
    monkeypatch.setattr(serve_viz, "_require_frontend", lambda: None)
    app = serve_viz.make_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_neighbors_cluster_returns_top_k(client_neighbors_cluster):
    r = client_neighbors_cluster.get("/neighbors/cluster/0?k=2")
    assert r.status_code == 200
    data = r.get_json()
    assert data["query_cluster_id"] == 0
    ids = [n["cluster_id"] for n in data["neighbors"]]
    assert 0 not in ids
    assert ids[0] == 1
    assert len(ids) == 2


def test_neighbors_cluster_unknown_404(client_neighbors_cluster):
    r = client_neighbors_cluster.get("/neighbors/cluster/999")
    assert r.status_code == 404
    assert r.get_json()["error"] == "unknown_cluster"


def test_neighbors_cluster_rejects_non_positive_k(client_neighbors_cluster):
    r = client_neighbors_cluster.get("/neighbors/cluster/0?k=0")
    assert r.status_code == 400
    assert r.is_json
    assert r.get_json()["error"] == "bad_k"


def test_neighbors_paper_uses_pgvector(client):
    r = client.get("/neighbors/paper/W001?k=2")
    assert r.status_code == 200
    data = r.get_json()
    assert data["query_paper_id"] == "W001"
    ids = [n["id"] for n in data["neighbors"]]
    assert ids == ["W002", "W003"]
    assert data["neighbors"][0]["cosine"] == pytest.approx(0.88, abs=1e-6)


def test_neighbors_paper_sql_uses_halfvec_hnsw_expression(client, fake_db):
    r = client.get("/neighbors/paper/W001?k=2")
    assert r.status_code == 200

    neighbor_queries = [
        sql for sql, _params in fake_db["executed_queries"]
        if "<=>" in sql and "ORDER BY" in sql
    ]
    assert neighbor_queries, "paper-neighbor query was not executed"
    normalized_sql = " ".join(neighbor_queries[-1].split()).lower()

    assert "halfvec(768)" in normalized_sql
    assert re.search(
        r"order by\s+\(?embedding_biobert\)?::halfvec\(768\)\s*<=>",
        normalized_sql,
    )
    assert re.search(
        r"<=>\s*\(select\s+\(?embedding_biobert\)?::halfvec\(768\)",
        normalized_sql,
    )
    assert not re.search(r"order by\s+embedding_biobert\s*<=>", normalized_sql)


def test_neighbors_paper_rejects_non_positive_k(client):
    r = client.get("/neighbors/paper/W001?k=0")
    assert r.status_code == 400
    assert r.is_json
    assert r.get_json()["error"] == "bad_k"


def test_neighbors_paper_no_embedding_409(client):
    r = client.get("/neighbors/paper/W_NULL")
    assert r.status_code == 409
    assert r.get_json()["error"] == "no_embedding"


def test_neighbors_paper_unknown_404(client):
    r = client.get("/neighbors/paper/W_UNKNOWN")
    assert r.status_code == 404
