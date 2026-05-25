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


@pytest.fixture
def health_context(
    fake_viz3d_dir,
    fake_clusters_json,
    fake_db,
    fake_ids_npy,
    fake_centroids_768d,
    monkeypatch,
):
    import serve_viz

    (fake_viz3d_dir / "index.html").write_text("<!doctype html><title>demo</title>")
    monkeypatch.setattr(serve_viz, "VIZ_DIR", fake_viz3d_dir)
    monkeypatch.setattr(serve_viz, "CLUSTERS_JSON", fake_clusters_json)
    monkeypatch.setattr(serve_viz, "IDS_NPY", fake_ids_npy)
    monkeypatch.setattr(serve_viz, "CENTROIDS_768D_NPY", fake_centroids_768d)
    monkeypatch.setattr(serve_viz, "CENTROIDS_3D_NPY", fake_viz3d_dir / "cluster_centroids_3d.npy")
    app = serve_viz.make_app()
    app.config["TESTING"] = True
    return {
        "client": app.test_client(),
        "centroids_768d": fake_centroids_768d,
    }


def test_healthz_happy_path_reports_required_checks(health_context):
    r = health_context["client"].get("/healthz")

    assert r.status_code == 200
    assert r.is_json
    data = r.get_json()
    assert data["status"] == "ok"
    assert isinstance(data["checks"], dict)

    expected_required = {
        "frontend_index",
        "manifest_points",
        "ids_npy",
        "cluster_index",
        "artifact_consistency",
        "centroids_3d",
        "centroids_768d",
        "db",
        "db_schema",
    }
    assert expected_required <= set(data["checks"])
    for name in expected_required:
        assert data["checks"][name]["status"] == "ok"
        assert data["checks"][name]["required"] is True


def test_healthz_missing_required_artifact_returns_degraded_503(health_context):
    health_context["centroids_768d"].unlink()

    r = health_context["client"].get("/healthz")

    assert r.status_code == 503
    data = r.get_json()
    assert data["status"] == "degraded"
    assert data["checks"]["centroids_768d"]["status"] != "ok"
    assert data["checks"]["centroids_768d"]["required"] is True


def test_startup_validation_strict_raises_but_allow_degraded_does_not(monkeypatch, capsys):
    import serve_viz

    def fail_frontend():
        raise RuntimeError("missing frontend")

    monkeypatch.setattr(serve_viz, "_require_frontend", fail_frontend)
    monkeypatch.setattr(
        serve_viz,
        "build_health_report",
        lambda: ({"status": "degraded", "checks": {"frontend_index": {"status": "fail", "required": True}}}, 503),
    )

    with pytest.raises(RuntimeError, match="missing frontend"):
        serve_viz._run_startup_validation(allow_degraded_startup=False)

    serve_viz._run_startup_validation(allow_degraded_startup=True)
    assert "degraded" in capsys.readouterr().out.lower()


def test_main_passes_allow_degraded_startup_flag(monkeypatch):
    import serve_viz

    seen = {}

    class FakeApp:
        def run(self, *, host, port, debug):
            seen["run"] = {"host": host, "port": port, "debug": debug}

    def fake_validation(*, allow_degraded_startup):
        seen["allow_degraded_startup"] = allow_degraded_startup

    monkeypatch.setattr(sys, "argv", ["serve_viz.py", "--allow-degraded-startup", "--host", "0.0.0.0", "--port", "9999"])
    monkeypatch.setattr(serve_viz, "_run_startup_validation", fake_validation)
    monkeypatch.setattr(serve_viz, "make_app", lambda: FakeApp())

    serve_viz.main()

    assert seen["allow_degraded_startup"] is True
    assert seen["run"] == {"host": "0.0.0.0", "port": 9999, "debug": False}


def test_healthz_artifact_consistency_mismatch_returns_degraded_503(health_context, fake_clusters_json):
    cluster_index = json.loads(fake_clusters_json.read_text())
    cluster_index["meta"]["n_papers"] = 999
    fake_clusters_json.write_text(json.dumps(cluster_index))

    r = health_context["client"].get("/healthz")

    assert r.status_code == 503
    data = r.get_json()
    assert data["status"] == "degraded"
    assert data["checks"]["artifact_consistency"]["required"] is True
    assert data["checks"]["artifact_consistency"]["status"] == "fail"
    assert "n_points" in data["checks"]["artifact_consistency"]["detail"]["error"]


def test_healthz_db_schema_probe_failure_returns_degraded_503(health_context, monkeypatch):
    class FailingSchemaCursor:
        def __init__(self):
            self._rows = []

        def execute(self, sql, params=None):
            sql_lower = sql.lower()
            if "select 1" in sql_lower:
                self._rows = [(1,)]
                return
            if "from works" in sql_lower:
                raise RuntimeError("missing column primary_domain")
            self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def close(self):
            pass

    class FailingSchemaConn:
        def cursor(self):
            return FailingSchemaCursor()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr("db.connect", lambda *args, **kwargs: FailingSchemaConn())

    r = health_context["client"].get("/healthz")

    assert r.status_code == 503
    data = r.get_json()
    assert data["status"] == "degraded"
    assert data["checks"]["db"]["status"] == "ok"
    assert data["checks"]["db_schema"]["required"] is True
    assert data["checks"]["db_schema"]["status"] == "fail"
    assert "primary_domain" in data["checks"]["db_schema"]["detail"]["error"]


def test_healthz_reads_ids_npy_header_without_loading_object_array(health_context, fake_ids_npy, monkeypatch):
    import numpy as np
    import serve_viz

    real_load = np.load

    def guarded_load(path, *args, **kwargs):
        if Path(path) == fake_ids_npy:
            raise AssertionError("/healthz must inspect ids.npy header without loading object array")
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(serve_viz.np, "load", guarded_load)

    r = health_context["client"].get("/healthz")

    assert r.status_code == 200
    data = r.get_json()
    assert data["checks"]["ids_npy"]["status"] == "ok"
    assert data["status"] == "ok"


def test_healthz_does_not_import_sentence_transformers(health_context, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "sentence_transformers" or name.startswith("sentence_transformers."):
            raise AssertionError("/healthz must not import sentence_transformers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    r = health_context["client"].get("/healthz")

    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"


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


def test_locate_top_results_include_cluster_name(
    fake_viz3d_dir,
    fake_clusters_json,
    fake_centroids_768d,
    fake_db,
    monkeypatch,
):
    import numpy as np
    import serve_viz

    fake_clusters_json.write_text(json.dumps({
        "meta": {"n_papers": 4, "n_clusters": 3, "cluster_id_order": [0, 1, 2]},
        "clusters": {
            "0": {
                "cluster_id": 0,
                "name": "Lumbar Fusion Outcomes",
                "size": 2,
                "primary_domain": "spine",
                "terms": ["tlif"],
            },
            "1": {
                "cluster_id": 1,
                "name": "Cerebrovascular Thrombectomy",
                "size": 1,
                "primary_domain": "cerebrovascular",
                "terms": ["mca"],
            },
            "2": {
                "cluster_id": 2,
                "name": "Tumor Skull Base",
                "size": 1,
                "primary_domain": "tumor_skull_base",
                "terms": ["gbm"],
                "is_subcluster": True,
                "parent_top_level_id": 0,
            },
        },
    }))

    class FakeSentenceTransformer:
        def __init__(self, *_args, **_kwargs):
            pass

        def encode(self, text, normalize_embeddings=False):
            assert text == "lumbar fusion"
            assert normalize_embeddings is False
            vec = np.zeros(768, dtype=np.float32)
            vec[0] = 1.0
            return vec

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer),
    )
    monkeypatch.setattr(serve_viz, "VIZ_DIR", fake_viz3d_dir)
    monkeypatch.setattr(serve_viz, "CLUSTERS_JSON", fake_clusters_json)
    monkeypatch.setattr(serve_viz, "CENTROIDS_768D_NPY", fake_centroids_768d)
    monkeypatch.setattr(serve_viz, "_require_frontend", lambda: None)

    app = serve_viz.make_app()
    app.config["TESTING"] = True
    r = app.test_client().get("/locate?q=lumbar%20fusion&k=3")

    assert r.status_code == 200
    top = r.get_json()["top"]
    assert [item["cluster_id"] for item in top] == [0, 1, 2]
    assert [item["name"] for item in top] == [
        "Lumbar Fusion Outcomes",
        "Cerebrovascular Thrombectomy",
        "Tumor Skull Base",
    ]

    # cluster 0 is top-level, not a subcluster
    assert top[0]["is_subcluster"] is False
    assert top[0]["parent_name"] is None

    # cluster 1 is top-level, not a subcluster
    assert top[1]["is_subcluster"] is False
    assert top[1]["parent_name"] is None

    # cluster 2 is a subcluster of cluster 0
    assert top[2]["is_subcluster"] is True
    assert top[2]["parent_name"] == "Lumbar Fusion Outcomes"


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
