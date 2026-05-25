"""Local Flask server for the 3D cluster visualization.

Run: python scripts/serve_viz.py [--port 8765]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

from flask import Flask, abort, jsonify, send_file, send_from_directory, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import db  # type: ignore
import numpy as np

VIZ_DIR = ROOT / "reports" / "full" / "viz3d"
CLUSTERS_JSON = ROOT / "reports" / "full" / "cluster_index.json"
IDS_NPY = ROOT / "data" / "full" / "ids.npy"
CENTROIDS_768D_NPY = ROOT / "reports" / "full" / "cluster_centroids_768d.npy"
CENTROIDS_3D_NPY = ROOT / "reports" / "full" / "viz3d" / "cluster_centroids_3d.npy"
DEEP_SPACE_DISTANCE = 6.0  # 3D UMAP units; tune in UAT
LOCATE_MODEL_ID = "pritamdeka/S-PubMedBert-MS-MARCO"
MAX_DEMO_QUERY_COUNT = 50


class BadQueryParam(ValueError):
    def __init__(self, name: str):
        super().__init__(name)
        self.name = name


def parse_int_arg(name: str, default: int, min_value: int, max_value: int) -> int:
    """Parse an integer query arg; absent uses default, above max is clamped."""
    raw = request.args.get(name)
    if raw is None:
        value = default
    else:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            raise BadQueryParam(name) from None
    if value < min_value:
        raise BadQueryParam(name)
    return min(value, max_value)


def bad_int_arg_response(exc: BadQueryParam):
    return jsonify({"error": f"bad_{exc.name}"}), 400


def _require_frontend() -> None:
    for name in ("index.html",):
        if not (VIZ_DIR / name).exists():
            raise RuntimeError(
                f"Missing frontend asset: {VIZ_DIR/name}. "
                f"Run scripts/build_umap3d.py first, then commit index.html + app.js (and module assets)."
            )


def _validate_manifest() -> dict:
    manifest_path = VIZ_DIR / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"Missing manifest: {manifest_path}. Run scripts/build_umap3d.py.")
    manifest = json.loads(manifest_path.read_text())
    pts = VIZ_DIR / "points.bin"
    if pts.stat().st_size != manifest["n_points"] * manifest["row_bytes"]:
        raise RuntimeError(
            f"points.bin size mismatch: got {pts.stat().st_size}, "
            f"manifest says {manifest['n_points'] * manifest['row_bytes']}"
        )
    return manifest


def _validate_db() -> None:
    with db.connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT 1")
        assert cur.fetchone() == (1,)


def _health_result(status: str, *, required: bool, detail=None) -> dict:
    result = {"status": status, "required": required}
    if detail is not None:
        result["detail"] = detail
    return result


def _health_ok(detail=None, *, required: bool = True) -> dict:
    return _health_result("ok", required=required, detail=detail)


def _health_fail(detail=None, *, required: bool = True) -> dict:
    return _health_result("fail", required=required, detail=detail)


def _as_plain_int(value) -> int | None:
    return value if type(value) is int else None


def _check_frontend_index() -> dict:
    path = VIZ_DIR / "index.html"
    try:
        if not path.is_file():
            return _health_fail({"path": str(path), "error": "missing"})
        return _health_ok({"path": str(path), "size_bytes": path.stat().st_size})
    except Exception as exc:
        return _health_fail({"path": str(path), "error": str(exc)})


def _check_manifest_points() -> dict:
    manifest_path = VIZ_DIR / "manifest.json"
    points_path = VIZ_DIR / "points.bin"
    try:
        if not manifest_path.is_file():
            return _health_fail({"path": str(manifest_path), "error": "missing"})
        manifest = json.loads(manifest_path.read_text())
        if not isinstance(manifest, dict):
            return _health_fail({"path": str(manifest_path), "error": "not an object"})
        n_points = _as_plain_int(manifest.get("n_points"))
        row_bytes = _as_plain_int(manifest.get("row_bytes"))
        if n_points is None or n_points < 0:
            return _health_fail({"path": str(manifest_path), "error": "bad n_points"})
        if row_bytes is None or row_bytes <= 0:
            return _health_fail({"path": str(manifest_path), "error": "bad row_bytes"})
        if not points_path.is_file():
            return _health_fail({"path": str(points_path), "error": "missing"})
        actual_size = points_path.stat().st_size
        expected_size = n_points * row_bytes
        if actual_size != expected_size:
            return _health_fail({
                "path": str(points_path),
                "error": "size_mismatch",
                "actual_size_bytes": actual_size,
                "expected_size_bytes": expected_size,
            })
        return _health_ok({
            "manifest_path": str(manifest_path),
            "points_path": str(points_path),
            "n_points": n_points,
            "row_bytes": row_bytes,
            "points_size_bytes": actual_size,
        })
    except Exception as exc:
        return _health_fail({"path": str(manifest_path), "error": str(exc)})


def _check_ids_npy() -> dict:
    path = IDS_NPY
    try:
        if not path.is_file():
            return _health_fail({"path": str(path), "error": "missing"})
        arr = np.load(path, allow_pickle=True)
        shape = [int(dim) for dim in arr.shape]
        if arr.ndim != 1 or arr.shape[0] <= 0:
            return _health_fail({"path": str(path), "error": "bad_shape", "shape": shape})
        return _health_ok({"path": str(path), "shape": shape, "dtype": str(arr.dtype)})
    except Exception as exc:
        return _health_fail({"path": str(path), "error": str(exc)})


def _check_cluster_index() -> dict:
    path = CLUSTERS_JSON
    try:
        if not path.is_file():
            return _health_fail({"path": str(path), "error": "missing"})
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            return _health_fail({"path": str(path), "error": "not an object"})
        meta = data.get("meta")
        clusters = data.get("clusters")
        if not isinstance(meta, dict):
            return _health_fail({"path": str(path), "error": "missing meta"})
        n_clusters = _as_plain_int(meta.get("n_clusters"))
        if n_clusters is None or n_clusters <= 0:
            return _health_fail({"path": str(path), "error": "bad n_clusters"})
        if not isinstance(clusters, dict) or not clusters:
            return _health_fail({"path": str(path), "error": "clusters missing or empty"})
        if len(clusters) != n_clusters:
            return _health_fail({
                "path": str(path),
                "error": "cluster_count_mismatch",
                "n_clusters": n_clusters,
                "clusters_mapping_count": len(clusters),
            })
        for key, entry in clusters.items():
            if not isinstance(entry, dict):
                return _health_fail({"path": str(path), "error": "bad cluster entry", "cluster_key": str(key)})
            cluster_id = _as_plain_int(entry.get("cluster_id"))
            size = _as_plain_int(entry.get("size"))
            primary_domain = entry.get("primary_domain")
            terms = entry.get("terms")
            if cluster_id is None or str(cluster_id) != str(key):
                return _health_fail({"path": str(path), "error": "bad cluster_id", "cluster_key": str(key)})
            if size is None or size < 0:
                return _health_fail({"path": str(path), "error": "bad size", "cluster_key": str(key)})
            if not isinstance(primary_domain, str) or not primary_domain:
                return _health_fail({"path": str(path), "error": "bad primary_domain", "cluster_key": str(key)})
            if not isinstance(terms, list):
                return _health_fail({"path": str(path), "error": "bad terms", "cluster_key": str(key)})
        return _health_ok({"path": str(path), "n_clusters": n_clusters})
    except Exception as exc:
        return _health_fail({"path": str(path), "error": str(exc)})


def _check_npy_matrix(path: Path, *, expected_last_dim: int) -> dict:
    try:
        if not path.is_file():
            return _health_fail({"path": str(path), "error": "missing"})
        arr = np.load(path, allow_pickle=False, mmap_mode="r")
        shape = [int(dim) for dim in arr.shape]
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] != expected_last_dim:
            return _health_fail({
                "path": str(path),
                "error": "bad_shape",
                "shape": shape,
                "expected_last_dim": expected_last_dim,
            })
        return _health_ok({"path": str(path), "shape": shape, "dtype": str(arr.dtype)})
    except Exception as exc:
        return _health_fail({"path": str(path), "error": str(exc)})


def _check_db() -> dict:
    try:
        with db.connect() as conn:
            cur = conn.cursor()
            try:
                cur.execute("SELECT 1")
                row = cur.fetchone()
            finally:
                cur.close()
        if row != (1,):
            return _health_fail({"error": "unexpected SELECT 1 result", "row": repr(row)})
        return _health_ok({"query": "SELECT 1"})
    except Exception as exc:
        return _health_fail({"error": str(exc)})


def _check_locate_model_cache() -> dict:
    """Report local cache hints without importing sentence_transformers or downloading."""
    try:
        model_cache_name = LOCATE_MODEL_ID.replace("/", "_")
        hf_model_cache_name = "models--" + LOCATE_MODEL_ID.replace("/", "--")
        candidates: list[Path] = []
        if os.environ.get("SENTENCE_TRANSFORMERS_HOME"):
            candidates.append(Path(os.environ["SENTENCE_TRANSFORMERS_HOME"]) / model_cache_name)
        if os.environ.get("HF_HOME"):
            candidates.append(Path(os.environ["HF_HOME"]) / "hub" / hf_model_cache_name)
        if os.environ.get("TRANSFORMERS_CACHE"):
            candidates.append(Path(os.environ["TRANSFORMERS_CACHE"]) / hf_model_cache_name)
        home = Path.home()
        candidates.extend([
            home / ".cache" / "huggingface" / "hub" / hf_model_cache_name,
            home / ".cache" / "torch" / "sentence_transformers" / model_cache_name,
        ])
        existing = [str(path) for path in candidates if path.exists()]
        if existing:
            return _health_result(
                "cached",
                required=False,
                detail={"model": LOCATE_MODEL_ID, "paths": existing},
            )
        return _health_result(
            "not_cached",
            required=False,
            detail={
                "model": LOCATE_MODEL_ID,
                "checked_paths": [str(path) for path in candidates],
            },
        )
    except Exception as exc:
        return _health_result("unknown", required=False, detail={"error": str(exc)})


def build_health_report() -> tuple[dict, int]:
    checks = {
        "frontend_index": _check_frontend_index(),
        "manifest_points": _check_manifest_points(),
        "ids_npy": _check_ids_npy(),
        "cluster_index": _check_cluster_index(),
        "centroids_3d": _check_npy_matrix(CENTROIDS_3D_NPY, expected_last_dim=3),
        "centroids_768d": _check_npy_matrix(CENTROIDS_768D_NPY, expected_last_dim=768),
        "db": _check_db(),
        "locate_model_cache": _check_locate_model_cache(),
    }
    degraded = any(
        result.get("required", True) and result.get("status") != "ok"
        for result in checks.values()
    )
    status = "degraded" if degraded else "ok"
    return {"status": status, "checks": checks}, 503 if degraded else 200


@lru_cache(maxsize=2000)
def _fetch_paper(pid: str) -> dict | None:
    with db.connect() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT id, title, abstract, NULL::text AS doi, pub_year, journal_id, primary_domain "
            "FROM works WHERE id = %s",
            (pid,),
        )
        row = cur.fetchone()
        cur.close()
        if not row:
            return None
        return {
            "id": row[0], "title": row[1], "abstract": row[2], "doi": row[3],
            "year": row[4], "journal": row[5], "primary_domain": row[6],
        }


def _search_titles(query: str, limit: int = 15) -> list[dict]:
    q = query.strip()
    if not q:
        return []
    with db.connect() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT id, title, 0 AS cluster_id FROM works "
            "WHERE title ILIKE %s LIMIT %s",
            (f"%{q}%", limit),
        )
        rows = cur.fetchall()
        cur.close()
        return [{"id": r[0], "title": r[1], "cluster_id": r[2]} for r in rows]


def make_app() -> Flask:
    app = Flask(__name__)

    @app.route("/healthz")
    def healthz():
        report, code = build_health_report()
        return jsonify(report), code

    @app.route("/")
    def index():
        return send_from_directory(VIZ_DIR, "index.html")

    @app.route("/points.bin")
    def points_bin():
        path = VIZ_DIR / "points.bin"
        if not path.exists():
            abort(503, "points.bin missing — run scripts/build_umap3d.py")
        return send_file(path, mimetype="application/octet-stream", conditional=True)

    @app.route("/clusters.json")
    def clusters_json():
        if not CLUSTERS_JSON.exists():
            abort(503, "cluster_index.json missing")
        return send_file(CLUSTERS_JSON, mimetype="application/json", conditional=True)

    @app.route("/paper/<pid>")
    def paper(pid: str):
        try:
            data = _fetch_paper(pid)
        except Exception as exc:
            return jsonify({"error": "db_offline", "detail": str(exc)}), 503
        if data is None:
            abort(404)
        return jsonify(data)

    @app.route("/search")
    def search():
        q = request.args.get("q", "")
        try:
            limit = parse_int_arg("limit", 15, 1, MAX_DEMO_QUERY_COUNT)
        except BadQueryParam as exc:
            return bad_int_arg_response(exc)
        try:
            results = _search_titles(q, limit=limit)
        except Exception as exc:
            return jsonify({"error": "db_offline", "detail": str(exc)}), 503
        return jsonify(results)

    import numpy as np
    _ids_cache = {"arr": None}

    def _load_ids():
        if _ids_cache["arr"] is None:
            _ids_cache["arr"] = np.load(IDS_NPY, allow_pickle=True)
        return _ids_cache["arr"]

    @app.route("/paper_at_index/<int:idx>")
    def paper_at_index(idx: int):
        try:
            ids = _load_ids()
        except FileNotFoundError:
            abort(503, "ids.npy missing")
        if idx < 0 or idx >= len(ids):
            abort(404)
        pid = str(ids[idx])
        data = _fetch_paper(pid)
        if data is None:
            abort(404)
        return jsonify(data)

    # --- /locate state (lazy-loaded model + centroids + threshold) ---
    _locate_state = {"model": None, "centroids": None, "norms": None,
                     "cluster_ids": None, "clusters": None, "off_substrate_threshold": None}

    def _load_centroids():
        if _locate_state["centroids"] is None:
            cents = np.load(CENTROIDS_768D_NPY).astype(np.float32)
            _locate_state["centroids"] = cents
            _locate_state["norms"] = np.linalg.norm(cents, axis=1)
            # cluster_id_order comes from cluster_index.json meta
            ci = json.loads(CLUSTERS_JSON.read_text())
            _locate_state["clusters"] = ci["clusters"]
            _locate_state["cluster_ids"] = ci["meta"].get("cluster_id_order")
            if _locate_state["cluster_ids"] is None:
                # Fall back to numeric sort of cluster keys (matches build_cluster_viz.py order)
                _locate_state["cluster_ids"] = sorted(int(k) for k in ci["clusters"].keys())
            # Empirical threshold: sample paper embeddings, find their nearest-centroid cosine,
            # use 5th percentile as the boundary. Computed once.
            sample_n = 500
            try:
                from db import connect as _db_connect
                with _db_connect() as conn:
                    cur = conn.cursor()
                    cur.execute(
                        "SELECT embedding_biobert FROM works WHERE embedding_biobert IS NOT NULL "
                        "ORDER BY id LIMIT %s", (sample_n,)
                    )
                    rows = cur.fetchall()
                    cur.close()
                sample = np.array([np.asarray(r[0], dtype=np.float32) for r in rows])
                sample_norms = np.linalg.norm(sample, axis=1, keepdims=True)
                sample_normed = sample / np.clip(sample_norms, 1e-8, None)
                cents_normed = cents / np.clip(_locate_state["norms"][:, None], 1e-8, None)
                sims = sample_normed @ cents_normed.T  # (sample_n, K)
                best = sims.max(axis=1)
                # Calibration note: 5th-percentile of paper->centroid cosine is ~0.946.
                # But QUERIES (short strings) embed lower than full abstracts, so that
                # threshold over-rejects on-topic queries. Empirically a 0.06-0.10 gap
                # exists between query cosines and paper cosines. We subtract a margin.
                paper_floor = float(np.percentile(best, 5))
                _locate_state["off_substrate_threshold"] = max(0.85, paper_floor - 0.08)
            except Exception:
                _locate_state["off_substrate_threshold"] = 0.85  # heuristic fallback
        return _locate_state

    @app.route("/neighbors/cluster/<int:cid>")
    def neighbors_cluster(cid: int):
        try:
            k = parse_int_arg("k", 8, 1, MAX_DEMO_QUERY_COUNT)
        except BadQueryParam as exc:
            return bad_int_arg_response(exc)
        try:
            state = _load_centroids()
        except FileNotFoundError as exc:
            return jsonify({"error": "centroids_missing", "detail": str(exc)}), 503
        cids = state["cluster_ids"]
        if cid not in cids:
            return jsonify({"error": "unknown_cluster", "cluster_id": cid}), 404
        i = cids.index(cid)
        cents = state["centroids"]
        cnorms = state["norms"]
        q = cents[i]
        qn = float(cnorms[i]) or 1e-8
        sims = (cents @ q) / (cnorms * qn)
        order = np.argsort(-sims)
        out = []
        for idx in order:
            if int(idx) == i:
                continue
            other_cid = cids[int(idx)]
            entry = state["clusters"].get(str(other_cid), {})
            out.append({
                "cluster_id": int(other_cid),
                "name": entry.get("name"),
                "primary_domain": entry.get("primary_domain"),
                "size": entry.get("size"),
                "cosine": float(sims[idx]),
            })
            if len(out) >= k:
                break
        return jsonify({"query_cluster_id": cid, "neighbors": out})

    @app.route("/neighbors/paper/<pid>")
    def neighbors_paper(pid: str):
        try:
            k = parse_int_arg("k", 10, 1, MAX_DEMO_QUERY_COUNT)
        except BadQueryParam as exc:
            return bad_int_arg_response(exc)
        try:
            with db.connect() as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT id, embedding_biobert IS NULL AS null_emb "
                    "FROM works WHERE id = %s",
                    (pid,),
                )
                row = cur.fetchone()
                if row is None:
                    cur.close()
                    return jsonify({"error": "unknown_paper", "id": pid}), 404
                if row[1]:
                    cur.close()
                    return jsonify({"error": "no_embedding", "id": pid}), 409
                cur.execute(
                    "SELECT id, title, (embedding_biobert)::halfvec(768) <=> "
                    "(SELECT (embedding_biobert)::halfvec(768) FROM works WHERE id = %s) AS dist, "
                    "primary_domain "
                    "FROM works WHERE id <> %s AND embedding_biobert IS NOT NULL "
                    "ORDER BY (embedding_biobert)::halfvec(768) <=> "
                    "(SELECT (embedding_biobert)::halfvec(768) FROM works WHERE id = %s) "
                    "LIMIT %s",
                    (pid, pid, pid, k),
                )
                rows = cur.fetchall()
                cur.close()
        except Exception as exc:
            return jsonify({"error": "db_error", "detail": str(exc)}), 503
        neighbors = [
            {"id": r[0], "title": r[1], "cosine": float(1.0 - r[2]), "primary_domain": r[3]}
            for r in rows
        ]
        return jsonify({"query_paper_id": pid, "neighbors": neighbors})

    def _get_locate_model():
        if _locate_state["model"] is None:
            from sentence_transformers import SentenceTransformer
            _locate_state["model"] = SentenceTransformer(LOCATE_MODEL_ID)
        return _locate_state["model"]

    @app.route("/locate")
    def locate():
        q = request.args.get("q", "").strip()
        try:
            k = parse_int_arg("k", 3, 1, MAX_DEMO_QUERY_COUNT)
        except BadQueryParam as exc:
            return bad_int_arg_response(exc)
        if not q:
            return jsonify({"error": "missing q"}), 400
        try:
            model = _get_locate_model()
            state = _load_centroids()
        except Exception as exc:
            return jsonify({"error": "locate_unavailable", "detail": str(exc)}), 503

        q_vec = model.encode(q, normalize_embeddings=False).astype(np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        cents = state["centroids"]
        cnorms = state["norms"]
        sims = (cents @ q_vec) / (cnorms * max(q_norm, 1e-8))  # (K,)

        order = np.argsort(-sims)[:k]
        top = []
        for rank, idx in enumerate(order):
            cid = state["cluster_ids"][idx]
            entry = state["clusters"].get(str(cid), {})
            top.append({
                "rank": rank + 1,
                "cluster_id": int(cid),
                "name": entry.get("name"),
                "cosine": float(sims[idx]),
                "primary_domain": entry.get("primary_domain"),
                "size": entry.get("size"),
                "pct_of_corpus": entry.get("pct_of_corpus"),
                "terms": entry.get("terms", [])[:8],
                "parent_top_level_id": entry.get("parent_top_level_id"),
                "is_subcluster": entry.get("is_subcluster", False),
            })
        best = top[0]["cosine"]
        # 3-band confidence (heuristic; calibrated on a handful of test queries):
        #   high   (>=0.91): query lands cleanly in a coherent cluster
        #   medium (0.86-0.91): semantic neighborhood plausible but not tight
        #   low    (<0.86): query is far from any cluster centroid; likely off-substrate
        if best >= 0.91:
            confidence = "high"
        elif best >= 0.86:
            confidence = "medium"
        else:
            confidence = "low"
        return jsonify({
            "query": q,
            "model": LOCATE_MODEL_ID,
            "confidence": confidence,
            "best_cosine": best,
            "threshold_note": "high>=0.91, medium>=0.86, low<0.86 (heuristic; cosine alone can mislead for semantically adjacent off-topic queries — see rank-2/3 spread)",
            "top": top,
        })

    # --- /sector_at state (lazy-loaded 3D centroids) ---
    _sector_state = {"centroids_3d": None, "cluster_ids": None, "clusters": None}

    def _load_centroids_3d():
        if _sector_state["centroids_3d"] is None:
            cents = np.load(CENTROIDS_3D_NPY).astype(np.float32)
            ci = json.loads(CLUSTERS_JSON.read_text())
            ids = ci["meta"].get("cluster_id_order") or sorted(int(k) for k in ci["clusters"].keys())
            _sector_state["centroids_3d"] = cents
            _sector_state["cluster_ids"] = ids
            _sector_state["clusters"] = ci["clusters"]
        return _sector_state

    @app.route("/sector_at")
    def sector_at():
        try:
            x = float(request.args.get("x", ""))
            y = float(request.args.get("y", ""))
            z = float(request.args.get("z", ""))
        except ValueError:
            return jsonify({"error": "bad_coords", "detail": "x,y,z must be numeric"}), 400
        try:
            state = _load_centroids_3d()
        except FileNotFoundError as exc:
            return jsonify({"error": "centroids_missing", "detail": str(exc)}), 503
        cents = state["centroids_3d"]
        cids = state["cluster_ids"]
        clusters = state["clusters"]
        d = np.linalg.norm(cents - np.array([x, y, z], dtype=np.float32), axis=1)
        order = np.argsort(d)
        k = 5
        nearest_idx = int(order[0])
        nearest_cid = cids[nearest_idx]
        nearest_entry = clusters.get(str(nearest_cid), {})
        nearby = []
        for idx in order[:k]:
            cid = cids[int(idx)]
            entry = clusters.get(str(cid), {})
            nearby.append({
                "cluster_id": int(cid),
                "name": entry.get("name"),
                "primary_domain": entry.get("primary_domain"),
                "size": entry.get("size"),
                "distance_3d": float(d[idx]),
            })
        return jsonify({
            "query": {"x": x, "y": y, "z": z},
            "nearest": {
                "cluster_id": int(nearest_cid),
                "name": nearest_entry.get("name"),
                "primary_domain": nearest_entry.get("primary_domain"),
                "distance_3d": float(d[nearest_idx]),
            },
            "is_deep_space": float(d[nearest_idx]) > DEEP_SPACE_DISTANCE,
            "nearby": nearby,
        })

    @app.route("/<path:fname>")
    def static_module(fname):
        # Only serve .js / .css from VIZ_DIR; reject anything else.
        if not (fname.endswith(".js") or fname.endswith(".css")):
            abort(404)
        target = (VIZ_DIR / fname).resolve()
        try:
            target.relative_to(VIZ_DIR.resolve())
        except ValueError:
            abort(404)
        if not target.exists():
            abort(404)
        mt = "text/css" if fname.endswith(".css") else "application/javascript"
        return send_from_directory(VIZ_DIR, fname, mimetype=mt)

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    args = ap.parse_args()

    _require_frontend()
    _validate_manifest()
    _validate_db()
    print(f"[serve_viz] manifest + DB OK; listening on http://{args.host}:{args.port}")
    app = make_app()
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
