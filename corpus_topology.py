"""
corpus_topology — embedding-based semantic search over the neurosurgery corpus.

Reusable backend extracted from the Galaxy Explorer. No Flask, no 3D, no
frontend dependencies. Just the semantic machinery:

    locate_clusters("thrombectomy M1 LKW 10h")  → top-K clusters by cosine
    paper_neighbors("pmid-12345", k=10)          → semantically similar papers
    get_paper("pmid-12345")                       → paper metadata
    cluster_info(42)                              → cluster details
    papers_in_cluster(42, k=20)                   → sample papers from a cluster

Requires: sentence-transformers, numpy, psycopg, pgvector, and the corpus
PostgreSQL DB (CORPUS_DB_URL env var). Data files (cluster centroids + index)
are resolved relative to CORPUS_TOPOLOGY_ROOT or auto-detected from this file.
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

_MODULE_DIR = Path(__file__).resolve().parent
_DEFAULT_ROOT = _MODULE_DIR  # project root when this file lives in corpus_clustering/

_CENTROIDS_768D_PATH = Path(
    os.environ.get(
        "CORPUS_TOPOLOGY_CENTROIDS_768D",
        str(_DEFAULT_ROOT / "reports" / "full" / "cluster_centroids_768d.npy"),
    )
)
_CLUSTER_INDEX_PATH = Path(
    os.environ.get(
        "CORPUS_TOPOLOGY_CLUSTER_INDEX",
        str(_DEFAULT_ROOT / "reports" / "full" / "cluster_index.json"),
    )
)
_IDS_NPY_PATH = Path(
    os.environ.get(
        "CORPUS_TOPOLOGY_IDS_NPY",
        str(_DEFAULT_ROOT / "data" / "full" / "ids.npy"),
    )
)

# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


class TopologyUnavailable(RuntimeError):
    """Raised when required data files or the database are not reachable."""


# ---------------------------------------------------------------------------
# Lazy state (loaded once, cached forever)
# ---------------------------------------------------------------------------

_locate_state: dict[str, Any] = {
    "model": None,           # SentenceTransformer | None
    "centroids": None,       # np.ndarray (K, 768) float32
    "norms": None,           # np.ndarray (K,) float32
    "cluster_ids": None,     # list[int]
    "clusters": None,        # dict[str, dict]
    "threshold": None,       # float — off-substrate cosine floor
}

_paper_cache: dict[str, Any] = {
    "ids_arr": None,         # np.ndarray of paper IDs
}


def _require_data_file(path: Path, label: str) -> None:
    if not path.exists():
        raise TopologyUnavailable(
            f"{label} not found at {path}. "
            f"Run build_umap3d.py / build_cluster_names.py first, "
            f"or set the corresponding CORPUS_TOPOLOGY_* env var."
        )


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def _connect():
    """Return a psycopg connection using the project's db module."""
    # Import late so the module is importable even without psycopg installed
    # (top-level imports fail gracefully until you call a function).
    try:
        import db  # type: ignore
    except ImportError:
        raise TopologyUnavailable(
            "Cannot import db module. Ensure corpus_clustering/ is on PYTHONPATH "
            "and psycopg + pgvector are installed."
        ) from None
    try:
        return db.connect()
    except Exception as exc:
        raise TopologyUnavailable(f"Corpus database unavailable: {exc}") from exc


# ---------------------------------------------------------------------------
# locate_clusters
# ---------------------------------------------------------------------------

def _load_centroids() -> dict[str, Any]:
    """Load cluster centroids + index.  Cached in _locate_state."""
    state = _locate_state
    if state["centroids"] is not None:
        return state

    _require_data_file(_CENTROIDS_768D_PATH, "cluster_centroids_768d.npy")
    _require_data_file(_CLUSTER_INDEX_PATH, "cluster_index.json")

    cents = np.load(_CENTROIDS_768D_PATH).astype(np.float32)
    ci = json.loads(_CLUSTER_INDEX_PATH.read_text())

    state["centroids"] = cents
    state["norms"] = np.linalg.norm(cents, axis=1).astype(np.float32)
    state["clusters"] = ci["clusters"]

    # cluster_id_order from meta, or fall back to sorted int keys
    ids = ci["meta"].get("cluster_id_order")
    if ids is None:
        ids = sorted(int(k) for k in ci["clusters"].keys())
    state["cluster_ids"] = ids

    # Calibrate off-substrate threshold once from a sample of paper embeddings.
    # Query embeddings (short strings) score lower than full abstracts, so we
    # subtract a margin from the paper-to-centroid floor.
    try:
        conn = _connect()
        cur = conn.cursor()
        cur.execute(
            "SELECT embedding_biobert FROM works "
            "WHERE embedding_biobert IS NOT NULL "
            "ORDER BY id LIMIT 500"
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()

        sample = np.array([np.asarray(r[0], dtype=np.float32) for r in rows])
        s_norms = np.linalg.norm(sample, axis=1, keepdims=True)
        s_normed = sample / np.clip(s_norms, 1e-8, None)
        c_normed = cents / np.clip(state["norms"][:, None], 1e-8, None)
        best = (s_normed @ c_normed.T).max(axis=1)
        paper_floor = float(np.percentile(best, 5))
        state["threshold"] = max(0.85, paper_floor - 0.08)
    except Exception:
        state["threshold"] = 0.85  # heuristic fallback

    return state


def _get_locate_model():
    """Lazy-load the sentence-transformers model."""
    if _locate_state["model"] is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise TopologyUnavailable(
                "sentence-transformers not installed. pip install sentence-transformers"
            ) from None
        model_id = os.environ.get(
            "CORPUS_TOPOLOGY_MODEL",
            "pritamdeka/S-PubMedBert-MS-MARCO",
        )
        _locate_state["model"] = SentenceTransformer(model_id)
    return _locate_state["model"]


def locate_clusters(
    query: str,
    k: int = 5,
    *,
    min_confidence: str | None = None,
) -> dict[str, Any]:
    """Embed *query* and return the top-K nearest cluster centroids by cosine.

    Returns a dict with keys:
        query, model, confidence, best_cosine, threshold_note, top

    Each entry in ``top`` has:
        rank, cluster_id, name, cosine, primary_domain, size,
        pct_of_corpus, terms, is_subcluster, parent_name

    Confidence bands (heuristic):
        high   >= 0.91   — query lands cleanly in a coherent cluster
        medium >= 0.86   — plausible but not tight
        low    <  0.86   — far from any centroid; likely off-substrate

    Set *min_confidence* to filter results (e.g. ``"medium"`` drops low-confidence).
    """
    if not query.strip():
        raise ValueError("query must be non-empty")

    model = _get_locate_model()
    state = _load_centroids()

    q_vec = model.encode(query, normalize_embeddings=False).astype(np.float32)
    q_norm = float(np.linalg.norm(q_vec))
    cents = state["centroids"]
    cnorms = state["norms"]
    sims = (cents @ q_vec) / (cnorms * max(q_norm, 1e-8))

    order = np.argsort(-sims)[:k]
    clusters_map = state["clusters"]
    cluster_ids = state["cluster_ids"]

    top = []
    for rank, idx in enumerate(order):
        cid = cluster_ids[idx]
        entry = clusters_map.get(str(cid), {})
        is_sub = entry.get("is_subcluster", False)
        parent_name = None
        if is_sub:
            parent_id = entry.get("parent_top_level_id")
            if parent_id is not None:
                parent_entry = clusters_map.get(str(parent_id))
                if parent_entry:
                    parent_name = parent_entry.get("name")

        top.append({
            "rank": rank + 1,
            "cluster_id": int(cid),
            "name": entry.get("name"),
            "cosine": float(sims[idx]),
            "primary_domain": entry.get("primary_domain"),
            "size": entry.get("size"),
            "pct_of_corpus": entry.get("pct_of_corpus"),
            "terms": entry.get("terms", [])[:10],
            "is_subcluster": is_sub,
            "parent_name": parent_name,
        })

    best = top[0]["cosine"]
    if best >= 0.91:
        confidence = "high"
    elif best >= 0.86:
        confidence = "medium"
    else:
        confidence = "low"

    # Optional confidence filter
    if min_confidence is not None:
        levels = {"low": 0, "medium": 1, "high": 2}
        cutoff = levels.get(min_confidence, 0)
        current = levels.get(confidence, 0)
        if current < cutoff:
            top = []

    return {
        "query": query,
        "model": os.environ.get(
            "CORPUS_TOPOLOGY_MODEL",
            "pritamdeka/S-PubMedBert-MS-MARCO",
        ),
        "confidence": confidence,
        "best_cosine": best,
        "threshold_note": (
            "high>=0.91, medium>=0.86, low<0.86 "
            "(heuristic; cosine alone can mislead for off-topic queries)"
        ),
        "top": top,
    }


# ---------------------------------------------------------------------------
# cluster_info  (static lookup, no DB needed)
# ---------------------------------------------------------------------------

def cluster_info(cluster_id: int) -> dict[str, Any] | None:
    """Return metadata for a single cluster, or None if not found."""
    state = _load_centroids()
    return state["clusters"].get(str(cluster_id))


# ---------------------------------------------------------------------------
# papers_in_cluster
# ---------------------------------------------------------------------------

def papers_in_cluster(
    cluster_id: int,
    k: int = 20,
    *,
    order_by: str = "citation_count",
) -> list[dict[str, Any]]:
    """Return top *k* papers assigned to *cluster_id*.

    Uses the in-memory cluster labels (ids.npy + combined_labels.npy) to
    find paper IDs, then fetches metadata from the corpus DB.

    *order_by*: 'citation_count' (default), 'pub_year', 'title'.
    """
    allowed = {"citation_count", "pub_year", "title"}
    if order_by not in allowed:
        raise ValueError(f"order_by must be one of {allowed}")

    _require_data_file(_IDS_NPY_PATH, "ids.npy")
    cluster_labels_path = _DEFAULT_ROOT / "reports" / "full" / "combined_labels.npy"
    _require_data_file(cluster_labels_path, "combined_labels.npy")

    # Load on first call, cache thereafter
    if _paper_cache["ids_arr"] is None:
        _paper_cache["ids_arr"] = np.load(_IDS_NPY_PATH, allow_pickle=True)

    ids_arr = _paper_cache["ids_arr"]
    labels = np.load(cluster_labels_path)

    mask = labels == cluster_id
    matched_ids = ids_arr[mask]

    if len(matched_ids) == 0:
        return []

    # Sort by paper-level metric requires DB lookup. For now, just sample
    # the first k matches and sort by DB metadata.
    # For large clusters, sample uniformly to avoid bias.
    if len(matched_ids) > 5000:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(matched_ids), size=min(5000, len(matched_ids)), replace=False)
        sampled_ids = matched_ids[indices]
    else:
        sampled_ids = matched_ids

    # Convert numpy string/bytes to Python str for DB query
    id_list = [str(pid) for pid in sampled_ids]

    conn = _connect()
    try:
        cur = conn.cursor()
        # Get metadata for these papers
        order_clause = (
            f"ORDER BY {order_by} DESC NULLS LAST"
            if order_by != "title"
            else "ORDER BY title ASC"
        )
        # Use ANY(array) for the ID list
        cur.execute(
            f"SELECT id, title, abstract, pub_year, primary_domain, "
            f"citation_count "
            f"FROM works "
            f"WHERE id = ANY(%s) AND inclusion_status = 'included' "
            f"{order_clause} "
            f"LIMIT %s",
            (id_list, k),
        )
        rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()

    return [
        {
            "id": r[0],
            "title": r[1],
            "abstract": (r[2] or "")[:600],
            "year": r[3],
            "primary_domain": r[4],
            "citation_count": r[5],
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# get_paper
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2000)
def get_paper(paper_id: str) -> dict[str, Any] | None:
    """Fetch paper metadata from the corpus DB.  Results are LRU-cached."""
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT id, title, abstract, pub_year, journal_id, primary_domain, "
            "citation_count "
            "FROM works WHERE id = %s",
            (paper_id,),
        )
        row = cur.fetchone()
        cur.close()
    finally:
        conn.close()

    if row is None:
        return None
    return {
        "id": row[0],
        "title": row[1],
        "abstract": row[2],
        "year": row[3],
        "journal": row[4],
        "primary_domain": row[5],
        "citation_count": row[6],
    }


# ---------------------------------------------------------------------------
# paper_neighbors  (pgvector halfvec HNSW)
# ---------------------------------------------------------------------------

def paper_neighbors(
    paper_id: str,
    k: int = 10,
) -> dict[str, Any]:
    """Return the *k* most semantically similar papers via pgvector halfvec.

    Returns {query_paper_id, neighbors: [{id, title, cosine, primary_domain}]}.
    Cosine similarity is derived from halfvec cosine distance (1.0 - distance).
    """
    if k < 1 or k > 100:
        raise ValueError("k must be between 1 and 100")

    conn = _connect()
    try:
        cur = conn.cursor()
        # Validate paper exists and has an embedding
        cur.execute(
            "SELECT id, embedding_biobert IS NULL AS null_emb "
            "FROM works WHERE id = %s",
            (paper_id,),
        )
        row = cur.fetchone()
        if row is None:
            return {"error": "unknown_paper", "id": paper_id}
        if row[1]:
            return {"error": "no_embedding", "id": paper_id}

        # HNSW halfvec nearest-neighbor query
        cur.execute(
            "SELECT id, title, "
            "(embedding_biobert)::halfvec(768) <=> "
            "(SELECT (embedding_biobert)::halfvec(768) FROM works WHERE id = %s) "
            "AS dist, "
            "primary_domain "
            "FROM works "
            "WHERE id <> %s AND embedding_biobert IS NOT NULL "
            "ORDER BY (embedding_biobert)::halfvec(768) <=> "
            "(SELECT (embedding_biobert)::halfvec(768) FROM works WHERE id = %s) "
            "LIMIT %s",
            (paper_id, paper_id, paper_id, k),
        )
        rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()

    neighbors = [
        {
            "id": r[0],
            "title": r[1],
            "cosine": float(1.0 - r[2]),
            "primary_domain": r[3],
        }
        for r in rows
    ]
    return {"query_paper_id": paper_id, "neighbors": neighbors}


# ---------------------------------------------------------------------------
# list_clusters  (convenience: all cluster metadata)
# ---------------------------------------------------------------------------

def list_clusters(
    *,
    primary_domain: str | None = None,
    min_size: int = 0,
) -> list[dict[str, Any]]:
    """Return cluster metadata, optionally filtered.

    Args:
        primary_domain: Filter by domain label (e.g. 'cerebrovascular').
        min_size: Only include clusters with at least this many papers.
    """
    state = _load_centroids()
    clusters = state["clusters"]

    result = []
    for cid_str, entry in clusters.items():
        size = entry.get("size", 0)
        if size < min_size:
            continue
        if primary_domain and entry.get("primary_domain") != primary_domain:
            continue
        result.append({
            "cluster_id": int(cid_str),
            "name": entry.get("name"),
            "primary_domain": entry.get("primary_domain"),
            "size": size,
            "pct_of_corpus": entry.get("pct_of_corpus"),
            "terms": entry.get("terms", [])[:8],
            "is_subcluster": entry.get("is_subcluster", False),
            "parent_top_level_id": entry.get("parent_top_level_id"),
        })

    result.sort(key=lambda c: c.get("size", 0), reverse=True)
    return result


# ---------------------------------------------------------------------------
# Quick self-test (run: python corpus_topology.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("=== corpus_topology self-test ===\n")

    # 1. Cluster listing
    try:
        all_clusters = list_clusters()
        cerebro = list_clusters(primary_domain="cerebrovascular")
        large = list_clusters(min_size=10000)
        print(f"Clusters: {len(all_clusters)} total, "
              f"{len(cerebro)} cerebrovascular, "
              f"{len(large)} with >=10K papers")
        if large:
            top3 = large[:3]
            for c in top3:
                print(f"  {c['cluster_id']:>4}  {c['name']:<45}  {c['size']:>7,}  {c['primary_domain']}")
    except TopologyUnavailable as e:
        print(f"SKIP cluster listing: {e}")

    # 2. locate_clusters
    print()
    for query in ["thrombectomy stent retriever", "vestibular schwannoma retrosigmoid", "spinal fusion TLIF"]:
        try:
            result = locate_clusters(query, k=3)
            print(f"locate('{query}') → confidence={result['confidence']}, "
                  f"best_cosine={result['best_cosine']:.4f}")
            for item in result["top"]:
                print(f"  #{item['rank']} cluster {item['cluster_id']}: {item['name']} "
                      f"(cos={item['cosine']:.4f}, domain={item['primary_domain']})")
        except TopologyUnavailable as e:
            print(f"SKIP locate: {e}")
            break

    # 3. paper_neighbors
    print()
    try:
        conn = _connect()
        cur = conn.cursor()
        cur.execute(
            "SELECT id FROM works WHERE embedding_biobert IS NOT NULL "
            "AND inclusion_status = 'included' LIMIT 1"
        )
        sample_id = cur.fetchone()[0]
        cur.close()
        conn.close()

        result = paper_neighbors(sample_id, k=5)
        if "error" in result:
            print(f"neighbors({sample_id}): {result['error']}")
        else:
            print(f"neighbors({sample_id}):")
            for n in result["neighbors"]:
                print(f"  {n['cosine']:.4f}  {n['title'][:80]}")
    except TopologyUnavailable as e:
        print(f"SKIP neighbors: {e}")
    except Exception as e:
        print(f"neighbors error: {e}")

    print("\n=== done ===")
