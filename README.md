# corpus_clustering — Neurosurgery Literature Topology

Unsupervised topology of 788K neurosurgery papers: BioBERT embeddings, UMAP+HDBSCAN clustering, and a reusable semantic search module. The 3D Galaxy Explorer frontend has been archived; the backend semantic machinery is now a standalone module integrated into CasePrep as `search_corpus_semantic` and `neighbors_paper` MCP tools.

## Layout

```
corpus_topology.py         Reusable semantic search module (no Flask, no 3D)
scripts/
  build_umap3d.py          cuML 3D UMAP + packed points.bin + cluster_centroids_3d.npy
  build_cluster_names.py   bake `name` into cluster_index.json (domain+term labels)
  serve_viz.py             Flask server (galaxy demo — frontend archived, server retained)
  smoke_galaxy.py          Hit every endpoint, exit 0 on all-pass
  screenshot_walkthrough.py  Playwright capture of 8 key demo states
tests/
  conftest.py              Shared fixtures
  test_serve_viz.py        30+ backend tests
  test_build_cluster_names.py  14 naming tests
reports/
  full/                    Cluster artifacts (cluster_index.json, centroids, labels)
  archive/                 Archived 3D frontend (galaxy_explorer_frontend/)
  publication/             Publishable topology report + data release manifest
  noise_triage/            Noise triage waterfall outputs
  noise_rescue/            Rescue/recluster outputs
data/full/                 ids.npy — paper ID to index mapping
```

## Reusable module: corpus_topology.py

The semantic machinery extracted from the galaxy Flask server into a single-file module with zero web dependencies. Importable from any project that needs embedding-based literature search.

### API

| Function | What it does |
|---|---|
| `locate_clusters(query, k)` | Embed query with BioBERT, return top-K matching clusters by cosine |
| `paper_neighbors(pid, k)` | pgvector halfvec HNSW — semantically similar papers |
| `papers_in_cluster(cid, k)` | Top papers from a given cluster (ids.npy + labels → DB) |
| `get_paper(pid)` | Paper metadata from corpus DB (LRU-cached) |
| `cluster_info(cid)` | Single cluster metadata |
| `list_clusters(domain, min_size)` | Filterable cluster catalog (270 clusters) |

### Quick self-test

```sh
python3 corpus_topology.py
```

### Example

```python
import corpus_topology as ct

# Find what clusters match a clinical case
result = ct.locate_clusters("vestibular schwannoma retrosigmoid approach", k=5)
for c in result["top"]:
    print(f"cluster {c['cluster_id']}: {c['name']} (cosine={c['cosine']:.4f}, {c['size']:,} papers)")

# Get top papers from the best cluster
papers = ct.papers_in_cluster(result["top"][0]["cluster_id"], k=10)

# Find similar papers to a landmark study
neighbors = ct.paper_neighbors("some-work-id", k=10)
```

### Configuration

Environment variables (all optional — defaults auto-detect from project root):

| Variable | Default |
|---|---|
| `CORPUS_TOPOLOGY_CENTROIDS_768D` | `reports/full/cluster_centroids_768d.npy` |
| `CORPUS_TOPOLOGY_CLUSTER_INDEX` | `reports/full/cluster_index.json` |
| `CORPUS_TOPOLOGY_IDS_NPY` | `data/full/ids.npy` |
| `CORPUS_TOPOLOGY_MODEL` | `pritamdeka/S-PubMedBert-MS-MARCO` |
| `CORPUS_DB_URL` | postgresql://corpus_pipeline:***@127.0.0.1:5432/corpus_pipeline |

### Dependencies

`numpy`, `sentence-transformers`, `psycopg[binary,pool]`, `pgvector`. No Flask, no frontend, no CDN.

## CasePrep integration

`corpus_topology` is imported by `caseprep/mcp_server.py` and exposed as two MCP tools:

- **`search_corpus_semantic`** — free-text semantic search over 270 BioBERT-derived topic clusters. Returns cluster names, terms, domain labels, confidence scores, and optionally top papers per cluster. Fills the gap where FTS5 keyword search fails on terminology mismatches.
- **`neighbors_paper`** — semantic paper neighbors via pgvector halfvec HNSW. Works like "cited by" but based on content similarity, not citation graphs.

Kill `caseprep-mcp` daemons after updating `mcp_server.py` to pick up new tools:
```sh
pkill -f caseprep-mcp
```

## Build (GPU + DB required)

```sh
# One-time build steps
python3 scripts/build_umap3d.py
python3 scripts/build_cluster_names.py reports/full/cluster_index.json
```

## Archived: Galaxy Explorer 3D frontend

The 3D WebGL atlas (`reports/full/viz3d/` → `reports/archive/galaxy_explorer_frontend/`) demonstrated spatial literature orientation using deck.gl + Three.js. It has been mothballed in favor of the reusable `corpus_topology` module. The Flask server (`scripts/serve_viz.py`) still runs if you point `VIZ_DIR` at the archive, but the integration path is now the module + MCP tools.

## Embedding model

`pritamdeka/S-PubMedBert-MS-MARCO` (sentence-transformers, mean-pooled, 768d).

## Database

PostgreSQL/pgvector (Docker). `CORPUS_DB_URL` defaults to `postgresql://corpus_pipeline:***@127.0.0.1:5432/corpus_pipeline`. Docker-based: `docker.exe` on WSL2, bind to `0.0.0.0`, access via `localhost`.
