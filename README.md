# corpus_clustering — 3D viz (NIRscope)

Interactive 3D WebGL atlas of a clustered literature corpus. Click any point to fetch the source paper from Postgres; hover a cluster bubble for TF-IDF terms; query `GET /locate?q=...` to find which cluster a free-text question lands in.

## Layout

```
scripts/
  build_umap3d.py    cuML 3D UMAP + packed points.bin + cluster_centroids_3d.npy
  serve_viz.py       Flask server (/, /viz.js, /points.bin, /clusters.json,
                     /paper/<id>, /paper_at_index/<i>, /search, /locate)
tests/
  conftest.py        Shared fixtures (fake_viz3d_dir, fake_clusters_json, fake_db, fake_ids_npy)
  test_build_umap3d.py
  test_serve_viz.py
reports/full/viz3d/
  index.html         Frontend shell (deck.gl via CDN)
  viz.js             PointCloudLayer + ScatterplotLayer + OrbitView + sidebar
  UAT.md             Manual acceptance checklist
```

## Run

```sh
python scripts/build_umap3d.py    # one-time, ~3 min on GPU
python scripts/serve_viz.py       # http://localhost:8765
pytest tests/                     # 9 smoke tests
```

## Dependencies (not pinned)

`numpy`, `flask`, `psycopg[binary,pool]`, `pgvector`, `sentence-transformers` (for `/locate`), `cuml` (GPU only, for the build).

## Embedding model

The `embedding_biobert` column in the upstream `works` table is actually `pritamdeka/S-PubMedBert-MS-MARCO` (sentence-transformers, mean-pooled, 768d). `/locate` re-uses that model to embed queries.

## Configuration

`db.py` reads `CORPUS_DB_URL` (default `postgresql://corpus_pipeline:corpus_pipeline@127.0.0.1:5432/corpus_pipeline`).
