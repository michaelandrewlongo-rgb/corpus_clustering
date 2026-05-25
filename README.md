# corpus_clustering — Galaxy Explorer (NIRscope)

Navigable galaxy of clustered neurosurgery literature. Three.js overlay (starfield, nebulae, named cluster labels) on a deck.gl point cloud of 788k papers. Free-text `/locate` query warps the camera to the matching cluster; "Nearby" panel surfaces semantic neighbors of the current sector or open paper.

## Layout

```
scripts/
  build_umap3d.py          cuML 3D UMAP + packed points.bin + cluster_centroids_3d.npy
  build_cluster_names.py   bake `name` into cluster_index.json from TF-IDF terms
  serve_viz.py             Flask server (existing + /sector_at, /neighbors/{cluster,paper})
tests/
  conftest.py              Shared fixtures
  test_build_umap3d.py
  test_serve_viz.py
  test_build_cluster_names.py
reports/full/viz3d/
  index.html               Stage + canvases + HUD slots
  app.js                   Entry: wires everything
  camera_controller.js     View-state owner + warp tween
  deck_layer.js            deck.gl PointCloudLayer + ScatterplotLayer
  galaxy_scene.js          Three.js scene (starfield, nebulae, sprites)
  warp_trail.js            Warp particles
  hud.js                   DOM HUD (warp bar, drawer, sector bar)
  nearby_panel.js          Right-rail semantic panel
  cluster_index.js         clusters.json loader
  UAT.md                   Manual acceptance checklist
```

## Run

```sh
python3 scripts/build_umap3d.py         # one-time, ~3 min on GPU
python3 scripts/build_cluster_names.py  # one-time per cluster_index.json refresh
python3 scripts/serve_viz.py            # http://localhost:8765
curl -fsS http://localhost:8765/healthz | python3 -m json.tool  # preflight before demos
python3 -m pytest tests/                # backend + offline tests
```

Before a live walkthrough, start the server and hit `/healthz`. It returns HTTP 200 with `status: ok` when required demo assets and the DB are ready, or HTTP 503 with `status: degraded` and per-check details naming any failing required preflight.

## Endpoints

`/healthz`, `/points.bin`, `/clusters.json`, `/paper/<id>`, `/paper_at_index/<i>`, `/search`, `/locate`
plus `/sector_at?x=&y=&z=`, `/neighbors/cluster/<cid>?k=`, `/neighbors/paper/<pid>?k=`.

## Dependencies

`numpy`, `flask`, `psycopg[binary,pool]`, `pgvector`, `sentence-transformers`, `cuml` (GPU only, build step). Front end pulls `deck.gl@9` and `three@0.160` from CDN.

## Embedding model

`embedding_biobert` is `pritamdeka/S-PubMedBert-MS-MARCO` (sentence-transformers, mean-pooled, 768d). `/locate` and `/neighbors/paper` use it.

## Configuration

`db.py` reads `CORPUS_DB_URL` (default `postgresql://corpus_pipeline:corpus_pipeline@127.0.0.1:5432/corpus_pipeline`).
