# corpus_clustering — Galaxy Explorer (NIRscope)

Navigable galaxy of clustered neurosurgery literature. Three.js overlay (starfield, nebulae, named cluster labels) on a deck.gl point cloud of 788k papers. Free-text `/locate` query warps the camera to the matching cluster; "Nearby" panel surfaces semantic neighbors of the current sector or open paper.

## Layout

```
scripts/
  build_umap3d.py          cuML 3D UMAP + packed points.bin + cluster_centroids_3d.npy
  build_cluster_names.py   bake `name` into cluster_index.json (domain+term labels, subcluster parent-prefixed)
  serve_viz.py             Flask server with /healthz, /locate, /sector_at, /neighbors, degraded-startup mode
  smoke_galaxy.py          Hit every endpoint, exit 0 on all-pass
  screenshot_walkthrough.py  Playwright capture of 8 key demo states
tests/
  conftest.py              Shared fixtures
  test_serve_viz.py        30+ backend tests
  test_build_cluster_names.py  14 naming tests
reports/full/viz3d/
  index.html               Stage + canvases + HUD slots + tooltip CSS
  app.js                   Entry: wires everything + cluster hover tooltip
  camera_controller.js     View-state owner + warp tween
  deck_layer.js            deck.gl PointCloudLayer + ScatterplotLayer (cluster bubbles)
  galaxy_scene.js          Three.js scene (starfield, nebulae, priority-culled sprites)
  warp_trail.js            Warp particles
  hud.js                   DOM HUD (warp bar, drawer, sector bar, orientation card)
  nearby_panel.js          Right-rail panel (Spatial / Semantic neighbors)
  cluster_index.js         clusters.json loader
  UAT.md                   Manual acceptance checklist
reports/screenshots/       Automated walkthrough captures (8 PNGs)
```

## Run

```sh
# One-time build steps (requires GPU + DB)
python3 scripts/build_umap3d.py
python3 scripts/build_cluster_names.py reports/full/cluster_index.json

# Start server (strict mode — fails if assets/DB missing)
python3 scripts/serve_viz.py
# Degraded mode — server starts even with missing prerequisites so /healthz can report
python3 scripts/serve_viz.py --allow-degraded-startup

# Health check
curl -fsS http://localhost:8765/healthz | python3 -m json.tool

# Automated smoke (starts server, hits all endpoints, exits 0 on pass)
python3 scripts/smoke_galaxy.py

# Backend test suite
python3 -m pytest tests/ -v

# Screenshot walkthrough (starts server, captures 8 key states)
python3 scripts/screenshot_walkthrough.py
```

## Endpoints

`/healthz`, `/points.bin`, `/clusters.json`, `/paper/<id>`, `/paper_at_index/<i>`, `/search`, `/locate`
plus `/sector_at?x=&y=&z=`, `/neighbors/cluster/<cid>?k=`, `/neighbors/paper/<pid>?k=`.

`/healthz` returns 200 with `status: ok` when all 9 required checks pass (frontend, manifest, ids.npy, cluster_index, artifact_consistency, centroids_3d, centroids_768d, db, db_schema) or 503 with `status: degraded` listing failures.

`/locate` returns `is_subcluster` and `parent_name` fields on each top result for subcluster-aware labeling.

## Dependencies

`numpy`, `flask`, `psycopg[binary,pool]`, `pgvector`, `sentence-transformers`, `cuml` (GPU only, build step). Front end pulls `deck.gl@9` and `three@0.160` from CDN. `playwright` (optional, for screenshot walkthrough).

## Embedding model

`embedding_biobert` is `pritamdeka/S-PubMedBert-MS-MARCO` (sentence-transformers, mean-pooled, 768d). `/locate` and `/neighbors/paper` use it.

## Configuration

`db.py` reads `CORPUS_DB_URL` (default `postgresql://corpus_pipeline:***@127.0.0.1:5432/corpus_pipeline`).
