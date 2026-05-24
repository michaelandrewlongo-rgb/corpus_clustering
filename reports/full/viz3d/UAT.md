# 3D Viz — Manual Acceptance Checklist

Run before declaring done. Tick each item.

Setup:
- [ ] `python scripts/build_umap3d.py` completed without error.
- [ ] `python scripts/serve_viz.py` started, log shows `manifest + DB OK; listening on http://127.0.0.1:8765`.

Open http://localhost:8765 in Chrome / Firefox.

Visual:
- [ ] Page loads within 3 s; no console errors in DevTools.
- [ ] Point cloud is visible and dense.
- [ ] All 8 primary_domain colors (blue/purple/green/red/orange/brown/pink/cyan) appear somewhere in the cloud.
- [ ] Cluster bubbles overlay is visible; toggling "show cluster bubbles" hides/shows them.

Camera:
- [ ] Mouse drag rotates the cloud.
- [ ] Mouse wheel zooms in/out.
- [ ] Shift + drag pans.

Interaction:
- [ ] Hovering a cluster bubble populates the "Cluster" panel with its terms.
- [ ] Clicking a point in the cloud fetches and displays a paper title + abstract in the "Paper" panel within ~50 ms.
- [ ] Clicking on a NOISE-colored (grey) point also returns a paper (noise points still have IDs).

Search:
- [ ] Typing "thrombectomy" returns at least 1 result in the search results list.
- [ ] Clicking a search result populates the paper panel.

Stability:
- [ ] Rotate continuously for 30 s — no FPS drop, no console errors.
- [ ] Click 10 different points in succession — all return data.
