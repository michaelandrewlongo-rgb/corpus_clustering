# 3D Viz — Manual Acceptance Checklist

Run before declaring done. Tick each item.

Setup:
- [ ] `python scripts/smoke_galaxy.py` exits 0, all 11 checks pass.
- [ ] `python scripts/build_umap3d.py` completed without error.
- [ ] `python scripts/serve_viz.py` started, log shows `listening on http://127.0.0.1:8765`.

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

## Galaxy Explorer UAT (2026-05)

Open http://localhost:8765 in Chrome (WebGL2 required).

- [ ] Cold load: starfield visible behind cluster cloud; nebula shells glow around top-level clusters; cluster name labels readable when zoomed near a cluster
- [ ] Bottom HUD shows "Sector: <name>" and live `(x.y, x.y, x.y)` coords
- [ ] Type a query (e.g. "aneurysm coiling") in the warp bar → 3 result cards appear within ~500 ms
- [ ] Click a result → camera glides ~1.6 s to the cluster centroid; warp particle trail visible during glide; HUD sector updates on settle
- [ ] Click a single point in the cloud → paper drawer slides in on the right with title + abstract; semantic-neighbor list populates below abstract within ~1 s
- [ ] Click a semantic neighbor → drawer updates to that paper; sector unchanged unless the new paper is in a different cluster
- [ ] Click a cluster bubble → camera warps to that cluster centroid
- [ ] Orbit camera far past the cluster cloud → bottom HUD shows "Sector: deep space"; warp bar still works
- [ ] Stop the Flask server (Ctrl-C) and refresh → "boot-error" banner appears; no JS uncaught exceptions in console
- [ ] Restart the server, then in DevTools throttle the connection → warp bar still returns results (just slower); confirm "search unavailable" when /locate is mocked to 503

### Performance smoke (manual)
- [ ] Open Chrome DevTools → Performance, record 5 s during a warp
- [ ] After warp settle, frame time should be ≤16 ms steady-state on integrated GPU
- [ ] No GC spike >50 ms during or after the warp
