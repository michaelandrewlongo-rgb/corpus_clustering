import { ClusterIndex } from './cluster_index.js';
import { CameraController } from './camera_controller.js';
import { DeckLayer, loadPoints, buildColors, buildCentroidData } from './deck_layer.js';
import { GalaxyScene } from './galaxy_scene.js';
import { HUD } from './hud.js';
import { NearbyPanel } from './nearby_panel.js';

(async function main() {
  const canvas = document.getElementById('canvas');
  if (!canvas.getContext('webgl2')) {
    document.getElementById('webgl-warn').hidden = false;
    canvas.hidden = true;
    return;
  }

  const camera = new CameraController({ target: [0, 0, 0], zoom: 4, rotationX: 20, rotationOrbit: 0 });

  let clusterIndex;
  try { clusterIndex = await ClusterIndex.load(); }
  catch (e) {
    const banner = document.createElement('div');
    banner.className = 'boot-error';
    banner.textContent = `cluster_index.json failed: ${e && e.message ? e.message : 'unknown error'}`;
    document.body.appendChild(banner);
    return;
  }

  const { N, positions, cluster_ids } = await loadPoints();
  const colors = buildColors(N, cluster_ids, clusterIndex);
  const centroidData = buildCentroidData(clusterIndex);

  const hud = new HUD(document.getElementById('hud-root'), camera);
  const nearbyPanel = new NearbyPanel(document.getElementById('nearby-root'), {
    camera, clusterIndex,
    onWarp: (opts) => camera.warpTo({ durationMs: 1600, ...opts }),
  });

  const tooltip = document.getElementById('cluster-tooltip');
  let _tooltipTarget = null;
  document.addEventListener('mousemove', (e) => {
    if (_tooltipTarget && tooltip) {
      tooltip.style.left = (e.clientX + 14) + 'px';
      tooltip.style.top = (e.clientY + 14) + 'px';
    }
  });

  const deckLayer = new DeckLayer({
    canvas, camera, N, positions, colors, centroidData,
    onPaperClick: async (idx) => {
      try {
        const r = await fetch(`/paper_at_index/${idx}`);
        if (!r.ok) { hud.showError(`paper load failed: HTTP ${r.status}`); return; }
        const paper = await r.json();
        hud.showPaper(paper);
        nearbyPanel.showPaperNeighbors(paper.id, hud.drawerNeighborsHost());
      } catch (err) {
        hud.showError('paper load failed: network error');
      }
    },
    onClusterClick: (cluster) => {
      if (cluster && cluster.centroid_3d) {
        camera.warpTo({ target: cluster.centroid_3d, zoom: 6, durationMs: 1600 });
      }
    },
    onClusterHover: (cluster) => {
      if (!tooltip) return;
      if (cluster) {
        const name = cluster.name || `C${cluster.cluster_id}`;
        const size = cluster.size || 0;
        const domain = cluster.primary_domain || '';
        tooltip.innerHTML = `<div class="ct-name">${name}</div><div class="ct-meta">${domain} · ${size} papers</div>`;
        tooltip.hidden = false;
        _tooltipTarget = cluster;
      } else {
        tooltip.hidden = true;
        _tooltipTarget = null;
      }
    },
  });

  const overlayCanvas = document.getElementById('overlay-canvas');
  let galaxy = null;
  try {
    galaxy = new GalaxyScene({ canvas: overlayCanvas, camera, clusterIndex });
    const tick = () => { galaxy.render(); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  } catch (e) {
    console.warn('galaxy scene disabled:', e);
    overlayCanvas.hidden = true;
  }

  hud.addEventListener('warpquery', async (e) => {
    const q = e.detail.q;
    try {
      const r = await fetch(`/locate?q=${encodeURIComponent(q)}&k=3`);
      if (!r.ok) { hud.showLocateError('search unavailable'); return; }
      const data = await r.json();
      hud.showLocateResults((data.top || []).map(t => ({ ...t, confidence: data.confidence })));
    } catch (err) {
      hud.showLocateError('search unavailable');
    }
  });

  hud.addEventListener('warpselect', (e) => {
    const c = clusterIndex.byId(e.detail.cluster_id);
    if (c && c.centroid_3d) {
      camera.warpTo({ target: c.centroid_3d, zoom: 6, durationMs: 1600 });
      hud.setCurrentSector({ name: c.name, is_deep_space: false });
    }
  });

  nearbyPanel.addEventListener('paperneighbor', async (e) => {
    const pid = e.detail.id;
    try {
      const r = await fetch(`/paper/${encodeURIComponent(pid)}`);
      if (!r.ok) { hud.showError(`paper load failed: HTTP ${r.status}`); return; }
      const paper = await r.json();
      hud.showPaper(paper);
      nearbyPanel.showPaperNeighbors(paper.id, hud.drawerNeighborsHost());
    } catch (err) {
      hud.showError('paper load failed: network error');
    }
  });

  nearbyPanel.refreshSector().catch(err => console.warn('initial sector refresh failed:', err));
})();
