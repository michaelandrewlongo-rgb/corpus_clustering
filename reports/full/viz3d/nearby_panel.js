// nearby_panel.js — right-rail panel.
// Two modes:
//   1) "sector" — refreshed on warpend via /sector_at
//   2) "paper neighbors" — rendered into the drawer's host element via /neighbors/paper

export class NearbyPanel extends EventTarget {
  constructor(root, { camera, clusterIndex, onWarp }) {
    super();
    this.root = root;
    this.camera = camera;
    this.clusterIndex = clusterIndex;
    this.onWarp = onWarp;
    this.root.innerHTML = `
      <div class="panel-head">Nearby</div>
      <div class="panel-mode" id="np-mode">Sector</div>
      <ul class="panel-list" id="np-list"></ul>
    `;
    this.modeEl = root.querySelector('#np-mode');
    this.listEl = root.querySelector('#np-list');

    let timer = null;
    camera.addEventListener('warpend', () => {
      clearTimeout(timer);
      timer = setTimeout(() => this.refreshSector(), 250);
    });
  }

  async refreshSector() {
    const t = this.camera.viewState.target;
    try {
      const r = await fetch(`/sector_at?x=${t[0]}&y=${t[1]}&z=${t[2]}`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      this.modeEl.textContent = data.is_deep_space
        ? 'Sector: deep space'
        : `Sector: ${data.nearest.name || '—'}`;
      this.listEl.innerHTML = data.nearby.map(n =>
        `<li class="np-item" data-cid="${n.cluster_id}">
          <span class="np-name">${n.name || ('C' + n.cluster_id)}</span>
          <span class="np-meta">${n.primary_domain || ''} · ${n.size || 0}</span>
        </li>`).join('');
      this.listEl.querySelectorAll('.np-item').forEach(el => {
        el.addEventListener('click', () => {
          const cid = parseInt(el.dataset.cid, 10);
          const c = this.clusterIndex.byId(cid);
          if (c && c.centroid_3d) this.onWarp({ target: c.centroid_3d, zoom: 6 });
        });
      });
    } catch (e) {
      this.listEl.innerHTML = `<li class="np-error">neighbors offline</li>`;
    }
  }

  async showPaperNeighbors(pid, hostEl) {
    hostEl.innerHTML = '<div class="np-loading">loading neighbors…</div>';
    try {
      const r = await fetch(`/neighbors/paper/${encodeURIComponent(pid)}?k=10`);
      if (r.status === 409) { hostEl.innerHTML = '<div class="np-error">no embedding for this paper</div>'; return; }
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      hostEl.innerHTML =
        '<div class="np-head">Semantic neighbors</div><ul class="np-list">' +
        data.neighbors.map(n =>
          `<li class="np-item" data-pid="${n.id}">
            <span class="np-name">${n.title || n.id}</span>
            <span class="np-meta">${n.primary_domain || ''} · cos ${(n.cosine || 0).toFixed(2)}</span>
          </li>`).join('') + '</ul>';
      hostEl.querySelectorAll('.np-item').forEach(el => {
        el.addEventListener('click', () => {
          const npid = el.dataset.pid;
          this.dispatchEvent(new CustomEvent('paperneighbor', { detail: { id: npid } }));
        });
      });
    } catch (e) {
      hostEl.innerHTML = '<div class="np-error">neighbors offline</div>';
    }
  }
}
