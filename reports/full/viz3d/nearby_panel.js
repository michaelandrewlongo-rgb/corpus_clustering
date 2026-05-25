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
    this.document = NearbyPanel._documentFor(root);
    this.root.innerHTML = `
      <div class="panel-head">Nearby</div>
      <div class="panel-mode" id="np-mode">Sector</div>
      <ul class="panel-list" id="np-list"></ul>
    `;
    this.modeEl = root.querySelector('#np-mode');
    this.listEl = root.querySelector('#np-list');

    this._disposed = false;
    this._timer = null;
    this._sectorController = null;
    this._neighborsController = null;

    this._boundWarpEnd = () => {
      if (this._disposed) return;
      if (this._timer !== null) clearTimeout(this._timer);
      this._timer = setTimeout(() => {
        this._timer = null;
        if (this._disposed) return;
        this.refreshSector();
      }, 250);
    };
    camera.addEventListener('warpend', this._boundWarpEnd);
  }

  async refreshSector() {
    if (this._disposed) return;

    const target = NearbyPanel._vector3(
      this.camera && this.camera.viewState && this.camera.viewState.target
    );
    if (!target) {
      this._clearNode(this.listEl);
      this.listEl.appendChild(this._el('li', { text: 'no sector' }));
      return;
    }

    if (this._sectorController) {
      try { this._sectorController.abort(); } catch (_) { /* best-effort */ }
    }
    const controller = typeof AbortController === 'function' ? new AbortController() : null;
    this._sectorController = controller;

    const [x, y, z] = target.map(v => encodeURIComponent(String(v)));
    const url = `/sector_at?x=${x}&y=${y}&z=${z}`;

    let data;
    try {
      const r = await fetch(url, controller ? { signal: controller.signal } : undefined);
      if (this._disposed || this._sectorController !== controller) return;
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      data = await r.json();
      if (this._disposed || this._sectorController !== controller) return;
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      if (this._disposed) return;
      this.modeEl.textContent = 'Spatial neighbors';
      this._clearNode(this.listEl);
      this.listEl.appendChild(this._el('li', {
        className: 'np-error',
        text: 'neighbors offline',
      }));
      return;
    }

    if (data && data.is_deep_space) {
      this.modeEl.textContent = 'Spatial: deep space';
    } else {
      const nearestName = data && data.nearest
        ? NearbyPanel._textValue(data.nearest.name)
        : '';
      this.modeEl.textContent = `Spatial: ${nearestName || '—'}`;
    }

    this._clearNode(this.listEl);
    const nearby = data && Array.isArray(data.nearby) ? data.nearby : [];
    if (!nearby.length) {
      this.listEl.appendChild(this._el('li', { text: 'no nearby clusters' }));
      return;
    }

    nearby.forEach(raw => {
      const n = raw && typeof raw === 'object' ? raw : {};
      const cid = NearbyPanel._clusterId(n.cluster_id);
      const li = this._el('li', { className: 'np-item' });
      if (cid !== null) {
        li.dataset.cid = String(cid);
        li.addEventListener('click', () => {
          if (this._disposed) return;
          const c = this.clusterIndex.byId(cid);
          if (c && c.centroid_3d) this.onWarp({ target: c.centroid_3d, zoom: 6 });
        });
      }

      const nameText = NearbyPanel._textValue(n.name)
        || (cid !== null ? `C${cid}` : '—');
      li.appendChild(this._el('span', { className: 'np-name', text: nameText }));

      const domain = NearbyPanel._textValue(n.primary_domain);
      const size = NearbyPanel._finiteNumber(n.size);
      const sizeText = size !== null ? String(size) : '0';
      const metaText = `${domain} · ${sizeText}`;
      li.appendChild(this._el('span', { className: 'np-meta', text: metaText }));

      this.listEl.appendChild(li);
    });
  }

  async showPaperNeighbors(pid, hostEl) {
    if (!hostEl) return;
    if (this._disposed) return;

    this._clearNode(hostEl);
    hostEl.appendChild(this._el('div', { className: 'np-loading', text: 'loading neighbors…' }));

    if (this._neighborsController) {
      try { this._neighborsController.abort(); } catch (_) { /* best-effort */ }
    }
    const controller = typeof AbortController === 'function' ? new AbortController() : null;
    this._neighborsController = controller;

    const url = `/neighbors/paper/${encodeURIComponent(pid)}?k=10`;

    let data;
    try {
      const r = await fetch(url, controller ? { signal: controller.signal } : undefined);
      if (this._disposed || this._neighborsController !== controller) return;
      if (!hostEl.isConnected) return;

      if (r.status === 409) {
        this._clearNode(hostEl);
        hostEl.appendChild(this._el('div', {
          className: 'np-error',
          text: 'no embedding for this paper',
        }));
        return;
      }
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      data = await r.json();
      if (this._disposed || this._neighborsController !== controller) return;
      if (!hostEl.isConnected) return;
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      if (this._disposed) return;
      if (!hostEl.isConnected) return;
      this._clearNode(hostEl);
      hostEl.appendChild(this._el('div', {
        className: 'np-error',
        text: 'neighbors offline',
      }));
      return;
    }

    this._clearNode(hostEl);
    hostEl.appendChild(this._el('div', { className: 'np-head', text: 'Semantic neighbors' }));

    const neighbors = data && Array.isArray(data.neighbors) ? data.neighbors : [];
    if (!neighbors.length) {
      hostEl.appendChild(this._el('div', { text: 'no semantic neighbors' }));
      return;
    }

    const ul = this._el('ul', { className: 'np-list' });
    neighbors.forEach(raw => {
      const n = raw && typeof raw === 'object' ? raw : {};
      const idText = NearbyPanel._textValue(n.id);
      const li = this._el('li', { className: 'np-item' });
      if (idText) {
        li.dataset.pid = idText;
        li.addEventListener('click', () => {
          if (this._disposed) return;
          this.dispatchEvent(this._customEvent('paperneighbor', { id: idText }));
        });
      }

      const titleText = NearbyPanel._textValue(n.title) || idText || '—';
      li.appendChild(this._el('span', { className: 'np-name', text: titleText }));

      const domain = NearbyPanel._textValue(n.primary_domain);
      const cosine = NearbyPanel._finiteNumber(n.cosine);
      const cosineText = (cosine !== null ? cosine : 0).toFixed(2);
      const metaText = `${domain} · cos ${cosineText}`;
      li.appendChild(this._el('span', { className: 'np-meta', text: metaText }));

      ul.appendChild(li);
    });
    hostEl.appendChild(ul);
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;

    if (this._timer !== null) {
      clearTimeout(this._timer);
      this._timer = null;
    }

    if (this._sectorController) {
      try { this._sectorController.abort(); } catch (_) { /* best-effort */ }
      this._sectorController = null;
    }
    if (this._neighborsController) {
      try { this._neighborsController.abort(); } catch (_) { /* best-effort */ }
      this._neighborsController = null;
    }

    if (this.camera && typeof this.camera.removeEventListener === 'function') {
      try {
        this.camera.removeEventListener('warpend', this._boundWarpEnd);
      } catch (_) { /* best-effort */ }
    }
  }

  _el(tag, { id, className, text, hidden = false, attrs = {} } = {}) {
    const node = this.document.createElement(tag);
    if (id) node.id = id;
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    if (hidden) node.hidden = true;
    Object.entries(attrs).forEach(([key, value]) => {
      if (value !== undefined && value !== null) node.setAttribute(key, String(value));
    });
    return node;
  }

  _clearNode(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  _customEvent(type, detail) {
    if (typeof CustomEvent === 'function') {
      return new CustomEvent(type, { detail });
    }
    if (typeof Event === 'function') {
      const event = new Event(type);
      try {
        Object.defineProperty(event, 'detail', { value: detail });
      } catch (_) {
        // Very old Event implementations may not accept new properties.
      }
      return event;
    }
    if (this.document && typeof this.document.createEvent === 'function') {
      const event = this.document.createEvent('CustomEvent');
      event.initCustomEvent(type, false, false, detail);
      return event;
    }
    throw new Error(`Cannot create event ${type}`);
  }

  static _documentFor(root) {
    if (root && root.ownerDocument) return root.ownerDocument;
    if (typeof document !== 'undefined') return document;
    throw new TypeError('NearbyPanel requires a DOM document.');
  }

  static _vector3(value) {
    if (!Array.isArray(value) || value.length !== 3) return null;
    const vector = value.map(Number);
    return vector.every(Number.isFinite) ? vector : null;
  }

  static _textValue(value) {
    if (value === undefined || value === null) return '';
    return String(value).trim();
  }

  static _finiteNumber(value) {
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  }

  static _clusterId(value) {
    if (value === undefined || value === null) return null;

    let numeric;
    if (typeof value === 'number') {
      numeric = value;
    } else if (typeof value === 'string') {
      const trimmed = value.trim();
      if (!/^\d+$/.test(trimmed)) return null;
      numeric = Number(trimmed);
    } else {
      return null;
    }

    return Number.isSafeInteger(numeric) && numeric >= 0 ? numeric : null;
  }
}
