// hud.js — DOM HUD shell for Galaxy Explorer.
// Pure DOM only: emits warpquery/warpselect and mirrors camera location state.

const WARP_QUERY_DEBOUNCE_MS = 250;
const WARP_PLACEHOLDER = 'warp to… (free-text query)';
const EMPTY_COORDS = '(—, —, —)';

export class HUD extends EventTarget {
  constructor(root, camera) {
    super();

    this.root = root;
    this.camera = camera;
    this.document = HUD._documentFor(root);

    if (!this.root || typeof this.root.appendChild !== 'function') {
      throw new TypeError('HUD requires a DOM root element.');
    }

    this.el = null;
    this.warpInput = null;
    this.results = null;
    this.sectorText = null;
    this.coordsText = null;
    this.orientationText = null;
    this.errorText = null;
    this.drawer = null;
    this.drawerClose = null;
    this.drawerBody = null;
    this._drawerNeighborsHost = null;

    this._queryTimer = null;
    this._disposed = false;
    this._hasViewStateListener = false;
    this._hasWarpEndListener = false;

    this._boundInput = () => this._handleWarpInput();
    this._boundCloseDrawer = () => this.hideDrawer();
    this._boundViewState = () => this._maybeUpdateCoords();
    this._boundWarpEnd = event => this._handleWarpEnd(event);

    this._build();
    this._installListeners();
    this._maybeUpdateCoords();
  }

  _build() {
    const shell = this._el('div', { id: 'hud', className: 'hud hud-shell' });

    const topBar = this._el('div', {
      id: 'hud-top',
      className: 'hud-top-bar hud-warp-bar',
      attrs: { role: 'search', 'aria-label': 'Warp search' },
    });
    const input = this._el('input', {
      id: 'warp-input',
      className: 'hud-warp-input',
      attrs: {
        type: 'search',
        autocomplete: 'off',
        placeholder: WARP_PLACEHOLDER,
        'aria-label': 'Warp to a cluster by free-text query',
        'aria-controls': 'warp-results',
        'aria-expanded': 'false',
      },
    });
    const results = this._el('div', {
      id: 'warp-results',
      className: 'hud-warp-results',
      hidden: true,
      attrs: { role: 'listbox', 'aria-live': 'polite', 'aria-hidden': 'true' },
    });
    topBar.appendChild(input);
    topBar.appendChild(results);

    const drawer = this._el('aside', {
      id: 'hud-drawer',
      className: 'hud-paper-drawer',
      hidden: true,
      attrs: { 'aria-hidden': 'true', 'aria-label': 'Paper details' },
    });
    const drawerHeader = this._el('div', { className: 'hud-drawer-header' });
    const drawerHeading = this._el('div', { className: 'hud-drawer-heading', text: 'Paper' });
    const drawerClose = this._el('button', {
      id: 'drawer-close',
      className: 'hud-drawer-close',
      text: '×',
      attrs: { type: 'button', 'aria-label': 'Close paper drawer' },
    });
    drawerHeader.appendChild(drawerHeading);
    drawerHeader.appendChild(drawerClose);

    const drawerBody = this._el('div', { id: 'drawer-body', className: 'hud-drawer-body' });
    const drawerNeighborsHost = this._el('div', {
      id: 'drawer-neighbors-host',
      className: 'hud-drawer-neighbors-host',
    });
    drawerBody.appendChild(drawerNeighborsHost);
    drawer.appendChild(drawerHeader);
    drawer.appendChild(drawerBody);

    const bottomBar = this._el('div', {
      id: 'hud-bottom',
      className: 'hud-bottom-bar hud-you-are-here-bar',
      attrs: { 'aria-live': 'polite' },
    });
    const hereLabel = this._el('span', { className: 'hud-you-are-here', text: 'You are here' });
    const sectorText = this._el('span', {
      id: 'hud-sector',
      className: 'hud-sector-text',
      text: 'Sector: —',
    });
    const coordsText = this._el('span', {
      id: 'hud-coords',
      className: 'hud-coords-text',
      text: EMPTY_COORDS,
    });
    const errorText = this._el('span', {
      id: 'hud-error',
      className: 'hud-error-text',
      hidden: true,
      attrs: { 'aria-hidden': 'true' },
    });
    const orientationText = this._el('span', {
      id: 'hud-orientation',
      className: 'hud-orientation-text',
      text: '',
    });
    bottomBar.appendChild(hereLabel);
    bottomBar.appendChild(sectorText);
    bottomBar.appendChild(coordsText);
    bottomBar.appendChild(errorText);
    bottomBar.appendChild(orientationText);

    shell.appendChild(topBar);
    shell.appendChild(drawer);
    shell.appendChild(bottomBar);
    this.root.appendChild(shell);

    this.el = shell;
    this.warpInput = input;
    this.results = results;
    this.sectorText = sectorText;
    this.coordsText = coordsText;
    this.orientationText = orientationText;
    this.errorText = errorText;
    this.drawer = drawer;
    this.drawerClose = drawerClose;
    this.drawerBody = drawerBody;
    this._drawerNeighborsHost = drawerNeighborsHost;
  }

  _installListeners() {
    this.warpInput.addEventListener('input', this._boundInput);
    this.drawerClose.addEventListener('click', this._boundCloseDrawer);

    if (this.camera && typeof this.camera.addEventListener === 'function') {
      try {
        this.camera.addEventListener('viewstate', this._boundViewState);
        this._hasViewStateListener = true;
      } catch (_) {
        this._hasViewStateListener = false;
      }

      try {
        this.camera.addEventListener('warpend', this._boundWarpEnd);
        this._hasWarpEndListener = true;
      } catch (_) {
        this._hasWarpEndListener = false;
      }
    }
  }

  _handleWarpInput() {
    this._clearQueryTimer();

    const q = this.warpInput.value.trim();
    if (!q) {
      this._hideResults(true);
      return;
    }

    this._queryTimer = setTimeout(() => {
      this._queryTimer = null;
      if (this._disposed) return;

      const current = this.warpInput.value.trim();
      if (!current) {
        this._hideResults(true);
        return;
      }
      this.dispatchEvent(this._customEvent('warpquery', { q: current }));
    }, WARP_QUERY_DEBOUNCE_MS);
  }

  _handleWarpEnd(event) {
    this._maybeUpdateCoords();
    this.dispatchEvent(this._customEvent('warpsettle', event && event.detail ? event.detail : {}));
  }

  showLocateResults(top) {
    const payload = top && typeof top === 'object' && !Array.isArray(top) ? top : null;
    const rows = HUD._locateRows(top);
    const sharedConfidence = HUD._textValue(payload && payload.confidence);

    this._clearNode(this.results);
    this.results.classList.remove('hud-warp-results--error');

    if (!rows.length) {
      this.results.appendChild(this._el('div', {
        className: 'hud-locate-empty',
        text: 'no clusters matched',
      }));
      this._showResults();
      return;
    }

    rows.forEach((row, index) => {
      this.results.appendChild(this._renderLocateRow(row, index, sharedConfidence));
    });
    this._showResults();
  }

  showLocateError(msg) {
    this._clearNode(this.results);
    this.results.classList.add('hud-warp-results--error');
    this.results.appendChild(this._el('div', {
      className: 'hud-locate-error',
      text: HUD._textValue(msg) || 'locate failed',
    }));
    this._showResults();
  }

  setCurrentSector({ name, is_deep_space, nearest } = {}) {
    if (is_deep_space) {
      this.sectorText.textContent = 'Sector: deep space';
      this.orientationText.textContent = '';
      return;
    }

    const nearestName = nearest && (nearest.name || nearest.primary_domain);
    const sectorName = HUD._textValue(name || nearestName) || '—';
    this.sectorText.textContent = `Sector: ${sectorName}`;
    this._maybeUpdateOrientation();
  }

  _maybeUpdateCoords() {
    if (!this.coordsText) return;

    let target = null;
    try {
      target = this.camera && this.camera.viewState && this.camera.viewState.target;
    } catch (_) {
      target = null;
    }

    const coords = HUD._vector3(target);
    this.coordsText.textContent = coords
      ? `(${coords.map(value => value.toFixed(1)).join(', ')})`
      : EMPTY_COORDS;

    this._maybeUpdateOrientation();
  }

  _maybeUpdateOrientation() {
    if (!this.orientationText) return;
    let target = null;
    try {
      target = this.camera && this.camera.viewState && this.camera.viewState.target;
    } catch (_) {
      target = null;
    }
    const coords = HUD._vector3(target);
    if (!coords) {
      this.orientationText.textContent = '';
      return;
    }
    const [x, y, z] = coords;
    const dist = Math.sqrt(x * x + y * y + z * z);
    if (dist < 2) {
      this.orientationText.textContent = '· core';
      return;
    }
    const absX = Math.abs(x); const absY = Math.abs(y); const absZ = Math.abs(z);
    const dominant = Math.max(absX, absY, absZ);
    let dir;
    if (dominant === absX) dir = x > 0 ? 'E' : 'W';
    else if (dominant === absY) dir = y > 0 ? 'Up' : 'Down';
    else dir = z > 0 ? 'N' : 'S';
    this.orientationText.textContent = `· ${dir} ${dist.toFixed(0)}u`;
  }

  showError(msg) {
    const text = HUD._textValue(msg);
    this.errorText.textContent = text;
    this._setHidden(this.errorText, !text);
  }

  showPaper(data) {
    if (!data) {
      this.hideDrawer();
      return;
    }

    this._clearNode(this.drawerBody);

    const title = this._el('h2', {
      className: 'hud-paper-title',
      text: HUD._textValue(data.title) || '(no title)',
    });

    const meta = this._el('div', { className: 'hud-paper-meta' });
    this._appendPaperMeta(meta, data);

    const domain = this._el('div', {
      className: 'hud-paper-domain',
      text: `domain: ${HUD._textValue(data.primary_domain) || '—'}`,
    });

    const abstract = this._el('div', {
      className: 'hud-paper-abstract',
      text: HUD._textValue(data.abstract) || '(no abstract)',
    });

    const neighborsHost = this._el('div', {
      id: 'drawer-neighbors-host',
      className: 'hud-drawer-neighbors-host',
    });

    this.drawerBody.appendChild(title);
    this.drawerBody.appendChild(meta);
    this.drawerBody.appendChild(domain);
    this.drawerBody.appendChild(abstract);
    this.drawerBody.appendChild(neighborsHost);
    this._drawerNeighborsHost = neighborsHost;

    this._setHidden(this.drawer, false);
  }

  hideDrawer() {
    if (this.drawer) this._setHidden(this.drawer, true);
  }

  drawerNeighborsHost() {
    if (
      this.drawerBody &&
      (!this._drawerNeighborsHost || !this.drawerBody.contains(this._drawerNeighborsHost))
    ) {
      this._drawerNeighborsHost = this.drawerBody.querySelector('#drawer-neighbors-host');
    }
    return this._drawerNeighborsHost || null;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._clearQueryTimer();

    if (this.warpInput) {
      this.warpInput.removeEventListener('input', this._boundInput);
    }
    if (this.drawerClose) {
      this.drawerClose.removeEventListener('click', this._boundCloseDrawer);
    }
    if (
      this._hasViewStateListener &&
      this.camera &&
      typeof this.camera.removeEventListener === 'function'
    ) {
      try {
        this.camera.removeEventListener('viewstate', this._boundViewState);
      } catch (_) {
        // Best-effort cleanup.
      }
    }
    if (
      this._hasWarpEndListener &&
      this.camera &&
      typeof this.camera.removeEventListener === 'function'
    ) {
      try {
        this.camera.removeEventListener('warpend', this._boundWarpEnd);
      } catch (_) {
        // Best-effort cleanup.
      }
    }
    this._hasViewStateListener = false;
    this._hasWarpEndListener = false;

    if (this.el && this.el.parentNode) {
      this.el.parentNode.removeChild(this.el);
    }
  }

  _renderLocateRow(rawRow, index, sharedConfidence) {
    const row = rawRow && typeof rawRow === 'object' ? rawRow : {};
    const cid = HUD._clusterId(row.cluster_id ?? row.cid);
    const button = this._el('button', {
      className: 'hud-locate-row',
      attrs: { type: 'button', role: 'option' },
    });

    if (cid === null) {
      button.disabled = true;
      button.classList.add('hud-locate-row--invalid');
    } else {
      button.dataset.clusterId = String(cid);
      button.addEventListener('click', () => this._selectLocateRow(button));
    }

    const header = this._el('div', { className: 'hud-locate-row-header' });
    header.appendChild(this._el('span', {
      className: 'hud-locate-cluster-id',
      text: cid === null ? 'C—' : `C${cid}`,
    }));
    header.appendChild(this._el('span', {
      className: 'hud-locate-rank',
      text: `rank ${HUD._rank(row.rank, index)}`,
    }));
    button.appendChild(header);

    const labelParts = [HUD._textValue(row.primary_domain), HUD._textValue(row.name)]
      .filter(Boolean);
    button.appendChild(this._el('div', {
      className: 'hud-locate-label',
      text: labelParts.length ? labelParts.join(' / ') : '—',
    }));

    const terms = HUD._terms(row.terms);
    if (terms.length) {
      const termsEl = this._el('div', { className: 'hud-locate-terms' });
      terms.slice(0, 10).forEach(term => {
        termsEl.appendChild(this._el('span', { className: 'hud-term', text: term }));
      });
      button.appendChild(termsEl);
    }

    const metrics = [];
    const confidence = HUD._textValue(row.confidence) || sharedConfidence;
    const cosine = HUD._finiteNumber(row.cosine ?? row.score ?? row.similarity);
    if (confidence) metrics.push(`confidence: ${confidence}`);
    if (cosine !== null) metrics.push(`cosine: ${cosine.toFixed(3)}`);
    if (metrics.length) {
      button.appendChild(this._el('div', {
        className: 'hud-locate-metrics',
        text: metrics.join(' · '),
      }));
    }

    return button;
  }

  _selectLocateRow(button) {
    const cid = HUD._clusterId(button && button.dataset ? button.dataset.clusterId : null);
    if (cid === null) return;

    this._clearQueryTimer();
    this.warpInput.value = '';
    this._hideResults(true);
    this.dispatchEvent(this._customEvent('warpselect', { cluster_id: cid }));
  }

  _appendPaperMeta(meta, data) {
    const journal = HUD._textValue(data.journal);
    const year = HUD._textValue(data.year);
    const doi = HUD._textValue(data.doi);
    const journalYear = [journal, year].filter(Boolean).join(' ');

    if (journalYear) {
      meta.appendChild(this.document.createTextNode(journalYear));
    }

    if (doi) {
      if (journalYear) meta.appendChild(this.document.createTextNode(' · '));
      const link = this._el('a', {
        className: 'hud-paper-doi',
        text: doi,
        attrs: {
          href: HUD._doiHref(doi),
          target: '_blank',
          rel: 'noopener noreferrer',
        },
      });
      meta.appendChild(link);
    }

    if (!journalYear && !doi) {
      meta.textContent = '—';
    }
  }

  _clearQueryTimer() {
    if (this._queryTimer !== null) {
      clearTimeout(this._queryTimer);
      this._queryTimer = null;
    }
  }

  _showResults() {
    this._setHidden(this.results, false);
    this.warpInput.setAttribute('aria-expanded', 'true');
  }

  _hideResults(clear = false) {
    if (clear) {
      this._clearNode(this.results);
      this.results.classList.remove('hud-warp-results--error');
    }
    this._setHidden(this.results, true);
    this.warpInput.setAttribute('aria-expanded', 'false');
  }

  _setHidden(el, hidden) {
    if (!el) return;
    el.hidden = !!hidden;
    el.setAttribute('aria-hidden', hidden ? 'true' : 'false');
  }

  _clearNode(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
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
    throw new TypeError('HUD requires a DOM document.');
  }

  static _locateRows(top) {
    if (Array.isArray(top)) return top.filter(Boolean);
    if (top && Array.isArray(top.top)) return top.top.filter(Boolean);
    if (top && Array.isArray(top.results)) return top.results.filter(Boolean);
    if (top && Array.isArray(top.matches)) return top.matches.filter(Boolean);
    return [];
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

  static _rank(value, fallbackIndex) {
    const text = HUD._textValue(value);
    return text || String(fallbackIndex + 1);
  }

  static _terms(value) {
    if (Array.isArray(value)) {
      return value.map(term => HUD._textValue(term)).filter(Boolean);
    }
    const term = typeof value === 'string' ? value.trim() : '';
    return term ? [term] : [];
  }

  static _finiteNumber(value) {
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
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

  static _doiHref(doi) {
    const normalized = HUD._textValue(doi)
      .replace(/^doi:\s*/i, '')
      .replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, '')
      .trim();
    return `https://doi.org/${encodeURIComponent(normalized)}`;
  }
}
