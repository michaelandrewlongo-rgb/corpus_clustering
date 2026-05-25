// galaxy_scene.js — Three.js overlay layered behind the deck.gl point cloud.
// Optional and degradable: any sub-feature can be disabled without affecting deck.gl.
// GalaxyScene owns the supplied canvas: pass a dedicated background canvas, not
// the deck.gl foreground canvas. The renderer may clear and resize this canvas.

import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';
import { WarpTrail } from './warp_trail.js';

const STAR_COUNT = 20000;
const STAR_RADIUS = 800;
const DEFAULT_VIEW_STATE = { target: [0, 0, 0], zoom: 4, rotationX: 20, rotationOrbit: 0 };
const NEBULA_DOMAIN_COLOR = Object.freeze({
  cerebrovascular:     [0.12, 0.47, 0.71],
  tumor_skull_base:    [0.58, 0.40, 0.74],
  spine:               [0.17, 0.63, 0.17],
  trauma_general:      [0.84, 0.15, 0.16],
  functional_epilepsy: [1.00, 0.50, 0.05],
  peripheral_nerve:    [0.55, 0.34, 0.29],
  pediatrics:          [0.89, 0.47, 0.76],
  neurocritical_care:  [0.09, 0.75, 0.81],
  '(other)':           [0.50, 0.50, 0.50],
});
const NEBULA_VERTEX_SHADER = `
  varying vec3 vViewOffset;

  void main() {
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    vec4 mvCenter = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
    vViewOffset = mvPosition.xyz - mvCenter.xyz;
    gl_Position = projectionMatrix * mvPosition;
  }
`;
const NEBULA_FRAGMENT_SHADER = `
  uniform vec3 uColor;
  uniform float uOpacity;
  uniform float uRadius;
  varying vec3 vViewOffset;

  void main() {
    float radial = clamp(length(vViewOffset.xy) / max(uRadius, 0.0001), 0.0, 1.0);
    float core = pow(1.0 - smoothstep(0.0, 1.0, radial), 1.8);
    float shell = smoothstep(0.18, 0.72, radial) * (1.0 - smoothstep(0.72, 1.0, radial));
    float alpha = (core * 0.45 + shell * 0.55) * uOpacity;
    if (alpha <= 0.001) discard;
    gl_FragColor = vec4(uColor, alpha);
  }
`;

export class GalaxyScene {
  constructor(options) {
    this.enabled = false;
    this.error = null;
    this.canvas = null;
    this.cameraCtrl = null;
    this.clusterIndex = null;
    this.renderer = null;
    this.scene = null;
    this.tCamera = null;
    this.starfield = null;
    this.warpTrail = null;
    this.nebulae = [];
    this.sprites = [];
    this._hasSize = false;
    this._disposed = false;
    this._resizeObserver = null;
    this._observedResizeTarget = null;
    this._hasWindowResizeListener = false;
    this._hasCameraListener = false;
    this._hasWarpStartListener = false;
    this._boundResize = () => this._safeCall(() => this._resize(), 'resize');
    this._boundViewState = () => this._safeCall(() => this._syncCamera(), 'camera sync');
    this._boundWarpStart = event => this._handleWarpStart(event);

    try {
      const { canvas, camera, clusterIndex } = options || {};
      this.canvas = canvas || null;
      this.cameraCtrl = camera || null;
      this.clusterIndex = clusterIndex || null;
      this._initialize(this.clusterIndex);
    } catch (error) {
      this._fail(GalaxyScene._withContext('initialization', error));
    }
  }

  _initialize(clusterIndex) {
    GalaxyScene._validateCanvas(this.canvas);
    GalaxyScene._validateCamera(this.cameraCtrl);

    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, alpha: true, antialias: false });
    this.renderer.autoClear = false;
    if (typeof this.renderer.setClearAlpha === 'function') {
      this.renderer.setClearAlpha(0);
    }

    this.scene = new THREE.Scene();
    try {
      this.warpTrail = new WarpTrail(this.scene);
    } catch (error) {
      this.warpTrail = null;
      GalaxyScene._warn('GalaxyScene warp trail disabled during initialization.', error);
    }
    this.tCamera = new THREE.PerspectiveCamera(50, 1, 0.1, 5000);
    this._addStarfield();
    if (clusterIndex) {
      this._addNebulaShells(clusterIndex);
      this._addClusterSprites(clusterIndex);
    }
    this._installResizeHandlers();
    this._installCameraHandler();
    this._resize();
    this._syncCamera();
    this.enabled = true;
  }

  static _validateCanvas(canvas) {
    if (!canvas || typeof canvas.getContext !== 'function') {
      throw new TypeError('GalaxyScene requires a canvas element with getContext().');
    }
  }

  static _validateCamera(camera) {
    if (!camera || typeof camera.addEventListener !== 'function') {
      throw new TypeError('GalaxyScene requires a camera controller with addEventListener().');
    }
    GalaxyScene._normalizeViewState(camera.viewState);
  }

  static _normalizeViewState(viewState) {
    if (!viewState || typeof viewState !== 'object') {
      throw new TypeError('camera.viewState must be an object.');
    }

    const target = viewState.target;
    if (!Array.isArray(target) || target.length !== 3 || !target.every(Number.isFinite)) {
      throw new TypeError('camera.viewState.target must be a 3-element number array.');
    }

    const zoom = GalaxyScene._finiteOrDefault(viewState.zoom, DEFAULT_VIEW_STATE.zoom, 'camera.viewState.zoom');
    const rotationX = GalaxyScene._finiteOrDefault(
      viewState.rotationX,
      DEFAULT_VIEW_STATE.rotationX,
      'camera.viewState.rotationX',
    );
    const rotationOrbit = GalaxyScene._finiteOrDefault(
      viewState.rotationOrbit,
      DEFAULT_VIEW_STATE.rotationOrbit,
      'camera.viewState.rotationOrbit',
    );

    return { target: [...target], zoom, rotationX, rotationOrbit };
  }

  static _finiteOrDefault(value, fallback, label) {
    if (value === undefined || value === null) return fallback;
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) {
      throw new TypeError(`${label} must be a finite number.`);
    }
    return numeric;
  }

  static _toFiniteVector3(value) {
    if (!Array.isArray(value) || value.length !== 3) return null;
    const numeric = value.map(item => {
      if (typeof item === 'number') return item;
      if (typeof item === 'string' && item.trim() !== '') return Number(item);
      return NaN;
    });
    return numeric.every(Number.isFinite) ? numeric : null;
  }

  static _nebulaRadius(cluster) {
    const size = Number(cluster && cluster.size);
    const scaled = Number.isFinite(size) && size > 0 ? Math.sqrt(size) / 8 : 4;
    const radius = Math.max(4, Math.min(20, scaled));
    return Number.isFinite(radius) ? radius : 4;
  }

  static _nebulaColor(domain) {
    return NEBULA_DOMAIN_COLOR[domain] || NEBULA_DOMAIN_COLOR['(other)'];
  }

  static _devicePixelRatio() {
    const ratio = typeof window === 'undefined' ? 1 : Number(window.devicePixelRatio);
    return Number.isFinite(ratio) && ratio > 0 ? ratio : 1;
  }

  static _toError(error) {
    return error instanceof Error ? error : new Error(String(error));
  }

  static _withContext(label, error) {
    const cause = GalaxyScene._toError(error);
    const wrapped = new Error(`GalaxyScene ${label} failed: ${cause.message}`);
    if (cause.stack) {
      wrapped.stack = `${wrapped.stack}\nCaused by: ${cause.stack}`;
    }
    return wrapped;
  }

  static _warn(message, error) {
    if (typeof console === 'undefined' || typeof console.warn !== 'function') return;
    try {
      if (error) {
        console.warn(message, error);
      } else {
        console.warn(message);
      }
    } catch (_) {
      // Best-effort diagnostics only; logging must not disable the scene.
    }
  }

  _safeCall(fn, label) {
    if (this._disposed) return undefined;
    try {
      return fn();
    } catch (error) {
      this._fail(GalaxyScene._withContext(label, error));
      return undefined;
    }
  }

  _fail(error) {
    if (!this.error) {
      this.error = GalaxyScene._toError(error);
    }
    this.disable();
  }

  _installResizeHandlers() {
    if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
      window.addEventListener('resize', this._boundResize);
      this._hasWindowResizeListener = true;
    }

    if (typeof ResizeObserver !== 'undefined') {
      this._resizeObserver = new ResizeObserver(this._boundResize);
      this._observedResizeTarget = this.canvas.parentElement || this.canvas;
      this._resizeObserver.observe(this._observedResizeTarget);
    }
  }

  _installCameraHandler() {
    this.cameraCtrl.addEventListener('viewstate', this._boundViewState);
    this._hasCameraListener = true;
    if (this.warpTrail) {
      try {
        this.cameraCtrl.addEventListener('warpstart', this._boundWarpStart);
        this._hasWarpStartListener = true;
      } catch (error) {
        this._hasWarpStartListener = false;
        GalaxyScene._warn('GalaxyScene warp trail listener skipped.', error);
      }
    }
  }

  _handleWarpStart(event) {
    if (this._disposed || !this.warpTrail) return;
    try {
      const detail = event && event.detail ? event.detail : {};
      this.warpTrail.spawn({
        from: detail.start && detail.start.target,
        to: detail.end && detail.end.target,
        durationMs: detail.durationMs,
      });
    } catch (error) {
      GalaxyScene._warn('GalaxyScene warp trail spawn failed; disabling trail.', error);
      this._disposeWarpTrail();
    }
  }

  _addStarfield() {
    if (!this.scene) return;

    let geo = null;
    let mat = null;
    try {
      geo = new THREE.BufferGeometry();
      const positions = new Float32Array(STAR_COUNT * 3);
      for (let i = 0; i < STAR_COUNT; i++) {
        const u = Math.random() * 2 - 1;
        const t = Math.random() * Math.PI * 2;
        const r = STAR_RADIUS * (0.6 + 0.4 * Math.random());
        const s = Math.sqrt(1 - u * u);
        positions[i*3]     = r * s * Math.cos(t);
        positions[i*3 + 1] = r * u;
        positions[i*3 + 2] = r * s * Math.sin(t);
      }
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      mat = new THREE.PointsMaterial({
        size: 1.5, color: 0xffffff, sizeAttenuation: false,
        transparent: true, opacity: 0.85, depthWrite: false,
      });
      this.starfield = new THREE.Points(geo, mat);
      this.scene.add(this.starfield);
    } catch (error) {
      GalaxyScene._disposeGeometry(geo);
      GalaxyScene._disposeMaterial(mat);
      throw error;
    }
  }

  _addNebulaShells(clusterIndex) {
    if (!this.scene || !clusterIndex) return;

    try {
      if (typeof clusterIndex.topLevelIds !== 'function' || typeof clusterIndex.byId !== 'function') {
        GalaxyScene._warn('GalaxyScene nebula shells skipped: clusterIndex must expose topLevelIds() and byId().');
        return;
      }

      let topLevelIds = null;
      try {
        topLevelIds = clusterIndex.topLevelIds();
      } catch (error) {
        GalaxyScene._warn('GalaxyScene nebula shells skipped: clusterIndex.topLevelIds() failed.', error);
        return;
      }

      if (!Array.isArray(topLevelIds)) {
        GalaxyScene._warn('GalaxyScene nebula shells skipped: clusterIndex.topLevelIds() did not return an array.');
        return;
      }

      for (const cid of topLevelIds) {
        let mesh = null;
        try {
          const cluster = clusterIndex.byId(cid);
          const centroid = GalaxyScene._toFiniteVector3(cluster && cluster.centroid_3d);
          if (!centroid) continue;

          const radius = GalaxyScene._nebulaRadius(cluster);
          const color = GalaxyScene._nebulaColor(cluster && cluster.primary_domain);
          mesh = this._createNebulaShell(centroid, radius, color);
          this.scene.add(mesh);
          this.nebulae.push(mesh);
        } catch (error) {
          this._disposeNebulaMesh(mesh);
          GalaxyScene._warn(`GalaxyScene nebula shell skipped for cluster ${String(cid)}.`, error);
        }
      }
    } catch (error) {
      GalaxyScene._warn('GalaxyScene nebula shells skipped after an unexpected error.', error);
    }
  }

  _createNebulaShell(centroid, radius, color) {
    let geo = null;
    let mat = null;
    try {
      geo = new THREE.SphereGeometry(radius, 24, 16);
      mat = new THREE.ShaderMaterial({
        uniforms: {
          uColor: { value: new THREE.Color(color[0], color[1], color[2]) },
          uOpacity: { value: 0.22 },
          uRadius: { value: radius },
        },
        vertexShader: NEBULA_VERTEX_SHADER,
        fragmentShader: NEBULA_FRAGMENT_SHADER,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(centroid[0], centroid[1], centroid[2]);
      return mesh;
    } catch (error) {
      GalaxyScene._disposeGeometry(geo);
      GalaxyScene._disposeMaterial(mat);
      throw error;
    }
  }

  _makeLabelTexture(text) {
    const canvas = (typeof document !== 'undefined' && typeof document.createElement === 'function')
      ? document.createElement('canvas')
      : (typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(512, 128) : null);
    if (!canvas || typeof canvas.getContext !== 'function') {
      throw new Error('2D canvas unavailable for cluster label texture.');
    }

    canvas.width = 512;
    canvas.height = 128;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('2D canvas context unavailable for cluster label texture.');
    }

    const label = text === undefined || text === null ? '' : String(text);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.font = '600 56px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    ctx.miterLimit = 2;
    ctx.lineWidth = 8;
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.88)';
    ctx.fillStyle = '#ffffff';
    ctx.strokeText(label, canvas.width / 2, canvas.height / 2, canvas.width - 32);
    ctx.fillText(label, canvas.width / 2, canvas.height / 2, canvas.width - 32);

    const texture = new THREE.CanvasTexture(canvas);
    texture.minFilter = THREE.LinearFilter;
    texture.magFilter = THREE.LinearFilter;
    texture.needsUpdate = true;
    return texture;
  }

  _addClusterSprites(clusterIndex) {
    if (!this.scene || !clusterIndex) return;

    try {
      if (!Array.isArray(this.sprites)) this.sprites = [];
      if (this.sprites.length) this._disposeSprites();

      if (typeof clusterIndex.all !== 'function') {
        GalaxyScene._warn('GalaxyScene cluster labels skipped: clusterIndex must expose all().');
        return;
      }

      let clusters = null;
      try {
        clusters = clusterIndex.all();
      } catch (error) {
        GalaxyScene._warn('GalaxyScene cluster labels skipped: clusterIndex.all() failed.', error);
        return;
      }

      if (!clusters || typeof clusters[Symbol.iterator] !== 'function') {
        GalaxyScene._warn('GalaxyScene cluster labels skipped: clusterIndex.all() did not return an iterable.');
        return;
      }

      const candidates = [];
      for (const cluster of clusters) {
        if (!cluster || typeof cluster !== 'object') continue;
        const centroid = GalaxyScene._toFiniteVector3(cluster.centroid_3d);
        if (!centroid) continue;
        candidates.push({ cluster, centroid });
      }
      // Rank top-level clusters by size so the largest stay visible at wide zoom.
      const topLevelRanked = candidates
        .filter(c => !c.cluster.is_subcluster)
        .sort((a, b) => (Number(b.cluster.size) || 0) - (Number(a.cluster.size) || 0));
      const rankMap = new Map();
      topLevelRanked.forEach(({ cluster }, i) => rankMap.set(cluster.cluster_id, i));

      for (const { cluster, centroid } of candidates) {
        let texture = null;
        let material = null;
        let sprite = null;
        try {
          const clusterId = cluster.cluster_id;
          const label = cluster.name || `C${clusterId}`;
          texture = this._makeLabelTexture(label);
          material = new THREE.SpriteMaterial({
            map: texture,
            transparent: true,
            depthWrite: false,
            opacity: 0,
          });
          sprite = new THREE.Sprite(material);
          sprite.position.set(centroid[0], centroid[1], centroid[2]);
          const isSub = !!cluster.is_subcluster;
          // Smaller sprites so they don't drown the cloud; opacity is driven per-frame.
          const w = isSub ? 3.0 : 5.0;
          sprite.scale.set(w, w * 0.28, 1);
          sprite.userData = {
            isSubcluster: isSub,
            rank: isSub ? Infinity : (rankMap.get(clusterId) ?? Infinity),
          };
          this.scene.add(sprite);
          this.sprites.push(sprite);
        } catch (error) {
          if (sprite) {
            this._disposeSprite(sprite);
          } else if (material) {
            GalaxyScene._disposeMaterial(material);
          } else {
            GalaxyScene._disposeTexture(texture);
          }
          const clusterId = cluster && cluster.cluster_id !== undefined ? cluster.cluster_id : '?';
          GalaxyScene._warn(`GalaxyScene cluster label skipped for cluster ${String(clusterId)}.`, error);
        }
      }
    } catch (error) {
      GalaxyScene._warn('GalaxyScene cluster labels skipped after an unexpected error.', error);
    }
  }

  _resize() {
    if (!this.renderer || !this.tCamera || !this.canvas) {
      this._hasSize = false;
      return false;
    }

    const w = Math.floor(Number(this.canvas.clientWidth) || 0);
    const h = Math.floor(Number(this.canvas.clientHeight) || 0);
    if (w <= 0 || h <= 0) {
      this._hasSize = false;
      return false;
    }

    this.renderer.setPixelRatio(GalaxyScene._devicePixelRatio());
    this.renderer.setSize(w, h, false);
    this.tCamera.aspect = w / h;
    this.tCamera.updateProjectionMatrix();
    this._hasSize = true;
    return true;
  }

  _syncCamera() {
    if (!this.tCamera || !this.cameraCtrl) return;

    const vs = GalaxyScene._normalizeViewState(this.cameraCtrl.viewState);
    const [tx, ty, tz] = vs.target;
    const distance = Math.pow(2, 8 - vs.zoom);
    if (!Number.isFinite(distance)) {
      throw new TypeError('camera.viewState.zoom produced a non-finite camera distance.');
    }

    const rxRad = vs.rotationX * Math.PI / 180;
    const roRad = vs.rotationOrbit * Math.PI / 180;
    const cx = tx + distance * Math.cos(rxRad) * Math.sin(roRad);
    const cy = ty + distance * Math.sin(rxRad);
    const cz = tz + distance * Math.cos(rxRad) * Math.cos(roRad);
    this.tCamera.position.set(cx, cy, cz);
    this.tCamera.lookAt(tx, ty, tz);
  }

  render() {
    if (!this.enabled || !this.renderer || !this.scene || !this.tCamera) return;
    if (!this._hasSize && !this._safeCall(() => this._resize(), 'resize')) return;
    if (!this._hasSize) return;

    this._updateSpriteOpacity();

    try {
      this.renderer.clear(true, true, true);
      this.renderer.render(this.scene, this.tCamera);
    } catch (error) {
      this._fail(GalaxyScene._withContext('render', error));
    }
  }

  // Fade labels by camera distance + cluster size rank.
  //   - Top-12 by size: visible everywhere, brighter when near.
  //   - Other top-level: only visible when reasonably close.
  //   - Subclusters: only visible when very close.
  //   - Hard cap: at most 15 labels visible at any time (priority: proximity + size rank).
  _updateSpriteOpacity() {
    if (!Array.isArray(this.sprites) || !this.sprites.length || !this.tCamera) return;
    const camPos = this.tCamera.position;
    const MAX_VISIBLE = 15;
    const scored = [];
    for (const sprite of this.sprites) {
      const ud = sprite.userData || {};
      const dx = sprite.position.x - camPos.x;
      const dy = sprite.position.y - camPos.y;
      const dz = sprite.position.z - camPos.z;
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);

      // Subclusters only within 8 units
      if (ud.isSubcluster && dist > 8) {
        sprite.visible = false;
        if (sprite.material) sprite.material.opacity = 0;
        continue;
      }

      // Priority: size rank (inverted, lower=bigger) + proximity
      const rank = ud.rank ?? Infinity;
      const rankScore = rank < 12 ? 1.0 - rank / 12 : 0.0;
      const proxScore = 1.0 - Math.min(dist / 30, 1.0);
      const priority = ud.isSubcluster ? proxScore * 0.5 : rankScore * 0.6 + proxScore * 0.4;
      scored.push({ sprite, priority, dist, ud });
    }

    // Sort by priority descending, cap at MAX_VISIBLE
    scored.sort((a, b) => b.priority - a.priority);
    scored.forEach((item, i) => {
      const { sprite, dist, ud } = item;
      const visible = i < MAX_VISIBLE;
      if (!visible) {
        sprite.visible = false;
        if (sprite.material) sprite.material.opacity = 0;
        return;
      }
      let opacity;
      if (ud.isSubcluster) {
        opacity = GalaxyScene._smoothFade(dist, 4, 10) * 0.7;
      } else if ((ud.rank ?? Infinity) < 12) {
        opacity = 0.20 + GalaxyScene._smoothFade(dist, 5, 25) * 0.6;
      } else {
        opacity = GalaxyScene._smoothFade(dist, 5, 14) * 0.7;
      }
      if (sprite.material) sprite.material.opacity = opacity;
      sprite.visible = opacity > 0.01;
    });
  }

  static _smoothFade(d, near, far) {
    if (d <= near) return 1;
    if (d >= far) return 0;
    const t = 1 - (d - near) / (far - near);
    return t * t * (3 - 2 * t);
  }

  disable() {
    this.enabled = false;
    this._disposed = true;
    this._hasSize = false;

    const cleanups = [
      () => this._removeResizeHandlers(),
      () => this._removeCameraHandler(),
      () => this._disposeWarpTrail(),
      () => this._disposeStarfield(),
      () => this._disposeNebulae(),
      () => this._disposeSprites(),
      () => this._clearScene(),
      () => this._disposeRenderer(),
    ];
    for (const cleanup of cleanups) {
      try {
        cleanup();
      } catch (error) {
        if (!this.error) {
          this.error = GalaxyScene._withContext('cleanup', error);
        }
      }
    }
  }

  _removeResizeHandlers() {
    if (this._hasWindowResizeListener && typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
      try {
        window.removeEventListener('resize', this._boundResize);
      } catch (_) {
        // Best-effort cleanup; disable() must remain safe after partial initialization.
      }
    }
    this._hasWindowResizeListener = false;

    if (this._resizeObserver) {
      try {
        this._resizeObserver.disconnect();
      } catch (_) {
        // Best-effort cleanup; disable() must remain safe after partial initialization.
      }
    }
    this._resizeObserver = null;
    this._observedResizeTarget = null;
  }

  _removeCameraHandler() {
    if (
      this._hasCameraListener &&
      this.cameraCtrl &&
      typeof this.cameraCtrl.removeEventListener === 'function'
    ) {
      try {
        this.cameraCtrl.removeEventListener('viewstate', this._boundViewState);
      } catch (_) {
        // Best-effort cleanup; disable() must remain safe after partial initialization.
      }
    }
    this._hasCameraListener = false;

    if (
      this._hasWarpStartListener &&
      this.cameraCtrl &&
      typeof this.cameraCtrl.removeEventListener === 'function'
    ) {
      try {
        this.cameraCtrl.removeEventListener('warpstart', this._boundWarpStart);
      } catch (_) {
        // Best-effort cleanup; disable() must remain safe after partial initialization.
      }
    }
    this._hasWarpStartListener = false;
  }

  _disposeWarpTrail() {
    if (!this.warpTrail) return;
    const warpTrail = this.warpTrail;
    this.warpTrail = null;
    if (typeof warpTrail.dispose === 'function') {
      warpTrail.dispose();
    } else if (typeof warpTrail._remove === 'function') {
      warpTrail._remove();
    }
  }

  _disposeStarfield() {
    if (!this.starfield) return;

    GalaxyScene._disposeGeometry(this.starfield.geometry);
    GalaxyScene._disposeMaterial(this.starfield.material);
    if (this.scene && typeof this.scene.remove === 'function') {
      try {
        this.scene.remove(this.starfield);
      } catch (_) {
        // Best-effort cleanup; scene.clear() below is still safe to attempt.
      }
    }
    this.starfield = null;
  }

  _disposeNebulae() {
    if (!Array.isArray(this.nebulae) || !this.nebulae.length) {
      this.nebulae = [];
      return;
    }

    const nebulae = this.nebulae;
    this.nebulae = [];
    for (const mesh of nebulae) {
      this._disposeNebulaMesh(mesh);
    }
  }

  _disposeNebulaMesh(mesh) {
    if (!mesh) return;

    GalaxyScene._disposeGeometry(mesh.geometry);
    GalaxyScene._disposeMaterial(mesh.material);
    if (this.scene && typeof this.scene.remove === 'function') {
      try {
        this.scene.remove(mesh);
      } catch (_) {
        // Best-effort cleanup; scene.clear() below is still safe to attempt.
      }
    }
  }

  _disposeSprites() {
    if (!Array.isArray(this.sprites) || !this.sprites.length) {
      this.sprites = [];
      return;
    }

    const sprites = this.sprites;
    this.sprites = [];
    for (const sprite of sprites) {
      this._disposeSprite(sprite);
    }
  }

  _disposeSprite(sprite) {
    if (!sprite) return;

    GalaxyScene._disposeMaterial(sprite.material);
    if (this.scene && typeof this.scene.remove === 'function') {
      try {
        this.scene.remove(sprite);
      } catch (_) {
        // Best-effort cleanup; scene.clear() below is still safe to attempt.
      }
    }
  }

  _clearScene() {
    if (!this.scene || typeof this.scene.clear !== 'function') return;
    try {
      this.scene.clear();
    } catch (_) {
      // Best-effort cleanup; disable() must not throw.
    }
    this.scene = null;
    this.tCamera = null;
  }

  _disposeRenderer() {
    if (!this.renderer) return;
    try {
      if (this.renderer.renderLists && typeof this.renderer.renderLists.dispose === 'function') {
        this.renderer.renderLists.dispose();
      }
      if (typeof this.renderer.dispose === 'function') {
        this.renderer.dispose();
      }
    } catch (_) {
      // Best-effort cleanup; renderer may have failed partway through construction.
    }
    this.renderer = null;
  }

  static _disposeGeometry(geometry) {
    if (geometry && typeof geometry.dispose === 'function') {
      try {
        geometry.dispose();
      } catch (_) {
        // Best-effort cleanup; disable() must not throw.
      }
    }
  }

  static _disposeTexture(texture) {
    if (Array.isArray(texture)) {
      for (const item of texture) {
        GalaxyScene._disposeTexture(item);
      }
      return;
    }

    if (texture && typeof texture.dispose === 'function') {
      try {
        texture.dispose();
      } catch (_) {
        // Best-effort cleanup; disable() must not throw.
      }
    }
  }

  static _disposeMaterial(material) {
    if (Array.isArray(material)) {
      for (const item of material) {
        GalaxyScene._disposeMaterial(item);
      }
      return;
    }

    if (material && material.map) {
      GalaxyScene._disposeTexture(material.map);
      try {
        material.map = null;
      } catch (_) {
        // Best-effort cleanup; material may not allow assignment.
      }
    }

    if (material && typeof material.dispose === 'function') {
      try {
        material.dispose();
      } catch (_) {
        // Best-effort cleanup; disable() must not throw.
      }
    }
  }
}
