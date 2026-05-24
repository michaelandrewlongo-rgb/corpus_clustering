// galaxy_scene.js — Three.js overlay layered behind the deck.gl point cloud.
// Optional and degradable: any sub-feature can be disabled without affecting deck.gl.
// GalaxyScene owns the supplied canvas: pass a dedicated background canvas, not
// the deck.gl foreground canvas. The renderer may clear and resize this canvas.

import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';

const STAR_COUNT = 20000;
const STAR_RADIUS = 800;
const DEFAULT_VIEW_STATE = { target: [0, 0, 0], zoom: 4, rotationX: 20, rotationOrbit: 0 };

export class GalaxyScene {
  constructor(options) {
    this.enabled = false;
    this.error = null;
    this.canvas = null;
    this.cameraCtrl = null;
    this.renderer = null;
    this.scene = null;
    this.tCamera = null;
    this.starfield = null;
    this._hasSize = false;
    this._disposed = false;
    this._resizeObserver = null;
    this._observedResizeTarget = null;
    this._hasWindowResizeListener = false;
    this._hasCameraListener = false;
    this._boundResize = () => this._safeCall(() => this._resize(), 'resize');
    this._boundViewState = () => this._safeCall(() => this._syncCamera(), 'camera sync');

    try {
      const { canvas, camera } = options || {};
      this.canvas = canvas || null;
      this.cameraCtrl = camera || null;
      this._initialize();
    } catch (error) {
      this._fail(GalaxyScene._withContext('initialization', error));
    }
  }

  _initialize() {
    GalaxyScene._validateCanvas(this.canvas);
    GalaxyScene._validateCamera(this.cameraCtrl);

    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, alpha: true, antialias: false });
    this.renderer.autoClear = false;
    if (typeof this.renderer.setClearAlpha === 'function') {
      this.renderer.setClearAlpha(0);
    }

    this.scene = new THREE.Scene();
    this.tCamera = new THREE.PerspectiveCamera(50, 1, 0.1, 5000);
    this._addStarfield();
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

    try {
      this.renderer.clear(true, true, true);
      this.renderer.render(this.scene, this.tCamera);
    } catch (error) {
      this._fail(GalaxyScene._withContext('render', error));
    }
  }

  disable() {
    this.enabled = false;
    this._disposed = true;
    this._hasSize = false;

    const cleanups = [
      () => this._removeResizeHandlers(),
      () => this._removeCameraHandler(),
      () => this._disposeStarfield(),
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

  static _disposeMaterial(material) {
    if (Array.isArray(material)) {
      for (const item of material) {
        GalaxyScene._disposeMaterial(item);
      }
      return;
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
