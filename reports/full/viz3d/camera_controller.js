// camera_controller.js — single source of truth for view state.
// Emits 'viewstate' on every change. Emits 'warpstart' / 'warpend' for warp tween.

export class CameraController extends EventTarget {
  constructor(initial = {}) {
    super();
    const defaults = { target: [0, 0, 0], zoom: 4, rotationX: 20, rotationOrbit: 0 };
    this._state = CameraController._normalizeState({ ...defaults, ...initial }, 'initial');
    this._warp = null;
    this._warpId = 0;
  }

  get state() { return CameraController._copyState(this._state); }
  get viewState() { return CameraController._copyState(this._state); }

  applyOrbit(newState = {}) {
    if (this._warp) return; // ignore input mid-warp
    this._state = CameraController._mergeState(this._state, newState, 'viewState');
    this._dispatchViewState();
  }

  static _copyState(state) {
    return { ...state, target: Array.isArray(state.target) ? [...state.target] : state.target };
  }

  static _normalizeState(state, label) {
    return { ...state, target: CameraController._normalizeTarget(state.target, `${label}.target`) };
  }

  static _mergeState(base, updates, label) {
    const next = { ...base, ...(updates || {}) };
    if (Object.prototype.hasOwnProperty.call(updates || {}, 'target')) {
      next.target = CameraController._normalizeTarget(next.target, `${label}.target`);
    } else {
      next.target = [...base.target];
    }
    return next;
  }

  static _normalizeTarget(target, label = 'target') {
    if (!Array.isArray(target) || target.length !== 3) {
      throw new TypeError(`${label} must be a 3-element number array`);
    }
    const copy = [...target];
    if (!copy.every(Number.isFinite)) {
      throw new TypeError(`${label} must be a 3-element number array`);
    }
    return copy;
  }

  static _normalizeDuration(durationMs) {
    const duration = Number(durationMs);
    if (!Number.isFinite(duration) || duration < 0) {
      throw new TypeError('durationMs must be a non-negative finite number');
    }
    return duration;
  }

  static _ease(t) {
    return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
  }

  _dispatchViewState() {
    this.dispatchEvent(new CustomEvent('viewstate', { detail: this.viewState }));
  }

  warpTo({ target, zoom, durationMs = 1600 } = {}) {
    const start = this.viewState;
    const end = {
      target: target === undefined ? [...start.target] : CameraController._normalizeTarget(target),
      zoom: zoom ?? start.zoom,
      rotationX: start.rotationX,
      rotationOrbit: start.rotationOrbit,
    };
    const duration = CameraController._normalizeDuration(durationMs);
    const t0 = performance.now();
    const warpId = ++this._warpId;
    this._warp = { id: warpId, start, end, durationMs: duration, t0 };
    this.dispatchEvent(new CustomEvent('warpstart', {
      detail: {
        start: CameraController._copyState(start),
        end: CameraController._copyState(end),
        durationMs: duration,
      },
    }));
    const step = (now) => {
      if (!this._warp || this._warp.id !== warpId) return;
      const t = duration === 0 ? 1 : Math.min(1, Math.max(0, (now - t0) / duration));
      const e = CameraController._ease(t);
      const lerp = (a, b) => a + (b - a) * e;
      this._state = {
        target: [
          lerp(start.target[0], end.target[0]),
          lerp(start.target[1], end.target[1]),
          lerp(start.target[2], end.target[2]),
        ],
        zoom: lerp(start.zoom, end.zoom),
        rotationX: start.rotationX,
        rotationOrbit: start.rotationOrbit,
      };
      this._dispatchViewState();
      if (!this._warp || this._warp.id !== warpId) return;
      if (t < 1) {
        requestAnimationFrame(step);
      } else {
        this._warp = null;
        this.dispatchEvent(new CustomEvent('warpend', { detail: { state: this.viewState } }));
      }
    };
    requestAnimationFrame(step);
  }

  isWarping() { return this._warp !== null; }
}
