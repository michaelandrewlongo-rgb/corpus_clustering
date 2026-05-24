// warp_trail.js — additive particle streak for CameraController warp transitions.

import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';

const DEFAULT_DURATION_MS = 2000;
const POINT_COUNT = 600;
const HEAD_END = 1.25;

const VERTEX_SHADER = `
  attribute float offset;
  uniform float uHead;
  varying float vAlpha;

  void main() {
    float behindHead = uHead - offset;
    float frontFade = smoothstep(-0.025, 0.025, behindHead);
    float tailFade = 1.0 - smoothstep(0.0, 0.22, behindHead);
    vAlpha = clamp(frontFade * tailFade, 0.0, 1.0);

    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = 3.5 * (0.35 + 0.65 * vAlpha);
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const FRAGMENT_SHADER = `
  varying float vAlpha;

  void main() {
    vec2 centered = gl_PointCoord - vec2(0.5);
    float radial = length(centered) * 2.0;
    float alpha = (1.0 - smoothstep(0.2, 1.0, radial)) * vAlpha;
    if (alpha <= 0.001) discard;
    gl_FragColor = vec4(0.55, 0.86, 1.0, alpha);
  }
`;

export class WarpTrail {
  constructor(scene) {
    this.scene = scene || null;
    this._active = null;
    this._nextId = 0;
    this._disposed = false;
  }

  spawn({ from, to, durationMs = DEFAULT_DURATION_MS } = {}) {
    this._remove();

    if (this._disposed) return false;

    const start = WarpTrail._toFiniteVector3(from);
    const end = WarpTrail._toFiniteVector3(to);
    if (!start || !end) {
      WarpTrail._warn('WarpTrail spawn skipped: from/to must be finite 3-element arrays.');
      return false;
    }

    if (!this.scene || typeof this.scene.add !== 'function') {
      WarpTrail._warn('WarpTrail spawn skipped: scene is unavailable.');
      return false;
    }

    if (typeof requestAnimationFrame !== 'function') {
      WarpTrail._warn('WarpTrail spawn skipped: requestAnimationFrame is unavailable.');
      return false;
    }

    const duration = WarpTrail._normalizeDurationMs(durationMs);
    const id = ++this._nextId;
    let geometry = null;
    let material = null;
    let points = null;

    try {
      geometry = new THREE.BufferGeometry();
      const positions = new Float32Array(POINT_COUNT * 3);
      const offsets = new Float32Array(POINT_COUNT);
      const denom = POINT_COUNT - 1;
      const dx = end[0] - start[0];
      const dy = end[1] - start[1];
      const dz = end[2] - start[2];

      for (let i = 0; i < POINT_COUNT; i++) {
        const offset = denom > 0 ? i / denom : 0;
        const base = i * 3;
        positions[base] = start[0] + dx * offset;
        positions[base + 1] = start[1] + dy * offset;
        positions[base + 2] = start[2] + dz * offset;
        offsets[i] = offset;
      }

      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geometry.setAttribute('offset', new THREE.BufferAttribute(offsets, 1));

      material = new THREE.ShaderMaterial({
        uniforms: {
          uHead: { value: 0 },
        },
        vertexShader: VERTEX_SHADER,
        fragmentShader: FRAGMENT_SHADER,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });

      points = new THREE.Points(geometry, material);
      points.frustumCulled = false;
      this.scene.add(points);
      this._active = { id, points, geometry, material, rafId: null };
    } catch (error) {
      if (points && this.scene && typeof this.scene.remove === 'function') {
        try {
          this.scene.remove(points);
        } catch (_) {
          // Best-effort cleanup; disposal below is still safe.
        }
      }
      WarpTrail._disposeGeometry(geometry);
      WarpTrail._disposeMaterial(material);
      WarpTrail._warn('WarpTrail spawn failed; trail disabled for this warp.', error);
      return false;
    }

    const startTime = WarpTrail._now();
    const step = (nowValue) => {
      const active = this._active;
      if (!active || active.id !== id) return;

      const now = Number.isFinite(Number(nowValue)) ? Number(nowValue) : WarpTrail._now();
      const t = duration === 0 ? 1 : Math.min(1, Math.max(0, (now - startTime) / duration));
      active.material.uniforms.uHead.value = t * HEAD_END;

      if (t < 1) {
        active.rafId = requestAnimationFrame(step);
      } else {
        this._remove(id);
      }
    };

    this._active.rafId = requestAnimationFrame(step);
    return true;
  }

  dispose() {
    this._disposed = true;
    this._remove();
    this.scene = null;
  }

  _remove(id = null) {
    const active = this._active;
    if (!active) return;
    if (id !== null && active.id !== id) return;

    this._active = null;

    if (
      active.rafId !== null &&
      active.rafId !== undefined &&
      typeof cancelAnimationFrame === 'function'
    ) {
      try {
        cancelAnimationFrame(active.rafId);
      } catch (_) {
        // Best-effort cleanup; stale callbacks are token-guarded.
      }
    }

    if (this.scene && typeof this.scene.remove === 'function' && active.points) {
      try {
        this.scene.remove(active.points);
      } catch (_) {
        // Best-effort cleanup; resources are still disposed below.
      }
    }

    WarpTrail._disposeGeometry(active.geometry || (active.points && active.points.geometry));
    WarpTrail._disposeMaterial(active.material || (active.points && active.points.material));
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

  static _normalizeDurationMs(value) {
    const duration = Number(value);
    return Number.isFinite(duration) && duration >= 0 ? duration : DEFAULT_DURATION_MS;
  }

  static _now() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  static _disposeGeometry(geometry) {
    if (geometry && typeof geometry.dispose === 'function') {
      try {
        geometry.dispose();
      } catch (_) {
        // Best-effort cleanup; dispose() must not throw.
      }
    }
  }

  static _disposeMaterial(material) {
    if (Array.isArray(material)) {
      for (const item of material) {
        WarpTrail._disposeMaterial(item);
      }
      return;
    }

    if (material && typeof material.dispose === 'function') {
      try {
        material.dispose();
      } catch (_) {
        // Best-effort cleanup; dispose() must not throw.
      }
    }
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
      // Best-effort diagnostics only.
    }
  }
}
