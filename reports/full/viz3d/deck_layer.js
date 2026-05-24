// deck_layer.js — deck.gl PointCloudLayer + ScatterplotLayer wrapper.
// All view-state I/O goes through CameraController.

const DOMAIN_COLOR = {
  cerebrovascular:     [31, 119, 180],
  tumor_skull_base:    [148, 103, 189],
  spine:               [44, 160, 44],
  trauma_general:      [214, 39, 40],
  functional_epilepsy: [255, 127, 14],
  peripheral_nerve:    [140, 86, 75],
  pediatrics:          [227, 119, 194],
  neurocritical_care:  [23, 190, 207],
  '(other)':           [127, 127, 127],
};
const NOISE_COLOR = [60, 60, 60];
const NOISE_SENTINEL = 0xFFFFFFFF;

export async function loadPoints(url = '/points.bin') {
  const response = await fetch(url);
  if (!response.ok) {
    const status = `${response.status}${response.statusText ? ` ${response.statusText}` : ''}`;
    throw new Error(`Failed to load points from ${url}: HTTP ${status}`);
  }

  const buf = await response.arrayBuffer();
  if (buf.byteLength % 16 !== 0) {
    throw new Error(`Malformed points.bin from ${url}: byte length ${buf.byteLength} is not a multiple of 16`);
  }

  const N = buf.byteLength / 16;
  const dv = new DataView(buf);
  const positions = new Float32Array(N * 3);
  const cluster_ids = new Uint32Array(N);
  for (let i = 0; i < N; i++) {
    const off = i * 16;
    positions[i*3]   = dv.getFloat32(off,     true);
    positions[i*3+1] = dv.getFloat32(off + 4, true);
    positions[i*3+2] = dv.getFloat32(off + 8, true);
    cluster_ids[i]   = dv.getUint32(off + 12, true);
  }
  return { N, positions, cluster_ids };
}

export function buildColors(N, cluster_ids, clusterIndex) {
  const colors = new Uint8Array(N * 3);
  for (let i = 0; i < N; i++) {
    const cid = cluster_ids[i];
    const rgb = cid === NOISE_SENTINEL
      ? NOISE_COLOR
      : (DOMAIN_COLOR[clusterIndex.domain(cid)] || DOMAIN_COLOR['(other)']);
    colors[i*3] = rgb[0]; colors[i*3+1] = rgb[1]; colors[i*3+2] = rgb[2];
  }
  return colors;
}

export function buildCentroidData(clusterIndex) {
  return clusterIndex.all()
    .filter(c => Array.isArray(c.centroid_3d))
    .map(c => ({
      position: c.centroid_3d,
      size: Math.max(8, Math.min(80, Math.sqrt(c.size) / 4)),
      color: DOMAIN_COLOR[c.primary_domain] || DOMAIN_COLOR['(other)'],
      cluster: c,
    }));
}

export class DeckLayer {
  constructor({ canvas, camera, N, positions, colors, centroidData,
                onPaperClick, onClusterHover, onClusterClick }) {
    const deckGl = typeof globalThis !== 'undefined' ? globalThis.deck : null;
    if (!deckGl) {
      throw new Error('Missing deck.gl global "deck"; load deck.gl before deck_layer.js');
    }
    const missingComponents = ['Deck', 'OrbitView', 'PointCloudLayer', 'ScatterplotLayer']
      .filter(name => !deckGl[name]);
    if (missingComponents.length) {
      throw new Error(`Missing deck.gl component(s): ${missingComponents.join(', ')}`);
    }
    const { Deck, OrbitView, PointCloudLayer, ScatterplotLayer } = deckGl;
    this.camera = camera;
    this.N = N;
    this.positions = positions;
    this.colors = colors;
    this.centroidData = centroidData ?? [];
    this.showBubbles = true;
    this.onPaperClick = onPaperClick;
    this.onClusterHover = onClusterHover;
    this.onClusterClick = onClusterClick;
    this.PointCloudLayer = PointCloudLayer;
    this.ScatterplotLayer = ScatterplotLayer;

    this.deck = new Deck({
      canvas,
      views: new OrbitView({ orbitAxis: 'Y', fov: 50 }),
      initialViewState: camera.viewState,
      controller: true,
      onViewStateChange: ({ viewState }) => {
        camera.applyOrbit(viewState);
        return viewState;
      },
      layers: this._layers(),
    });

    camera.addEventListener('viewstate', () => {
      this.deck.setProps({ viewState: camera.viewState });
    });
  }

  _layers() {
    const layers = [
      new this.PointCloudLayer({
        id: 'papers',
        data: { length: this.N, attributes: {
          getPosition: { value: this.positions, size: 3 },
          getColor:    { value: this.colors,    size: 3 },
        }},
        pointSize: 1.5,
        pickable: true,
        onClick: info => {
          if (this.onPaperClick && info && typeof info.index === 'number') {
            this.onPaperClick(info.index);
          }
        },
      }),
    ];
    if (this.showBubbles && this.centroidData.length) {
      layers.push(new this.ScatterplotLayer({
        id: 'centroids',
        data: this.centroidData,
        getPosition: d => d.position,
        getRadius: d => d.size,
        getFillColor: d => [...d.color, 110],
        getLineColor: [255, 255, 255, 200],
        radiusUnits: 'pixels',
        lineWidthMinPixels: 1,
        pickable: true,
        onHover: info => {
          const cluster = info && info.object && info.object.cluster
            ? info.object.cluster
            : null;
          if (this.onClusterHover) {
            this.onClusterHover(cluster);
          }
        },
        onClick: info => {
          const cluster = info && info.object && info.object.cluster;
          if (cluster && this.onClusterClick) {
            this.onClusterClick(cluster);
          }
        },
      }));
    }
    return layers;
  }

  setShowBubbles(v) {
    this.showBubbles = !!v;
    this.deck.setProps({ layers: this._layers() });
  }
}
