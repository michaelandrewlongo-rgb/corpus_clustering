// reports/full/viz3d/viz.js
(async function () {
  const canvas = document.getElementById('canvas');
  if (!canvas.getContext('webgl2')) {
    document.getElementById('webgl-warn').hidden = false;
    canvas.hidden = true;
    return;
  }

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

  const [clustersResp, pointsResp] = await Promise.all([
    fetch('/clusters.json').then(r => r.json()),
    fetch('/points.bin').then(r => r.arrayBuffer()),
  ]);

  const N = pointsResp.byteLength / 16;
  const dv = new DataView(pointsResp);
  const positions = new Float32Array(N * 3);
  const cluster_ids = new Uint32Array(N);
  for (let i = 0; i < N; i++) {
    const off = i * 16;
    positions[i*3]   = dv.getFloat32(off,     true);
    positions[i*3+1] = dv.getFloat32(off + 4, true);
    positions[i*3+2] = dv.getFloat32(off + 8, true);
    cluster_ids[i]   = dv.getUint32(off + 12, true);
  }

  const clusterToDomain = {};
  for (const [cid, info] of Object.entries(clustersResp.clusters)) {
    clusterToDomain[cid] = info.primary_domain || '(other)';
  }
  const colors = new Uint8Array(N * 3);
  for (let i = 0; i < N; i++) {
    const cid = cluster_ids[i];
    let rgb;
    if (cid === NOISE_SENTINEL) {
      rgb = NOISE_COLOR;
    } else {
      const dom = clusterToDomain[String(cid)] || '(other)';
      rgb = DOMAIN_COLOR[dom] || DOMAIN_COLOR['(other)'];
    }
    colors[i*3] = rgb[0]; colors[i*3+1] = rgb[1]; colors[i*3+2] = rgb[2];
  }

  const centroidData = Object.values(clustersResp.clusters)
    .filter(c => Array.isArray(c.centroid_3d))
    .map(c => ({
      position: c.centroid_3d,
      size: Math.max(8, Math.min(80, Math.sqrt(c.size) / 4)),
      color: DOMAIN_COLOR[c.primary_domain] || DOMAIN_COLOR['(other)'],
      cluster: c,
    }));

  const { Deck, OrbitView, PointCloudLayer, ScatterplotLayer } = deck;

  let showBubbles = true;

  function makeLayers() {
    const layers = [
      new PointCloudLayer({
        id: 'papers',
        data: { length: N, attributes: {
          getPosition: { value: positions, size: 3 },
          getColor:    { value: colors,    size: 3 },
        }},
        pointSize: 1.5,
        pickable: true,
        onClick: info => loadPaper(info.index),
      }),
    ];
    if (showBubbles && centroidData.length) {
      layers.push(new ScatterplotLayer({
        id: 'centroids',
        data: centroidData,
        getPosition: d => d.position,
        getRadius: d => d.size,
        getFillColor: d => [...d.color, 110],
        getLineColor: [255, 255, 255, 200],
        radiusUnits: 'pixels',
        lineWidthMinPixels: 1,
        pickable: true,
        onHover: info => renderClusterPanel(info.object ? info.object.cluster : null),
      }));
    }
    return layers;
  }

  const deckInstance = new Deck({
    canvas,
    views: new OrbitView({ orbitAxis: 'Y', fov: 50 }),
    initialViewState: { target: [0, 0, 0], rotationX: 20, rotationOrbit: 0, zoom: 4 },
    controller: true,
    layers: makeLayers(),
  });

  document.getElementById('show-bubbles').addEventListener('change', e => {
    showBubbles = e.target.checked;
    deckInstance.setProps({ layers: makeLayers() });
  });

  async function loadPaper(idx) {
    const resp = await fetch(`/paper_at_index/${idx}`);
    if (!resp.ok) {
      renderPaperPanel(null, `failed: HTTP ${resp.status}`);
      return;
    }
    renderPaperPanel(await resp.json());
  }

  function renderClusterPanel(cluster) {
    const panel = document.getElementById('cluster-panel');
    if (!cluster) {
      panel.innerHTML = '<h3>Cluster (hover a bubble)</h3><div class="body">Hover a cluster bubble in the cloud.</div>';
      return;
    }
    const terms = (cluster.terms || []).map(t => `<span class="term">${t}</span>`).join(' ');
    const parent = cluster.is_subcluster ? `sub of C${cluster.parent_top_level_id}` : 'top-level';
    panel.innerHTML = `
      <h3>Cluster C${cluster.cluster_id}</h3>
      <div class="title">${cluster.primary_domain}</div>
      <div class="meta">${cluster.size.toLocaleString()} papers (${cluster.pct_of_corpus}%) — ${parent}</div>
      <div class="body">${terms}</div>`;
  }

  function renderPaperPanel(data, err) {
    const panel = document.getElementById('paper-panel');
    if (err) { panel.innerHTML = `<h3>Paper</h3><div class="body" style="color:#b00">${err}</div>`; return; }
    if (!data) { panel.innerHTML = '<h3>Paper</h3><div class="body">Click a point.</div>'; return; }
    const doiLink = data.doi ? `<a href="https://doi.org/${data.doi}" target="_blank">${data.doi}</a>` : '';
    panel.innerHTML = `
      <h3>Paper ${data.id}</h3>
      <div class="title">${data.title || '(no title)'}</div>
      <div class="meta">${data.journal || ''} ${data.year || ''} ${doiLink}<br>domain: ${data.primary_domain || ''}</div>
      <div class="body">${data.abstract || '(no abstract)'}</div>`;
  }

  const input = document.getElementById('search-input');
  const results = document.getElementById('search-results');
  let searchTimer = null;
  input.addEventListener('input', () => {
    clearTimeout(searchTimer);
    const q = input.value.trim();
    if (!q) { results.innerHTML = ''; return; }
    searchTimer = setTimeout(async () => {
      const resp = await fetch(`/search?q=${encodeURIComponent(q)}`);
      const hits = await resp.json();
      results.innerHTML = hits.map(h =>
        `<div class="hit" data-id="${h.id}">${h.title || h.id}</div>`).join('');
      results.querySelectorAll('.hit').forEach(el => {
        el.addEventListener('click', async () => {
          const r = await fetch(`/paper/${el.dataset.id}`);
          if (r.ok) renderPaperPanel(await r.json());
        });
      });
    }, 250);
  });
})();
