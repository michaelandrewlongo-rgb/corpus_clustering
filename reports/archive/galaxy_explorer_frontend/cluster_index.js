// cluster_index.js — loads /clusters.json once; exposes lookups.
export class ClusterIndex {
  constructor(json = {}) {
    const data = json || {};
    const clusters = {};
    for (const [cid, cluster] of Object.entries(data.clusters || {})) {
      clusters[cid] = ClusterIndex._freezeCopy(cluster);
    }
    Object.defineProperties(this, {
      meta: { value: ClusterIndex._freezeCopy(data.meta || {}), enumerable: true },
      clusters: { value: Object.freeze(clusters), enumerable: true },
      _ids: { value: Object.freeze(Object.keys(clusters).map(k => parseInt(k, 10))), enumerable: true },
    });
  }

  static async load(url = '/clusters.json') {
    const urlLabel = typeof url === 'string' ? url : (url && url.url) || String(url);
    const json = await fetch(url).then(r => {
      if (!r.ok) throw new Error(`${urlLabel} HTTP ${r.status}`);
      return r.json();
    });
    return new ClusterIndex(json);
  }

  static _copyCluster(cluster) {
    return cluster ? ClusterIndex._copyValue(cluster) : null;
  }

  static _copyValue(value) {
    if (Array.isArray(value)) return value.map(v => ClusterIndex._copyValue(v));
    if (value && typeof value === 'object') {
      const copy = {};
      for (const [key, child] of Object.entries(value)) copy[key] = ClusterIndex._copyValue(child);
      return copy;
    }
    return value;
  }

  static _freezeCopy(value) {
    if (Array.isArray(value)) return Object.freeze(value.map(v => ClusterIndex._freezeCopy(v)));
    if (value && typeof value === 'object') {
      const copy = {};
      for (const [key, child] of Object.entries(value)) copy[key] = ClusterIndex._freezeCopy(child);
      return Object.freeze(copy);
    }
    return value;
  }

  byId(cid)        { return ClusterIndex._copyCluster(this.clusters[String(cid)] || null); }
  name(cid)        { const c = this.clusters[String(cid)]; return c ? (c.name || `C${cid}`) : `C${cid}`; }
  domain(cid)      { const c = this.clusters[String(cid)]; return (c && c.primary_domain) ? c.primary_domain : '(other)'; }
  centroid3d(cid)  { const c = this.clusters[String(cid)]; return c && Array.isArray(c.centroid_3d) ? [...c.centroid_3d] : null; }
  topLevelIds()    { return this._ids.filter(id => !this.clusters[String(id)].is_subcluster); }
  all()            { return Object.values(this.clusters).map(c => ClusterIndex._copyCluster(c)); }
}
