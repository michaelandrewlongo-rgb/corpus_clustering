"""
Build 3D UMAP coordinates and pack them into points.bin for the viz frontend.

Reuses extracted embeddings + cluster labels from the 2D run.
Idempotent: overwrites outputs.
"""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EMB = ROOT / "data" / "full" / "embeddings.npy"
LABELS = ROOT / "reports" / "full" / "combined_labels.npy"
OUT_DIR = ROOT / "reports" / "full" / "viz3d"

UINT32_MAX = 0xFFFFFFFF


def pack_points_bin(coords: np.ndarray, labels: np.ndarray, out_path: Path) -> int:
    """Pack (x,y,z,cluster_id) per row; noise label (-1) becomes UINT32_MAX."""
    assert coords.shape[0] == labels.shape[0]
    assert coords.shape[1] == 3
    assert coords.dtype == np.float32

    n = coords.shape[0]
    cluster_ids = np.where(labels < 0, UINT32_MAX, labels).astype(np.uint32)

    buf = np.empty((n, 4), dtype=np.uint32)
    buf[:, 0] = coords[:, 0].view(np.uint32)
    buf[:, 1] = coords[:, 1].view(np.uint32)
    buf[:, 2] = coords[:, 2].view(np.uint32)
    buf[:, 3] = cluster_ids

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(buf.tobytes(order="C"))
    return n


def compute_umap_3d(embeddings: np.ndarray, seed: int = 42) -> np.ndarray:
    import cuml
    reducer = cuml.UMAP(
        n_components=3, n_neighbors=15, min_dist=0.0, metric="cosine", random_state=seed,
    )
    umap3 = reducer.fit_transform(embeddings)
    if hasattr(umap3, "to_numpy"):
        umap3 = umap3.to_numpy()
    return np.asarray(umap3, dtype=np.float32)


def compute_centroids_3d(coords: np.ndarray, labels: np.ndarray) -> tuple[list[int], np.ndarray]:
    cluster_ids = sorted(int(c) for c in np.unique(labels) if c >= 0)
    cent = np.zeros((len(cluster_ids), 3), dtype=np.float32)
    for i, cid in enumerate(cluster_ids):
        mask = labels == cid
        cent[i] = coords[mask].mean(axis=0)
    return cluster_ids, cent


def main() -> None:
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] loading embeddings + labels")
    emb = np.load(EMB)
    labels = np.load(LABELS)
    assert emb.shape[0] == labels.shape[0], (
        f"embed/labels shape mismatch: {emb.shape[0]} vs {labels.shape[0]}"
    )

    print(f"[{time.strftime('%H:%M:%S')}] running cuML UMAP n_components=3 (this takes ~3 min)")
    t = time.time()
    umap3 = compute_umap_3d(emb)
    assert umap3.shape == (emb.shape[0], 3)
    assert not np.isnan(umap3).any()
    print(f"[{time.strftime('%H:%M:%S')}]   UMAP done in {time.time()-t:.1f}s")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "umap3_seed42.npy", umap3)

    print(f"[{time.strftime('%H:%M:%S')}] computing centroids")
    cluster_ids, cent3d = compute_centroids_3d(umap3, labels)
    np.save(OUT_DIR / "cluster_centroids_3d.npy", cent3d)

    print(f"[{time.strftime('%H:%M:%S')}] packing points.bin")
    n_written = pack_points_bin(umap3, labels, OUT_DIR / "points.bin")
    assert (OUT_DIR / "points.bin").stat().st_size == n_written * 16

    manifest = {
        "n_points": int(n_written),
        "n_clusters": len(cluster_ids),
        "cluster_id_order": cluster_ids,
        "dtype": "float32_xyz_uint32_cluster_id_little_endian",
        "row_bytes": 16,
        "noise_sentinel": UINT32_MAX,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "src_embeddings_mtime": int(EMB.stat().st_mtime),
        "src_labels_mtime": int(LABELS.stat().st_mtime),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    ci_path = ROOT / "reports" / "full" / "cluster_index.json"
    if ci_path.exists():
        ci = json.loads(ci_path.read_text())
        for i, cid in enumerate(cluster_ids):
            entry = ci["clusters"].get(str(cid))
            if entry is not None:
                entry["centroid_3d"] = [
                    float(cent3d[i][0]), float(cent3d[i][1]), float(cent3d[i][2]),
                ]
        ci["meta"]["centroid_3d_array_path"] = "viz3d/cluster_centroids_3d.npy"
        ci_path.write_text(json.dumps(ci, indent=2))
        print(f"[{time.strftime('%H:%M:%S')}] injected centroid_3d into {ci_path.name}")

    print(f"[{time.strftime('%H:%M:%S')}] DONE total {time.time()-t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
