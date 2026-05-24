import struct
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_umap3d


def test_pack_points_bin_layout(tmp_path):
    coords = np.array([[1.0, 2.0, 3.0], [4.5, 5.5, 6.5]], dtype=np.float32)
    labels = np.array([7, 12], dtype=np.int64)
    out = tmp_path / "points.bin"
    n_written = build_umap3d.pack_points_bin(coords, labels, out)

    assert n_written == 2
    raw = out.read_bytes()
    assert len(raw) == 2 * 16

    # Row 0: x,y,z,cluster_id little-endian
    x0, y0, z0, c0 = struct.unpack("<fffI", raw[0:16])
    x1, y1, z1, c1 = struct.unpack("<fffI", raw[16:32])
    assert (x0, y0, z0) == (1.0, 2.0, 3.0)
    assert c0 == 7
    assert (x1, y1, z1) == (4.5, 5.5, 6.5)
    assert c1 == 12


def test_pack_points_bin_rejects_noise_labels(tmp_path):
    # Noise (-1) must be remapped to a sentinel cluster id (UINT32_MAX = 0xFFFFFFFF)
    # so the frontend can color it grey.
    coords = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    labels = np.array([-1], dtype=np.int64)
    out = tmp_path / "points.bin"
    build_umap3d.pack_points_bin(coords, labels, out)

    raw = out.read_bytes()
    _, _, _, cid = struct.unpack("<fffI", raw)
    assert cid == 0xFFFFFFFF
