import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def fake_viz3d_dir(tmp_path):
    """Create a tiny viz3d directory with valid manifest + points.bin + clusters JSON."""
    d = tmp_path / "viz3d"
    d.mkdir()
    n = 4
    rows = [
        (0.0, 0.0, 0.0, 0),
        (1.0, 1.0, 1.0, 1),
        (2.0, 2.0, 2.0, 2),
        (3.0, 3.0, 3.0, 0xFFFFFFFF),
    ]
    with open(d / "points.bin", "wb") as f:
        for x, y, z, c in rows:
            f.write(struct.pack("<fffI", x, y, z, c))
    (d / "manifest.json").write_text(json.dumps({
        "n_points": n,
        "n_clusters": 3,
        "cluster_id_order": [0, 1, 2],
        "row_bytes": 16,
        "noise_sentinel": 0xFFFFFFFF,
    }))
    np.save(d / "cluster_centroids_3d.npy",
            np.array([[0,0,0],[1,1,1],[2,2,2]], dtype=np.float32))
    return d


@pytest.fixture
def fake_clusters_json(tmp_path):
    p = tmp_path / "cluster_index.json"
    p.write_text(json.dumps({
        "meta": {"n_papers": 4, "n_clusters": 3, "cluster_id_order": [0, 1, 2]},
        "clusters": {
            "0": {"cluster_id": 0, "size": 2, "primary_domain": "spine", "terms": ["tlif"]},
            "1": {"cluster_id": 1, "size": 1, "primary_domain": "cerebrovascular", "terms": ["mca"]},
            "2": {"cluster_id": 2, "size": 1, "primary_domain": "tumor_skull_base", "terms": ["gbm"]},
        },
    }))
    return p


@pytest.fixture
def fake_db(monkeypatch):
    """Replace db.connect with a fake yielding canned rows."""
    executed_queries = []
    PAPERS = {
        "W001": {"id": "W001", "title": "Lumbar fusion outcomes", "abstract": "Cohort of 200 patients ...",
                 "doi": "10.1/x", "year": 2021, "journal": "Spine", "primary_domain": "spine"},
        "W002": {"id": "W002", "title": "MCA thrombectomy registry", "abstract": "Multicenter ...",
                 "doi": "10.2/y", "year": 2022, "journal": "Stroke", "primary_domain": "cerebrovascular"},
        "W_NULL": {"id": "W_NULL", "title": "no embedding", "abstract": "",
                   "doi": "", "year": 2020, "journal": "X", "primary_domain": "spine"},
    }

    class FakeCursor:
        def __init__(self, papers, executed): self.papers = papers; self.executed = executed; self._rows = []
        def execute(self, sql, params=None):
            self.executed.append((sql, params))
            sql_lower = sql.lower()
            if "select 1" in sql_lower:
                self._rows = [(1,)]
            elif "embedding_biobert is null as null_emb" in sql_lower:
                pid = params[0]
                if pid not in self.papers:
                    self._rows = []
                else:
                    self._rows = [(pid, pid == "W_NULL")]
            elif "<=>" in sql_lower and "order by" in sql_lower:
                # pgvector neighbor query: ORDER BY embedding_biobert <=> (...) LIMIT k
                self._rows = [
                    ("W002", "MCA thrombectomy registry", 0.12, "cerebrovascular"),
                    ("W003", "Spinal cord ischemia", 0.18, "spine"),
                ]
            elif "where id = " in sql_lower or "id = %s" in sql_lower:
                pid = params[0]
                p = self.papers.get(pid)
                self._rows = [(p["id"], p["title"], p["abstract"], p["doi"],
                               p["year"], p["journal"], p["primary_domain"])] if p else []
            elif "ilike" in sql_lower:
                q = params[0].strip("%").lower()
                self._rows = [(p["id"], p["title"], 0)
                              for p in self.papers.values()
                              if q in p["title"].lower()]
            else:
                self._rows = []
        def fetchone(self): return self._rows[0] if self._rows else None
        def fetchall(self): return list(self._rows)
        def close(self): pass

    class FakeConn:
        def __init__(self, papers, executed): self.papers = papers; self.executed = executed
        def cursor(self): return FakeCursor(self.papers, self.executed)
        def close(self): pass
        def __enter__(self): return self
        def __exit__(self, *a): self.close()

    def fake_connect(*args, **kwargs):
        return FakeConn(PAPERS, executed_queries)

    monkeypatch.setattr("db.connect", fake_connect)
    return {"papers": PAPERS, "executed_queries": executed_queries}


@pytest.fixture
def fake_ids_npy(tmp_path):
    import numpy as np
    ids = np.array(["W001", "W002", "W003", "W004"], dtype=object)
    p = tmp_path / "ids.npy"
    np.save(p, ids, allow_pickle=True)
    return p


@pytest.fixture
def fake_centroids_768d(tmp_path):
    """3 fake 768d centroids; by cosine cluster 0 and 1 are close, 2 is orthogonal."""
    import numpy as np
    arr = np.zeros((3, 768), dtype=np.float32)
    arr[0, 0] = 1.0
    arr[1, 0] = 0.9; arr[1, 1] = 0.1
    arr[2, 100] = 1.0
    p = tmp_path / "cluster_centroids_768d.npy"
    np.save(p, arr)
    return p
