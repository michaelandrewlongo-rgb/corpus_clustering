import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_cluster_names import (
    name_for_terms,
    name_for_cluster,
    build_names_in_place,
    domain_label,
)


def test_picks_noun_phrase_when_present():
    assert name_for_terms(["aneurysm coiling", "stent", "flow"]) == "Aneurysm Coiling"


def test_fallback_joins_top_two_terms():
    assert name_for_terms(["aneurysm", "stent", "flow"]) == "Aneurysm · Stent"


def test_capitalizes_all_words():
    assert name_for_terms(["deep brain stimulation", "tremor"]) == "Deep Brain Stimulation"


def test_single_term_falls_back_to_capitalized():
    assert name_for_terms(["glioblastoma"]) == "Glioblastoma"


def test_empty_terms_returns_unknown():
    assert name_for_terms([]) == "Unnamed Region"


def test_idempotent_rewrite(tmp_path):
    p = tmp_path / "ci.json"
    p.write_text(json.dumps({
        "meta": {"n_clusters": 1},
        "clusters": {"0": {"cluster_id": 0, "size": 10, "terms": ["aneurysm coiling", "stent"]}}
    }))
    build_names_in_place(p)
    once = p.read_text()
    build_names_in_place(p)
    assert p.read_text() == once
    data = json.loads(once)
    assert data["clusters"]["0"]["name"] == "Aneurysm Coiling"


def test_preserves_unrelated_fields(tmp_path):
    p = tmp_path / "ci.json"
    p.write_text(json.dumps({
        "meta": {"n_clusters": 1},
        "clusters": {"0": {"cluster_id": 0, "size": 10, "terms": ["a"],
                            "centroid_3d": [1, 2, 3], "primary_domain": "spine"}}
    }))
    build_names_in_place(p)
    data = json.loads(p.read_text())
    c = data["clusters"]["0"]
    assert c["centroid_3d"] == [1, 2, 3]
    assert c["primary_domain"] == "spine"
    assert c["size"] == 10


# ── name_for_cluster tests ──────────────────────────────────────────────


def test_name_for_cluster_top_level_uses_domain():
    """Top-level clusters get 'DomainName · TopTerm' format."""
    cluster = {
        "primary_domain": "cerebrovascular",
        "terms": ["thrombectomy", "stent"],
        "is_subcluster": False,
    }
    assert name_for_cluster(cluster) == "Cerebrovascular · Thrombectomy"


def test_name_for_cluster_subcluster_uses_parent():
    """Subclusters get 'ParentName — SubTerm' format."""
    cluster = {
        "is_subcluster": True,
        "parent_name": "Cerebrovascular · Thrombectomy",
        "terms": ["mca", "occlusion"],
    }
    assert name_for_cluster(cluster) == "Cerebrovascular · Thrombectomy — Mca"


def test_name_for_cluster_falls_back_when_no_domain():
    """Without domain info, falls back to name_for_terms behaviour."""
    cluster = {
        "terms": ["aneurysm", "coiling"],
    }
    assert name_for_cluster(cluster) == "Aneurysm · Coiling"


# ── Edge-case tests (None / null-value guards) ──────────────────────────


def test_name_for_cluster_none_input():
    """name_for_cluster(None) returns 'Unnamed Region' instead of crashing."""
    assert name_for_cluster(None) == "Unnamed Region"


def test_name_for_cluster_null_values():
    """Cluster with primary_domain=None and parent_name=None falls back to terms."""
    cluster = {
        "primary_domain": None,
        "parent_name": None,
        "terms": ["a", "b"],
    }
    assert name_for_cluster(cluster) == "A · B"


def test_domain_label_none():
    """domain_label(None) returns '' instead of crashing."""
    assert domain_label(None) == ""


def test_domain_label_empty():
    """domain_label('') returns ''."""
    assert domain_label("") == ""
