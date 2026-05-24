import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_cluster_names import name_for_terms, build_names_in_place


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
