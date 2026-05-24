"""Bake deterministic human-readable cluster names into cluster_index.json.

Names are derived from the existing TF-IDF term list for each cluster so the
Galaxy Explorer can render labels without doing runtime naming work.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLUSTER_INDEX = ROOT / "reports" / "full" / "cluster_index.json"


def _title_case(term: str) -> str:
    return term.strip().title()


def _clean_terms(terms: list[str]) -> list[str]:
    return [term.strip() for term in terms if isinstance(term, str) and term.strip()]


def name_for_terms(terms: list[str]) -> str:
    """Return a deterministic display name for a cluster's TF-IDF terms."""
    clean = _clean_terms(terms)
    if not clean:
        return "Unnamed Region"

    top_three = clean[:3]
    phrases = [term for term in top_three if len(term.split()) > 1]
    if phrases:
        return _title_case(max(phrases, key=lambda term: (len(term.split()), len(term))))

    if len(clean) >= 2:
        return f"{_title_case(clean[0])} · {_title_case(clean[1])}"

    return _title_case(clean[0])


def build_names_in_place(path: Path) -> int:
    """Add/update cluster name fields in ``path`` and return changed count."""
    data = json.loads(path.read_text())
    clusters = data.get("clusters", {})

    changed = 0
    for cluster in clusters.values():
        terms = cluster.get("terms", [])
        if not isinstance(terms, list):
            terms = []
        name = name_for_terms(terms)
        if cluster.get("name") != name:
            cluster["name"] = name
            changed += 1

    if changed:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")

    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_CLUSTER_INDEX,
        help=f"cluster_index.json path (default: {DEFAULT_CLUSTER_INDEX})",
    )
    args = parser.parse_args()

    n_changed = build_names_in_place(args.path)
    print(f"[build_cluster_names] wrote {n_changed} new/changed names → {args.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
