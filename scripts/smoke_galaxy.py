#!/usr/bin/env python3
"""Smoke-test every Galaxy Explorer backend endpoint.

Usage:
    python scripts/smoke_galaxy.py [--port 8765]

Exits 0 when all checks pass, 1 when any fail.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = ROOT / "scripts" / "serve_viz.py"


def _check(url: str, label: str, *, timeout: float = 8) -> tuple[bool, str]:
    """Fetch *url*; return (ok, detail_string)."""
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return (True, f"HTTP {resp.status} ({len(body)} B)")
    except urllib.error.HTTPError as exc:
        return (False, f"HTTP {exc.code}")
    except Exception as exc:
        return (False, str(exc))


def _check_healthz(base: str) -> bool:
    ok, detail = _check(f"{base}/healthz", "healthz")
    print(f"  {'PASS' if ok else 'FAIL'} healthz — {detail}")
    return ok


def _check_index(base: str) -> bool:
    ok, detail = _check(f"{base}/", "index.html")
    print(f"  {'PASS' if ok else 'FAIL'} index.html — {detail}")
    return ok


def _check_clusters(base: str) -> bool:
    ok, detail = _check(f"{base}/clusters.json", "clusters.json")
    print(f"  {'PASS' if ok else 'FAIL'} clusters.json — {detail}")
    return ok


def _check_points(base: str) -> bool:
    ok, detail = _check(f"{base}/points.bin", "points.bin")
    print(f"  {'PASS' if ok else 'FAIL'} points.bin — {detail}")
    return ok


def _check_paper(base: str) -> bool:
    ok, detail = _check(f"{base}/paper/W001", "paper known")
    print(f"  {'PASS' if ok else 'FAIL'} /paper/W001 — {detail}")
    return ok


def _check_search(base: str) -> bool:
    ok, detail = _check(f"{base}/search?q=thrombectomy", "search")
    print(f"  {'PASS' if ok else 'FAIL'} /search — {detail}")
    return ok


def _check_neighbors_paper(base: str) -> bool:
    ok, detail = _check(f"{base}/neighbors/paper/W001?k=2", "neighbors/paper")
    print(f"  {'PASS' if ok else 'FAIL'} /neighbors/paper — {detail}")
    return ok


def _check_neighbors_cluster(base: str) -> bool:
    ok, detail = _check(f"{base}/neighbors/cluster/0?k=2", "neighbors/cluster")
    print(f"  {'PASS' if ok else 'FAIL'} /neighbors/cluster — {detail}")
    return ok


def _check_locate(base: str) -> bool:
    ok, detail = _check(f"{base}/locate?q=aneurysm&k=2", "locate")
    print(f"  {'PASS' if ok else 'FAIL'} /locate — {detail}")
    return ok


def _check_sector_at(base: str) -> bool:
    ok, detail = _check(f"{base}/sector_at?x=0&y=0&z=0", "sector_at")
    print(f"  {'PASS' if ok else 'FAIL'} /sector_at — {detail}")
    return ok


def _check_404(base: str) -> bool:
    ok, detail = _check(f"{base}/paper/W99999", "paper 404")
    # 404 is correct behavior
    passed = not ok and "HTTP 404" in detail
    print(f"  {'PASS' if passed else 'FAIL'} /paper/unknown → 404 — {detail}")
    return passed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765, help="server port (default: 8765)")
    ap.add_argument("--host", type=str, default="127.0.0.1", help="server host")
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}"

    # Start server
    print(f"[smoke] starting serve_viz on {args.host}:{args.port} …")
    proc = subprocess.Popen(
        [sys.executable, str(SERVER_SCRIPT), "--port", str(args.port), "--host", args.host,
         "--allow-degraded-startup"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        # Wait for server to be ready
        deadline = time.time() + 15
        ready = False
        print("[smoke] waiting for server …", end="", flush=True)
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"{base}/healthz", timeout=2)
                ready = True
                break
            except Exception:
                time.sleep(0.5)
                print(".", end="", flush=True)
        print()

        if not ready:
            print("[smoke] FAIL — server did not respond within 15 s")
            return 1

        # Run checks
        results = [
            _check_healthz(base),
            _check_index(base),
            _check_clusters(base),
            _check_points(base),
            _check_paper(base),
            _check_search(base),
            _check_neighbors_paper(base),
            _check_neighbors_cluster(base),
            _check_locate(base),
            _check_sector_at(base),
            _check_404(base),
        ]

        passed = sum(results)
        total = len(results)
        print(f"\n[smoke] {passed}/{total} checks passed")

        return 0 if passed == total else 1

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
