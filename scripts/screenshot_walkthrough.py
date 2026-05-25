#!/usr/bin/env python3
"""Capture Galaxy Explorer screenshots for key demo states via Playwright.

Usage:
    python scripts/screenshot_walkthrough.py [--port 8765]

Output: reports/screenshots/*.png
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SCREENSHOT_DIR = ROOT / "reports" / "screenshots"
SERVER_SCRIPT = ROOT / "scripts" / "serve_viz.py"


def _wait_for_server(url: str, timeout: float = 20) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=3)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def capture_screenshots(port: int, host: str) -> list[Path]:
    base = f"http://{host}:{port}"

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

    screenshots: list[Path] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})

        try:
            # Shot 1: Initial galaxy view
            print("[ss] 1/8 loading initial view …")
            page.goto(f"{base}/?screenshot", wait_until="networkidle", timeout=15000)
            # Allow deck.gl + Three.js to render
            page.wait_for_timeout(4000)
            path = SCREENSHOT_DIR / "01-initial-galaxy.png"
            page.screenshot(path=path, full_page=False)
            screenshots.append(path)
            print(f"       → {path}")

            # Shot 2: Warp bar search
            print("[ss] 2/8 warp bar search …")
            page.click("#warp-input")
            page.fill("#warp-input", "thrombectomy")
            page.wait_for_timeout(1200)
            path = SCREENSHOT_DIR / "02-warp-search.png"
            page.screenshot(path=path, full_page=False)
            screenshots.append(path)
            print(f"       → {path}")

            # Shot 3: Clear search, zoom out for wide view
            print("[ss] 3/8 wide zoom …")
            page.fill("#warp-input", "")
            page.wait_for_timeout(800)
            # Scroll to zoom out
            for _ in range(8):
                page.mouse.wheel(0, -200)
                page.wait_for_timeout(100)
            page.wait_for_timeout(1500)
            path = SCREENSHOT_DIR / "03-wide-zoom.png"
            page.screenshot(path=path, full_page=False)
            screenshots.append(path)
            print(f"       → {path}")

            # Shot 4: Deep space (scroll far out)
            print("[ss] 4/8 deep space …")
            for _ in range(10):
                page.mouse.wheel(0, -300)
                page.wait_for_timeout(100)
            page.wait_for_timeout(1500)
            path = SCREENSHOT_DIR / "04-deep-space.png"
            page.screenshot(path=path, full_page=False)
            screenshots.append(path)
            print(f"       → {path}")

            # Shot 5: Reload and hover a point to trigger paper drawer
            print("[ss] 5/8 paper drawer open …")
            page.goto(f"{base}/?screenshot", wait_until="networkidle", timeout=15000)
            page.wait_for_timeout(4000)
            # Click a point in the center of the canvas
            canvas = page.locator("#canvas")
            box = canvas.bounding_box()
            if box:
                page.mouse.click(box["x"] + box["width"] // 2 + 50, box["y"] + box["height"] // 2 - 20)
                page.wait_for_timeout(2000)
            path = SCREENSHOT_DIR / "05-paper-drawer.png"
            page.screenshot(path=path, full_page=False)
            screenshots.append(path)
            print(f"       → {path}")

            # Shot 6: Close drawer, show nearby panel + bottom HUD
            print("[ss] 6/8 nearby panel + HUD …")
            close_btn = page.locator("#drawer-close")
            if close_btn.is_visible():
                close_btn.click()
                page.wait_for_timeout(800)
            # Hover a cluster centroid to show tooltip
            page.mouse.move(600, 450)
            page.wait_for_timeout(1200)
            path = SCREENSHOT_DIR / "06-nearby-hud.png"
            page.screenshot(path=path, full_page=False)
            screenshots.append(path)
            print(f"       → {path}")

            # Shot 7: Search for a specific query and warp
            print("[ss] 7/8 warp result …")
            page.click("#warp-input")
            page.fill("#warp-input", "spine fusion")
            page.wait_for_timeout(1200)
            # Click first result
            first_result = page.locator(".hud-locate-row").first
            if first_result.is_visible():
                first_result.click()
                page.wait_for_timeout(2500)
            path = SCREENSHOT_DIR / "07-warp-result.png"
            page.screenshot(path=path, full_page=False)
            screenshots.append(path)
            print(f"       → {path}")

            # Shot 8: Final settled view with full HUD
            print("[ss] 8/8 settled view …")
            page.wait_for_timeout(2000)
            path = SCREENSHOT_DIR / "08-settled-hud.png"
            page.screenshot(path=path, full_page=False)
            screenshots.append(path)
            print(f"       → {path}")

        finally:
            browser.close()

    return screenshots


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765, help="server port (default: 8765)")
    ap.add_argument("--host", type=str, default="127.0.0.1", help="server host")
    args = ap.parse_args()

    # Start server
    print(f"[ss] starting serve_viz on {args.host}:{args.port} …")
    proc = subprocess.Popen(
        [sys.executable, str(SERVER_SCRIPT), "--port", str(args.port), "--host", args.host],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        base = f"http://{args.host}:{args.port}"
        if not _wait_for_server(f"{base}/healthz"):
            print("[ss] FAIL — server did not start")
            return 1

        paths = capture_screenshots(args.port, args.host)

        print(f"\n[ss] {len(paths)} screenshots saved to {SCREENSHOT_DIR}/")
        for p in paths:
            size_kb = p.stat().st_size / 1024
            print(f"     {p.name} ({size_kb:.0f} KB)")

        return 0

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
