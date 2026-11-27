"""Take a screenshot of the running dashboard (used for docs/figures/dashboard.png).

    signalsense dashboard &            # in another terminal
    python scripts/screenshot_dashboard.py --url http://localhost:8000 --out docs/figures/dashboard.png
Requires Playwright and a Chrome/Chromium install.
"""

from __future__ import annotations

import argparse
import time

from playwright.sync_api import sync_playwright


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--out", default="docs/figures/dashboard.png")
    ap.add_argument("--wait", type=float, default=3.0)
    args = ap.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1500, "height": 860}, device_scale_factor=2)
        page.goto(args.url)
        time.sleep(args.wait)
        page.screenshot(path=args.out)
        browser.close()


if __name__ == "__main__":
    main()
