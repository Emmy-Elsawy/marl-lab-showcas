"""Capture GAME ARENA screenshots (decision + outcome phases) for all games."""
import re
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
SHOTS = "apps/marl_lab/screenshots/arena"
W, H = 1600, 1000

GAMES = [
    ("Prisoner's Dilemma", "prisoners_dilemma"),
    ("Hawk-Dove", "hawk_dove"),
    ("Stag Hunt", "stag_hunt"),
]


def click_button(page, label):
    page.get_by_role("button", name=re.compile(re.escape(label))).first.click()


def arena_frame(page, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        for fr in page.frames:
            try:
                if fr.locator("svg.scene").count():
                    return fr
            except Exception:
                pass
        time.sleep(0.3)
    return None


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": W, "height": H})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL, wait_until="networkidle")
    page.wait_for_selector("text=episodes completed", timeout=90000)
    time.sleep(3)

    for display, key in GAMES:
        page.get_by_label("Game").first.click()
        page.get_by_role("option", name=re.compile(re.escape(display))).first.click()
        time.sleep(3)
        page.screenshot(path=f"{SHOTS}/{key}_idle.png", full_page=False)

        click_button(page, "Step round")
        page.wait_for_selector("text=round 1/", timeout=60000)
        fr = arena_frame(page)
        assert fr, f"no arena frame for {key}"
        # animation restarts when the iframe document loads; give it a moment
        time.sleep(0.9)
        page.screenshot(path=f"{SHOTS}/{key}_decide.png", full_page=False)
        time.sleep(2.3)   # outcome window (~2.4-4.3s of 5.4s timeline)
        page.screenshot(path=f"{SHOTS}/{key}_outcome.png", full_page=False)
        time.sleep(2.0)   # learn window tail
        page.screenshot(path=f"{SHOTS}/{key}_learn.png", full_page=False)
        print("captured", key, "| outcome:",
              fr.locator("svg.scene").get_attribute("class"))

    # decision-explanation toggle
    page.locator('label:has-text("Show decision explanation")').first.click()
    time.sleep(1.5)
    page.screenshot(path=f"{SHOTS}/explanation.png", full_page=False)

    print("page errors:", errors)
    browser.close()
    print("DONE")
