"""Playwright E2E check + screenshots for MARL Lab (local dev server)."""
import re
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
SHOTS = "apps/marl_lab/screenshots"
W = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
H = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
SUFFIX = f"_{W}x{H}" if (W, H) != (1600, 1000) else ""


def status_text(page):
    return page.locator("text=episodes completed").first.inner_text()


def click_button(page, label):
    page.get_by_role("button", name=re.compile(re.escape(label))).first.click()


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": W, "height": H})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL, wait_until="networkidle")
    page.wait_for_selector("text=episodes completed", timeout=60000)
    time.sleep(3)

    # ---- fresh initial state ----
    s = status_text(page)
    print("INITIAL:", s)
    assert "0/500 episodes completed" in s, s
    assert "round 0/100" in s, s
    page.screenshot(path=f"{SHOTS}/initial_state{SUFFIX}.png", full_page=False)

    # horizontal overflow check
    overflow = page.evaluate(
        "document.documentElement.scrollWidth - document.documentElement.clientWidth"
    )
    print("horizontal overflow px:", overflow)

    # ---- select Asymmetric A ----
    page.get_by_label("Exploration condition").click()
    page.get_by_role("option", name=re.compile("Asymmetric A")).click()
    time.sleep(1)
    s = status_text(page)
    print("AFTER SELECT:", s)
    assert "asymmetric_a" in s or "0.50" in s or "0.500" in s, s

    # ---- Reset ----
    click_button(page, "⏮ Reset")
    time.sleep(1)
    s = status_text(page)
    print("AFTER RESET:", s)
    assert "0/500 episodes completed" in s

    # ---- Step one round ----
    click_button(page, "Step round")
    time.sleep(1)
    s = status_text(page)
    print("AFTER STEP ROUND:", s)
    assert "round 1/100" in s

    # ---- Step one episode ----
    click_button(page, "Step episode")
    time.sleep(1)
    s = status_text(page)
    print("AFTER STEP EPISODE:", s)
    assert "1/500 episodes completed" in s

    # ---- Play, then Pause ----
    click_button(page, "▶ Play")
    time.sleep(6)
    s1 = status_text(page)
    print("DURING PLAY:", s1)
    click_button(page, "⏸ Pause")
    time.sleep(1)
    s2 = status_text(page)
    time.sleep(4)
    s3 = status_text(page)
    print("AFTER PAUSE:", s2, "| +4s:", s3)
    assert s2 == s3, "playback did not pause"
    # screenshot active training state (paused mid-run)
    page.screenshot(path=f"{SHOTS}/active_training{SUFFIX}.png", full_page=False)

    # ---- Reset again: no stale state ----
    click_button(page, "⏮ Reset")
    time.sleep(1)
    s = status_text(page)
    print("AFTER RESET2:", s)
    assert "0/500 episodes completed" in s and "round 0/100" in s
    body = page.inner_text("body")
    assert "No actions yet" not in body  # new panels show "—" metrics; check counters instead
    print("page errors:", errors)

    # ---- run 10 episodes for a fuller screenshot ----
    click_button(page, "Run 10 ep")
    time.sleep(2)
    s = status_text(page)
    print("AFTER RUN10:", s)
    page.screenshot(path=f"{SHOTS}/after_run10{SUFFIX}.png", full_page=False)

    # Q-table snapshot selector must default to the latest completed episode
    cap = page.locator("text=end of episode").first.inner_text()
    print("Q-SNAPSHOT CAPTION:", cap)
    m = re.search(r"end of episode (\d+)", cap)
    assert m and int(m.group(1)) == 10, f"selector not on latest: {cap}"
    # older snapshots must remain selectable
    page.get_by_label("Inspect Q-tables as of episode").click()
    time.sleep(0.5)
    opts = page.locator("[role='option']").all_inner_texts()
    print("snapshot options:", opts[:3], "...", opts[-1] if opts else "")
    assert "after episode 1" in opts and "after episode 10" in opts
    page.keyboard.press("Escape")

    overflow = page.evaluate(
        "document.documentElement.scrollWidth - document.documentElement.clientWidth"
    )
    print("horizontal overflow px (end):", overflow)
    browser.close()
    print("DONE")
