"""
Takes real screenshots of the running app with headless Chrome.

1. Start the app:        python -m streamlit run app.py
2. In a second terminal: python tools/capture_screenshots.py

First time only:  pip install -r requirements-dev.txt  and  playwright install chromium
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(__file__).resolve().parent.parent / "screenshots"
OUT.mkdir(exist_ok=True)


def settle(page):
    """Wait until Streamlit has finished running and the charts are drawn."""
    page.wait_for_timeout(700)
    page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=30_000)
    page.wait_for_timeout(1200)


def shot(page, name, anchor=None):
    """Save the visible part of the page, scrolled so that `anchor` is near the top."""
    main = "document.querySelector('[data-testid=\"stMain\"]')"
    if anchor is None:
        page.evaluate(f"{main}.scrollTo(0, 0)")
    else:
        anchor.evaluate(f"e => {main}.scrollBy(0, e.getBoundingClientRect().top - 24)")
    page.mouse.move(2, 2)
    page.wait_for_timeout(500)
    page.screenshot(path=str(OUT / f"{name}.png"))
    print("saved", name)


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5)
    page.goto(URL)
    page.get_by_role("tab", name="Resume analyzer").wait_for()
    settle(page)
    shot(page, "01_home")

    page.get_by_role("button", name="Try the full sample").click()
    page.get_by_text("Match for Junior").wait_for()
    settle(page)
    shot(page, "02_match_score", page.get_by_text("Match for Junior"))
    shot(page, "03_ats_checklist", page.get_by_text("ATS improvement checklist"))
    shot(page, "04_genai_studio", page.get_by_role("heading", name="GenAI Studio"))

    page.get_by_role("tab", name="Job recommender").click()
    settle(page)
    shot(page, "05_job_recommender")
    shot(page, "06_role_cards", page.get_by_text("1. ", exact=False).locator("visible=true").first)

    page.get_by_role("tab", name="Skill-gap roadmap").click()
    settle(page)
    shot(page, "07_roadmap", page.get_by_text("4-week plan for"))
    shot(page, "08_roadmap_weeks", page.get_by_text("Week 1: Foundations"))

    page.get_by_role("tab", name="Market insights").click()
    settle(page)
    shot(page, "09_market_insights", page.get_by_text("What entry-level roles ask for"))
    shot(page, "10_dataset_table", page.get_by_role("heading", name="Explore the dataset"))

    page.get_by_role("tab", name="How it works").click()
    settle(page)
    shot(page, "11_how_it_works", page.get_by_text("How it works, and how to explain it"))
    browser.close()
