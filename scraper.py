"""
SHL Catalog Scraper
Scrapes Individual Test Solutions from https://www.shl.com/solutions/products/product-catalog/
Saves results to data/catalog.json
"""

import json
import time
import re
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
CATALOG_URL = "https://www.shl.com/solutions/products/product-catalog/"

# ── Test-type code mapping (from SHL docs) ──────────────────────────────────
TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "M": "Motivation",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


def scrape_with_playwright() -> list[dict]:
    """Primary scraper: uses Playwright to render JS and extract catalog rows."""
    from playwright.sync_api import sync_playwright

    results = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        print("Loading SHL catalog page…")
        page.goto(CATALOG_URL, wait_until="networkidle", timeout=60_000)

        # Filter to Individual Test Solutions only (not pre-packaged job solutions)
        # The page has a filter/tab for this — try clicking it
        try:
            # Look for "Individual Test Solutions" tab/button
            its_selector = "text=Individual Test Solutions"
            if page.locator(its_selector).count() > 0:
                page.locator(its_selector).first.click()
                page.wait_for_load_state("networkidle", timeout=15_000)
                print("Clicked 'Individual Test Solutions' filter")
        except Exception as e:
            print(f"Warning: could not click ITS filter: {e}")

        # Scroll to load all lazy-loaded content
        prev_height = 0
        for _ in range(20):
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(1.0)
            height = page.evaluate("document.body.scrollHeight")
            if height == prev_height:
                break
            prev_height = height

        # Try to paginate through all pages
        page_num = 1
        while True:
            print(f"  Scraping page {page_num}…")
            rows = _extract_rows_from_page(page)
            results.extend(rows)
            print(f"  Found {len(rows)} items on page {page_num}")

            # Look for "Next" pagination button
            next_btn = page.locator("a[aria-label='Next'], button:has-text('Next'), .pagination__next")
            if next_btn.count() > 0 and next_btn.first.is_enabled():
                next_btn.first.click()
                page.wait_for_load_state("networkidle", timeout=15_000)
                page_num += 1
            else:
                break

        browser.close()

    return results


def _extract_rows_from_page(page) -> list[dict]:
    """Extract product rows from the current page state."""
    items = []

    # Strategy 1: table rows
    rows = page.locator("table tbody tr, .product-catalogue__row, [class*='catalogue'] tr").all()
    for row in rows:
        try:
            text = row.inner_text()
            if not text.strip():
                continue

            # Find the link (product URL)
            link = row.locator("a").first
            href = ""
            name = ""
            if link.count() > 0:
                href = link.get_attribute("href") or ""
                name = link.inner_text().strip()

            if not name:
                continue

            # Normalize URL
            if href and not href.startswith("http"):
                href = "https://www.shl.com" + href

            # Extract test-type codes (letters in square brackets or standalone cells)
            type_codes = re.findall(r"\b([ABCDEKMPRS])\b", text)

            # Remote/supervised info
            remote = "yes" if re.search(r"remote|untimed", text, re.I) else "unknown"
            supervised = "yes" if re.search(r"supervised|proctored", text, re.I) else "unknown"

            items.append(
                {
                    "name": name,
                    "url": href,
                    "test_types": list(set(type_codes)),
                    "remote_testing": remote,
                    "description": "",  # filled by detail scrape
                }
            )
        except Exception:
            continue

    # Strategy 2: card-style layout
    if not items:
        cards = page.locator("[class*='product-card'], [class*='catalogue__item'], [class*='solution-card']").all()
        for card in cards:
            try:
                link = card.locator("a").first
                href = link.get_attribute("href") or "" if link.count() > 0 else ""
                name = card.locator("h3, h4, [class*='title']").first.inner_text().strip() if card.locator("h3, h4, [class*='title']").count() > 0 else ""
                if not name:
                    continue
                if href and not href.startswith("http"):
                    href = "https://www.shl.com" + href
                items.append({"name": name, "url": href, "test_types": [], "remote_testing": "unknown", "description": ""})
            except Exception:
                continue

    return items


def scrape_product_details(items: list[dict]) -> list[dict]:
    """Visit each product page and enrich with description and metadata."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        for i, item in enumerate(items):
            if not item.get("url") or not item["url"].startswith("http"):
                continue
            try:
                print(f"  Detail {i+1}/{len(items)}: {item['name']}")
                page.goto(item["url"], wait_until="domcontentloaded", timeout=20_000)
                # Grab description from meta or first paragraph
                meta_desc = page.locator("meta[name='description']").get_attribute("content") or ""
                body_text = page.locator("main p, .product-detail p, article p").first
                body = body_text.inner_text().strip() if body_text.count() > 0 else ""
                item["description"] = meta_desc or body or ""

                # Extract test-type badge if present on detail page
                badge_text = page.inner_text("body")
                codes = re.findall(r"\b([ABCDEKMPRS])\b", badge_text[:2000])
                if codes and not item["test_types"]:
                    item["test_types"] = list(set(codes))
            except Exception as e:
                print(f"    Warning: {e}")

        browser.close()

    return items


def scrape_with_requests() -> list[dict]:
    """Fallback scraper using requests + BeautifulSoup (works if page is SSR)."""
    import requests
    from bs4 import BeautifulSoup

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; SHLBot/1.0)",
        "Accept": "text/html,application/xhtml+xml",
    }

    items = []
    url = CATALOG_URL

    while url:
        resp = requests.get(url, headers=headers, timeout=30)
        soup = BeautifulSoup(resp.text, "html.parser")

        # Try multiple selector strategies
        rows = (
            soup.select("table tbody tr")
            or soup.select("[class*='catalogue'] [class*='row']")
            or soup.select("[class*='product'] li")
        )

        for row in rows:
            a_tag = row.find("a")
            if not a_tag:
                continue
            name = a_tag.get_text(strip=True)
            href = a_tag.get("href", "")
            if not href.startswith("http"):
                href = "https://www.shl.com" + href
            text = row.get_text()
            type_codes = re.findall(r"\b([ABCDEKMPRS])\b", text)
            items.append(
                {
                    "name": name,
                    "url": href,
                    "test_types": list(set(type_codes)),
                    "remote_testing": "yes" if "remote" in text.lower() else "unknown",
                    "description": "",
                }
            )

        # Pagination
        next_link = soup.select_one("a[aria-label='Next'], .pagination__next a")
        url = ("https://www.shl.com" + next_link["href"]) if next_link else None

    return items


def run_scraper(detail_pages: bool = False) -> list[dict]:
    """Main entry point. Tries playwright first, falls back to requests."""
    DATA_DIR.mkdir(exist_ok=True)

    try:
        print("Attempting Playwright scrape…")
        items = scrape_with_playwright()
    except Exception as e:
        print(f"Playwright failed ({e}), falling back to requests…")
        items = scrape_with_requests()

    # Filter: keep only plausible Individual Test Solution items
    # (exclude Job Solutions which have different URL patterns)
    items = [
        i for i in items
        if i["name"] and not re.search(r"job solution|pre-packaged", i["name"], re.I)
    ]

    # Deduplicate by URL
    seen = set()
    unique = []
    for i in items:
        key = i["url"] or i["name"]
        if key not in seen:
            seen.add(key)
            unique.append(i)
    items = unique

    if detail_pages and items:
        print(f"Enriching {len(items)} items with detail pages…")
        items = scrape_product_details(items)

    out_path = DATA_DIR / "catalog.json"
    with open(out_path, "w") as f:
        json.dump(items, f, indent=2)

    print(f"\n✓ Saved {len(items)} items to {out_path}")
    return items


if __name__ == "__main__":
    detail = "--details" in sys.argv
    items = run_scraper(detail_pages=detail)
    print(f"\nSample items:")
    for it in items[:5]:
        print(f"  {it['name']} | types={it['test_types']} | {it['url'][:60]}")
