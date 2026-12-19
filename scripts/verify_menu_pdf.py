"""Verify data/saffron_table_menu.pdf against data/menu_facts.json.

Checks:
  1. exactly 5 pages
  2. every page has extractable text, plain ASCII only (no ligatures / odd glyphs)
  3. each page's expected heading is on that page
  4. every menu item name appears on the page menu_facts.json says it does
  5. refusal test terms (sushi, pizza, alcohol, ...) appear NOWHERE in the PDF
Exit code 1 on any failure.

Usage: python scripts/verify_menu_pdf.py [--show-text]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

DATA = Path(__file__).resolve().parents[1] / "data"
EXPECTED_HEADINGS = {1: "About the restaurant", 2: "Starters and Soups", 3: "Main Courses",
                     4: "Allergen Information", 5: "Policies"}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-text", action="store_true", help="print the extracted text of every page")
    args = ap.parse_args()

    facts = json.loads((DATA / "menu_facts.json").read_text())
    reader = PdfReader(DATA / "saffron_table_menu.pdf")
    pages = [norm(p.extract_text() or "") for p in reader.pages]
    errors: list[str] = []

    if len(pages) != facts["total_pages"]:
        errors.append(f"expected {facts['total_pages']} pages, got {len(pages)}")

    for n, text in enumerate(pages, start=1):
        bad = sorted({c for c in text if not (32 <= ord(c) < 127)})
        print(f"page {n}: {len(text):5d} chars, {len(text.split()):4d} words"
              f"{'  NON-ASCII: ' + repr(bad) if bad else ''}")
        if len(text) < 300:
            errors.append(f"page {n}: too little extractable text")
        if bad:
            errors.append(f"page {n}: non-ASCII characters {bad}")
        if n in EXPECTED_HEADINGS and EXPECTED_HEADINGS[n] not in text:
            errors.append(f"page {n}: heading '{EXPECTED_HEADINGS[n]}' missing")
        if args.show_text:
            print("-" * 80, "\n", text, "\n", "-" * 80)

    for item in facts["menu_items"]:
        p = item["page"]
        if p > len(pages) or item["name"] not in pages[p - 1]:
            errors.append(f"'{item['name']}' not found on page {p}")
        if item["allergens"] and f"{item['name']} contains: {', '.join(item['allergens'])}." not in pages[3]:
            errors.append(f"allergen sentence for '{item['name']}' missing on page 4")

    full_text = " ".join(pages).lower()
    for term in facts["not_on_menu"]:
        if re.search(rf"\b{re.escape(term)}\b", full_text):
            errors.append(f"refusal test term '{term}' appears in the PDF")

    n_full = sum(1 for m in facts["menu_items"] if m["kind"] == "full")
    print(f"menu items: {n_full} full items + {len(facts['menu_items']) - n_full} breads/sides")
    if n_full < 25:
        errors.append(f"only {n_full} full menu items (need >= 25)")

    if errors:
        print("\nFAILED:\n  " + "\n  ".join(errors))
        return 1
    print("\nOK: 5 pages, clean ASCII text, all items on their pages, no refusal-test terms.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
