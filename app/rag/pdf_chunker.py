"""PDF -> chunks with page-number metadata.

Strategy (section/paragraph chunking):
  1. PyMuPDF returns the page as text *blocks*: one block per paragraph in our
     generated PDF (each menu item, each policy paragraph, ...).
  2. Blocks whose font size is >= HEADING_MIN_SIZE are headings. They are not
     chunks themselves; they set the current section.
  3. Within a section, paragraphs are packed into chunks: a paragraph that is
     already long enough (>= min_chars) becomes its own chunk (one menu item =
     one chunk, which makes retrieval and citations precise); runs of short
     lines (e.g. opening hours) are merged until min_chars, never above max_chars.
  4. The page footer ("Saffron Table - Page 2 of 5") is dropped.
  5. Every chunk keeps its page number, and its text is prefixed with the
     section name ("[Desserts] ...") so queries like "what desserts do you have"
     match.
Chunks never cross a page or a section boundary, so each one has exactly one page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from app.rag.types import Chunk

HEADING_MIN_SIZE = 11.0
FOOTER_RE = re.compile(r"^.{1,80} - Page \d+ of \d+$")


@dataclass(frozen=True)
class Block:
    page: int          # 1-based
    text: str          # whitespace-normalised
    font_size: float   # largest span size in the block

    @property
    def is_heading(self) -> bool:
        return self.font_size >= HEADING_MIN_SIZE


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_blocks(pdf_path: str | Path) -> list[Block]:
    """Read text blocks from the PDF in reading order, with page number and font size."""
    import pymupdf  # imported lazily so unit tests of chunk_blocks() don't need it

    blocks: list[Block] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for page_index, page in enumerate(doc):
            for b in page.get_text("dict", sort=True)["blocks"]:
                spans = [s for line in b.get("lines", []) for s in line["spans"]]
                if not spans:
                    continue  # image block / empty
                # Join lines with spaces: wrapped words ("Doodh Patti / Chai") are re-joined.
                text = _clean(" ".join("".join(s["text"] for s in line["spans"]) for line in b["lines"]))
                if text and not FOOTER_RE.match(text):
                    blocks.append(Block(page_index + 1, text, max(s["size"] for s in spans)))
    return blocks


def chunk_blocks(blocks: Iterable[Block], min_chars: int = 200, max_chars: int = 900) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = "General"
    buf: list[str] = []
    buf_page: int | None = None

    def flush() -> None:
        nonlocal buf
        if buf:
            n = len(chunks)
            text = f"[{section}] " + " ".join(buf)
            chunks.append(Chunk(chunk_id=f"p{buf_page}-c{n:03d}", text=text, page=buf_page, section=section))
            buf = []

    for blk in blocks:
        if buf and blk.page != buf_page:
            flush()                      # never cross pages
        if blk.is_heading:
            flush()                      # never cross sections
            section = blk.text
            continue
        if buf and sum(map(len, buf)) + len(blk.text) > max_chars:
            flush()
        buf.append(blk.text)
        buf_page = blk.page
        if sum(map(len, buf)) >= min_chars:
            flush()
    flush()
    return chunks


def chunk_pdf(pdf_path: str | Path, min_chars: int = 200, max_chars: int = 900) -> list[Chunk]:
    return chunk_blocks(extract_blocks(pdf_path), min_chars=min_chars, max_chars=max_chars)
