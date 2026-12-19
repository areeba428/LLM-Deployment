"""Ingest the menu PDF into ChromaDB: parse -> chunk (with page metadata) -> embed -> store.

Usage:
  python -m app.ingest                 # uses MENU_PDF_PATH / CHROMA_HOST / CHROMA_PORT from env
  python -m app.ingest --dry-run       # only print the chunks, no ChromaDB needed
Re-running is safe: the collection is dropped and rebuilt, so it always matches the PDF.
"""

from __future__ import annotations

import argparse
import sys
import time

from app.config import get_settings
from app.rag.pdf_chunker import chunk_pdf


def main(argv: list[str] | None = None) -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pdf", default=str(s.pdf_path))
    ap.add_argument("--dry-run", action="store_true", help="print chunks and exit")
    ap.add_argument("--retries", type=int, default=30, help="wait for ChromaDB up to N x 2 s")
    args = ap.parse_args(argv)

    chunks = chunk_pdf(args.pdf)
    pages = sorted({c.page for c in chunks})
    print(f"{len(chunks)} chunks from {args.pdf} (pages {pages})")
    if args.dry_run:
        for c in chunks:
            print(f"--- {c.chunk_id} | page {c.page} | {c.section} | {len(c.text)} chars\n{c.text}")
        return 0

    from app.rag.embeddings import SentenceTransformerEmbedder
    from app.rag.vector_store import ChromaStore

    store = None
    for attempt in range(1, args.retries + 1):  # ChromaDB may still be starting (compose / k8s)
        try:
            store = ChromaStore(s.chroma_host, s.chroma_port, s.chroma_collection)
            break
        except Exception as e:
            print(f"ChromaDB at {s.chroma_host}:{s.chroma_port} not ready ({attempt}/{args.retries}): "
                  f"{e.__class__.__name__}")
            time.sleep(2)
    if store is None:
        print("ERROR: could not reach ChromaDB", file=sys.stderr)
        return 1

    embedder = SentenceTransformerEmbedder(s.embedding_model)
    vectors = embedder.embed([c.text for c in chunks])
    store.reset()
    store.upsert(chunks, vectors)
    print(f"Stored {store.count()} chunks in collection '{s.chroma_collection}' "
          f"at {s.chroma_host}:{s.chroma_port} (dim={vectors.shape[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
