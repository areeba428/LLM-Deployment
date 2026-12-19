"""Chunking keeps page-number metadata and respects page/section boundaries."""

from app.rag.pdf_chunker import Block, chunk_blocks, chunk_pdf, extract_blocks

H, B = 14.0, 9.0  # heading / body font sizes


def test_chunks_keep_page_and_section():
    blocks = [
        Block(2, "Starters and Soups", H),
        Block(2, "Vegetable Samosa - PKR 650 " + "x" * 220, B),
        Block(2, "Aloo Chaat - PKR 750 " + "y" * 220, B),
        Block(3, "Main Courses", H),
        Block(3, "Chicken Karahi - PKR 2,450 " + "z" * 220, B),
    ]
    chunks = chunk_blocks(blocks)
    assert [(c.page, c.section) for c in chunks] == [
        (2, "Starters and Soups"), (2, "Starters and Soups"), (3, "Main Courses")]
    assert chunks[0].text.startswith("[Starters and Soups] Vegetable Samosa")
    assert chunks[2].metadata == {"page": 3, "section": "Main Courses", "source": "saffron_table_menu.pdf"}


def test_short_paragraphs_merge_but_never_cross_pages():
    blocks = [Block(1, "Opening hours", H), Block(1, "Monday: 12 PM.", B), Block(1, "Friday: 2 PM.", B),
              Block(2, "Tuesday line on another page.", B)]
    chunks = chunk_blocks(blocks, min_chars=200)
    assert len(chunks) == 2
    assert "Monday" in chunks[0].text and "Friday" in chunks[0].text and chunks[0].page == 1
    assert chunks[1].page == 2 and "Monday" not in chunks[1].text


def test_max_chars_respected():
    blocks = [Block(1, "Sec", H)] + [Block(1, "w" * 150, B) for _ in range(10)]
    chunks = chunk_blocks(blocks, min_chars=1000, max_chars=400)
    assert all(len(c.text) <= 400 + len("[Sec] ") + 10 for c in chunks)
    assert sum(c.text.count("w") for c in chunks) == 1500  # nothing lost


def test_real_pdf_pages_and_footer(menu_pdf):
    blocks = extract_blocks(menu_pdf)
    assert not any("Page 2 of 5" in b.text for b in blocks), "footer must be stripped"
    chunks = chunk_pdf(menu_pdf)
    assert {c.page for c in chunks} == {1, 2, 3, 4, 5}
    assert len({c.chunk_id for c in chunks}) == len(chunks)

    def page_of(snippet):
        return {c.page for c in chunks if snippet in c.text}

    assert page_of("Chicken Karahi - Half kg (serves 2) PKR 2,450") == {3}
    assert page_of("Gulab Jamun - PKR") == {4}
    assert page_of("Doodh Patti Chai") == {4}          # name wrapped across lines is re-joined
    assert page_of("minimum order for delivery is PKR 1,500") == {5}
    assert page_of("Friday: 2:00 PM to 11:30 PM") == {1}
