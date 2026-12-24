import pytest

from rag.loaders import load_bytes, load_file


def test_text_file_is_one_page():
    pages = load_bytes("notes.txt", "Hello there.".encode())
    assert len(pages) == 1
    assert pages[0].source == "notes.txt" and pages[0].page is None


def test_unsupported_type_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        load_bytes("image.png", b"...")


def test_empty_file_is_rejected():
    with pytest.raises(ValueError, match="No text"):
        load_bytes("empty.txt", b"   \n  ")


def test_missing_file_is_reported():
    with pytest.raises(FileNotFoundError):
        load_file("does/not/exist.txt")


def test_pdf_pages_are_numbered(tmp_path):
    reportlab = pytest.importorskip("reportlab.pdfgen.canvas")
    path = tmp_path / "two_pages.pdf"
    pdf = reportlab.Canvas(str(path))
    pdf.drawString(72, 720, "Text on the first page.")
    pdf.showPage()
    pdf.drawString(72, 720, "Text on the second page.")
    pdf.save()

    pages = load_file(path)
    assert [p.page for p in pages] == [1, 2]
    assert "second page" in pages[1].text
