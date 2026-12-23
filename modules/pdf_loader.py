from pathlib import Path
from pypdf import PdfReader

def extract_pdf_pages(pdf_path):
    """Return one dictionary per PDF page, keeping the original page number."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())
        if text:
            pages.append({
                "text": text,
                "page": page_number,
                "source": Path(pdf_path).name
            })
    return pages
