from dataclasses import dataclass, field
from pathlib import Path
import hashlib


@dataclass
class PageContent:
    page_num: int
    text: str
    char_start: int   # offset in the full concatenated document string
    char_end: int


@dataclass
class ParsedDocument:
    doc_id: str
    filename: str
    pages: list[PageContent]


def parse(filepath: str | Path) -> ParsedDocument:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    doc_id = _make_doc_id(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        pages = _parse_pdf(path)
    elif suffix in (".docx", ".doc"):
        pages = _parse_docx(path)
    elif suffix == ".txt":
        pages = _parse_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return ParsedDocument(doc_id=doc_id, filename=path.name, pages=pages)


def _make_doc_id(path: Path) -> str:
    # Stable ID based on filename. Same file name → same doc_id.
    return hashlib.md5(path.name.encode()).hexdigest()[:12]


def _parse_pdf(path: Path) -> list[PageContent]:
    import fitz  # PyMuPDF

    pages = []
    char_offset = 0
    with fitz.open(str(path)) as doc:
        for i, page in enumerate(doc):
            text = page.get_text()
            pages.append(PageContent(
                page_num=i + 1,
                text=text,
                char_start=char_offset,
                char_end=char_offset + len(text),
            ))
            char_offset += len(text)
    return pages


def _parse_docx(path: Path) -> list[PageContent]:
    from docx import Document

    doc = Document(str(path))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    # DOCX has no native page info; whole document is page 1
    return [PageContent(page_num=1, text=text, char_start=0, char_end=len(text))]


def _parse_txt(path: Path) -> list[PageContent]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [PageContent(page_num=1, text=text, char_start=0, char_end=len(text))]
