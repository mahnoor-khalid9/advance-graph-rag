import os
from pypdf import PdfReader
import requests
from bs4 import BeautifulSoup
import tempfile
from pptx import Presentation
import nltk
nltk.download("punkt_tab")
from nltk.tokenize import sent_tokenize
try:
    from docx import Document
    _DOCX_AVAILABLE = True
except Exception:
    _DOCX_AVAILABLE = False

def chunk_text_semantic(
    text: str,
    max_tokens: int = 300,
    overlap_sentences: int = 2,
    tokenizer=None
):
    if not text:
        return []

    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_tokens = 0

    for sent in sentences:
        token_count = len(tokenizer(sent)) if tokenizer else len(sent.split())

        if current_tokens + token_count > max_tokens:
            chunks.append(" ".join(current_chunk))

            # overlap by last N sentences
            current_chunk = current_chunk[-overlap_sentences:]
            current_tokens = sum(len(s.split()) for s in current_chunk)

        current_chunk.append(sent)
        current_tokens += token_count

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks



def extract_pages_from_pdf(path: str):
    """Return a list of (page_number, text) tuples for the given PDF file.

    This preserves page boundaries so downstream indexing can attach page
    metadata to each chunk for precise provenance and verification.
    """
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append((i, text))
    return pages


def extract_text_from_pdf(path: str) -> str:
    # Backwards-compatible convenience that concatenates pages
    pages = extract_pages_from_pdf(path)
    parts = [t for (_, t) in pages if t]
    return "\n\n".join(parts)


def fetch_and_extract(url: str) -> str:
    """Fetch a URL. If it's a PDF, download and extract text. Otherwise try to
    find a PDF link on the page or extract visible HTML text.
    Returns extracted text or empty string on failure.
    This function performs a few retry attempts for network requests and
    cleans up temporary files used for PDF extraction.
    """
    headers = {"User-Agent": "rag-reader/1.0"}

    # simple retry loop for robustness
    r = None
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=20, headers=headers, allow_redirects=True)
            break
        except Exception:
            r = None
    if r is None or r.status_code != 200:
        return ""

    content_type = r.headers.get("content-type", "").lower()

    def _save_and_extract_pdf(content_bytes: bytes) -> str:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tf:
                tf.write(content_bytes)
                tmp_path = tf.name
            text = extract_text_from_pdf(tmp_path)
        except Exception:
            text = ""
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        return text

    # direct PDF by content-type or URL suffix
    if "application/pdf" in content_type or url.lower().endswith(".pdf"):
        return _save_and_extract_pdf(r.content)

    # HTML: parse and try to locate a PDF link first
    try:
        soup = BeautifulSoup(r.text, "html.parser")
    except Exception:
        return ""

    # find candidate PDF links (absolute-ize them)
    pdf_candidates = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href:
            continue
        full = requests.compat.urljoin(url, href)
        if full.lower().endswith(".pdf"):
            pdf_candidates.append((a.get_text(strip=True).lower(), full))

    # prefer links whose anchor text contains 'pdf'
    pdf_url = None
    for txt, full in pdf_candidates:
        if "pdf" in txt:
            pdf_url = full
            break
    if not pdf_url and pdf_candidates:
        pdf_url = pdf_candidates[0][1]

    if pdf_url:
        # fetch pdf with retries
        rr = None
        for attempt in range(3):
            try:
                rr = requests.get(pdf_url, timeout=20, headers=headers, allow_redirects=True)
                break
            except Exception:
                rr = None
        if rr is not None and rr.status_code == 200:
            return _save_and_extract_pdf(rr.content)

    # fallback: extract visible text from HTML while skipping scripts/styles
    texts = []
    blacklist = set(["style", "script", "head", "meta", "noscript"])
    for elem in soup.find_all(text=True):
        parent = getattr(elem, "parent", None)
        if parent and parent.name and parent.name.lower() in blacklist:
            continue
        txt = elem.strip()
        if not txt:
            continue
        # skip very short fragments (e.g., navigation tokens)
        if len(txt) < 3:
            continue
        texts.append(txt)

    return "\n\n".join(texts)


def extract_text_from_pptx(path: str) -> str:
    try:
        prs = Presentation(path)
    except Exception:
        return ""
    parts = []
    for slide in prs.slides:
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                t = shape.text
                if t:
                    texts.append(t)
        if texts:
            parts.append("\n".join(texts))
    return "\n\n".join(parts)


def extract_text_from_docx(path: str) -> str:
    """Extract paragraphs from a .docx file. Returns plain text."""
    if not _DOCX_AVAILABLE:
        return ""
    try:
        doc = Document(path)
    except Exception:
        return ""
    paragraphs = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
    return "\n\n".join(paragraphs)

    