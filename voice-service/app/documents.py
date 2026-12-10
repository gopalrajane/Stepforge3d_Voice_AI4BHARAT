import os
from pypdf import PdfReader
from PIL import Image
import pytesseract

# Default place where Windows installs Tesseract
_DEFAULT_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(_DEFAULT_TESSERACT):
    pytesseract.pytesseract.tesseract_cmd = _DEFAULT_TESSERACT

AUDIO_VIDEO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm",
                          ".mp4", ".mkv", ".mov", ".avi"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
PDF_EXTENSIONS = {".pdf"}

# ---- Limits (change these if your guide wants different ones) ----
MAX_FILE_MB = 10
MAX_PDF_PAGES = 20
MAX_TEXT_CHARS = 1000


class DocumentError(Exception):
    """An error whose message is safe to show to the user."""


def file_kind(filename):
    ext = os.path.splitext(filename or "")[1].lower()
    if ext in PDF_EXTENSIONS:
        return "pdf"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in AUDIO_VIDEO_EXTENSIONS:
        return "audio_video"
    return "unknown"


def _clean(text):
    return " ".join(text.split())


def _extract_pdf(path):
    try:
        reader = PdfReader(path)
    except Exception:
        raise DocumentError("This PDF could not be opened. It may be damaged.")
    if reader.is_encrypted:
        raise DocumentError("This PDF is password-protected. Please upload an unlocked copy.")
    page_count = len(reader.pages)
    if page_count > MAX_PDF_PAGES:
        raise DocumentError(
            f"This PDF has {page_count} pages. Please upload a PDF with at most {MAX_PDF_PAGES} pages."
        )
    parts = [(page.extract_text() or "") for page in reader.pages]
    return _clean(" ".join(parts)), page_count


def _extract_image(path):
    try:
        image = Image.open(path)
        image.load()
    except Exception:
        raise DocumentError("This image could not be opened.")
    try:
        text = pytesseract.image_to_string(image, lang="eng")
    except pytesseract.TesseractNotFoundError:
        raise DocumentError(
            "The text-reading tool (Tesseract) is not installed on the server. "
            "Please install it and restart the server."
        )
    return _clean(text)


def extract_text(path, kind):
    pages = None
    if kind == "pdf":
        text, pages = _extract_pdf(path)
        empty_message = (
            "No selectable text was found in this PDF. It looks like a scanned document. "
            "Please upload a clear photo or screenshot of the page as an image instead."
        )
    elif kind == "image":
        text = _extract_image(path)
        empty_message = (
            "No readable text was found in this image. "
            "Please upload a clearer picture of printed text."
        )
    else:
        raise DocumentError("Unsupported file type.")

    if not text:
        raise DocumentError(empty_message)

    truncated = False
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS].rsplit(" ", 1)[0]
        truncated = True

    return {"text": text, "truncated": truncated, "pages": pages}