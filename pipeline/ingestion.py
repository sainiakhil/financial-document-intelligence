"""Converts uploaded PDF or image files into a list of PIL Images (one per page)."""

from pathlib import Path
from PIL import Image
import pdf2image


SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".tiff", ".bmp", ".webp"}


def load_document(file_path: str | Path) -> list[Image.Image]:
    """Return a list of PIL Images from a PDF or image file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return pdf2image.convert_from_path(str(path), dpi=200)

    if suffix in SUPPORTED_IMAGES:
        return [Image.open(path).convert("RGB")]

    raise ValueError(f"Unsupported file type: {suffix}. Expected PDF or image.")


def load_document_from_bytes(file_bytes: bytes, filename: str) -> list[Image.Image]:
    """Return a list of PIL Images from raw bytes (used with Streamlit file uploader)."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return pdf2image.convert_from_bytes(file_bytes, dpi=200)

    if suffix in SUPPORTED_IMAGES:
        import io
        return [Image.open(io.BytesIO(file_bytes)).convert("RGB")]

    raise ValueError(f"Unsupported file type: {suffix}")
