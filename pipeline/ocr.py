"""OCR layer — doctr (mindee) document OCR."""

from __future__ import annotations
from dataclasses import dataclass, field
from PIL import Image

_model = None


def _get_model():
    global _model
    if _model is None:
        from doctr.models import ocr_predictor
        # db_resnet50 detection + master recognition — best accuracy for receipts
        _model = ocr_predictor(
            det_arch="db_resnet50",
            reco_arch="master",
            pretrained=True,
        )
    return _model


@dataclass
class OCRWord:
    text: str
    bbox: list[list[int]]  # [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
    confidence: float


@dataclass
class OCRResult:
    words: list[OCRWord] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return " ".join(w.text for w in self.words)

    def to_dict(self) -> dict:
        return {
            "full_text": self.full_text,
            "words": [
                {"text": w.text, "bbox": w.bbox, "confidence": round(w.confidence, 4)}
                for w in self.words
            ],
        }


def run_ocr(image: Image.Image) -> OCRResult:
    """Run doctr OCR on a single PIL Image and return structured OCR output."""
    import io
    from doctr.io import DocumentFile

    model = _get_model()
    width, height = image.size

    # doctr from_images expects file paths or bytes — convert PIL to bytes
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    doc = DocumentFile.from_images([buf.getvalue()])
    result = model(doc)

    words = []
    for page in result.pages:
        for block in page.blocks:
            for line in block.lines:
                for word in line.words:
                    if not word.value.strip():
                        continue
                    # geometry: ((x_min, y_min), (x_max, y_max)) normalized 0-1
                    (x0, y0), (x1, y1) = word.geometry
                    x0_px = int(x0 * width)
                    y0_px = int(y0 * height)
                    x1_px = int(x1 * width)
                    y1_px = int(y1 * height)
                    # Convert to quad format expected by extraction pipeline
                    bbox = [
                        [x0_px, y0_px],
                        [x1_px, y0_px],
                        [x1_px, y1_px],
                        [x0_px, y1_px],
                    ]
                    words.append(OCRWord(
                        text=word.value.strip(),
                        bbox=bbox,
                        confidence=float(word.confidence),
                    ))

    return OCRResult(words=words)


def run_ocr_on_pages(pages: list[Image.Image]) -> list[OCRResult]:
    """Run OCR across all pages of a document."""
    return [run_ocr(page) for page in pages]
