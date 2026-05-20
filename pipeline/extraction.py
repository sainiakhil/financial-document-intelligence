"""Entity extraction — ML-based (LayoutLMv3) with rule-based fallback."""

from __future__ import annotations
import re
import time
from dataclasses import dataclass, field
from PIL import Image
from .ocr import OCRResult

# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #

@dataclass
class DocumentEntities:
    vendor_name: str | None = None
    invoice_number: str | None = None
    invoice_date: str | None = None
    subtotal: str | None = None
    discount: str | None = None
    tax_amount: str | None = None
    total_amount: str | None = None
    total_qty: str | None = None
    gstin: str | None = None
    line_items: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "vendor_name": self.vendor_name,
            "invoice_number": self.invoice_number,
            "invoice_date": self.invoice_date,
            "subtotal": self.subtotal,
            "discount": self.discount,
            "tax_amount": self.tax_amount,
            "total_amount": self.total_amount,
            "total_qty": self.total_qty,
            "gstin": self.gstin,
            "line_items": self.line_items,
        }


@dataclass
class ExtractionResult:
    entities: DocumentEntities
    method: str          # "ml" or "baseline"
    latency_ms: float


# --------------------------------------------------------------------------- #
# Rule-based baseline (keep for comparison + fallback)
# --------------------------------------------------------------------------- #

_AMOUNT_PATTERN = re.compile(
    r"(?:Rs\.?|INR|₹|\$)?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)", re.IGNORECASE
)
_DATE_PATTERN = re.compile(
    r"\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\d{4}[\/\-]\d{2}[\/\-]\d{2})\b"
)
_INVOICE_NUM_PATTERN = re.compile(
    r"(?:invoice\s*(?:no\.?|number|#)|inv\.?\s*no\.?|bill\s*no\.?)\s*[:\-]?\s*([A-Z0-9\-\/]+)",
    re.IGNORECASE,
)
_GSTIN_PATTERN = re.compile(
    r"\b\d{2}[A-Z]{5}\d{4}[A-Z]{1}[A-Z\d]{1}[Z]{1}[A-Z\d]{1}\b"
)
_TOTAL_PATTERN = re.compile(
    r"(?:grand\s*total|total\s*amount|net\s*payable|amount\s*due|total)[^\d\n]{0,20}"
    r"(?:Rs\.?|INR|₹|\$)?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
_TAX_PATTERN = re.compile(
    r"(?:gst|tax|vat|igst|cgst|sgst)[^\d\n]{0,20}"
    r"(?:Rs\.?|INR|₹|\$)?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)",
    re.IGNORECASE,
)


def _extract_baseline(ocr_result: OCRResult) -> DocumentEntities:
    text = ocr_result.full_text
    entities = DocumentEntities()

    m = _INVOICE_NUM_PATTERN.search(text)
    if m:
        entities.invoice_number = m.group(1).strip()

    m = _DATE_PATTERN.search(text)
    if m:
        entities.invoice_date = m.group(1)

    m = _GSTIN_PATTERN.search(text)
    if m:
        entities.gstin = m.group(0)

    m = _TOTAL_PATTERN.search(text)
    if m:
        entities.total_amount = m.group(1)
    else:
        amounts = _AMOUNT_PATTERN.findall(text)
        if amounts:
            numeric = [float(a.replace(",", "")) for a in amounts]
            entities.total_amount = amounts[numeric.index(max(numeric))]

    m = _TAX_PATTERN.search(text)
    if m:
        entities.tax_amount = m.group(1)

    # Vendor name: only attempt if GSTIN is present (company receipts have GSTIN near the header).
    # Without GSTIN there's no reliable heuristic — leave as None to avoid wrong guesses.
    if entities.gstin and ocr_result.words:
        ys = [w.bbox[0][1] for w in ocr_result.words]
        y_threshold = min(ys) + 0.20 * (max(ys) - min(ys))
        top_words = [w.text for w in ocr_result.words if w.bbox[0][1] <= y_threshold and len(w.text) > 3]
        if top_words:
            entities.vendor_name = top_words[0]

    return entities


# --------------------------------------------------------------------------- #
# ML-based extraction (LayoutLMv3)
# --------------------------------------------------------------------------- #

_processor = None
_model = None


def _load_model(repo_id: str):
    global _processor, _model
    if _processor is None:
        import torch
        from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
        # Processor is identical to base model; fine-tuning only changes weights
        _processor = LayoutLMv3Processor.from_pretrained(
            "microsoft/layoutlmv3-base", apply_ocr=False
        )
        _model = LayoutLMv3ForTokenClassification.from_pretrained(repo_id)
        _model.eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model.to(device)
    return _processor, _model


def _box_from_easyocr(bbox: list, img_width: int, img_height: int) -> list[int]:
    """EasyOCR bbox: [[x1,y1],[x2,y1],[x2,y2],[x1,y2]] → [x0,y0,x1,y1] normalized 0-1000."""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return [
        max(0, min(1000, int(1000 * min(xs) / img_width))),
        max(0, min(1000, int(1000 * min(ys) / img_height))),
        max(0, min(1000, int(1000 * max(xs) / img_width))),
        max(0, min(1000, int(1000 * max(ys) / img_height))),
    ]


_NUMERIC_FIELD_TAGS = {"ITEM_NUM", "ITEM_QTY", "UNIT_PRICE", "ITEM_PRICE",
                       "ITEM_SUBTOTAL", "ITEM_DISCOUNT", "SUBTOTAL", "DISCOUNT",
                       "TAX_PRICE", "TOTAL_PRICE", "TOTAL_QTY"}

def _clean_numeric(value: str) -> str:
    """Fix common OCR misreads in numeric/price fields from thermal receipts."""
    v = value.strip()
    # Replace letter-for-digit substitutions
    for bad, good in [('o', '0'), ('O', '0'), ('D', '0'), ('l', '1'),
                      ('I', '1'), ('S', '5'), ('s', '5')]:
        # Only replace when surrounded by digits or at boundaries of a number
        v = re.sub(rf'(?<=\d){re.escape(bad)}|{re.escape(bad)}(?=\d)', good, v)
    # Collapse spaces around commas/periods inside numbers
    v = re.sub(r'(\d)\s*[,،]\s*(\d)', r'\1,\2', v)
    v = re.sub(r'(\d)\s*\.\s*(\d)', r'\1.\2', v)
    # Strip trailing punctuation
    v = re.sub(r'[:\s]+$', '', v)
    return v.strip()


def _decode_bio(words: list[str], labels: list[str]) -> DocumentEntities:
    """Convert BIO-tagged word list into DocumentEntities."""
    entities = DocumentEntities()
    current_tag: str | None = None
    current_words: list[str] = []
    current_item: dict = {}
    # Holds item-level fields seen before the first ITEM_NAME in a line
    # (receipts often print QTY before the item name)
    pending_item_fields: dict = {}

    def commit(tag: str, value: str):
        nonlocal current_item, pending_item_fields
        if tag in _NUMERIC_FIELD_TAGS:
            value = _clean_numeric(value)

        if tag == "VENDOR_NAME":
            entities.vendor_name = entities.vendor_name or value
        elif tag == "INVOICE_NUM":
            entities.invoice_number = entities.invoice_number or value
        elif tag == "INVOICE_DATE":
            entities.invoice_date = entities.invoice_date or value
        elif tag == "TOTAL_PRICE":
            entities.total_amount = entities.total_amount or value
        elif tag == "TAX_PRICE":
            entities.tax_amount = entities.tax_amount or value
        elif tag == "SUBTOTAL":
            entities.subtotal = entities.subtotal or value
        elif tag == "DISCOUNT":
            entities.discount = entities.discount or value
        elif tag == "TOTAL_QTY":
            entities.total_qty = entities.total_qty or value
        elif tag == "ITEM_NAME":
            if current_item:
                entities.line_items.append(current_item)
            current_item = {"name": value}
            # Apply fields that arrived before this item name (e.g. leading qty)
            current_item.update(pending_item_fields)
            pending_item_fields = {}
        elif tag in ("ITEM_NUM", "ITEM_QTY", "UNIT_PRICE", "ITEM_PRICE",
                     "ITEM_SUBTOTAL", "ITEM_DISCOUNT"):
            if current_item:
                current_item[tag.lower()] = value
            else:
                # Field seen before any item name — hold for the next item
                pending_item_fields[tag.lower()] = value

    def flush():
        nonlocal current_tag, current_words
        if current_tag and current_words:
            commit(current_tag, " ".join(current_words))
        current_tag = None
        current_words = []

    for word, label in zip(words, labels):
        if label.startswith("B-"):
            flush()
            current_tag = label[2:]
            current_words = [word]
        elif label.startswith("I-") and current_tag == label[2:]:
            current_words.append(word)
        else:
            flush()

    flush()
    if current_item:
        entities.line_items.append(current_item)

    return entities


def _extract_ml(image: Image.Image, ocr_result: OCRResult, repo_id: str) -> DocumentEntities:
    import torch
    processor, model = _load_model(repo_id)

    width, height = image.size
    words = [w.text for w in ocr_result.words]
    boxes = [_box_from_easyocr(w.bbox, width, height) for w in ocr_result.words]

    if not words:
        return DocumentEntities()

    encoding = processor(
        image.convert("RGB"),
        words,
        boxes=boxes,
        max_length=512,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    # Must extract word_ids from BatchEncoding before converting to plain tensors
    word_ids = encoding.word_ids(batch_index=0)

    device = next(model.parameters()).device
    encoding = {k: v.to(device) for k, v in encoding.items()}

    with torch.no_grad():
        logits = model(**encoding).logits

    predictions = logits.argmax(dim=-1).squeeze(0).tolist()

    seen: set[int] = set()
    word_labels: list[str] = []
    for token_idx, word_id in enumerate(word_ids):
        if word_id is None or word_id in seen:
            continue
        seen.add(word_id)
        word_labels.append(model.config.id2label[predictions[token_idx]])

    # Pad / truncate word_labels to match words length (truncation may shorten)
    word_labels = word_labels[: len(words)]

    # Sanity-check vendor name prediction: if any vendor token shares the same
    # horizontal line as an item price/qty token, it's a mislabeled menu item.
    vendor_indices = [
        i for i, lbl in enumerate(word_labels)
        if lbl in ("B-VENDOR_NAME", "I-VENDOR_NAME")
    ]
    price_indices = [
        i for i, lbl in enumerate(word_labels)
        if lbl in ("B-ITEM_PRICE", "I-ITEM_PRICE", "B-UNIT_PRICE", "I-UNIT_PRICE",
                   "B-ITEM_QTY", "I-ITEM_QTY")
    ]
    if vendor_indices and price_indices:
        def _y_overlap(b1: list[int], b2: list[int]) -> bool:
            return b1[1] < b2[3] and b1[3] > b2[1]
        reject = any(
            _y_overlap(boxes[vi], boxes[pi])
            for vi in vendor_indices
            for pi in price_indices
        )
        if reject:
            for i in vendor_indices:
                word_labels[i] = "O"

    entities = _decode_bio(words[: len(word_labels)], word_labels)

    # Rule-based fills: model covers vendor/date/invoice# now, but GSTIN is not
    # a CORD label so always falls back to regex. Others fill gaps only.
    baseline = _extract_baseline(ocr_result)
    entities.vendor_name = entities.vendor_name or baseline.vendor_name
    entities.invoice_number = entities.invoice_number or baseline.invoice_number
    entities.invoice_date = entities.invoice_date or baseline.invoice_date
    entities.gstin = baseline.gstin  # always regex — not in CORD label set

    return entities


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def extract_entities(
    ocr_result: OCRResult,
    image: Image.Image | None = None,
    ml_repo: str | None = None,
) -> ExtractionResult:
    """
    Extract entities from a document page.

    If ml_repo and image are provided, uses LayoutLMv3 (ML) with rule-based
    fallback for fields the model doesn't cover (invoice#, date, GSTIN).
    Falls back to pure rule-based if ML fails or args are missing.
    """
    t0 = time.perf_counter()

    if ml_repo and image is not None:
        try:
            entities = _extract_ml(image, ocr_result, ml_repo)
            method = "ml"
        except Exception as exc:
            print(f"[extraction] ML failed ({exc}), using rule-based fallback")
            entities = _extract_baseline(ocr_result)
            method = "baseline"
    else:
        entities = _extract_baseline(ocr_result)
        method = "baseline"

    latency_ms = (time.perf_counter() - t0) * 1000
    return ExtractionResult(entities=entities, method=method, latency_ms=latency_ms)
