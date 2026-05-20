"""Field-level evaluation metrics for entity extraction.

Compares predicted DocumentEntities against ground truth labels.
Produces per-field and macro precision/recall/F1.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


# Fields evaluable on CORD-v2 (restaurant receipts — no info.* annotations in test split)
ENTITY_FIELDS = [
    "total_amount",
    "tax_amount",
    "subtotal",
    "discount",
]


@dataclass
class FieldScore:
    field: str
    precision: float
    recall: float
    f1: float
    support: int


def _normalize(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = value[0] if value else None
        return _normalize(value)
    return str(value).lower().replace(" ", "").replace(",", "").replace(".", "").strip()


def _token_f1(pred: str, gold: str) -> tuple[float, float, float]:
    """Character-level token F1 (same metric as SQuAD)."""
    pred_tokens = set(_normalize(pred))
    gold_tokens = set(_normalize(gold))

    if not gold_tokens:
        return (1.0, 1.0, 1.0) if not pred_tokens else (0.0, 1.0, 0.0)
    if not pred_tokens:
        return (1.0, 0.0, 0.0)

    common = pred_tokens & gold_tokens
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def evaluate_field(
    predictions: list[Optional[str]],
    ground_truths: list[Optional[str]],
    field_name: str,
) -> FieldScore:
    """Compute precision, recall, F1 for a single field across a test set."""
    assert len(predictions) == len(ground_truths)

    precisions, recalls, f1s = [], [], []
    support = sum(1 for g in ground_truths if g is not None and str(g).strip())

    for pred, gold in zip(predictions, ground_truths):
        p, r, f = _token_f1(pred or "", gold or "")
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    return FieldScore(
        field=field_name,
        precision=sum(precisions) / len(precisions),
        recall=sum(recalls) / len(recalls),
        f1=sum(f1s) / len(f1s),
        support=support,
    )


def evaluate_extraction(
    predictions: list[dict],
    ground_truths: list[dict],
) -> dict:
    """Evaluate all fields across a list of (prediction, ground_truth) pairs."""
    results = {}
    macro_f1s = []

    for field in ENTITY_FIELDS:
        preds = [p.get(field) for p in predictions]
        golds = [g.get(field) for g in ground_truths]
        score = evaluate_field(preds, golds, field)
        results[field] = {
            "precision": round(score.precision, 4),
            "recall":    round(score.recall, 4),
            "f1":        round(score.f1, 4),
            "support":   score.support,
        }
        macro_f1s.append(score.f1)

    results["macro_avg"] = {
        "precision": round(sum(r["precision"] for r in results.values() if "precision" in r) / len(ENTITY_FIELDS), 4),
        "recall":    round(sum(r["recall"]    for r in results.values() if "recall"    in r) / len(ENTITY_FIELDS), 4),
        "f1":        round(sum(macro_f1s) / len(macro_f1s), 4),
    }

    return results


def print_eval_report(results: dict, label: str = "") -> None:
    if label:
        print(f"\n{'='*62}")
        print(f"  {label}")
    print(f"\n{'Field':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 62)
    for field in ENTITY_FIELDS:
        r = results[field]
        print(f"{field:<20} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f} {r['support']:>10}")
    print("-" * 62)
    m = results["macro_avg"]
    print(f"{'MACRO AVG':<20} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f}")
