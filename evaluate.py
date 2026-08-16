"""
Week 5 - NER for Legal Documents
Evaluates predicted entity spans against a hand-labeled test set.
Reports per-entity-type and micro-averaged precision/recall/F1, under
two matching regimes:
  - EXACT match: predicted (start, end, label) must equal gold exactly.
  - OVERLAP match (partial credit): predicted and gold spans of the same
    label must overlap by at least `overlap_threshold` (IoU). This is
    the standard, more forgiving metric for token-classification-based
    NER, since subword/token boundaries rarely land exactly on the
    hand-labeled character boundaries (see data_utils.py docstring).

This script only needs predicted spans (list of {start,end,label} per
example) and gold spans — it does NOT need the trained model, so it
was fully tested here with synthetic predictions.
"""
import json
from collections import defaultdict
from pathlib import Path

from data_utils import LABELS

HERE = Path(__file__).parent


def iou(a, b):
    inter = max(0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    union = max(a["end"], b["end"]) - min(a["start"], b["start"])
    return inter / union if union > 0 else 0.0


def match_spans(gold, pred, mode="exact", overlap_threshold=0.5):
    """Greedy matching per label. Returns (tp, fp, fn) counts overall and per label."""
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for label in LABELS:
        g = [s for s in gold if s["label"] == label]
        p = [s for s in pred if s["label"] == label]
        matched_g = [False] * len(g)

        for ps in p:
            found = False
            for i, gs in enumerate(g):
                if matched_g[i]:
                    continue
                is_match = (ps["start"] == gs["start"] and ps["end"] == gs["end"]) if mode == "exact" \
                    else iou(ps, gs) >= overlap_threshold
                if is_match:
                    matched_g[i] = True
                    found = True
                    break
            if found:
                tp[label] += 1
            else:
                fp[label] += 1
        fn[label] += matched_g.count(False)

    return tp, fp, fn


def prf1(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def evaluate_dataset(gold_examples, pred_examples_by_text, mode="exact", overlap_threshold=0.5):
    """
    gold_examples: list of {"text":..., "entities":[...]}
    pred_examples_by_text: dict text -> list of predicted entity spans
    """
    total_tp, total_fp, total_fn = defaultdict(int), defaultdict(int), defaultdict(int)

    for ex in gold_examples:
        gold = ex["entities"]
        pred = pred_examples_by_text.get(ex["text"], [])
        tp, fp, fn = match_spans(gold, pred, mode=mode, overlap_threshold=overlap_threshold)
        for lab in LABELS:
            total_tp[lab] += tp[lab]
            total_fp[lab] += fp[lab]
            total_fn[lab] += fn[lab]

    report = {}
    micro_tp = micro_fp = micro_fn = 0
    for lab in LABELS:
        p, r, f1 = prf1(total_tp[lab], total_fp[lab], total_fn[lab])
        report[lab] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
                        "support": total_tp[lab] + total_fn[lab]}
        micro_tp += total_tp[lab]
        micro_fp += total_fp[lab]
        micro_fn += total_fn[lab]

    p, r, f1 = prf1(micro_tp, micro_fp, micro_fn)
    report["MICRO_AVG"] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
                            "support": micro_tp + micro_fn}
    return report


def print_report(report):
    print(f"{'Label':16s} {'P':>7s} {'R':>7s} {'F1':>7s} {'Support':>8s}")
    for lab, m in report.items():
        print(f"{lab:16s} {m['precision']:7.3f} {m['recall']:7.3f} {m['f1']:7.3f} {m['support']:8d}")


def _load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def _self_test():
    """
    Simulates model predictions on the hand-labeled test set by taking
    the gold spans and perturbing them (drop some, jitter boundaries by
    a token or two, add a false positive) — mimicking realistic model
    errors — then verifies the metrics behave sensibly under both
    'exact' and 'overlap' matching. This is how the evaluation logic
    itself was validated without needing a trained model.
    """
    import random
    random.seed(0)
    gold_examples = _load_jsonl(HERE / "data" / "test_hand_labeled.jsonl")

    preds_by_text = {}
    for ex in gold_examples:
        pred_spans = []
        for ent in ex["entities"]:
            r = random.random()
            if r < 0.15:
                continue  # simulate a missed entity (false negative)
            jitter = random.choice([0, 0, 0, 1, -1, 2])  # most exact, some off-by-a-few-chars
            pred_spans.append({"start": max(0, ent["start"] + jitter),
                                "end": ent["end"], "label": ent["label"]})
        if random.random() < 0.1 and pred_spans:
            # simulate a spurious false positive
            pred_spans.append({"start": 0, "end": 5, "label": random.choice(LABELS)})
        preds_by_text[ex["text"]] = pred_spans

    print("=== EXACT match ===")
    print_report(evaluate_dataset(gold_examples, preds_by_text, mode="exact"))
    print("\n=== OVERLAP match (IoU >= 0.5) ===")
    print_report(evaluate_dataset(gold_examples, preds_by_text, mode="overlap", overlap_threshold=0.5))


if __name__ == "__main__":
    _self_test()
