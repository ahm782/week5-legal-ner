"""
Week 5 - NER for Legal Documents
Generates a synthetic legal-contract dataset with span-level entity
annotations that INCLUDE nested / overlapping entities (e.g. a DATE
span nested inside a broader TERM_CLAUSE span). Standard flat BIO
tagging cannot represent overlaps, so annotations are stored as
(start_char, end_char, label) spans in JSONL — see data_utils.py for
how these get converted into a trainable multi-channel tag scheme.

Produces:
    data/train.jsonl
    data/dev.jsonl
    data/test_hand_labeled.jsonl   (held-out "hand labeled" evaluation set)
"""
import json
import random
from pathlib import Path

random.seed(42)

PARTIES = ["Acme Corporation", "Beta LLC", "Nimbus Technologies Inc.", "Orion Partners LP",
           "Silverline Holdings Ltd.", "Vertex Global Trading Co.", "Falcon Industries Inc.",
           "Redwood Capital Partners", "Meridian Services LLC", "Cobalt Systems Inc."]
GOVERNING_LAWS = ["the State of Delaware", "the State of New York", "England and Wales",
                  "the Province of Ontario", "the State of California", "Singapore"]
MONEY = ["$50,000", "$1,250,000", "$75,500.00", "$2,000,000", "$120,000", "$500,000.00"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

TEMPLATES = [
    # Each template returns (text, spans) where spans may overlap/nest.
    "This Agreement (\"Agreement\") is entered into as of {date}, by and between {party1}, "
    "and {party2}. This Agreement shall be governed by the laws of {law}.",

    "Effective Date. The term of this Agreement shall commence on {date} and, unless "
    "earlier terminated, shall continue for a period of twelve (12) months.",

    "In consideration of the services rendered, {party1} shall pay {party2} the sum of "
    "{money} within thirty (30) days of the Effective Date of {date}.",

    "{party1} and {party2} hereby agree that any dispute arising under this Agreement "
    "shall be resolved in accordance with the laws of {law}, effective {date}.",

    "This Master Services Agreement is made effective {date} between {party1} "
    "(\"Client\") and {party2} (\"Vendor\"), governed by {law}, for total fees of {money}.",
]


def _find_span(text, sub, search_from=0):
    idx = text.index(sub, search_from)
    return idx, idx + len(sub)


def make_example():
    template = random.choice(TEMPLATES)
    party1, party2 = random.sample(PARTIES, 2)
    law = random.choice(GOVERNING_LAWS)
    money = random.choice(MONEY)
    date = f"{random.choice(MONTHS)} {random.randint(1,28)}, {random.randint(2019,2025)}"

    text = template.format(date=date, party1=party1, party2=party2, law=law, money=money)

    spans = []
    # Party spans
    for p in [party1, party2]:
        try:
            s, e = _find_span(text, p)
            spans.append({"start": s, "end": e, "label": "PARTY"})
        except ValueError:
            pass
    # Date span
    try:
        s, e = _find_span(text, date)
        spans.append({"start": s, "end": e, "label": "DATE"})
    except ValueError:
        pass
    # Governing law span
    try:
        s, e = _find_span(text, law)
        spans.append({"start": s, "end": e, "label": "GOVERNING_LAW"})
    except ValueError:
        pass
    # Money span
    if money in text:
        s, e = _find_span(text, money)
        spans.append({"start": s, "end": e, "label": "MONEY"})

    # ---- deliberately nested/overlapping span: a broader "clause" span that
    # contains the DATE (and sometimes PARTY) span inside it, to exercise
    # overlap handling. This mimics how legal NER often needs both the fine
    # entity (DATE) and the coarse clause type (TERM_CLAUSE / PAYMENT_CLAUSE).
    if "Effective Date" in text or "commence" in text or "Agreement shall be governed" in text:
        clause_start = 0
        clause_end = min(len(text), text.find(".", text.find(date) if date in text else 0) + 1)
        if clause_end > clause_start:
            clause_label = "PAYMENT_CLAUSE" if money in text else "TERM_CLAUSE"
            spans.append({"start": clause_start, "end": clause_end, "label": clause_label})

    spans.sort(key=lambda s: (s["start"], s["end"]))
    return {"text": text, "entities": spans}


def generate(n):
    return [make_example() for _ in range(n)]


if __name__ == "__main__":
    out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(exist_ok=True)

    train = generate(400)
    dev = generate(80)
    test_hand_labeled = generate(60)  # stands in for a smaller, carefully hand-labeled eval set

    for name, rows in [("train.jsonl", train), ("dev.jsonl", dev),
                        ("test_hand_labeled.jsonl", test_hand_labeled)]:
        path = out_dir / name
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"Wrote {len(rows)} examples -> {path}")

    # sanity check: show one example with overlaps
    example = next(e for e in train if len(e["entities"]) >= 4)
    print("\nExample with overlapping spans:")
    print(example["text"])
    for e in example["entities"]:
        print(f"  {e['label']:15s} [{e['start']:3d}:{e['end']:3d}]  ->  "
              f"{example['text'][e['start']:e['end']]!r}")
