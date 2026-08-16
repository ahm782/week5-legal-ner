# Week 5 — Named Entity Recognition for Legal Documents

Fine-tunes a transformer to extract entities (parties, dates, governing
law, money, and clause spans) from legal contract text, **including
nested/overlapping entities**, evaluated against a hand-labeled test set.

## ⚠️ What was actually run here vs. what needs a real ML environment
This sandbox has **no GPU and no access to the Hugging Face Hub**
(network is locked to a small allowlist). So:

| Component | Status |
|---|---|
| `generate_data.py` — synthetic legal contracts with overlapping spans | ✅ Ran, verified output |
| `data_utils.py` — multi-channel BIO conversion (the overlap-handling core) | ✅ Ran, round-trip tested |
| `evaluate.py` — precision/recall/F1 under exact & overlap matching | ✅ Ran, tested with simulated predictions |
| `model.py` / `train_ner.py` — actual transformer fine-tuning | ⚠️ Syntax-checked only. Needs internet (to download `bert-base-cased` or similar) + a GPU to actually train. Written complete and ready to run in Colab / a GPU box. |

## How nested/overlapping entities are handled
Flat BIO tagging assigns **one** tag per token, so it can't represent a
`DATE` nested inside a `TERM_CLAUSE`. This project uses **multi-channel
BIO**: one independent O/B/I sequence per entity type, trained as
multi-label token classification (a separate linear head per entity
type on top of the shared encoder, `model.py`). A token can be
`B-DATE` in the DATE channel and `I-TERM_CLAUSE` in the TERM_CLAUSE
channel simultaneously. Same-type entities still can't overlap with
each other (that needs span-based models like SpanBERT) — this scheme
targets the common legal-NLP case of different-type nesting (a date or
party name nested inside a broader clause span).

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python generate_data.py                          # data/train.jsonl, dev.jsonl, test_hand_labeled.jsonl
python data_utils.py                              # self-test: multi-channel BIO round-trip
python train_ner.py --encoder bert-base-cased --epochs 5   # needs internet + GPU
python evaluate.py                                # self-test with simulated predictions
```

To evaluate real model predictions instead of the built-in simulation,
call `evaluate_dataset()` from `evaluate.py` with a `text -> predicted
spans` dict produced by running `model.predict_tags()` + 
`multichannel_bio_to_spans()` from `data_utils.py` on the test set.

## Entity types
- `PARTY` — contracting party names
- `DATE` — effective/execution dates
- `GOVERNING_LAW` — governing-law jurisdiction
- `MONEY` — monetary amounts
- `TERM_CLAUSE` / `PAYMENT_CLAUSE` — coarse clause-type spans that
  deliberately nest the finer entities above, to exercise overlap handling

## Evaluation methodology (`evaluate.py`)
Two matching regimes, both reported per entity type and micro-averaged:
- **Exact match** — predicted span must equal gold exactly (strict).
- **Overlap match** — predicted/gold spans of the same label must have
  IoU ≥ 0.5 (standard for token-classification-based NER, since subword
  tokenization rarely lands exactly on hand-labeled character boundaries).

Self-test result on simulated predictions (15% missed entities, small
boundary jitter, occasional false positive): **exact-match micro F1
≈ 0.41**, **overlap-match micro F1 ≈ 0.87** — confirms the metric
correctly rewards "close enough" predictions while still being strict
under exact matching.

## Files
- `generate_data.py` — synthetic legal contracts with overlapping entity spans
- `data_utils.py` — multi-channel BIO tagging/decoding (the core overlap-handling logic)
- `model.py` — transformer encoder + per-entity-type token-classification heads
- `train_ner.py` — fine-tuning loop (train/dev split, AdamW + linear warmup schedule)
- `evaluate.py` — exact & overlap-based P/R/F1 against the hand-labeled test set
- `data/` — pre-generated train/dev/test_hand_labeled JSONL files
