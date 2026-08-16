"""
Week 5 - NER for Legal Documents
Utilities for handling NESTED / OVERLAPPING entities.

Standard flat BIO tagging assigns exactly one tag per token, so it
cannot represent two entities of different types covering the same
token (e.g. a DATE nested inside a TERM_CLAUSE). The standard fix,
used here, is MULTI-CHANNEL BIO: one independent B/I/O tag sequence
per entity TYPE. A token can then be "B-DATE" in the DATE channel AND
"I-TERM_CLAUSE" in the TERM_CLAUSE channel at the same time, because
each channel is tagged independently. This is trained as multi-label
token classification (sigmoid + BCE per channel-tag, not softmax).

Entities of the SAME type still can't overlap with each other (that
would need span-based models like SpanBERT); this scheme specifically
solves the common legal-NLP case of different-type nesting.
"""
import re
from typing import List, Dict

LABELS = ["PARTY", "DATE", "GOVERNING_LAW", "MONEY", "TERM_CLAUSE", "PAYMENT_CLAUSE"]

TOKEN_RE = re.compile(r"\S+")


def tokenize_with_offsets(text: str):
    """Simple whitespace tokenizer that keeps char offsets (swap in a real
    subword tokenizer's offset_mapping when using e.g. AutoTokenizer)."""
    tokens, offsets = [], []
    for m in TOKEN_RE.finditer(text):
        tokens.append(m.group())
        offsets.append((m.start(), m.end()))
    return tokens, offsets


def spans_to_multichannel_bio(text: str, entities: List[Dict], labels=LABELS):
    """
    Returns dict: {label: [tag_per_token, ...]} with BIO tags, one
    independent sequence per label/channel.
    """
    tokens, offsets = tokenize_with_offsets(text)
    channels = {lab: ["O"] * len(tokens) for lab in labels}

    for ent in entities:
        lab = ent["label"]
        if lab not in channels:
            continue
        first = True
        for i, (tok_s, tok_e) in enumerate(offsets):
            # token overlaps the entity span
            if tok_e > ent["start"] and tok_s < ent["end"]:
                channels[lab][i] = ("B-" if first else "I-") + lab
                first = False
    return tokens, channels


def multichannel_bio_to_spans(tokens, offsets, channels: Dict[str, List[str]]):
    """Inverse of spans_to_multichannel_bio: decode each channel's BIO
    sequence back into (start, end, label) character spans, independently
    per channel, then merge — this is how overlaps get reconstructed."""
    spans = []
    for label, tags in channels.items():
        i = 0
        while i < len(tags):
            if tags[i].startswith("B-"):
                start_char = offsets[i][0]
                end_char = offsets[i][1]
                j = i + 1
                while j < len(tags) and tags[j] == f"I-{label}":
                    end_char = offsets[j][1]
                    j += 1
                spans.append({"start": start_char, "end": end_char, "label": label})
                i = j
            else:
                i += 1
    spans.sort(key=lambda s: (s["start"], s["end"]))
    return spans


def spans_equal(a: Dict, b: Dict) -> bool:
    return a["start"] == b["start"] and a["end"] == b["end"] and a["label"] == b["label"]


if __name__ == "__main__":
    # quick self-test / round-trip check
    text = ('This Agreement is entered into as of March 24, 2019, by and between '
            'Acme Corporation, and Silverline Holdings Ltd.')
    entities = [
        {"start": 0, "end": 105, "label": "TERM_CLAUSE"},
        {"start": 38, "end": 52, "label": "DATE"},
        {"start": 71, "end": 87, "label": "PARTY"},
        {"start": 93, "end": 105, "label": "PARTY"},
    ]
    tokens, offsets = tokenize_with_offsets(text)
    _, channels = spans_to_multichannel_bio(text, entities)
    decoded = multichannel_bio_to_spans(tokens, offsets, channels)

    print("Tokens:", tokens)
    print("\nChannels:")
    for lab, tags in channels.items():
        if any(t != "O" for t in tags):
            print(f"  {lab}: {tags}")

    print("\nOriginal spans (sorted):", sorted(entities, key=lambda s: (s["start"], s["label"])))
    print("Decoded spans:          ", decoded)
