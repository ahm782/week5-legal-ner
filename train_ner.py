"""
Week 5 - NER for Legal Documents
Fine-tunes a pretrained transformer encoder (default: bert-base-cased)
with the multi-channel token-classification head from model.py, on
the synthetic legal-contract dataset from generate_data.py.

Run (needs internet access + ideally a GPU):
    python generate_data.py
    python train_ner.py --epochs 5 --encoder bert-base-cased

This environment cannot reach the Hugging Face Hub, so this script is
provided complete and ready-to-run in a normal ML environment (local
GPU box, Colab, SageMaker, etc.) but was not executed end-to-end here.
The data pipeline, tagging scheme, and evaluation logic (data_utils.py,
evaluate.py) WERE tested locally without needing the pretrained weights.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from data_utils import LABELS, spans_to_multichannel_bio
from model import MultiChannelNERModel, BIO_CLASSES

HERE = Path(__file__).parent
TAG2ID = {t: i for i, t in enumerate(BIO_CLASSES)}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


class LegalNERDataset(Dataset):
    """
    Converts each (text, entities) example into subword-tokenized
    input_ids/attention_mask plus per-channel O/B/I labels, aligned
    to subwords via the tokenizer's offset mapping (subwords inside a
    word inherit the word's tag, first subword gets B/I, rest get I,
    special tokens get -100 so they're ignored by the loss).
    """
    def __init__(self, examples, tokenizer, max_length=160):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        text, entities = ex["text"], ex["entities"]

        enc = self.tokenizer(text, return_offsets_mapping=True, truncation=True,
                              max_length=self.max_length, padding="max_length")
        offsets = enc.pop("offset_mapping")

        channel_labels = {lab: [-100] * len(offsets) for lab in LABELS}
        for lab in LABELS:
            for i, (s, e) in enumerate(offsets):
                if s == e:  # special token ([CLS]/[SEP]/pad)
                    continue
                channel_labels[lab][i] = TAG2ID["O"]

        for ent in entities:
            lab = ent["label"]
            if lab not in LABELS:
                continue
            first = True
            for i, (s, e) in enumerate(offsets):
                if s == e:
                    continue
                if e > ent["start"] and s < ent["end"]:
                    channel_labels[lab][i] = TAG2ID["B"] if first else TAG2ID["I"]
                    first = False

        item = {k: torch.tensor(v) for k, v in enc.items()}
        item["channel_labels"] = {lab: torch.tensor(v) for lab, v in channel_labels.items()}
        return item


def collate(batch):
    out = {"input_ids": torch.stack([b["input_ids"] for b in batch]),
           "attention_mask": torch.stack([b["attention_mask"] for b in batch])}
    out["channel_labels"] = {
        lab: torch.stack([b["channel_labels"][lab] for b in batch]) for lab in LABELS
    }
    return out


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    model = MultiChannelNERModel(args.encoder, LABELS).to(device)

    train_examples = load_jsonl(HERE / "data" / "train.jsonl")
    dev_examples = load_jsonl(HERE / "data" / "dev.jsonl")
    train_ds = LegalNERDataset(train_examples, tokenizer)
    dev_ds = LegalNERDataset(dev_examples, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps),
                                                 num_training_steps=total_steps)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            channel_labels = {k: v.to(device) for k, v in batch["channel_labels"].items()}

            optimizer.zero_grad()
            out = model(input_ids, attn, channel_labels)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += out["loss"].item()

        val_loss = evaluate_loss(model, dev_loader, device)
        print(f"Epoch {epoch+1}/{args.epochs} | train_loss={total_loss/len(train_loader):.4f} "
              f"| val_loss={val_loss:.4f}")

    ckpt_dir = HERE / "model" / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / "pytorch_model.bin")
    tokenizer.save_pretrained(ckpt_dir)
    with open(ckpt_dir / "config.json", "w") as f:
        json.dump({"encoder": args.encoder, "labels": LABELS}, f, indent=2)
    print(f"Saved checkpoint -> {ckpt_dir}")


@torch.no_grad()
def evaluate_loss(model, loader, device):
    model.eval()
    total = 0.0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        channel_labels = {k: v.to(device) for k, v in batch["channel_labels"].items()}
        out = model(input_ids, attn, channel_labels)
        total += out["loss"].item()
    return total / max(1, len(loader))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="bert-base-cased")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()
    train(args)
