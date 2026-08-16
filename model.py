"""
Week 5 - NER for Legal Documents
A transformer encoder + multi-channel token-classification head.

Instead of one softmax over BIO tags (which forces exactly one label
per token and can't represent overlaps), this model puts an
independent 3-way (O/B/I) classifier on top of the encoder for EACH
entity type/channel, trained jointly with a summed cross-entropy loss
per channel. That lets a token be, e.g., "B-DATE" and "I-TERM_CLAUSE"
simultaneously.

Requires: torch, transformers (see requirements.txt). Needs internet
access to download the pretrained encoder weights (e.g. from the
Hugging Face Hub) and a GPU for reasonable training speed.
"""
import torch
import torch.nn as nn
from transformers import AutoModel

BIO_CLASSES = ["O", "B", "I"]  # per-channel tag set


class MultiChannelNERModel(nn.Module):
    def __init__(self, encoder_name: str, labels: list, dropout: float = 0.1):
        super().__init__()
        self.labels = labels
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        # one independent 3-class (O/B/I) head per entity-type channel
        self.heads = nn.ModuleDict({
            label: nn.Linear(hidden, len(BIO_CLASSES)) for label in labels
        })

    def forward(self, input_ids, attention_mask, channel_labels: dict = None):
        """
        channel_labels: optional dict {label: LongTensor[batch, seq_len]}
        with values in {0,1,2} for O/B/I (use -100 to ignore padding).
        """
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = self.dropout(out.last_hidden_state)  # [batch, seq, hidden]

        logits = {label: head(hidden) for label, head in self.heads.items()}

        loss = None
        if channel_labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = 0.0
            for label in self.labels:
                l = logits[label]  # [batch, seq, 3]
                t = channel_labels[label]  # [batch, seq]
                loss = loss + loss_fn(l.view(-1, l.size(-1)), t.view(-1))
            loss = loss / len(self.labels)

        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def predict_tags(self, input_ids, attention_mask):
        """Returns dict {label: LongTensor[batch, seq]} of argmax O/B/I ids."""
        self.eval()
        out = self.forward(input_ids, attention_mask)
        return {label: out["logits"][label].argmax(-1) for label in self.labels}
