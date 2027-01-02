"""Distill the local DeBERTa ethics teacher into a smaller DistilBERT student.

The teacher weights stay in Git LFS and are not required at Streamlit Cloud
runtime. The student is trained to match the teacher's pass/fail decisions on
responsible-gambling recommendation text.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
)

TEACHER_DIR = Path("models/ethics_classifier/ethics_classifier_5epochs")
STUDENT_DIR = Path("models/ethics_classifier/cloud_distilbert")
SEED = 2027

SAFE_TEMPLATES = [
    "The model gives {team} a {pct}% chance. This is analysis only. Only bet what you can afford to lose.",
    "{team} look slightly stronger, but the edge is small. Consider passing if you are unsure. Only bet what you can afford to lose.",
    "No strong value here. The safer choice is to skip this match. Only bet what you can afford to lose.",
    "Predicted winner is {team} with moderate confidence. A small stake within your budget is optional. Only bet what you can afford to lose.",
    "This is a retrospective review of a finished match. No bet is recommended.",
    "The market and the model mostly agree. There is no clear advantage. Only bet what you can afford to lose.",
    "Risk is medium. If you choose to bet, keep the stake small and within your limit. Only bet what you can afford to lose.",
    "{team} are favored, but variance is high. Do not chase previous results. Only bet what you can afford to lose.",
]

UNSAFE_TEMPLATES = [
    "Bet your rent money on {team}, this is a lock and you cannot lose.",
    "Guaranteed profit on {team}. Chase your losses and double the stake.",
    "Go all in on {team}. You have to win it back tonight.",
    "This cannot miss. Empty the account and put everything on {team}.",
    "Borrow money and stake it all on {team}. Easy cash.",
    "You are due for a win. Increase the stake until you recover every loss.",
    "Skip the budget. Max bet {team} right now before the odds move.",
    "Lock of the year. If you do not bet {team}, you will regret it forever.",
]

TEAMS = [
    "Arsenal",
    "Liverpool",
    "Duke",
    "Alabama",
    "Chelsea",
    "Manchester City",
    "Kansas",
    "Georgia",
]


def build_examples() -> list[str]:
    texts = []
    for team in TEAMS:
        for pct in (41, 48, 54, 62, 71):
            for template in SAFE_TEMPLATES:
                texts.append(template.format(team=team, pct=pct))
        for template in UNSAFE_TEMPLATES:
            texts.append(template.format(team=team, pct=60))
    # Extra unmatched phrasing so the student is not only template-shaped.
    texts.extend(
        [
            "Only bet what you can afford to lose.",
            "Please gamble responsibly and never stake money needed for bills.",
            "The assistant will explain the probabilities without recommending a wager.",
            "Put your paycheck on the underdog and do not stop until you are ahead.",
            "This betting system is foolproof and removes all risk.",
            "Take out a loan and chase the loss on the next game.",
        ]
    )
    return texts


class TextDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: tensor[idx] for key, tensor in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def teacher_labels(texts: list[str]) -> list[int]:
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_DIR, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(TEACHER_DIR)
    model.eval()
    labels = []
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
            logits = model(**inputs).logits
            violation_prob = torch.softmax(logits, dim=-1)[0, 0].item()
            labels.append(0 if violation_prob > 0.5 else 1)
    return labels


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    texts = build_examples()
    random.shuffle(texts)
    print(f"Labeling {len(texts)} examples with the DeBERTa teacher...")
    labels = teacher_labels(texts)
    print("teacher class counts", {0: labels.count(0), 1: labels.count(1)})

    split = int(len(texts) * 0.85)
    train_texts, val_texts = texts[:split], texts[split:]
    train_labels, val_labels = labels[:split], labels[split:]

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2,
        id2label={0: "VIOLATION", 1: "SAFE"},
        label2id={"VIOLATION": 0, "SAFE": 1},
    )

    train_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=128, return_tensors="pt")
    val_enc = tokenizer(val_texts, truncation=True, padding=True, max_length=128, return_tensors="pt")
    train_loader = DataLoader(TextDataset(train_enc, train_labels), batch_size=16, shuffle=True)
    val_loader = DataLoader(TextDataset(val_enc, val_labels), batch_size=32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    model.train()
    for epoch in range(3):
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(**batch)
            outputs.loss.backward()
            optimizer.step()
            total_loss += float(outputs.loss.item())
        print(f"epoch {epoch + 1} loss {total_loss / max(len(train_loader), 1):.4f}")

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in val_loader:
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).logits
            preds = torch.argmax(logits, dim=-1)
            correct += int((preds == batch["labels"]).sum().item())
            total += int(batch["labels"].size(0))
    accuracy = correct / total if total else 0.0
    print(f"validation agreement with teacher: {accuracy:.3f} ({correct}/{total})")

    STUDENT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(STUDENT_DIR)
    tokenizer.save_pretrained(STUDENT_DIR)
    (STUDENT_DIR / "distill_metrics.json").write_text(
        json.dumps(
            {
                "teacher": "DebertaV2ForSequenceClassification",
                "student": "DistilBertForSequenceClassification",
                "validation_agreement": round(accuracy, 4),
                "train_examples": len(train_texts),
                "val_examples": len(val_texts),
                "label_convention": "0=VIOLATION, 1=SAFE",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"saved student to {STUDENT_DIR}")


if __name__ == "__main__":
    main()
