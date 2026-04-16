import os
import csv
import random

import torch

from config import Config
from vocab import Vocab
from dataset import tokenize
from model import TextClassifier


LABEL_MAP = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_train_texts(data_dir=".data/ag_news_csv"):
    train_path = os.path.join(data_dir, "train.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"train.csv not found: {train_path}")

    train_texts = []

    with open(train_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            title = row[1]
            description = row[2]
            text = title + " " + description
            train_texts.append(text)

    return train_texts


def build_vocab_from_texts(texts, cfg):
    tokenized_texts = [tokenize(text) for text in texts]

    vocab = Vocab(
        max_size=cfg.max_vocab_size,
        specials=[cfg.pad_token, cfg.unk_token]
    )
    vocab.build(tokenized_texts)

    return vocab


def preprocess_text(text, vocab, cfg):
    """
    text: str
    return: input_ids [1, L]
    """
    tokens = tokenize(text)

    input_ids = [
        vocab.token_to_idx.get(token, vocab.token_to_idx[cfg.unk_token])
        for token in tokens
    ]

    # 截断
    input_ids = input_ids[:cfg.max_seq_len]

    # padding
    pad_idx = vocab.token_to_idx[cfg.pad_token]
    if len(input_ids) < cfg.max_seq_len:
        input_ids += [pad_idx] * (cfg.max_seq_len - len(input_ids))

    input_ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)

    return input_ids


def predict(model, text, vocab, cfg, device):
    model.eval()

    input_ids = preprocess_text(text, vocab, cfg).to(device)

    with torch.no_grad():
        logits = model(input_ids)               # [1, 4]
        probs = torch.softmax(logits, dim=1)    # [1, 4]

        pred_idx = probs.argmax(dim=1).item()
        confidence = probs[0, pred_idx].item()

    return pred_idx, confidence, probs.squeeze(0)


def main():
    cfg = Config()
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    checkpoint_path = "checkpoints/best_model.pth"
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    train_texts = load_train_texts()
    vocab = build_vocab_from_texts(train_texts, cfg)

    pad_idx = vocab.token_to_idx[cfg.pad_token]

    model = TextClassifier(
        vocab_size=len(vocab),
        max_len=cfg.max_seq_len,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        num_classes=cfg.num_classes,
        pad_idx=pad_idx,
        dropout=cfg.dropout
    ).to(device)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    print("Model loaded successfully.\n")

    while True:
        text = input("Enter news text (or type 'quit'): ")

        if text.lower() == "quit":
            break

        pred_idx, confidence, probs = predict(
            model, text, vocab, cfg, device
        )

        print("\nPrediction Result")
        print("-" * 30)
        print(f"Predicted class: {LABEL_MAP[pred_idx]}")
        print(f"Confidence: {confidence * 100:.2f}%")
        print("Class probabilities:")

        for i, prob in enumerate(probs):
            print(f"  {LABEL_MAP[i]}: {prob.item() * 100:.2f}%")

        print()


if __name__ == "__main__":
    main()