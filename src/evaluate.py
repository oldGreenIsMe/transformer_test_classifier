import os
import csv
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from vocab import Vocab
from dataset import TextClassificationDataset, tokenize
from model import TextClassifier


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_ag_news_csv(data_dir=".data/ag_news_csv"):
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"train.csv not found: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"test.csv not found: {test_path}")

    train_texts = []
    train_labels = []
    test_texts = []
    test_labels = []

    with open(train_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            label = int(row[0]) - 1
            title = row[1]
            description = row[2]
            text = title + " " + description

            train_texts.append(text)
            train_labels.append(label)

    with open(test_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            label = int(row[0]) - 1
            title = row[1]
            description = row[2]
            text = title + " " + description

            test_texts.append(text)
            test_labels.append(label)

    return train_texts, train_labels, test_texts, test_labels


def build_vocab_from_texts(texts, cfg):
    tokenized_texts = [tokenize(text) for text in texts]

    vocab = Vocab(
        max_size=cfg.max_vocab_size,
        specials=[cfg.pad_token, cfg.unk_token]
    )
    vocab.build(tokenized_texts)

    return vocab


def create_test_dataloader(cfg, vocab, test_texts, test_labels):
    pad_idx = vocab.token_to_idx[cfg.pad_token]

    test_dataset = TextClassificationDataset(
        texts=test_texts,
        labels=test_labels,
        vocab=vocab,
        max_len=cfg.max_seq_len,
        pad_idx=pad_idx
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False
    )

    return test_loader


def evaluate(model, dataloader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="Evaluating", leave=False)

        for input_ids, labels in progress_bar:
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            logits = model(input_ids)            # [B, num_classes]
            loss = criterion(logits, labels)     # scalar

            preds = logits.argmax(dim=1)         # [B]

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (preds == labels).sum().item()
            total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    return avg_loss, avg_acc


def main():
    cfg = Config()
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    checkpoint_path = "checkpoints/best_model.pth"
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    train_texts, train_labels, test_texts, test_labels = load_ag_news_csv()

    vocab = build_vocab_from_texts(train_texts, cfg)
    print("Vocab size:", len(vocab))

    test_loader = create_test_dataloader(cfg, vocab, test_texts, test_labels)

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
    print(f"Loaded checkpoint from: {checkpoint_path}")

    criterion = nn.CrossEntropyLoss()

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Acc: {test_acc:.4f}")


if __name__ == "__main__":
    main()