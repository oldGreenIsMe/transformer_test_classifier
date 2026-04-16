import os
import csv
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from config import Config
from vocab import Vocab
from dataset import TextClassificationDataset, tokenize
from model import TextClassifier
import matplotlib.pyplot as plt


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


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


def create_dataloaders(cfg, vocab):
    train_texts, train_labels, test_texts, test_labels = load_ag_news_csv()

    full_train_dataset = TextClassificationDataset(
        texts=train_texts,
        labels=train_labels,
        vocab=vocab,
        max_len=cfg.max_seq_len,
        pad_idx=vocab.token_to_idx[cfg.pad_token]
    )

    test_dataset = TextClassificationDataset(
        texts=test_texts,
        labels=test_labels,
        vocab=vocab,
        max_len=cfg.max_seq_len,
        pad_idx=vocab.token_to_idx[cfg.pad_token]
    )

    train_size = int(0.9 * len(full_train_dataset))
    valid_size = len(full_train_dataset) - train_size

    train_dataset, valid_dataset = random_split(
        full_train_dataset,
        [train_size, valid_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=cfg.batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False
    )

    return train_loader, valid_loader, test_loader


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress_bar = tqdm(dataloader, desc="Training", leave=False)

    for input_ids, labels in progress_bar:
        input_ids = input_ids.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(input_ids)               # [B, num_classes]
        loss = criterion(logits, labels)        # scalar

        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=1)            # [B]

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (preds == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    return avg_loss, avg_acc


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

            logits = model(input_ids)             # [B, num_classes]
            loss = criterion(logits, labels)

            preds = logits.argmax(dim=1)          # [B]

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (preds == labels).sum().item()
            total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    return avg_loss, avg_acc


def plot_training_curves(train_losses, valid_losses, train_accs, valid_accs):
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 6))

    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, valid_losses, label="Valid Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig("checkpoints/loss_curve.png")
    plt.close()

    plt.figure(figsize=(8, 6))

    plt.plot(epochs, train_accs, label="Train Acc")
    plt.plot(epochs, valid_accs, label="Valid Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)

    plt.savefig("checkpoints/accuracy_curve.png")
    plt.close()

    print("Training curves saved:")
    print("  checkpoints/loss_curve.png")
    print("  checkpoints/accuracy_curve.png")


def main():
    cfg = Config()
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 建立 vocab
    train_texts, train_labels, _, _ = load_ag_news_csv()
    vocab = build_vocab_from_texts(train_texts, cfg)

    print("Vocab size:", len(vocab))

    train_loader, valid_loader, test_loader = create_dataloaders(cfg, vocab)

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

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    os.makedirs("checkpoints", exist_ok=True)

    best_valid_acc = 0.0

    train_losses = []
    valid_losses = []
    train_accs = []
    valid_accs = []

    for epoch in range(cfg.num_epochs):
        print(f"\nEpoch [{epoch + 1}/{cfg.num_epochs}]")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        valid_loss, valid_acc = evaluate(
            model, valid_loader, criterion, device
        )

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Valid Loss: {valid_loss:.4f} | Valid Acc: {valid_acc:.4f}")

        train_losses.append(train_loss)
        valid_losses.append(valid_loss)
        train_accs.append(train_acc)
        valid_accs.append(valid_acc)

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            torch.save(model.state_dict(), "checkpoints/best_model.pth")
            print("Best model saved.")

    best_model_path = "checkpoints/best_model.pth"
    model.load_state_dict(torch.load(best_model_path, map_location=device))

    plot_training_curves(
        train_losses,
        valid_losses,
        train_accs,
        valid_accs
    )
    
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nFinal Test Loss: {test_loss:.4f} | Final Test Acc: {test_acc:.4f}")


if __name__ == "__main__":
    main()