import os
import csv
from torch.utils.data import DataLoader
from torchtext.datasets import AG_NEWS

from config import Config
from vocab import Vocab
from dataset import TextClassificationDataset, tokenize


def load_ag_news(data_dir=".data/ag_news_csv"):
    data_root = ".data"

    if not os.path.exists(data_root):
        os.makedirs(data_root)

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
    
    # 读取 train.csv
    with open(train_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            # AG_NEWS 的每一行通常是:
            # [label, title, description]
            label = int(row[0]) - 1
            title = row[1]
            description = row[2]

            text = title + " " + description

            train_labels.append(label)
            train_texts.append(text)

    # 读取 test.csv
    with open(test_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            label = int(row[0]) - 1
            title = row[1]
            description = row[2]

            text = title + " " + description

            test_labels.append(label)
            test_texts.append(text)

    return train_texts, train_labels, test_texts, test_labels


def main():
    cfg = Config()

    train_texts, train_labels, test_texts, test_labels = load_ag_news()

    print("number of train samples:", len(train_texts))
    print("number of test samples:", len(test_texts))
    print("sample raw text:", train_texts[0][:200])
    print("sample raw label:", train_labels[0])

     # 1. 先把训练集文本做分词
    tokenized_texts = [tokenize(text) for text in train_texts]

    # 2. 建词表
    vocab = Vocab(
        max_size=cfg.max_vocab_size,
        specials=[cfg.pad_token, cfg.unk_token]
    )
    vocab.build(tokenized_texts)

    # 3. 找到 PAD 的索引
    pad_idx = vocab.token_to_idx[cfg.pad_token]

    # 4. 构建数据集
    train_dataset = TextClassificationDataset(
        texts=train_texts,
        labels=train_labels,
        vocab=vocab,
        max_len=cfg.max_seq_len,
        pad_idx=pad_idx
    )

     # 5. 构建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True
    )

    # 6. 取一个 batch 看看形状
    batch = next(iter(train_loader))
    input_ids, labels = batch


    print("input_ids shape:", input_ids.shape)   # [B, L]
    print("labels shape:", labels.shape)         # [B]

    print("sample input_ids:", input_ids[0][:20])
    print("sample label:", labels[0])

    # 再额外打印一下第一个样本 tokenize 后长度
    sample_tokens = tokenize(train_texts[0])
    print("sample tokens[:20]:", sample_tokens[:20])
    print("sample token count:", len(sample_tokens))


if __name__ == "__main__":
    main()