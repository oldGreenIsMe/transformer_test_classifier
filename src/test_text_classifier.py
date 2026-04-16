import torch

from config import Config
from model import TextClassifier


def main():
    cfg = Config()

    vocab_size = 20000
    pad_idx = 0

    model = TextClassifier(
        vocab_size=vocab_size,
        max_len=cfg.max_seq_len,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        num_classes=cfg.num_classes,
        pad_idx=pad_idx,
        dropout=cfg.dropout
    )

    input_ids = torch.randint(
        low=1,
        high=vocab_size,
        size=(cfg.batch_size, cfg.max_seq_len)
    )

    # 手动把后半部分位置设成PAD， 模拟真实情况
    input_ids[:, 100:] = pad_idx

    print("input_ids shape:", input_ids.shape)

    logits = model(input_ids)

    print("logits shape:", logits.shape)
    print("logits dtype:", logits.dtype)


if __name__ == "__main__":
    main()