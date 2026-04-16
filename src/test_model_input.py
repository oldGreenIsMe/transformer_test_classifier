import torch

from config import Config
from model import InputEmbedding


def main():
    cfg = Config()

    vocab_size = 20000
    model = InputEmbedding(
        vocab_size=vocab_size,
        d_model=cfg.d_model,
        max_len=cfg.max_seq_len,
        dropout=cfg.dropout
    )

    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(cfg.batch_size, cfg.max_seq_len)
    )   # [B, L]

    print("input_ids shape", input_ids.shape)

    x = model(input_ids)

    print("output shape:", x.shape)
    print("output dtype:", x.dtype)


if __name__ == "__main__":
    main()