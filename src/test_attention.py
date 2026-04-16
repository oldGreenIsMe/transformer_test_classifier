import torch

from config import Config
from model import MultiHeadSelfAttention


def main():
    cfg = Config()

    attention = MultiHeadSelfAttention(
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        dropout=cfg.dropout
    )

    x = torch.randn(cfg.batch_size, cfg.max_seq_len, cfg.d_model)

    print("input x shape:", x.shape)

    output, attn_weights = attention(x)

    print("output shape:", output.shape)
    print("attn_weights shape:", attn_weights.shape)


if __name__ == "__main__":
    main()