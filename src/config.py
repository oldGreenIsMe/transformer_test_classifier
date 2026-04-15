from dataclasses import dataclass


@dataclass
class Config:
    # data
    max_vocab_size: int = 20000
    max_seq_len: int = 128
    batch_size: int = 64

    # model
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.1
    num_classes: int =4

    # train
    lr: float = 1e-3
    num_epochs: int = 10

    # special tokens
    pad_token: str = "<PAD>"
    unk_token: str = "<UNK>"