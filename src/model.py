import math
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model
        )
        self.d_model = d_model

    def forward(self, input_ids):
        """
        input_ids: [B, L]
        output:    [B, L, d_model]
        """
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        return x
    

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)  # [L, d_model]

        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) # [L, 1]

        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )   # [d_model/2]

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0) # [1, L, d_model]

        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x:      [B, L, d_model]
        output: [B, L, d_model]
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x
    

class InputEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_len, dropout=0.1):
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids):
        """
        input_ids:      [B, L]
        output:         [B, L, d_model]
        """
        x = self.token_embedding(input_ids)
        x = self.positional_encoding(x)
        x = self.dropout(x)
        return x
    

