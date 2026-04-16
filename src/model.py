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
    

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()

        assert d_model % nhead == 0, "d_model must bed divisible by nhead"

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        """
        x:              [B, L, d_model]
        attn_mask:      [B, 1, 1, L] or None
        return:
            output          [B, L, d_model]
            attn_weights:   [B, nhead, L, L]
        """
        B, L, _ = x.shape

        # 1) 先得到 Q, K, V
        q = self.q_proj(x)  # [B, L, d_model]
        k = self.k_proj(x)  # [B, L, d_model]
        v = self.v_proj(x)  # [B, L, d_model]

        # 2) 拆成多头
        q = q.view(B, L, self.nhead, self.head_dim).transpose(1, 2) # [B, nhead, L, head_dim]
        k = k.view(B, L, self.nhead, self.head_dim).transpose(1, 2) # [B, nhead, L, head_dim]
        v = v.view(B, L, self.nhead, self.head_dim).transpose(1, 2) # [B, nhead, L, head_dim]

        # 3) 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)    # [B, nhead, L, L]

        # 4) 如果有 mask, 就把不该看的位置设成很小
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask==0, float("-inf"))

        # 5) softmax 得到注意力权重
        attn_weights = torch.softmax(scores, dim=-1) # [B, nhead, L, L]
        attn_weights = self.dropout(attn_weights)

        # 6) 用权重加权求和 V
        context = torch.matmul(attn_weights, v) # [B, nhead, L, head_dim]

        # 7) 多头拼回去
        context = context.transpose(1, 2).contiguous()  # [B, L, nhead, head_dim]
        context = context.view(B, L, self.d_model)      # [B, L, d_model]

        # 8) 输出线性层
        output = self.out_proj(context)     # [B, L, d_model]

        return output, attn_weights
    

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, dim_feedforward, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

    def forward(self, x):
        """
        x:      [B, L, d_model]
        output: [B, L, d_model]
        """
        x = self.linear1(x)     # [B, L, dim_feedforward]
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)     # [B, L, d_model]
        return x
    

class EncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()

        self.self_attn = MultiHeadSelfAttention(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.ffn = PositionwiseFeedForward(
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )

    def forward(self, x, attn_mask=None):
        """
        x:          [B, L, d_model]
        attn_mask:  [B, 1, 1, L] or None
        return:
            x:              [B, L, d_model]
            attn_weights:   [B, nhead, L, L]
        """
        # 1) Self-Attention 子层
        attn_output, attn_weights = self.self_attn(x, attn_mask=attn_mask)
        x = x + self.dropout1(attn_output)
        x = self.norm1(x)

        # 2) Feed Forward 子层
        ffn_output = self.ffn(x)
        x = x + self.dropout2(ffn_output)
        x = self.norm2(x)

        return x, attn_weights
    

class TransformerEncoder(nn.Module):
    def __init__(self, num_layers, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, attn_mask=None):
        """
        x:          [B, L, d_model]
        attn_mask:  [B, 1, 1, L] or None
        return:
            x: [B, L, d_model]
        """
        for layer in self.layers:
            x, _ = layer(x, attn_mask=attn_mask)
        return x
    

class TextClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        max_len,
        d_model,
        nhead,
        num_layers,
        dim_feedforward,
        num_classes,
        pad_idx,
        dropout=0.1
    ):
        super().__init__()

        self.pad_idx = pad_idx

        self.input_embedding = InputEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_len=max_len,
            dropout=dropout
        )

        self.encoder = TransformerEncoder(
            num_layers=num_layers,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def make_padding_mask(self, input_ids):
        """
        input_ids:  [B, L]
        return:     [B, 1, 1, L]
        """
        mask = (input_ids != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return mask
    
    def masked_mean_pooling(self, x, input_ids):
        """
        x:          [B, L, d_model]
        input_ids:  [B, L]
        return:     [B, d_model]
        """
        mask = (input_ids != self.pad_idx).unsqueeze(-1).float()    # [B, L, 1]

        x = x * mask    # [B, L, d_model]

        sum_x = x.sum(dim=1)    # [B, d_model]
        valid_token_count = mask.sum(dim=1) #[B, 1]

        pooled = sum_x / valid_token_count.clamp(min=1e-9)
        return pooled
    
    def forward(self, input_ids):
        """
        input_ids:  [B, L]
        return:     [B, num_classes]
        """
        attn_mask = self.make_padding_mask(input_ids)   # [B, 1, 1, L]

        x = self.input_embedding(input_ids)             # [B, L, d_model]
        x = self.encoder(x, attn_mask=attn_mask)        # [B, L, d_model]

        x = self.masked_mean_pooling(x, input_ids)      # [B, d_model]
        x = self.dropout(x)

        logits = self.classifier(x)                     # [B, num_classes]
        return logits