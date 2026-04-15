import re
import torch
from torch.utils.data import Dataset


def tokenize(text: str):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    return tokens


def pad_or_truncate(token_ids, max_len, pad_idx):
    if len(token_ids) < max_len:
        token_ids = token_ids + [pad_idx] * (max_len - len(token_ids))
    else:
        token_ids = token_ids[:max_len]
    return token_ids
    

class TextClassificationDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len, pad_idx):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
        self.pad_idx = pad_idx

    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        tokens = tokenize(text)
        token_ids = self.vocab.encode(tokens)
        token_ids = pad_or_truncate(token_ids, self.max_len, self.pad_idx)

        input_ids = torch.tensor(token_ids, dtype=torch.long)
        label = torch.tensor(label, dtype=torch.long)

        return input_ids, label