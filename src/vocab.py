from collections import Counter


class Vocab:
    def __init__(self, max_size, min_freq=1, specials=None):
        if specials is None:
            specials = ["<PAD>", "<UNK>"]

        self.max_size = max_size
        self.min_freq = min_freq
        self.specials = specials

        self.token_to_idx = {}
        self.idx_to_token = {}

    def build(self, texts):
        counter = Counter()
        for tokens in texts:
            counter.update(tokens)

        sorted_tokens = sorted(
            [item for item in counter.items() if item[1] >= self.min_freq],
            key=lambda x: (-x[1], x[0])
        )

        all_tokens = list(self.specials)
        all_tokens += [token for token, _ in sorted_tokens]

        if self.max_size is not None:
            all_tokens = all_tokens[:self.max_size]

        self.token_to_idx = {token: idx for idx, token in enumerate(all_tokens)}
        self.idx_to_token = {idx: token for token, idx in self.token_to_idx.items()}

    def encode(self, tokens):
        unk_idx = self.token_to_idx["<UNK>"]
        return [self.token_to_idx.get(token, unk_idx) for token in tokens]
    
    def decode(self, indices):
        return [self.idx_to_token.get(idx, "<UNK>") for idx in indices]
    
    def __len__(self):
        return len(self.token_to_idx)
    
    