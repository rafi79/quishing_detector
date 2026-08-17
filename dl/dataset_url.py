"""
dataset_url.py
---------------
Character-level tokenization of raw URL strings for the CNN/LSTM models.
No hand-crafted features here -- the whole point of this model is to learn
directly from the character sequence, complementing the lexical-feature
classical models in src/url_features.py.
"""

import torch
from torch.utils.data import Dataset

# Fixed vocabulary of characters that actually occur in URLs. Index 0 is
# reserved for padding, index 1 for any out-of-vocabulary character.
_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%"
CHAR2IDX = {c: i + 2 for i, c in enumerate(_CHARS)}
PAD_IDX = 0
UNK_IDX = 1
VOCAB_SIZE = len(_CHARS) + 2
MAX_LEN = 200  # covers the vast majority of real-world URLs


def encode_url(url: str, max_len: int = MAX_LEN) -> torch.Tensor:
    """Convert a URL string into a fixed-length tensor of character indices."""
    url = url.lower().strip()
    # Strip any scheme prefix before encoding. Root cause of a real bug found
    # during testing: 99.97% of the training corpus has no "http(s)://"
    # prefix at all (the raw dataset overwhelmingly stores bare
    # domain/path strings), so a character-level model trained on it never
    # learns what a scheme prefix looks like. Real-world QR codes, however,
    # almost always encode a full "https://..." URL -- so at inference time
    # every input was out-of-distribution purely because of this prefix,
    # independent of whether the URL was actually phishing or not. Stripping
    # the scheme for both training and inference removes this mismatch.
    for prefix in ("https://", "http://"):
        if url.startswith(prefix):
            url = url[len(prefix):]
            break
    url = url[:max_len]
    ids = [CHAR2IDX.get(c, UNK_IDX) for c in url]
    ids = ids + [PAD_IDX] * (max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)


class URLCharDataset(Dataset):
    def __init__(self, urls, labels, weights=None, max_len: int = MAX_LEN):
        self.urls = list(urls)
        self.labels = list(labels)
        self.weights = list(weights) if weights is not None else [1.0] * len(self.urls)
        self.max_len = max_len

    def __len__(self):
        return len(self.urls)

    def __getitem__(self, idx):
        x = encode_url(self.urls[idx], self.max_len)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        w = torch.tensor(self.weights[idx], dtype=torch.float32)
        return x, y, w


if __name__ == "__main__":
    t = encode_url("http://paypal-verify.xyz/login")
    print(t.shape, t[:20])
    print("vocab size:", VOCAB_SIZE)
