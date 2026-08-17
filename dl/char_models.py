"""
char_models.py
--------------
Two character-level deep learning architectures for URL phishing
classification, both operating directly on the raw character sequence
(no hand-crafted features):

  CharCNN  -- multi-kernel 1D convolutions over character embeddings,
              following the character-level CNN family used for phishing
              URL classification (cf. Aljofey et al., 2020).
  CharBiLSTM -- a bidirectional LSTM baseline over the same embeddings,
                for comparison against the convolutional approach.
"""

import torch
import torch.nn as nn

from dataset_url import VOCAB_SIZE, PAD_IDX


class CharCNN(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=32, num_filters=64,
                 kernel_sizes=(3, 4, 5), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, kernel_size=k, padding=k // 2)
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(num_filters * len(kernel_sizes), 64)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x).transpose(1, 2)  # (batch, embed_dim, seq_len)
        pooled = []
        for conv in self.convs:
            c = torch.relu(conv(emb))              # (batch, filters, seq_len)
            p = torch.max(c, dim=2).values          # global max pool -> (batch, filters)
            pooled.append(p)
        h = torch.cat(pooled, dim=1)
        h = self.dropout(h)
        h = self.act(self.fc1(h))
        return self.fc2(h).squeeze(-1)               # (batch,) raw logits


class CharBiLSTM(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=32, hidden_dim=64, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        emb = self.embedding(x)                       # (batch, seq_len, embed_dim)
        out, (h_n, _) = self.lstm(emb)
        # concat final forward/backward hidden states
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)       # (batch, hidden_dim*2)
        h = self.dropout(h)
        h = self.act(self.fc1(h))
        return self.fc2(h).squeeze(-1)


if __name__ == "__main__":
    from dataset_url import encode_url
    batch = torch.stack([encode_url("http://paypal-verify.xyz/login"),
                          encode_url("https://www.google.com")])
    for Model in (CharCNN, CharBiLSTM):
        m = Model()
        out = m(batch)
        n_params = sum(p.numel() for p in m.parameters())
        print(f"{Model.__name__}: output shape {tuple(out.shape)}, params={n_params:,}")
