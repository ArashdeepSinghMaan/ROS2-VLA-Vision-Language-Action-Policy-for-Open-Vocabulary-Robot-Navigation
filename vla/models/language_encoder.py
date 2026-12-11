"""Word + hashed character-trigram language encoder.

Each word embedding = word-vocab embedding (UNK for unseen words) + mean of hashed
char-trigram embeddings, so unseen-but-similar words ("staircase" vs "stairs") still
share sub-word features. A stand-in for a pretrained VLM text tower, which could not
be downloaded in the environment used for the reported experiments.
"""
import re
import zlib

import numpy as np
import torch
import torch.nn as nn

MAX_TOKENS = 20
N_BUCKETS = 2048
MAX_TRIGRAMS = 12


class Tokenizer:
    def __init__(self, vocab):
        self.itos = ["<pad>", "<unk>"] + list(vocab)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @staticmethod
    def words(text):
        return re.findall(r"[a-z]+", text.lower())[:MAX_TOKENS]

    @staticmethod
    def trigrams(w):
        w = f"#{w}#"
        return [zlib.crc32(w[i:i + 3].encode()) % (N_BUCKETS - 1) + 1 for i in range(len(w) - 2)][:MAX_TRIGRAMS]

    def encode(self, text):
        ids = np.zeros(MAX_TOKENS, np.int64)
        tri = np.zeros((MAX_TOKENS, MAX_TRIGRAMS), np.int64)
        for i, w in enumerate(self.words(text)):
            ids[i] = self.stoi.get(w, 1)
            t = self.trigrams(w)
            tri[i, :len(t)] = t
        return ids, tri

    def encode_batch(self, texts):
        out = [self.encode(t) for t in texts]
        return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


class LanguageEncoder(nn.Module):
    def __init__(self, vocab_size, d=96, layers=1):
        super().__init__()
        self.word = nn.Embedding(vocab_size, d, padding_idx=0)
        self.tri = nn.Embedding(N_BUCKETS, d, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, MAX_TOKENS, d) * 0.02)

    def forward(self, ids, tri):
        cnt = (tri > 0).sum(-1, keepdim=True).clamp(min=1)
        x = self.word(ids) + self.tri(tri).sum(2) / cnt
        return x + self.pos, ids == 0  # tokens, padding mask
