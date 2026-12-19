"""Le cerveau de l'IA : un mini Transformer (même architecture que GPT, en miniature).

Il lit du texte lettre par lettre et apprend à deviner la lettre suivante.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 104        # nombre de caractères différents
    contexte: int = 256     # combien de lettres l'IA « voit » en même temps
    couches: int = 6        # nombre de blocs Transformer empilés
    tetes: int = 6          # têtes d'attention par bloc
    dim: int = 384          # taille de la représentation de chaque lettre
    dropout: float = 0.2


class Attention(nn.Module):
    """Chaque lettre regarde les lettres précédentes pour décider ce qui compte."""

    def __init__(self, c):
        super().__init__()
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.proj = nn.Linear(c.dim, c.dim, bias=False)
        self.tetes, self.dropout = c.tetes, c.dropout
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.tetes, C // self.tetes).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.drop(self.proj(y.transpose(1, 2).contiguous().view(B, T, C)))


class Bloc(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.dim), nn.LayerNorm(c.dim)
        self.att = Attention(c)
        self.mlp = nn.Sequential(nn.Linear(c.dim, 4 * c.dim, bias=False), nn.GELU(),
                                 nn.Linear(4 * c.dim, c.dim, bias=False), nn.Dropout(c.dropout))

    def forward(self, x):
        x = x + self.att(self.n1(x))
        return x + self.mlp(self.n2(x))


class MiniGPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.lettres = nn.Embedding(c.vocab, c.dim)
        self.positions = nn.Embedding(c.contexte, c.dim)
        self.drop = nn.Dropout(c.dropout)
        self.blocs = nn.ModuleList(Bloc(c) for _ in range(c.couches))
        self.norm = nn.LayerNorm(c.dim)
        self.sortie = nn.Linear(c.dim, c.vocab, bias=False)
        self.sortie.weight = self.lettres.weight  # partage des poids, classique dans GPT
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("mlp.2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.couches))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def parametres(self):
        return sum(p.numel() for p in self.parameters()) - self.positions.weight.numel()

    def forward(self, idx, cibles=None):
        T = idx.size(1)
        x = self.drop(self.lettres(idx) + self.positions(torch.arange(T, device=idx.device)))
        for b in self.blocs:
            x = b(x)
        logits = self.sortie(self.norm(x))
        perte = None if cibles is None else F.cross_entropy(logits.view(-1, logits.size(-1)), cibles.view(-1))
        return logits, perte

    @torch.no_grad()
    def ecrire(self, idx, n, temperature=0.8, top_k=None):
        """Écrit n lettres de plus, une par une."""
        for _ in range(n):
            logits, _ = self(idx[:, -self.c.contexte:])
            logits = logits[:, -1, :] / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, dim=-1), 1)], dim=1)
        return idx
