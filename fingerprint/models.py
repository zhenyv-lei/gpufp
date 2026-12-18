"""Sequence classifiers for telemetry / probe windows (plan §3).

  cnngru      : our model — 1-D conv front end (local kernel-level texture) -> bidirectional GRU (iteration-level order)
                -> mean+max pooling -> classifier. Lecture 08/09 (CNN) + 10 (GRU, LRCN-style hybrid).
  resnet1d    : ablation — convolution only (1-D ResNet with global pooling).
  bigru       : ablation — recurrence only (avg-pooled input -> 2-layer bi-GRU).
  transformer : reference — conv patch embedding -> 2-layer Transformer encoder -> CLS token.
Every encoder maps (B, C, L) -> (B, D). `Fingerprinter` wraps one encoder per modality and concatenates (late fusion, H3).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin, cout, k, stride, p_drop=0.0):
    return nn.Sequential(nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False), nn.BatchNorm1d(cout), nn.ReLU(inplace=True),
                         nn.Dropout(p_drop) if p_drop > 0 else nn.Identity())


def front_end(cin, width, n_down, p_drop):
    """Conv stack that halves the sequence n_down times (long probe sequences shrink to a few hundred steps)."""
    layers, c = [conv_block(cin, width, 7, 2, p_drop)], width
    for _ in range(n_down - 1):
        layers.append(conv_block(c, c, 5, 2, p_drop))
    return nn.Sequential(*layers)


class CNNGRU(nn.Module):
    def __init__(self, cin, seq_len, width=64, hidden=128, p_drop=0.2):
        super().__init__()
        n_down = max(1, min(5, int(torch.log2(torch.tensor(max(2.0, seq_len / 32.0))).item()) + 1))
        self.fe = front_end(cin, width, n_down, p_drop)
        self.gru = nn.GRU(width, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.out_dim = 4 * hidden

    def forward(self, x):
        h = self.fe(x).transpose(1, 2)                      # (B, T, width)
        h, _ = self.gru(h)                                  # (B, T, 2*hidden)
        return torch.cat([h.mean(1), h.amax(1)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 5, stride=stride, padding=2, bias=False); self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 5, padding=2, bias=False); self.b2 = nn.BatchNorm1d(cout)
        self.sc = nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm1d(cout)) if (stride != 1 or cin != cout) else nn.Identity()

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + self.sc(x))


class ResNet1D(nn.Module):
    def __init__(self, cin, seq_len, width=64, p_drop=0.2):
        super().__init__()
        self.stem = conv_block(cin, width, 7, 2)
        self.stages = nn.Sequential(ResBlock(width, width, 1), ResBlock(width, 2 * width, 2), ResBlock(2 * width, 2 * width, 1),
                                    ResBlock(2 * width, 4 * width, 2), ResBlock(4 * width, 4 * width, 1))
        self.drop = nn.Dropout(p_drop)
        self.out_dim = 8 * width

    def forward(self, x):
        h = self.stages(self.stem(x))
        return self.drop(torch.cat([h.mean(2), h.amax(2)], dim=1))


class BiGRU(nn.Module):
    def __init__(self, cin, seq_len, hidden=128, p_drop=0.2, max_steps=256):
        super().__init__()
        self.pool = max(1, seq_len // max_steps)
        self.gru = nn.GRU(cin, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=p_drop)
        self.out_dim = 4 * hidden

    def forward(self, x):
        if self.pool > 1:
            x = F.avg_pool1d(x, self.pool)
        h, _ = self.gru(x.transpose(1, 2))
        return torch.cat([h.mean(1), h.amax(1)], dim=1)


class TransformerEnc(nn.Module):
    def __init__(self, cin, seq_len, d=128, heads=4, layers=2, p_drop=0.2, max_tokens=128):
        super().__init__()
        patch = max(1, -(-seq_len // max_tokens))           # ceil so that tokens <= max_tokens
        self.embed = nn.Conv1d(cin, d, patch, stride=patch)
        n_tok = -(-seq_len // patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, d)); self.pos = nn.Parameter(torch.zeros(1, n_tok + 1, d))
        nn.init.trunc_normal_(self.pos, std=0.02); nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=p_drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.out_dim = d

    def forward(self, x):
        h = self.embed(x).transpose(1, 2)                   # (B, T, d)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], dim=1) + self.pos[:, :h.shape[1] + 1]
        return self.norm(self.enc(h)[:, 0])


ENCODERS = {'cnngru': CNNGRU, 'resnet1d': ResNet1D, 'bigru': BiGRU, 'transformer': TransformerEnc}


class Fingerprinter(nn.Module):
    """One encoder per modality, late fusion by concatenation, linear classifier. Also exposes the embedding (open-set later)."""
    def __init__(self, arch, modalities, n_classes, p_drop=0.3, enc_kwargs=None):
        super().__init__()
        enc_kwargs = enc_kwargs or {}
        self.encs = nn.ModuleList([ENCODERS[arch](c, L, **enc_kwargs) for (c, L) in modalities])
        d = sum(e.out_dim for e in self.encs)
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(d, n_classes))

    def embed(self, xs):
        return torch.cat([e(x) for e, x in zip(self.encs, xs)], dim=1)

    def forward(self, xs):
        return self.head(self.embed(xs))
