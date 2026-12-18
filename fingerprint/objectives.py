"""Metric-learning objectives for the fingerprint encoder (plan §3, contrastive / prototypical encoder).

  ce      : cross-entropy on the linear head (default)
  supcon  : CE + w * supervised contrastive loss (Khosla et al. 2020) on a 2-layer projection of the embedding
  proto   : CE + w * prototypical loss (Snell et al. 2017): inside each class-balanced batch, half of every class's
            windows form the prototype, the other half are queries classified by cosine similarity to all prototypes
Both metric losses need several windows of every class in each batch -> ClassBalancedSampler.
The classifier head is still trained (so max-softmax scores remain meaningful); evaluation uses model.embed().
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassBalancedSampler(torch.utils.data.Sampler):
    """Each batch = every class x per_class items drawn (with replacement when needed) from the dataset's train index."""
    def __init__(self, ds, per_class=8, seed=0):
        self.by_class = {}
        for pos, (i, _) in enumerate(ds.index):
            self.by_class.setdefault(ds.c2i[ds.runs[i]['cls']], []).append(pos)
        self.per_class, self.rng = per_class, np.random.default_rng(seed)
        self.n_batches = max(1, len(ds.index) // (per_class * len(self.by_class)))

    def __iter__(self):
        for _ in range(self.n_batches):
            idx = []
            for c, items in self.by_class.items():
                idx += list(self.rng.choice(items, self.per_class, replace=len(items) < self.per_class))
            self.rng.shuffle(idx); yield [int(i) for i in idx]

    def __len__(self):
        return self.n_batches


class ProjectionHead(nn.Module):
    def __init__(self, d, out=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.ReLU(inplace=True), nn.Linear(d, out))

    def forward(self, z):
        return F.normalize(self.net(z), dim=1)


def supcon_loss(z, y, tau=0.1):
    z = F.normalize(z, dim=1); sim = z @ z.t() / tau
    n = len(y); eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    npos = pos.sum(1)
    if (npos > 0).sum() == 0:
        return z.sum() * 0.0
    return -(logp * pos).sum(1)[npos > 0].div(npos[npos > 0]).mean()


def proto_loss(z, y, tau=0.1):
    z = F.normalize(z, dim=1)
    classes = torch.unique(y)
    protos, q_idx, q_lab = [], [], []
    for k, c in enumerate(classes):
        idx = torch.nonzero(y == c).flatten()
        if len(idx) < 2:
            continue
        s, q = idx[: len(idx) // 2], idx[len(idx) // 2:]
        protos.append(F.normalize(z[s].mean(0), dim=0)); q_idx.append(q); q_lab.append(torch.full((len(q),), len(protos) - 1, device=z.device))
    if len(protos) < 2:
        return z.sum() * 0.0
    P = torch.stack(protos); Q = z[torch.cat(q_idx)]
    return F.cross_entropy(Q @ P.t() / tau, torch.cat(q_lab))


def make_train_loader(ds, bs, objective, collate, per_class=8, seed=0):
    if objective == 'ce':
        return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, collate_fn=collate, num_workers=0)
    return torch.utils.data.DataLoader(ds, batch_sampler=ClassBalancedSampler(ds, per_class, seed), collate_fn=collate, num_workers=0)
