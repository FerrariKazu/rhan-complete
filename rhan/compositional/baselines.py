"""G12 baselines B0-B4 on identical fixture inputs and equal trained head size.

Every learned baseline uses the same ``SmallHead`` (12 -> 32 -> 7) with the same
optimizer, learning rate, steps and seed.  Only the representation fed to the
head differs:

* B0_trivial_prior   : per-predicate majority class from the training split.
* B1_dense           : frozen scene-level dense features (single view) + slot one-hot.
* B2_multiview_pool  : frozen dense features pooled across views.
* B3_alt_object_centric: alternative object-centric slots built from the same
  frozen dense views (round-robin view-to-slot assignment; a fixture stand-in,
  not slot attention).
* B4_rhan_no_recurrent: RHAN object-centric features with a single pooled pass
  and no cross-object difference interaction.

All of this is harness mechanics on a generated fixture; it is not evidence
for or against any real representation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.errors import ConfigError
from ..core.seed import derive_seed
from .fixture import FEATURE_DIM, PREDICATES, FixtureScene, scene_object_features
from .relation_head import relation_targets

PAIR_DIM = 12
N_VIEWS = 4
DENSE_DIM = 12


class SmallHead(nn.Module):
    """Identical trained head for every learned baseline."""

    def __init__(self, pair_dim: int = PAIR_DIM, hidden_dim: int = 32,
                 n_predicates: int = len(PREDICATES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_predicates),
        )

    def forward(self, pair_feats: torch.Tensor) -> torch.Tensor:
        return self.net(pair_feats)


@dataclass
class MajorityPrior:
    prob: np.ndarray  # (P,)


def _rng(tag: str) -> np.random.Generator:
    return np.random.default_rng(derive_seed("g12-baseline", tag))


def _project(raw: np.ndarray, in_dim: int, tag: str) -> np.ndarray:
    """Fixed, untrained projection to PAIR_DIM so every head has the same size."""
    p = _rng(f"proj:{tag}:{in_dim}").normal(0.0, 1.0 / np.sqrt(max(in_dim, 1)), size=(in_dim, PAIR_DIM))
    return raw.astype(np.float32) @ p.astype(np.float32)


def frozen_dense_views(scene: FixtureScene, dim: int = DENSE_DIM) -> np.ndarray:
    """Frozen dense features for N_VIEWS views: a deterministic projection of the whole scene."""
    feats = scene_object_features(scene)  # (N, FEATURE_DIM); relations never read
    flat = feats.reshape(-1).astype(np.float32)
    p = _rng("dense-encoder").normal(0.0, 1.0 / np.sqrt(max(flat.size, 1)), size=(flat.size, dim))
    shared = flat @ p.astype(np.float32)
    views = []
    rng = _rng(f"view-noise:{scene.scene_id}")
    for _ in range(N_VIEWS):
        views.append(shared + rng.normal(0.0, 0.02, size=dim).astype(np.float32))
    return np.stack(views).astype(np.float32)


def _onehot(i: int, n: int) -> np.ndarray:
    v = np.zeros(n, dtype=np.float32)
    v[i] = 1.0
    return v


def _raw_pair(kind: str, scene: FixtureScene, i: int, j: int) -> np.ndarray:
    n = len(scene.objects)
    obj = scene_object_features(scene)
    if kind == "B4_rhan_no_recurrent":
        return np.concatenate([obj[i], obj[j]])
    if kind == "B1_dense":
        dense = frozen_dense_views(scene)[0]
        return np.concatenate([dense, _onehot(i, n), _onehot(j, n)])
    if kind == "B2_multiview_pool":
        dense = frozen_dense_views(scene).mean(axis=0)
        return np.concatenate([dense, _onehot(i, n), _onehot(j, n)])
    if kind == "B3_alt_object_centric":
        views = frozen_dense_views(scene)
        slots = np.stack([views[k % N_VIEWS] for k in range(n)])
        return np.concatenate([slots[i], slots[j], slots[i] - slots[j]])
    raise ConfigError(f"unknown baseline {kind!r}")


def baseline_names() -> Tuple[str, ...]:
    return ("B0_trivial_prior", "B1_dense", "B2_multiview_pool", "B3_alt_object_centric", "B4_rhan_no_recurrent")


def _pair_tensor(kind: str, scenes: Sequence[FixtureScene]) -> torch.Tensor:
    if not scenes:
        raise ConfigError("at least one scene is required")
    n = len(scenes[0].objects)
    if any(len(s.objects) != n for s in scenes):
        raise ConfigError("all scenes in a batch must have the same number of objects")
    rows = []
    for scene in scenes:
        mat = np.zeros((n, n, PAIR_DIM), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                raw = _raw_pair(kind, scene, i, j)
                mat[i, j] = _project(raw, raw.size, kind)
        rows.append(mat)
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def train_baseline(kind: str, train_scenes: Sequence[FixtureScene], *, steps: int = 60,
                   seed: int = 0, hidden_dim: int = 32, lr: float = 0.02):
    if kind not in baseline_names():
        raise ConfigError(f"unknown baseline {kind!r}; choose from {baseline_names()}")
    if not train_scenes:
        raise ConfigError("training needs at least one scene")
    y = relation_targets(train_scenes)
    n_pred = len(PREDICATES)
    if kind == "B0_trivial_prior":
        n = len(train_scenes[0].objects)
        mask = ~np.eye(n, dtype=bool)
        vals = y[:, mask, :]
        return MajorityPrior(prob=vals.mean(axis=(0, 1)).astype(np.float32))
    torch.manual_seed(int(seed))
    x = _pair_tensor(kind, train_scenes)
    yt = torch.tensor(y, dtype=torch.float32)
    model = SmallHead(pair_dim=PAIR_DIM, hidden_dim=hidden_dim, n_predicates=n_pred)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    b, n = x.shape[0], x.shape[1]
    mask = (~torch.eye(n, dtype=torch.bool)).unsqueeze(-1).expand(b, n, n, n_pred)
    model.train()
    for _ in range(max(1, int(steps))):
        opt.zero_grad()
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, yt, reduction="none")
        loss = (loss * mask.float()).sum() / mask.float().sum()
        loss.backward()
        opt.step()
    model.eval()
    return model


def predict_baseline(kind: str, model, scenes: Sequence[FixtureScene], *, threshold: float = 0.5) -> np.ndarray:
    if kind not in baseline_names():
        raise ConfigError(f"unknown baseline {kind!r}")
    if kind == "B0_trivial_prior":
        n = len(scenes[0].objects)
        out = []
        for _ in scenes:
            pred = np.broadcast_to(model.prob[None, None, :] >= 0.5, (n, n, len(PREDICATES))).copy()
            pred[np.arange(n), np.arange(n), :] = False
            out.append(pred)
        return np.stack(out)
    with torch.no_grad():
        probs = torch.sigmoid(model(_pair_tensor(kind, scenes))).numpy()
    pred = probs >= float(threshold)
    n = pred.shape[1]
    pred[:, np.arange(n), np.arange(n), :] = False
    return pred


def per_scene_accuracy(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-scene mean element accuracy over off-diagonal ordered pairs and predicates."""
    n = pred.shape[1]
    mask = ~np.eye(n, dtype=bool)
    p = pred[:, mask, :]
    t = target[:, mask, :]
    return (p == t).mean(axis=(1, 2)).astype(float)
