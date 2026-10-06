"""Directional supervision for the SAC-FOP critic on the MPC action manifold.

The ordinary Bellman loss observes one action per state.  A pair record observes two actions
obtained by solving the *same* MPC state/context at ``mu_lo`` and ``mu_hi`` and labels their
value difference with a paired rollout return difference::

    dG = G(s, u(mu_hi)) - G(s, u(mu_lo)).

The loss below does not put ``mu`` into the critic and does not bypass the FOP actor path.  It
only teaches each scalar Q critic the directional secant which the actor later consumes through
``dQ/du * du/dmu``.  ``slope`` mode divides both sides by ``mu_hi-mu_lo``; this makes pairs with
different h comparable and directly targets the derivative relevant to the actor.

JSONL schema (one object per line):
    obs, u_lo, u_hi, mu_lo, mu_hi, g_lo, g_hi, dG, weight

Extra provenance/diagnostic fields are allowed and preserved by the data-generation scripts.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F


PairLossMode = Literal["delta", "slope", "rank"]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_vector(record: dict[str, Any], key: str) -> np.ndarray:
    x = np.asarray(record[key], dtype=np.float32).reshape(-1)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(f"pair field {key!r} must be a non-empty finite vector")
    return x


@dataclass
class PairBatch:
    obs: torch.Tensor
    u_lo: torch.Tensor
    u_hi: torch.Tensor
    dmu: torch.Tensor
    dG: torch.Tensor
    weight: torch.Tensor
    # formal/mpcc_margin_schedule (2026-10-06): observation of the HIGH branch when it differs
    # from the low one (a per-lap parameter held in the observation). None = ``obs`` for both.
    obs_hi: torch.Tensor | None = None


class PairDataset:
    """Static pair replay with deterministic, reproducible sampling."""

    def __init__(
        self,
        path: str | Path,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        h: float | None = None,
        obs_dims: int | None = None,
    ) -> None:
        """``obs_dims`` keeps only the first entries of every observation (a critic that sees
        less than the records store). Records may carry ``obs_hi``, the high branch's own
        observation; without it both branches use ``obs`` (every older file)."""
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        records = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        if h is not None:
            records = [r for r in records if abs(float(r.get("h", np.nan)) - h) < 1e-12]
        if not records:
            raise ValueError(f"no pair records in {self.path}" + (f" at h={h}" if h else ""))

        obs, obs_hi, u_lo, u_hi, dmu, dG, weight = [], [], [], [], [], [], []
        cut = (lambda x: x[:obs_dims]) if obs_dims is not None else (lambda x: x)
        for i, r in enumerate(records):
            o, lo, hi = _as_vector(r, "obs"), _as_vector(r, "u_lo"), _as_vector(r, "u_hi")
            o_hi = _as_vector(r, "obs_hi") if "obs_hi" in r else o
            o, o_hi = cut(o), cut(o_hi)
            if lo.shape != hi.shape:
                raise ValueError(f"pair {i}: u_lo shape {lo.shape} != u_hi shape {hi.shape}")
            dm = float(r["mu_hi"]) - float(r["mu_lo"])
            dg = float(r.get("dG", float(r["g_hi"]) - float(r["g_lo"])))
            w = float(r.get("weight", 1.0))
            if not (np.isfinite(dm) and dm > 0 and np.isfinite(dg) and np.isfinite(w) and w >= 0):
                raise ValueError(f"pair {i}: invalid dmu={dm}, dG={dg}, weight={w}")
            obs.append(o); obs_hi.append(o_hi); u_lo.append(lo); u_hi.append(hi)
            dmu.append(dm); dG.append(dg); weight.append(w)

        if len({x.shape for x in obs + obs_hi}) != 1 or len({x.shape for x in u_lo}) != 1:
            raise ValueError("pair observations/actions do not have a fixed shape")
        self.device, self.dtype = torch.device(device), dtype
        tensor = lambda x: torch.as_tensor(np.asarray(x), device=self.device, dtype=self.dtype)
        self.obs, self.u_lo, self.u_hi = tensor(obs), tensor(u_lo), tensor(u_hi)
        self.obs_hi = tensor(obs_hi) if any("obs_hi" in r for r in records) else None
        self.dmu = tensor(dmu).reshape(-1, 1)
        self.dG = tensor(dG).reshape(-1, 1)
        self.weight = tensor(weight).reshape(-1, 1)
        if not bool((self.weight > 0).any()):
            raise ValueError(f"all pair weights are zero in {self.path}")
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))
        self.file_sha256 = sha256_file(self.path)
        self.n_records = len(records)

    def extend(self, records: list[dict[str, Any]]) -> int:
        """Append on-policy refresh records (task1_r2). Same validation as the file loader."""
        if not records:
            return 0
        if getattr(self, "obs_hi", None) is not None:
            raise NotImplementedError("refresh records carry no obs_hi; not supported here")
        obs, u_lo, u_hi, dmu, dG, weight = [], [], [], [], [], []
        for i, r in enumerate(records):
            o, lo, hi = _as_vector(r, "obs"), _as_vector(r, "u_lo"), _as_vector(r, "u_hi")
            dm = float(r["mu_hi"]) - float(r["mu_lo"])
            dg = float(r.get("dG", float(r["g_hi"]) - float(r["g_lo"])))
            w = float(r.get("weight", 1.0))
            if not (np.isfinite(dm) and dm > 0 and np.isfinite(dg) and np.isfinite(w) and w >= 0):
                raise ValueError(f"refresh pair {i}: invalid dmu={dm}, dG={dg}, weight={w}")
            if o.shape != tuple(self.obs.shape[1:]) or lo.shape != tuple(self.u_lo.shape[1:]):
                raise ValueError(f"refresh pair {i}: shape mismatch with {self.path}")
            obs.append(o); u_lo.append(lo); u_hi.append(hi)
            dmu.append(dm); dG.append(dg); weight.append(w)
        tensor = lambda x: torch.as_tensor(np.asarray(x), device=self.device, dtype=self.dtype)
        self.obs = torch.cat([self.obs, tensor(obs)])
        self.u_lo = torch.cat([self.u_lo, tensor(u_lo)])
        self.u_hi = torch.cat([self.u_hi, tensor(u_hi)])
        self.dmu = torch.cat([self.dmu, tensor(dmu).reshape(-1, 1)])
        self.dG = torch.cat([self.dG, tensor(dG).reshape(-1, 1)])
        self.weight = torch.cat([self.weight, tensor(weight).reshape(-1, 1)])
        self.n_records += len(records)
        return len(records)

    def __len__(self) -> int:
        return self.n_records

    def _batch(self, idx: torch.Tensor) -> PairBatch:
        idx = idx.to(self.device)
        batch = PairBatch(*(x[idx] for x in
                            (self.obs, self.u_lo, self.u_hi, self.dmu, self.dG, self.weight)))
        obs_hi = getattr(self, "obs_hi", None)
        if obs_hi is not None:
            batch.obs_hi = obs_hi[idx]
        return batch

    def sample(self, n: int) -> PairBatch:
        if n <= 0:
            raise ValueError(f"pair batch size must be positive, got {n}")
        # Replacement is intentional: a small, expensive pair set can supervise every TD update.
        idx = torch.randint(len(self), (int(n),), generator=self.generator)
        return self._batch(idx)

    def all(self) -> PairBatch:
        return self._batch(torch.arange(len(self)))

    def target(self, mode: PairLossMode) -> torch.Tensor:
        return self.dG / self.dmu if mode == "slope" else self.dG

    def robust_target_scale(self, mode: PairLossMode) -> float:
        target = self.target(mode)[self.weight.reshape(-1) > 0].abs().detach().cpu().numpy()
        # Median is robust to the one-step completion-time jumps in lap return.  A zero median
        # is possible when many genuinely flat pairs are retained, so fall back to mean then 1.
        scale = float(np.median(target))
        if not np.isfinite(scale) or scale < 1e-6:
            scale = float(np.mean(target))
        return scale if np.isfinite(scale) and scale >= 1e-6 else 1.0

    def config(self, mode: PairLossMode) -> dict[str, Any]:
        return dict(path=str(self.path), sha256=self.file_sha256, records=len(self),
                    positive_weight=int((self.weight > 0).sum()),
                    target_scale=self.robust_target_scale(mode), mode=mode)


def pair_predictions(
    critic, batch: PairBatch, mode: PairLossMode
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-head predictions, target, and the actor's actual clipped-double-Q secant.

    The actor evaluates ``min(Q1, Q2)`` separately at each action.  Therefore its finite
    difference is ``min(Q_hi) - min(Q_lo)``; taking the minimum of the two head-wise
    differences is a different quantity when the active critic head switches between actions.
    """
    q_lo = torch.cat(critic(batch.obs, batch.u_lo), dim=1)
    q_hi = torch.cat(critic(batch.obs if batch.obs_hi is None else batch.obs_hi,
                            batch.u_hi), dim=1)
    pred = q_hi - q_lo
    pred_min = q_hi.min(dim=1, keepdim=True).values - q_lo.min(dim=1, keepdim=True).values
    target = batch.dG
    if mode == "slope":
        pred, pred_min, target = pred / batch.dmu, pred_min / batch.dmu, target / batch.dmu
    return pred, target, pred_min


def pair_critic_loss(
    critic,
    batch: PairBatch,
    mode: PairLossMode,
    target_scale: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Directional loss on every critic, with effective weights normalized to mean one.

    ``delta`` and ``slope`` regress the magnitude with Huber loss. ``rank`` asks only that each
    critic order the actions correctly; near-flat labels are downweighted continuously.
    """
    if target_scale <= 0 or not np.isfinite(target_scale):
        raise ValueError(f"target_scale must be finite and positive, got {target_scale}")
    pred, target, pred_min = pair_predictions(critic, batch, mode)
    if mode == "rank":
        per = F.softplus(-target.sign() * pred / float(target_scale))
        confidence = (target.abs() / float(target_scale)).clamp(max=1.0)
        effective_weight = batch.weight * confidence
    else:
        err = (pred - target) / float(target_scale)
        per = F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none")
        effective_weight = batch.weight
    weights = effective_weight / effective_weight.mean().clamp_min(1e-12)
    loss = (per * weights).mean()
    with torch.no_grad():
        resolved = target.abs() > 1e-6
        agree = ((pred_min.sign() == target.sign()) & resolved).sum() / resolved.sum().clamp_min(1)
        stats = dict(pair_loss=float(loss), pair_pred_mean=float(pred_min.mean()),
                     pair_target_mean=float(target.mean()), pair_sign_agreement=float(agree),
                     pair_resolved_fraction=float(resolved.float().mean()),
                     pair_weight_mean=float(batch.weight.mean()))
    return loss, stats


@torch.no_grad()
def evaluate_pair_dataset(
    critic,
    dataset: PairDataset,
    mode: PairLossMode,
    target_scale: float | None = None,
) -> dict[str, float]:
    batch = dataset.all()
    pred, target, pred_min_tensor = pair_predictions(critic, batch, mode)
    pred_min = pred_min_tensor[:, 0].detach().cpu().numpy()
    target_np = target[:, 0].detach().cpu().numpy()
    weight = batch.weight[:, 0].detach().cpu().numpy()
    use = (weight > 0) & (np.abs(target_np) > 1e-6)
    scale = dataset.robust_target_scale(mode) if target_scale is None else float(target_scale)
    metrics: dict[str, float] = {
        "records": float(len(dataset)),
        "positive_weight": float((weight > 0).sum()),
        "resolved": float(use.sum()),
        "target_scale": scale,
        "target_mean": float(target_np[weight > 0].mean()),
        "pred_min_mean": float(pred_min[weight > 0].mean()),
    }
    metrics["sign_agreement_min"] = float(np.mean(np.sign(pred_min[use]) == np.sign(target_np[use]))) \
        if use.any() else float("nan")
    positive = use & (target_np > 0)
    negative = use & (target_np < 0)
    metrics["positive_label_accuracy_min"] = \
        float(np.mean(pred_min[positive] > 0)) if positive.any() else float("nan")
    metrics["negative_label_accuracy_min"] = \
        float(np.mean(pred_min[negative] < 0)) if negative.any() else float("nan")
    class_acc = [metrics[key] for key in
                 ("positive_label_accuracy_min", "negative_label_accuracy_min")
                 if np.isfinite(metrics[key])]
    metrics["balanced_sign_accuracy_min"] = \
        float(np.mean(class_acc)) if class_acc else float("nan")
    metrics["pearson_min"] = float(np.corrcoef(pred_min[use], target_np[use])[0, 1]) \
        if use.sum() >= 2 and np.std(pred_min[use]) > 0 and np.std(target_np[use]) > 0 else float("nan")
    # Spearman is Pearson on average ranks. Implement it locally so the training/evaluation
    # path does not gain a scipy dependency merely for a release gate.
    def average_rank(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty(len(x), dtype=float)
        i = 0
        while i < len(x):
            j = i + 1
            while j < len(x) and x[order[j]] == x[order[i]]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        return ranks
    if use.sum() >= 2:
        pred_rank, target_rank = average_rank(pred_min[use]), average_rank(target_np[use])
        metrics["spearman_min"] = float(np.corrcoef(pred_rank, target_rank)[0, 1]) \
            if np.std(pred_rank) > 0 and np.std(target_rank) > 0 else float("nan")
    else:
        metrics["spearman_min"] = float("nan")
    for i in range(pred.shape[1]):
        p = pred[:, i].detach().cpu().numpy()
        metrics[f"sign_agreement_q{i + 1}"] = \
            float(np.mean(np.sign(p[use]) == np.sign(target_np[use]))) if use.any() else float("nan")
    return metrics
