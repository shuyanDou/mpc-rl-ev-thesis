"""Stratified replay and the direct-mu risk model (plan 7 and plan 9/12).

Why these two things exist, in one place, because they answer the same failure:

exp10 finished with both of its learning channels blind at exactly the constraint boundary
where the optimum sits.

* The critic never saw the cliff. Off-track transitions were 0.02% of a 64-sample batch, so
  ``Q_violation`` sat at -12.78 against a Bellman target of -581.75. Uniform sampling from a
  buffer whose failures are ~1 in 5000 cannot fix that by training longer.
* The actor's gradient collapsed and flipped. ``du/dmu`` had 2 of 6 probe states usable at
  mu = 0.085, with 18 of 42 finite-difference comparisons pointing the wrong way, because
  ``a_lat`` and ``e_c`` go active together there and the KKT system degrades. float64 did
  not help: the noise floor is the solver tolerance, not the arithmetic.

``StratifiedReplayBuffer`` attacks the first: keep separate views of the buffer for
near-boundary and failure transitions and guarantee a per-batch quota from each.

``RiskModel`` attacks the second: a small network taking ``(observation, mu)`` and predicting
"does a violation follow within RISK_HORIZON steps". Its gradient with respect to mu is an
ordinary backprop path -- it never touches the MPC sensitivity -- so the actor keeps a usable
safety gradient in precisely the states where ``du/dmu`` is unusable.
"""
from __future__ import annotations

import collections
import random

import numpy as np
import torch
from torch import nn

from leap_c.torch.rl.buffer import ReplayBuffer
from leap_c.torch.nn.extractor import get_extractor_cls
from leap_c.torch.nn.mlp import Mlp, MlpConfig

# Batch composition (plan 7): 48 uniform + 8 near-boundary + 8 failure out of 64.
DEFAULT_QUOTA = dict(failure=8, near_boundary=8)


class StratifiedReplayBuffer(ReplayBuffer):
    """``ReplayBuffer`` plus two extra views, sampled under a per-batch quota.

    The views hold *references to the same transition tuples* as the main deque, so a
    transition counted as a failure costs one pointer, not a second copy. Each view has its
    own ``maxlen``, which is the point: a failure stays available long after the main FIFO
    has dropped it, and that is how a 2000-step run can keep every failure it ever saw.

    What this deliberately does NOT do (plan 7): it does not duplicate one failure to fill the
    quota. If the failure view holds 3 transitions, a batch gets 3 failure samples and the
    remaining 5 slots come from the uniform draw. ``last_composition`` reports what was
    actually drawn and how many DISTINCT failures exist, so "the critic saw failures" can be
    checked against "the critic saw the same failure 200 times".
    """

    def __init__(self, buffer_limit, device=None, tensor_dtype=None, collate_fn_map=None,
                 quota: dict | None = None, view_limit: int | None = None) -> None:
        super().__init__(buffer_limit, device, tensor_dtype, collate_fn_map)
        self.quota = dict(DEFAULT_QUOTA if quota is None else quota)
        limit = buffer_limit if view_limit is None else int(view_limit)
        self.views = {name: collections.deque(maxlen=limit) for name in self.quota}
        self.view_seen = {name: 0 for name in self.quota}     # lifetime count, incl. evicted
        self.last_composition: dict[str, float] = {}

    def put(self, data, tags=()) -> None:
        """``tags`` names the views this transition also belongs to (e.g. ``('failure',)``)."""
        super().put(data)
        for name in tags:
            if name in self.views:
                self.views[name].append(data)
                self.view_seen[name] += 1

    def sample(self, n: int):
        """Draw ``n`` DISTINCT transitions: the quota from each view first, then uniform.

        Distinctness is enforced by object identity across the whole batch, not just between a
        view and the uniform draw. A transition can legitimately belong to several views (a
        step in the run-up to a crash is both a failure and near-boundary), and counting it
        once per view would inflate the reported failure fraction -- the one number this class
        exists to make honest. ``batch_<view>`` therefore counts what each view ADDED.

        Sampling ``want + len(seen)`` candidates is enough to guarantee ``want`` new ones,
        because at most ``len(seen)`` of them can already be in the batch. That keeps the
        uniform draw O(batch) instead of O(buffer).
        """
        picked: list = []
        seen: set[int] = set()

        def take_from(pool, want: int) -> int:
            want = min(int(want), max(0, n - len(picked)))
            if want <= 0 or not len(pool):
                return 0
            added = 0
            for t in random.sample(pool, min(len(pool), want + len(seen))):
                if added >= want:
                    break
                if id(t) not in seen:
                    picked.append(t)
                    seen.add(id(t))
                    added += 1
            return added

        comp = {}
        for name, want in self.quota.items():
            comp[f'batch_{name}'] = float(take_from(self.views[name], want))
            comp[f'view_{name}_size'] = float(len(self.views[name]))
            comp[f'view_{name}_seen'] = float(self.view_seen[name])
        comp['batch_uniform'] = float(take_from(self.buffer, n - len(picked)))
        comp['batch_size'] = float(len(picked))
        comp['batch_requested'] = float(n)
        self.last_composition = comp
        return self.collate(picked)

    # -- checkpointing: one pickle call keeps the views as references, not copies
    def get_extra_state(self) -> dict:
        return {'buffer': self.buffer,
                'views': {k: list(v) for k, v in self.views.items()},
                'view_seen': dict(self.view_seen)}

    def set_extra_state(self, state: dict) -> None:
        self.buffer = collections.deque(state['buffer'], maxlen=self.buffer.maxlen)
        for name, items in state.get('views', {}).items():
            if name in self.views:
                self.views[name] = collections.deque(items, maxlen=self.views[name].maxlen)
        self.view_seen.update(state.get('view_seen', {}))


class RiskModel(nn.Module):
    """``P(violation within H steps | observation, mu)`` -- plan 9's risk head.

    Input is the FULL scaled observation (the critic's extractor, not the actor's: this is an
    estimator, so hiding ``s`` or ``D`` only adds variance) concatenated with mu, mapped to the
    box-normalised coordinate so the input scale matches everything else.

    The only structural requirement is that mu enters as a plain network input. That is what
    makes ``d risk / d mu`` a backprop path independent of the MPC's ``du/dmu``, which is the
    quantity exp10 measured collapsing at the boundary.
    """

    def __init__(self, observation_space, param_space, extractor_name='scaling',
                 hidden_dims=(256, 256)) -> None:
        super().__init__()
        self.extractor = get_extractor_cls(extractor_name)(observation_space)
        cfg = MlpConfig(hidden_dims=tuple(hidden_dims), activation='relu',
                        weight_init='orthogonal')
        self.mlp = Mlp(input_sizes=(self.extractor.output_size, 1), output_sizes=1, mlp_cfg=cfg)
        lo = torch.as_tensor(param_space.low, dtype=torch.get_default_dtype())
        hi = torch.as_tensor(param_space.high, dtype=torch.get_default_dtype())
        self.register_buffer('param_loc', (hi + lo) / 2.0)
        self.register_buffer('param_scale', (hi - lo) / 2.0)

    def logits(self, obs: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
        z = (param - self.param_loc) / self.param_scale
        return self.mlp(self.extractor(obs), z)[0]

    def forward(self, obs: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(obs, param))


def risk_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """AUROC, recall, precision and calibration of one risk batch (plan 9).

    AUROC is computed exactly, by rank, and is ``nan`` when the batch has only one class --
    which for a boundary dataset is the common case and must not be silently reported as 0.5.
    """
    with torch.no_grad():
        p = torch.sigmoid(logits).reshape(-1).cpu()
        y = labels.reshape(-1).cpu()
        pos, neg = (y > 0.5), (y <= 0.5)
        n_pos, n_neg = int(pos.sum()), int(neg.sum())
        out = {'risk_n_positive': float(n_pos), 'risk_n_negative': float(n_neg),
               'risk_p_mean': float(p.mean()),
               'risk_p_mean_positive': float(p[pos].mean()) if n_pos else float('nan'),
               'risk_p_mean_negative': float(p[neg].mean()) if n_neg else float('nan')}
        if n_pos and n_neg:
            order = torch.argsort(p)
            ranks = torch.empty_like(p)
            ranks[order] = torch.arange(1, len(p) + 1, dtype=p.dtype)
            out['risk_auroc'] = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
        else:
            out['risk_auroc'] = float('nan')
        hit = (p > 0.5)
        out['risk_recall'] = float(hit[pos].float().mean()) if n_pos else float('nan')
        out['risk_precision'] = float(y[hit].mean()) if int(hit.sum()) else float('nan')
        out['risk_calibration_error'] = float((p.mean() - y.mean()).abs())
    return out

class RunUpLabeller:
    """Writes the "risk event within H steps" label BACKWARDS over the steps leading into one.

    A risk event is ``is_risk_event``: off-track or grip. ``on_violation`` keeps its name
    (it is called for both) so the trainer and the prefill generator read the same.

    Shared by the training loop and by ``prefill_boundary.py`` so the offline dataset and the
    online one are labelled by the same code -- a divergence there would be invisible and would
    show up only as a risk model that works on one and not the other.

    The label is written by MUTATING the stored meta dict. Nothing is re-inserted, so a
    failure is never duplicated (plan 7), and no reward or ``done`` flag is touched: the
    Bellman transition stays exactly what the environment produced (plan 7, explicitly).
    """

    def __init__(self, horizon: int) -> None:
        self.horizon = int(horizon)
        self.recent: collections.deque = collections.deque(maxlen=self.horizon)

    def new_episode(self) -> None:
        self.recent.clear()

    def append(self, meta: dict, data) -> None:
        self.recent.append((meta, data))

    def on_violation(self, buffer=None) -> int:
        """Relabel the run-up. Returns how many transitions this call newly tagged."""
        tagged = 0
        for distance, (meta, data) in enumerate(reversed(self.recent), start=1):
            if meta['risk_label'] >= 1.0 and meta['steps_to_violation'] <= distance:
                continue
            meta['risk_label'] = 1.0
            meta['steps_to_violation'] = float(distance)
            tagged += 1
            # A run-up step is near-boundary by consequence even if it looked calm at the time.
            if (isinstance(buffer, StratifiedReplayBuffer) and not meta['near_boundary']
                    and 'near_boundary' in buffer.views):
                buffer.views['near_boundary'].append(data)
                buffer.view_seen['near_boundary'] += 1
        return tagged


# R1: set by ``common.configure_run(alat_mode=...)``. With alat_mode 'report' a grip excess is an
# accepted use of the OCP's soft constraint, so it must not be trained on as a failure either.
ALAT_IS_RISK_EVENT = True


def is_risk_event(meta: dict, kind_is_violation: bool) -> bool:
    """A step that IS a failure under exp11's safety definition (plan 9).

    Off-track (the terminal violation) OR grip: ``|a_lat| > ALAT_MAX`` on the plant at any
    sub-step. Plan 9 requires the risk label to follow the safety definition once a_lat is in
    it, together with validation, checkpoint ordering and reward -- the first version of this
    module labelled only off-track, so the risk term in the actor loss (lambda = 30) said
    nothing about the grip excess the reward charges 60 per step for.
    """
    return bool(kind_is_violation) or (ALAT_IS_RISK_EVENT and float(meta['a_lat_violation']) >= 1.0)


def transition_tags(meta: dict, kind_is_violation: bool) -> list[str]:
    """Which stratified views a transition belongs to, from its meta dict.

    ``failure``        the failure EVENTS themselves: off-track terminals and grip-violation
                       steps (``is_risk_event``). Plan 7's batch is 48 normal + 8 near-boundary
                       + 8 failure, with "violation within H steps" listed under near-boundary;
                       the first version also put that run-up here, so the failure quota was
                       ~15 run-up steps per real failure.
    ``near_boundary``  instantaneous proximity (a_lat > 0.9 limit, |n| > 0.85 nominal) or a
                       risk label, i.e. the run-up to an event.

    Online the run-up is added in two stages -- the instantaneous test at insertion, then
    ``RunUpLabeller`` appending the run-up afterwards -- while a shard merged offline sees the
    final label in one pass. Reading ``risk_label`` here too makes the two paths agree.
    """
    tags = []
    if is_risk_event(meta, kind_is_violation):
        tags.append('failure')
    if meta['near_boundary'] >= 1.0 or meta['risk_label'] >= 1.0:
        tags.append('near_boundary')
    return tags


def relabel_sequence(items: list, horizon: int, kind_violation: float,
                     meta_index: int = 7, kind_index: int = 5) -> int:
    """Recompute ``risk_label`` / ``steps_to_violation`` over ONE episode's ordered transitions.

    The offline twin of ``RunUpLabeller``: a step is positive iff a risk event happens at it or
    within the next ``horizon`` steps, and ``steps_to_violation`` is the distance to the NEAREST
    such event. Used at merge time so shards generated before the event definition changed are
    labelled exactly like new ones. Returns the number of positives.
    """
    next_event = None
    positives = 0
    for i in range(len(items) - 1, -1, -1):
        meta = items[i][meta_index]
        if is_risk_event(meta, float(items[i][kind_index]) == kind_violation):
            next_event = i
        if next_event is not None and next_event - i <= horizon:
            meta['risk_label'], meta['steps_to_violation'] = 1.0, float(next_event - i)
            positives += 1
        else:
            meta['risk_label'], meta['steps_to_violation'] = 0.0, float(horizon + 1)
    return positives


class ShardSink:
    """Collects transitions in order, for a generator that writes shards instead of a buffer.

    ``prefill_boundary.py`` is interrupted often enough (three times so far) that writing only at
    the end lost 25 completed laps twice. Each lap now goes to its own file through this, and the
    views are re-derived from the final meta at merge time.
    """

    def __init__(self) -> None:
        self.items: list = []
        self.views: dict = {}

    def put(self, data, tags=()) -> None:
        self.items.append(data)

    def __len__(self) -> int:
        return len(self.items)


def split_holdout_by_episode(buffer: StratifiedReplayBuffer, every: int = 5,
                             meta_index: int = 7) -> list:
    """Move every ``every``-th EPISODE out of ``buffer`` and return those transitions.

    Held out by episode, not by transition: consecutive steps of one lap are strongly
    correlated, so a per-transition split would put near-duplicates of a training step into the
    evaluation set and report an AUROC that means nothing. The plan asks to screen out
    configurations whose risk model does badly on a HELD-OUT boundary set, which only works if
    the split is at the level the correlation lives at.

    The views are rebuilt from the surviving transitions so a held-out failure cannot be reached
    through the failure quota either.
    """
    keep, held = [], []
    for d in buffer.buffer:
        (held if int(d[meta_index]['episode_id']) % every == 0 else keep).append(d)
    kept_ids = {id(t) for t in keep}
    buffer.buffer = collections.deque(keep, maxlen=buffer.buffer.maxlen)
    for name, view in buffer.views.items():
        buffer.views[name] = collections.deque(
            (t for t in view if id(t) in kept_ids), maxlen=view.maxlen)
    return held
