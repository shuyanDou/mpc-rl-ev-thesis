"""Task-1 round 2: fit a frozen safety critic C(s, mu) on sustained-mu outcomes.

Data: t1r2_sustain_data.py (label 1 = holding mu from s to the lap end is not acceptable).
Model: the existing boundary.RiskModel (full scaled observation + box-normalised mu -> logit),
built with the SAME mu box as the actor run that will load it, because the box sets the
normalisation buffers. Split by base lap (lap % 5 == 0 -> holdout), early stopping on holdout
BCE. Reported, all on the holdout laps:

  AUROC, calibration, monotonicity (share of states with C(s,.14) > C(s,.11)),
  mean dC/dmu by track segment -- the quantity that would make the actor state dependent.

  python t1r2_risk_fit.py --data task1_r2/sustain_data --mu-box 0.08,0.14 --out task1_r2/risk_v1
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from common import OUTPUT, configure_run, make_env, save_json
from boundary import RiskModel, risk_metrics

SEGMENTS = {"start_to_6.8": (-3.0, 6.8), "danger_6.8_8.4": (6.8, 8.4), "after_8.4": (8.4, 99.0)}


def load(data: Path):
    recs = []
    for p in sorted((data / "raw").glob("shard*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("empty"):
                    recs.append(r)
    return recs


def tensors(recs):
    obs = torch.tensor(np.array([r["obs"] for r in recs]), dtype=torch.float32)
    mu = torch.tensor([[r["mu"]] for r in recs], dtype=torch.float32)
    y = torch.tensor([[0.0 if r["safe"] else 1.0] for r in recs], dtype=torch.float32)
    return obs, mu, y


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="task1_r2/sustain_data")
    p.add_argument("--mu-box", default="0.08,0.14")
    p.add_argument("--out", default="task1_r2/risk_v1")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    configure_run(alat_mode="report", plant_mode="nominal", warm_start_mode="shifted",
                  solver_profile="smooth")
    out = OUTPUT / a.out
    out.mkdir(parents=True, exist_ok=True)
    recs = load(OUTPUT / a.data)
    train = [r for r in recs if r["lap"] % 5 != 0]
    hold = [r for r in recs if r["lap"] % 5 == 0]
    lo, hi = (float(x) for x in a.mu_box.split(","))
    obs_space = make_env().observation_space
    param_space = gym.spaces.Box(low=np.array([lo], dtype=np.float32),
                                 high=np.array([hi], dtype=np.float32))
    model = RiskModel(obs_space, param_space).to(torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    Xo, Xm, Y = tensors(train)
    Ho, Hm, HY = tensors(hold)
    best, best_state, history = float("inf"), None, []
    for epoch in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Y))
        for i in range(0, len(Y), 128):
            idx = perm[i:i + 128]
            loss = F.binary_cross_entropy_with_logits(model.logits(Xo[idx], Xm[idx]), Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            hl = float(F.binary_cross_entropy_with_logits(model.logits(Ho, Hm), HY))
            tl = float(F.binary_cross_entropy_with_logits(model.logits(Xo, Xm), Y))
        history.append((epoch, tl, hl))
        if hl < best:
            best, best_state = hl, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        m_hold = risk_metrics(model.logits(Ho, Hm), HY)
        m_train = risk_metrics(model.logits(Xo, Xm), Y)
    # monotonicity and per-segment slope, on the holdout STATES (unique obs)
    states = {}
    for r in hold:
        states.setdefault((r["lap"], r["step_id"]), r)
    S = torch.tensor(np.array([r["obs"] for r in states.values()]), dtype=torch.float32)
    s_pos = np.array([r["s"] for r in states.values()])
    with torch.no_grad():
        c = {mu: model(S, torch.full((len(S), 1), mu)).reshape(-1).numpy()
             for mu in (0.10, 0.11, 0.12, 0.13, 0.14)}
    mono = float(np.mean(c[0.14] > c[0.11]))
    mu_t = torch.full((len(S), 1), 0.125, requires_grad=True)
    model(S, mu_t).sum().backward()
    slope = mu_t.grad.reshape(-1).numpy()
    seg = {k: dict(n=int(((s_pos >= lo_) & (s_pos < hi_)).sum()),
                   mean_dC_dmu=float(slope[(s_pos >= lo_) & (s_pos < hi_)].mean()) if ((s_pos >= lo_) & (s_pos < hi_)).any() else None,
                   mean_C_011=float(c[0.11][(s_pos >= lo_) & (s_pos < hi_)].mean()) if ((s_pos >= lo_) & (s_pos < hi_)).any() else None,
                   mean_C_014=float(c[0.14][(s_pos >= lo_) & (s_pos < hi_)].mean()) if ((s_pos >= lo_) & (s_pos < hi_)).any() else None)
           for k, (lo_, hi_) in SEGMENTS.items()}
    torch.save(model.state_dict(), out / "risk_model.pt")
    summary = dict(schema="t1r2_risk_fit_v1", data=a.data, mu_box=[lo, hi],
                   records_train=len(train), records_holdout=len(hold),
                   positive_rate_train=float(Y.mean()), positive_rate_holdout=float(HY.mean()),
                   best_holdout_bce=best, best_epoch=int(min(history, key=lambda h: h[2])[0]),
                   holdout=m_hold, train=m_train,
                   monotone_fraction_C014_gt_C011=mono, segments=seg,
                   epochs=a.epochs, lr=a.lr, weight_decay=a.weight_decay, seed=a.seed)
    save_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
