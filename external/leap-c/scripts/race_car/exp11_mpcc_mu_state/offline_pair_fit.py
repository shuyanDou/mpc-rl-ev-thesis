"""Fast unit experiment for the same-state directional critic loss.

This does *not* claim a final SAC result and never interacts with the environment.  Starting from
an existing critic checkpoint, it asks a narrower implementation question: can the pair loss fix
the sign on state-disjoint held-out pairs while an anchor loss keeps Q unchanged on ordinary
replay ``(state, executed_action)`` points?  The online experiment replaces that frozen anchor by
the ordinary Bellman loss.
"""
from __future__ import annotations

from common import OUTPUT, json, save_json, torch
from pair_supervision import PairDataset, evaluate_pair_dataset, pair_critic_loss
from probe_critic import load_critic
from pathlib import Path
import argparse
import copy


def replay_anchors(run: Path) -> tuple[torch.Tensor, torch.Tensor]:
    state = torch.load(run / 'ckpts' / 'last_buffer.ckpt', weights_only=False)
    entries = state['_extra_state']['buffer']
    obs = torch.as_tensor([d[0] for d in entries], dtype=torch.float32)
    act = torch.as_tensor([d[1] for d in entries], dtype=torch.float32)
    return obs, act


@torch.no_grad()
def anchor_metrics(q, q_ref, obs: torch.Tensor, act: torch.Tensor) -> dict[str, float]:
    err = torch.cat(q(obs, act), dim=1) - torch.cat(q_ref(obs, act), dim=1)
    return {'anchor_rmse': float(err.square().mean().sqrt()),
            'anchor_mae': float(err.abs().mean()),
            'anchor_max_abs': float(err.abs().max())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('run', nargs='?', default='r1/p2_critic_only')
    p.add_argument('--step', type=int, default=None)
    p.add_argument('--train', default=None)
    p.add_argument('--holdout', default=None)
    p.add_argument('--h', type=float, default=.01)
    p.add_argument('--updates', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weights', nargs='+', type=float, default=[.01, .03, .1, .3])
    p.add_argument('--mode', choices=['delta', 'slope', 'rank'], default='slope')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=None)
    args = p.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    run = Path(args.run) if Path(args.run).is_dir() else OUTPUT / args.run
    base, _, step = load_critic(run, args.step)
    train_path = Path(args.train) if args.train else run / 'pair_bootstrap' / 'train.jsonl'
    holdout_path = Path(args.holdout) if args.holdout else run / 'pair_bootstrap' / 'holdout.jsonl'
    train = PairDataset(train_path, seed=args.seed + 1, h=args.h)
    holdout = PairDataset(holdout_path, seed=args.seed + 2, h=args.h)
    scale = train.robust_target_scale(args.mode)
    obs, act = replay_anchors(run)
    # A fixed, reproducible ordinary-replay view.  It includes no counterfactual pair actions.
    gen = torch.Generator().manual_seed(args.seed + 3)
    keep = torch.randperm(len(obs), generator=gen)[:min(4096, len(obs))]
    obs, act = obs[keep], act[keep]
    q_ref = copy.deepcopy(base).eval()
    for param in q_ref.parameters():
        param.requires_grad_(False)

    checkpoints = sorted({0, 10, 50, 100, 300, int(args.updates)})
    report = {'run': str(run), 'checkpoint': step, 'h': args.h, 'updates': args.updates,
              'lr': args.lr, 'batch_size': args.batch_size, 'mode': args.mode, 'target_scale': scale,
              'train': train.config(args.mode), 'holdout': holdout.config(args.mode), 'weights': {}}
    for lam in args.weights:
        q = copy.deepcopy(base).train()
        optim = torch.optim.Adam(q.parameters(), lr=args.lr)
        history = []
        for update in range(args.updates + 1):
            if update in checkpoints:
                q.eval()
                history.append({'update': update,
                                'train': evaluate_pair_dataset(q, train, args.mode, scale),
                                'holdout': evaluate_pair_dataset(q, holdout, args.mode, scale),
                                **anchor_metrics(q, q_ref, obs, act)})
                q.train()
            if update == args.updates:
                break
            idx = torch.randint(len(obs), (args.batch_size,), generator=gen)
            pred = torch.cat(q(obs[idx], act[idx]), dim=1)
            with torch.no_grad():
                target = torch.cat(q_ref(obs[idx], act[idx]), dim=1)
            anchor_loss = (pred - target).square().mean()
            pair_loss, _ = pair_critic_loss(q, train.sample(args.batch_size), args.mode, scale)
            loss = anchor_loss + float(lam) * pair_loss
            optim.zero_grad()
            loss.backward()
            optim.step()
        report['weights'][f'{lam:g}'] = history
        final = history[-1]
        print(f"lambda={lam:g}: heldout agree={final['holdout']['sign_agreement_min']:.3f}, "
              f"corr={final['holdout']['pearson_min']:.3f}, anchor RMSE={final['anchor_rmse']:.4f}",
              flush=True)

    dest = Path(args.out) if args.out else run / 'pair_bootstrap' / 'offline_fit.json'
    save_json(dest, report)
    print(json.dumps(report['weights'], indent=2))
    print('->', dest)


if __name__ == '__main__':
    main()
