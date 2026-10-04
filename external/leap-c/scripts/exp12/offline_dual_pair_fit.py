"""Offline screening for TD-anchor + smooth-slope + safety-cliff rank supervision.

This is a cheap falsification step before any online experiment. It freezes the actor and the
reference critic, preserves Q on ordinary replay actions with an anchor loss, and varies only the
cliff-rank weight while keeping the smooth pair loss fixed.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import copy
import json

import torch

from common import OUTPUT, save_json
from offline_pair_fit import anchor_metrics, replay_anchors
from pair_supervision import PairDataset, evaluate_pair_dataset, pair_critic_loss
from probe_critic import load_critic


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_file() else OUTPUT / path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", default="r1/step_e_pw10")
    parser.add_argument("--step", type=int, default=1000)
    parser.add_argument("--smooth-train", default="r1/pair_formal_v2/train.jsonl")
    parser.add_argument("--smooth-holdout", default="r1/pair_formal_v2/holdout.jsonl")
    parser.add_argument("--smooth-holdout-h", type=float, default=.01)
    parser.add_argument("--cliff-train", default="task1/cliff_pairs_v1/train.jsonl")
    parser.add_argument("--cliff-holdout", default="task1/cliff_pairs_v1/holdout.jsonl")
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--smooth-weight", type=float, default=10.0)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--cliff-weights", nargs="+", type=float,
                        default=[0.0, .1, .3, 1.0, 3.0, 10.0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cliff-target-scale", type=float, default=None,
                        help="rank-loss temperature; default is the dataset target scale")
    parser.add_argument("--out", default="task1/offline_dual_pair_fit.json")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    run = Path(args.run) if Path(args.run).is_dir() else OUTPUT / args.run
    base, _, step = load_critic(run, args.step)
    smooth_train = PairDataset(resolve(args.smooth_train), seed=args.seed + 1)
    smooth_holdout = PairDataset(resolve(args.smooth_holdout), seed=args.seed + 2,
                                 h=args.smooth_holdout_h)
    cliff_train = PairDataset(resolve(args.cliff_train), seed=args.seed + 3)
    cliff_holdout = PairDataset(resolve(args.cliff_holdout), seed=args.seed + 4)
    smooth_scale = smooth_train.robust_target_scale("slope")
    cliff_scale = (cliff_train.robust_target_scale("rank")
                   if args.cliff_target_scale is None else float(args.cliff_target_scale))

    obs, act = replay_anchors(run)
    generator = torch.Generator().manual_seed(args.seed + 5)
    keep = torch.randperm(len(obs), generator=generator)[:min(4096, len(obs))]
    obs, act = obs[keep], act[keep]
    reference = copy.deepcopy(base).eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)

    checkpoints = sorted({0, 10, 50, 100, 300, int(args.updates)})
    report = {
        "purpose": "offline screening of combined smooth and cliff pair supervision",
        "run": str(run), "checkpoint": step, "updates": args.updates,
        "batch_size": args.batch_size, "lr": args.lr,
        "smooth_weight": args.smooth_weight, "cliff_weights": args.cliff_weights,
        "smooth_train": smooth_train.config("slope"),
        "smooth_holdout": smooth_holdout.config("slope"),
        "cliff_train": cliff_train.config("rank"),
        "cliff_holdout": cliff_holdout.config("rank"),
        "results": {},
    }
    for cliff_weight in args.cliff_weights:
        critic = copy.deepcopy(base).train()
        optimizer = torch.optim.Adam(critic.parameters(), lr=args.lr)
        history = []
        for update in range(args.updates + 1):
            if update in checkpoints:
                critic.eval()
                history.append({
                    "update": update,
                    "smooth_train_eval": evaluate_pair_dataset(
                        critic, smooth_train, "slope", smooth_scale),
                    "cliff_train_eval": evaluate_pair_dataset(
                        critic, cliff_train, "rank", cliff_scale),
                    "smooth_holdout": evaluate_pair_dataset(
                        critic, smooth_holdout, "slope", smooth_scale),
                    "cliff_holdout": evaluate_pair_dataset(
                        critic, cliff_holdout, "rank", cliff_scale),
                    **anchor_metrics(critic, reference, obs, act),
                })
                critic.train()
            if update == args.updates:
                break
            index = torch.randint(len(obs), (args.batch_size,), generator=generator)
            prediction = torch.cat(critic(obs[index], act[index]), dim=1)
            with torch.no_grad():
                target = torch.cat(reference(obs[index], act[index]), dim=1)
            anchor_loss = (prediction - target).square().mean()
            smooth_loss, _ = pair_critic_loss(
                critic, smooth_train.sample(args.batch_size), "slope", smooth_scale)
            cliff_loss, _ = pair_critic_loss(
                critic, cliff_train.sample(args.batch_size), "rank", cliff_scale)
            loss = (args.anchor_weight * anchor_loss + args.smooth_weight * smooth_loss
                    + cliff_weight * cliff_loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        report["results"][f"{cliff_weight:g}"] = history
        final = history[-1]
        smooth = final["smooth_holdout"]
        cliff = final["cliff_holdout"]
        print(
            f"cliff_weight={cliff_weight:g}: "
            f"smooth classes={smooth['positive_label_accuracy_min']:.3f}/"
            f"{smooth['negative_label_accuracy_min']:.3f} "
            f"rho={smooth['spearman_min']:.3f}; "
            f"cliff={cliff['sign_agreement_min']:.3f}; "
            f"anchor_rmse={final['anchor_rmse']:.4f}",
            flush=True,
        )

    destination = resolve(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_json(destination, report)
    print(json.dumps({"destination": str(destination)}, indent=2))


if __name__ == "__main__":
    main()
