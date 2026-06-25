"""exp03 — 复现 leap-c 官方示例：cartpole + SAC-FOP（可微 MPC 作为 actor 层）。

本脚本是对 leap-c 仓库 `scripts/run_sac_fop.py` 的最小化、自包含复现，
目的是把 leap-c 的「MPC+RL」完整管线在本项目里跑通、看懂，为后续把同样的
SAC-FOP 模式移植到 EV bicycle / DLC 模型做准备。

集成方法（SAC-FOP = First-Order Predictive）
--------------------------------------------------
    观测 obs ──► MLP(特征+策略) ──► MPC 可学习参数 θ ──► acados 求解 OCP ──► 动作 u
                     ▲                                                        │
                     └──────────────  SAC 反向传播（梯度穿过 acados 求解器）  ◄┘

- `create_controller("cartpole")` 构建一个 `ParameterizedController`：
  内部是 acados 的 cartpole OCP，其可学习参数 = 代价权重 q_diag_sqrt / r_diag_sqrt
  （对应论文策略①「RL 调整 MPC 权重」）+ 参考角度 xref1。
- `HierachicalMPCActor`（在 SacFopTrainer 内部构建）：MLP 从 obs 输出这些可学习参数，
  喂给可微 MPC 层求解得到动作。这正是论文策略③「differentiable MPC as actor layer」。
- `SacFopTrainer`：标准 SAC（actor-critic + replay buffer + 温度自适应），
  但 actor 前向里包含 acados 可微求解，梯度通过 acados 的灵敏度回传到 MLP。

用法
----
    source ~/thesis/activate.sh          # 必须：设置 ACADOS_SOURCE_DIR / LD_LIBRARY_PATH
    # 先快速 smoke（几百步）确认管线能跑通：
    python experiments/exp03_cartpole_sac_fop.py --smoke
    # 正式短训练（默认 20k 步，比官方 200k 短，便于在本机观察学习曲线）：
    python experiments/exp03_cartpole_sac_fop.py --train-steps 20000 --device cuda --with-val

产出
----
    logs/cartpole_sac_fop/<时间戳>/ 下包含 CSV 日志、TensorBoard 日志、checkpoint。
    查看学习曲线：tensorboard --logdir logs/cartpole_sac_fop
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from leap_c.examples import create_controller, create_env
from leap_c.run import init_run
from leap_c.torch.rl.sac_fop import SacFopTrainer, SacFopTrainerConfig

# 输出根目录（放在本项目 logs/ 下，保持自包含）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "logs" / "cartpole_sac_fop"


def build_config(train_steps: int, val_freq: int, with_val: bool, seed: int) -> SacFopTrainerConfig:
    """构建 SAC-FOP 训练配置（数值取自官方 run_sac_fop.py 的 cartpole 设置，仅缩短训练步数）。"""
    cfg = SacFopTrainerConfig()

    # ---- 训练循环 ----
    cfg.seed = seed
    cfg.train_steps = train_steps
    cfg.train_start = 0  # 官方 cartpole 设置：从第 0 步就开始更新
    cfg.batch_size = 64
    cfg.buffer_size = 1_000_000
    cfg.gamma = 0.99
    cfg.tau = 0.005
    cfg.soft_update_freq = 1
    cfg.update_freq = 4

    # ---- 验证 ----
    cfg.val_freq = val_freq
    cfg.val_num_rollouts = 20
    cfg.val_deterministic = True
    cfg.val_num_render_rollouts = 0
    cfg.val_render_mode = "rgb_array"
    cfg.val_report_score = "cum"
    cfg.ckpt_modus = "best" if with_val else "last"

    # ---- 优化器 / 温度 ----
    cfg.lr_q = 1e-3
    cfg.lr_pi = 1e-3
    cfg.lr_alpha = 1e-3
    cfg.init_alpha = 0.02
    cfg.target_entropy = None
    cfg.entropy_reward_bonus = True
    cfg.num_critics = 2

    # ---- 日志 ----
    cfg.log.verbose = True
    cfg.log.interval = 1_000
    cfg.log.window = 10_000
    cfg.log.csv_logger = True
    cfg.log.tensorboard_logger = True
    cfg.log.wandb_logger = False

    # ---- critic / actor 网络 ----
    cfg.critic_mlp.hidden_dims = (256, 256, 256)
    cfg.critic_mlp.activation = "relu"
    cfg.critic_mlp.weight_init = "orthogonal"

    # actor：'fop' 变体 = 参数空间噪声、无熵修正（最标准的 SAC-FOP）
    cfg.actor.noise = "param"
    cfg.actor.entropy_correction = False
    cfg.actor.residual = False
    cfg.actor.extractor_name = "identity"
    cfg.actor.distribution_name = "squashed_gaussian"
    cfg.actor.mlp.hidden_dims = (256, 256, 256)
    cfg.actor.mlp.activation = "relu"
    cfg.actor.mlp.weight_init = "orthogonal"

    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="复现 leap-c cartpole + SAC-FOP 示例")
    parser.add_argument("--train-steps", type=int, default=20_000, help="训练步数（官方为 200k）")
    parser.add_argument("--val-freq", type=int, default=5_000, help="验证间隔（步）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu", help="cpu / cuda")
    parser.add_argument("--with-val", action="store_true", help="启用验证环境")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="快速冒烟：仅 300 步、不验证，确认管线端到端能跑通",
    )
    args = parser.parse_args()

    if args.smoke:
        train_steps, val_freq, with_val = 300, 100_000, False
    else:
        train_steps, val_freq, with_val = args.train_steps, args.val_freq, args.with_val

    device = torch.device(args.device)
    dtype = torch.float32

    cfg = build_config(train_steps, val_freq, with_val, args.seed)

    output_path = OUTPUT_ROOT / ("smoke" if args.smoke else f"seed{args.seed}_{train_steps}steps")

    # val_env：用于周期性评估当前策略；train_env：采样环境。
    val_env = create_env("cartpole", render_mode="rgb_array") if with_val else None
    trainer = SacFopTrainer(
        val_env=val_env,
        train_env=create_env("cartpole"),
        controller=create_controller("cartpole"),  # 可微 MPC（acados cartpole OCP）
        output_path=output_path,
        device=device,
        dtype=dtype,
        cfg=cfg,
        extractor_cls="identity",
    )
    init_run(trainer, cfg, output_path)
    final_score = trainer.run()
    print(f"\n[exp03] 训练结束，final score = {final_score}")
    print(f"[exp03] 输出目录：{output_path}")


if __name__ == "__main__":
    main()
