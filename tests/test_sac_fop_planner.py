"""Tests for the learnable, differentiable Frenet MPC planner (SAC-FOP).

These build and compile an acados diff-MPC solver, so they need the acados env
vars (set by ``tests/conftest.py`` / ``source activate.sh``). A small horizon
(``N=20``) keeps code-gen + compile time down.
"""

import numpy as np
import pytest
import torch

from ev_tv.reference.circle_track import CircleTrack
from ev_tv.vehicle.params import FrenetKinematicParams

N_LEARNABLE = 14  # q_diag_sqrt(6) + r_diag_sqrt(2) + q_e_diag_sqrt(6)


@pytest.fixture(scope="module")
def controller():
    from ev_tv.controllers.sac_fop_planner import (
        FrenetSacFopPlannerConfig,
        build_frenet_controller,
    )

    params = FrenetKinematicParams.from_default_vehicle()
    track = CircleTrack(150.0)
    cfg = FrenetSacFopPlannerConfig(
        N_horizon=20, T_horizon=1.0, sref_lookahead=20.0, mode="fast", dtype=torch.float64
    )
    return build_frenet_controller(params, track, cfg=cfg)


def test_param_space_and_default(controller):
    space = controller.param_space
    assert space.shape == (N_LEARNABLE,)

    default = controller.default_param(np.zeros(6))
    assert default.shape == (N_LEARNABLE,)
    # Defaults must lie inside the learnable box.
    assert np.all(default >= space.low - 1e-9)
    assert np.all(default <= space.high + 1e-9)


def test_forward_returns_action(controller):
    # v > 0 so steering is observable (the v=0 null direction is masked in SAC-FOP).
    obs = torch.tensor([[0.0, 0.0, 0.0, 10.0, 0.0, 0.0]], dtype=torch.float64)
    ctx, action = controller(obs, None)
    assert action.shape == (1, 2)
    assert torch.isfinite(action).all()
    assert np.asarray(ctx.status).reshape(-1)[0] == 0


def test_jacobian_action_param_nonzero(controller):
    # Batch of two driving states.
    obs = torch.tensor(
        [[0.0, 0.0, 0.0, 10.0, 0.3, 0.05], [5.0, 0.2, 0.0, 12.0, 0.2, -0.03]],
        dtype=torch.float64,
    )
    ctx, _ = controller(obs, None)
    jac = controller.jacobian_action_param(ctx)  # du0/dp
    assert jac.shape == (2, 2, N_LEARNABLE)
    # The cost weights must influence the first action, else no gradient flows.
    assert np.any(np.abs(jac) > 0.0)


def test_param_perturbation_changes_action(controller):
    """A different cost-weight vector should change the optimal first action."""
    obs = torch.tensor([[0.0, 0.0, 0.0, 10.0, 0.0, 0.0]], dtype=torch.float64)

    default = torch.as_tensor(controller.default_param(np.zeros(6)), dtype=torch.float64)
    space = controller.param_space
    high = torch.as_tensor(space.high, dtype=torch.float64)

    _, a_default = controller(obs, default.unsqueeze(0))
    _, a_high = controller(obs, high.unsqueeze(0))
    assert not torch.allclose(a_default, a_high, atol=1e-6)


@pytest.mark.slow
def test_sac_fop_smoke():
    """End-to-end: a few SAC-FOP training steps run and update the policy."""
    from leap_c.torch.rl.sac_fop import SacFopTrainer, SacFopTrainerConfig

    from ev_tv.controllers.sac_fop_planner import (
        FrenetSacFopPlannerConfig,
        build_frenet_controller,
    )
    from ev_tv.envs.circle_env import CircleEnv

    params = FrenetKinematicParams.from_default_vehicle()
    track = CircleTrack(150.0)
    # float32 throughout: leap-c's SacFopTrainer casts only the critic (not the
    # actor MLP) to the trainer dtype, so float64 would mix dtypes.
    planner_cfg = FrenetSacFopPlannerConfig(
        N_horizon=20, T_horizon=1.0, sref_lookahead=20.0, mode="fast", dtype=torch.float32
    )
    controller = build_frenet_controller(params, track, cfg=planner_cfg)

    cfg = SacFopTrainerConfig()
    cfg.train_steps = 40
    cfg.train_start = 0
    cfg.batch_size = 8
    cfg.update_freq = 4
    cfg.val_freq = 1_000_000  # no validation in the smoke test
    cfg.ckpt_modus = "none"
    cfg.log.csv_logger = False
    cfg.log.tensorboard_logger = False
    cfg.actor.extractor_name = "identity"

    import tempfile

    with tempfile.TemporaryDirectory() as out:
        trainer = SacFopTrainer(
            cfg=cfg,
            val_env=None,
            train_env=CircleEnv(params, track, dt=0.05, num_substeps=3, max_steps=100),
            controller=controller,
            output_path=out,
            device="cpu",
            dtype=torch.float32,
            extractor_cls="identity",
        )
        pi_before = [p.detach().clone() for p in trainer.pi.parameters()]
        trainer.run()
        pi_after = list(trainer.pi.parameters())
        # At least one policy parameter changed -> the update path executed.
        assert any(not torch.allclose(b, a) for b, a in zip(pi_before, pi_after))
