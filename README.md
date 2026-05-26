# Thesis — MPC + RL for Over-actuated EV Control

**Author**: Shuyan Dou
**Programme**: Chalmers University of Technology — M.Sc. Complex Adaptive Systems
**Supervisors**: TBD

## Project goal

Develop and compare three control strategies for an over-actuated electric vehicle
performing the ISO 3888-1 Double Lane Change (DLC) manoeuvre:

1. **Pure MPC** — OLTV formulation with acados (Phase 1)
2. **Pure RL** — SAC/PPO policy trained in simulation (Phase 2)
3. **Hybrid MPC+RL** — RL adjusts MPC weights online (Phase 2–3)

The vehicle model is a planar double-track with Dugoff tyre forces and
individual wheel torque actuation, following Wenliang et al. (2020) IEEE TVT.

## Phase 1 progress

- [x] Environment setup (acados + leap-c + PyTorch CUDA)
- [x] Project skeleton
- [ ] Vehicle model (planar double-track)
- [ ] DLC reference generator
- [ ] Pure MPC controller (OLTV)
- [ ] Smoke test passing

## Getting started

```bash
source ~/thesis/activate.sh      # activate .venv + set ACADOS_SOURCE_DIR
pip install -e .                 # editable install of leap_ev package
pytest tests/ -v                 # run test suite (all skipped in Phase 1)
```

## Repository layout

```
thesis/
├── src/leap_ev/          # main package
│   ├── vehicle/          # params, tyre model, dynamics, simulator
│   ├── reference/        # DLC reference generator
│   ├── controllers/      # BaseController, PureMPC, PureRL
│   ├── envs/             # Gymnasium DLC environment (Phase 2)
│   ├── metrics/          # KPI functions
│   └── utils/            # logging, plotting
├── experiments/          # numbered experiment scripts (exp01..exp99)
├── configs/              # YAML configs: vehicle, reference, controllers
├── tests/                # pytest unit tests
├── data/                 # experiment outputs (gitignored)
├── notebooks/            # Jupyter notebooks (gitignored)
└── external/             # acados, leap-c (git submodules / installs)
```
