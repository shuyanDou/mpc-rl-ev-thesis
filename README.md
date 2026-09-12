# Thesis — MPC, SAC, and Residual MPC--RL for EV Torque Vectoring

**Author**: Shuyan Dou
**Programme**: Chalmers University of Technology — M.Sc. Complex Adaptive Systems
**Supervisors**: TBD

## Project goal

Develop and compare three control strategies for an over-actuated electric vehicle
performing the ISO 3888-1 Double Lane Change (DLC) manoeuvre:

1. **Pure MPC** — dynamic-bicycle NMPC with direct yaw moment
2. **Pure RL** — SAC outputs steering rate and, with TV enabled, yaw moment
3. **Residual MPC+RL** — SAC adds a bounded 20% residual to the MPC action

All methods drive the same nonlinear planar double-track plant with combined-slip
brush tyres, individual wheel torque actuation, a shared longitudinal PI loop, and
the same ISO 3888-1-inspired DLC reference.  The active, frozen experiment contract is
in [`EV_TV_DLC_PROTOCOL.md`](EV_TV_DLC_PROTOCOL.md).

## Current progress

- [x] Environment setup (acados + leap-c + PyTorch CUDA)
- [x] Project skeleton
- [x] Full-size double-track plant, brush tyres, and torque allocator
- [x] DLC reference and vehicle-envelope check
- [x] Pure MPC TV-on/off baseline at 70 km/h
- [x] Common Gymnasium environment and KPI/CSV/manifest pipeline
- [x] Pure SAC and residual SAC training/checkpoint smoke tests
- [x] Formal matrix/bootstrap analysis smoke test
- [ ] 12 formal learned-policy training runs
- [ ] Frozen 3-method evaluation matrix and complete manuscript

## Getting started

```bash
source ~/thesis/activate.sh      # activate .venv + set ACADOS_SOURCE_DIR
pip install -e .                 # editable install of leap_ev package
pytest tests -q
python experiments/exp10_ev_dlc_mpc.py --speed-kmh 70
python experiments/exp11_ev_dlc_sac.py --method pure_sac --tv on --smoke
```

## External dependencies and the leap-c patch

`external/acados` and `external/leap-c` are submodules pinned to upstream
commits. All thesis-specific work inside leap-c (the `race_car` / MPCC
examples, the `scripts/race_car/exp01`-`exp10` experiment drivers and the
`diff_mpc` / `sac_fop` modifications) lives in `external/leap-c-thesis.patch`
rather than in a fork, so it is version-controlled here:

```bash
git submodule update --init --recursive   # checks out leap-c at cf0618f
git -C external/leap-c apply ../leap-c-thesis.patch
```

The patch is generated against leap-c `cf0618f` and reproduces the working
tree exactly. To regenerate it after further changes to leap-c:

```bash
git -C external/leap-c add -A -- . ':(exclude)external'
git -C external/leap-c diff --cached --binary HEAD -- . ':(exclude)external' \
    > external/leap-c-thesis.patch
```

## Repository layout

```
thesis/
├── src/ev_tv/            # main package
│   ├── vehicle/          # params, tyre model, dynamics, simulator
│   ├── reference/        # DLC reference generator
│   ├── controllers/      # MPC and SAC/residual inference adapters
│   ├── envs/             # common DLC and residual-training environments
│   ├── metrics/          # KPI functions
│   └── utils/            # logging, plotting
├── experiments/          # plant, MPC, training, evaluation and analysis entry points
├── tests/                # pytest unit tests
├── data/                 # experiment outputs (gitignored)
├── notebooks/            # Jupyter notebooks (gitignored)
└── external/           # acados, leap-c submodules + leap-c-thesis.patch
```
