# Environment Snapshot — MPC+RL+CUDA Pipeline

**Verified:** 2026-05-18

## System

| Item | Value |
|------|-------|
| OS / Kernel | Linux DESKTOP-LI4N3MT 6.6.87.2-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64 |
| Python | 3.11.15 (venv at `~/thesis/.venv`) |
| GPU | NVIDIA GeForce GTX 1050 Ti, 4096 MiB |
| Driver (Windows host) | 582.28 |
| CUDA Version (driver cap) | 13.0 |

## Key Component Versions

| Component | Version / Commit |
|-----------|-----------------|
| acados | `e0759960cae76e4f2e8177cf2866a6ab088f4e86` (compiled from source) |
| leap-c | `cf0618f` (main branch, locked) |
| PyTorch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 |
| CasADi | 3.7.2 |
| acados_template | 0.5.1 (editable, source) |
| scipy | 1.15.2 |
| gymnasium | 1.1.1 |
| numpy | 2.4.5 |
| tera_renderer | v0.2.0 (at `~/thesis/external/acados/bin/t_renderer`) |

## Installation Paths

```
~/thesis/
├── .venv/                          # Python 3.11 venv
├── activate.sh                     # source this to activate venv + set env vars
├── external/
│   ├── acados/                     # compiled from source
│   │   ├── lib/libacados.so
│   │   └── bin/t_renderer          # tera_renderer v0.2.0
│   └── leap-c/                     # editable install, locked at cf0618f
├── requirements.txt                # pip freeze snapshot
└── ENVIRONMENT.md                  # this file
```

## Environment Variables (set by activate.sh)

```bash
ACADOS_SOURCE_DIR=$HOME/thesis/external/acados
LD_LIBRARY_PATH=$ACADOS_SOURCE_DIR/lib:$LD_LIBRARY_PATH
```

## Verified Chain — 2026-05-18

All five steps passed:

- [1] leap-c `CartPolePlanner` built via acados + CasADi (code generation + compile) ✓
- [2] Observation tensor created on `cuda:0`, shape `[1, 4]` ✓
- [3] MPC parameter tensor on `cuda:0`, shape `[1, 1]` ✓
- [4] MPC forward pass returned action on `cuda:0`: `tensor([[80.]])` ✓
- [5] GPU matmul `(512×512) @ (512×512).T` completed on GTX 1050 Ti ✓

pytest cartpole: `5 passed` (test_solution[EXTERNAL], test_solution[NONLINEAR_LS],
test_env_terminates, test_env_truncates, test_env_types)

## Known Warnings (non-blocking)

- `acados was compiled without OpenMP` — leap-c runs forward + sensitivity solvers
  sequentially. Recompile acados with `-DACADOS_WITH_OPENMP=ON` if solver speed becomes
  a bottleneck.
- Several `DeprecationWarning` from acados_template 0.5.1 vs leap-c API (end_stages →
  splits). Functional, not critical.

## Reproduction

```bash
source ~/thesis/activate.sh
cd ~/thesis/external/leap-c
python -m pytest tests/leap_c/examples/test_cartpole.py \
    -k "test_solution or test_env_types or test_env_terminates or test_env_truncates" -v
```
