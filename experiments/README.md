# Experiments

## Numbering convention

Each experiment lives in its own file: `expNN_<short_description>.py`.
Files are **never modified after they are committed** — create a new file
for each new variant.  This keeps results reproducible.

| File | Status | Description |
|------|--------|-------------|
| `exp01_vehicle_smoke.py` | Phase 1 | Open-loop step steering smoke test |
| `exp02_pure_mpc_dlc.py`  | Phase 1 | Pure MPC (OLTV) closed-loop DLC |
| `exp04_casadi_race_car.py` | Learning | CasADi 1-D race car (direct multiple-shooting) |
| `exp05_josipkh_race_car.py` | Learning | Minimal CasADi reproduction of josipkh dimensionless-learning-mpc race_car (Frenet minimum-time NMPC) |

## Output directory convention

Each run writes to:

```
data/expNN_<description>/<ISO-timestamp>/
```

Example:

```
data/exp02_mpc_dlc/2025-06-01T14-32-00/
├── exp02_xy.png
├── exp02_tracking.png
└── exp02_kpi.json
```

## Running an experiment

```bash
source ~/thesis/activate.sh
python experiments/exp01_vehicle_smoke.py --output-dir data/exp01_smoke/
```
