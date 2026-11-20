# Constant-weight maps on mismatched cars (no training)

Written 2026-11-20 before any lap of this experiment (Shuyan's request; LEDGER §18).

## Question

The learners of `formal/mpcc_two_param` adapt only the cost weights (μ, q_c); the MPC's model
stays nominal. If the plant differs from the model, is there anything for such a learner to
adapt to? A weight learner can at best do what the best constant does on each car (the per-car
ceiling); a state-dependent schedule could do more in principle, but on the nominal car it did not
reliably beat the best constant (LEDGER §16). So the question here is whether the best constant
weights change with the car, measured without training:

1. the nominal best constant (1.85, 25.12) on each car: laps inside and mean lap;
2. each car's own best constant (fastest pair with all 20 validation laps inside);
3. the gap between 2 and 1 on fresh test starts;
4. whether one retuned constant, robust over all cars of one mismatch kind, already closes the gap.

## Cars

The plant's parameters are scaled one at a time (prefill_boundary's env construction with the
nominal base plant; the scaled copy of `RaceCarDynamicsParameters` drives the plant integrator and
the plant-side a_lat check). The MPC, its constraints and its fallback keep the nominal model.

| Kind | Parameter in the model | Levels |
|---|---|---|
| steering gain | C2 in dα/dt = v C2 δ − κ ṡ and in a_lat = C2 v² δ + ... | × 0.85, 0.90, 0.95, 1.05, 1.10, 1.15 |
| motor | Cm1 in dv/dt (drive force (Cm1 − Cm2 v) D) | × 0.80, 0.90, 1.10, 1.20 |
| drag | Cr2 in dv/dt (− Cr2 v²) | × 0.50, 0.75, 1.50, 2.00 |

A constant C2 factor is a simplification: it scales the yaw response at every speed, while real
understeer grows with lateral acceleration. It is called a steering-gain mismatch, not a tyre or
grip mismatch. The 2026-10-21 laptop probe (not formal) suggested that Cm1 ±20 % and Cr2 ×0.5-2
shift lap time without changing the ranking of constants; this experiment tests that formally and
adds the lateral parameter.

## Platform

Controller, fallback, lap record and rule of the z = 100 map (`formal/mpcc_mu_qc_map_z100/ctrl.py`,
`formal/mpcc_mu_qc_map_two_z`): every soft constraint's linear slack weight 100, μ compiled per
controller, q_c a parameter, the fallback re-solve at (0.10, 10). Admissible lap: `track_012`
(|n| ≤ 0.12 m at every 0.02 s integration substep). Validation starts 7000-7019 and test starts
8400-8459, both n ~ U[-0.02, 0.02] with s and α nominal. All jobs single-threaded.

**Reconcile first.** The nominal car through this experiment's builder must reproduce the z = 100
map bitwise on (1.85, 25.12) start 7000, (0.10, 10) start 7000 and (2.0, 12.5893) start 7008 (lap
time, max |n|, `track_012`, steps), else the chain stops. Laptop check 2026-11-20: 3/3 bitwise.

## Stages

1. **Coarse map** on the validation starts, 14 mismatched cars × 16 μ × 9 q_c × 20 = 40 320 laps.
   μ ∈ {0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90, 1.10, 1.30, 1.50, 1.60, 1.70, 1.80, 1.85, 1.90,
   2.00}; q_c ∈ {1, 1.58, 2.51, 3.98, 6.31, 10, 15.85, 25.12, 30} (every second value of the map's
   16, and 30). Both grids are subsets of the nominal map, which supplies the nominal car's cells.
2. **Refinement** on the validation starts: around each car's fastest admissible coarse cell, the
   nominal map's fine cells within ±0.10 in μ (step 0.05) and ±2 positions among its 16 q_c values,
   at most 24 new cells per car.
3. **Selection** on the validation starts only. Car best: the fastest admissible cell of the car
   (coarse and refined). Robust constant of a kind: among the coarse cells, the most validation
   laps inside summed over the kind's cars and the nominal car, then the lowest mean of the per-car
   mean laps.
4. **Test** on the 60 test starts, per car: the nominal best, the car best and the robust constant
   of its kind (the nominal car: the nominal best and the three robust constants).

## Decision rules (fixed before any lap)

Per car, comparing a constant with a reference by start (`formal/mpcc_margin_schedule/evaluate.paired`,
test starts):

- **inside room**: the constant has at least 3 more laps inside than the reference and the exact
  McNemar p on the inside outcomes is below 0.05;
- **time room**: on the starts where both are inside, the reference is slower by at least 20 ms on
  average and the bootstrap 95 % interval of that gain lies above 0. 20 ms is about one quantisation
  level of the paired lap differences on the nominal car (Appendix `tab:app_paired`: −20, +2,
  +40 ms) and the spread of the map's 12 fastest admissible pairs (26 ms).

Per kind:

- **nothing to learn** if no car of the kind has room (inside or time) for its own best against
  the nominal best;
- **one retuned constant suffices** if some car has room against the nominal best but no car has
  room for its own best against the kind's robust constant;
- **per-car adaptation could pay** if some car's own best has room against the robust constant.

Also reported: how much the mismatch shifts the nominal best's lap (against the nominal car), the
exits and their positions, solver-failure laps, and the full coarse and refined maps per car.
What a learner would capture of a per-car gap is not measured here (no training).

## Changes

| Date | Change | By |
|---|---|---|
| 2026-11-20 | Protocol written before any lap; code `map3.py`, `chain.sh` | Shuyan / Claude |
