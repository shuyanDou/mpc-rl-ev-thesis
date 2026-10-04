"""Reconcile the formal MPCC platform with the development fixed-mu sweep (formal rule 2).

Drives laps of exp13 task 1's 30-start fixed-mu sweep (output/exp12/task1_r2/d2_fixed_landscape,
laptop only) through formal/common/mpcc.py's controller settings and start environments, and
requires every lap time, pass verdict, solver-failure and fallback count to be bitwise equal.
The development sweep used the scan box and a different anchor mu; neither enters a fixed-mu
lap (mu is a runtime parameter, the anchor only matters for a residual actor).

    python -m formal.mpcc_nominal_training.reconcile            # 6 mu x 6 starts, ~3 min
"""

from __future__ import annotations

import argparse
import json

from formal.common import mpcc as P
from formal.common.paths import LEAPC_ROOT

import common as exp12

SWEEP = LEAPC_ROOT / "output" / "exp12" / "task1_r2" / "d2_fixed_landscape" / "raw"
FIELDS = ("lap_time_interp_s", "is_acceptable_hard_max", "solver_failures", "fallback_count",
          "completion", "max_abs_n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mus", default="0.1,0.105,0.1169,0.12,0.125,0.135")
    parser.add_argument("--seeds", default="0,3000,3001,3004,3005,3020")
    args = parser.parse_args()
    mus = [float(x) for x in args.mus.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]

    ref = {}
    for path in SWEEP.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            ref[(round(r["mu_fixed"], 5), r["seed"])] = r

    P.configure()
    kwargs = P.controller_kwargs(threads=1)
    controller = exp12.make_controller(**kwargs)
    fallback = None
    same = total = 0
    for mu in mus:
        for seed in seeds:
            env = P.make_start_env(seed)
            if fallback is None:
                fallback = exp12.Fallback(kwargs, env.unwrapped.cfg)
            result, rows = exp12.rollout(controller, mu=mu, fallback=fallback, env=env,
                                         seed=seed, diagnostics=False)
            rec = P.lap_record(result, rows, seed)
            old = ref[(round(mu, 5), seed)]
            diff = {k: (rec[k], old[k]) for k in FIELDS if rec[k] != old[k]}
            total += 1
            same += not diff
            print(f"mu {mu:.4f} seed {seed}: lap {rec['lap_time_interp_s']} "
                  f"pass {rec['passed']} {'IDENTICAL' if not diff else f'DIFFERS {diff}'}",
                  flush=True)
    print(f"{same}/{total} laps bitwise identical to the development sweep "
          f"(SQP limit {P.SQP_MAX_ITER})")
    raise SystemExit(0 if same == total else 1)


if __name__ == "__main__":
    main()
