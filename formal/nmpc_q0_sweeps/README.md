# Q[0] sweeps on the tracking NMPC

**Question.** Without any learning, how much can the arc-length weight Q[0] of leap-c's
Frenet NMPC buy: as one well-chosen constant, as a "straight / corner" schedule within the
lap, and as a constant tuned to each vehicle? These are the reference policies the two
SAC-FOP learners on this platform are compared with, and they decide the learners' box and
starting value.

**Protocol.** `PROTOCOL.md`, written before the runs: platform and solver settings, starts,
vehicles, admissible lap, selection rule, the three sweeps, statistics.

**Code.** `formal/common/nmpc.py` holds the platform (env, controller, one lap, the lap
record, admissibility, selection rule) and is shared with the later training runs.
`sweep.py` runs one sweep, `analyze.py` reads them, `reconcile.py` checks the platform
against the development runs.

**Run.**

```bash
ALLOW_DIRTY=1 python -m formal.nmpc_q0_sweeps.reconcile --out /tmp/nmpc_reconcile   # or committed, default dir
bash formal/nmpc_q0_sweeps/launch_sweeps.sh 16          # four jobs, 16 single-threaded workers
python -m formal.nmpc_q0_sweeps.analyze --root output/formal/nmpc_q0_sweeps
```

| Run | Laps | Content |
|---|---|---|
| `fixed` | 2013 | Q[0] = 0.010 ... 0.170 (33 values) on 30 validation + 30 test starts + the un-jittered start |
| `fixed_above_box` | 976 | Q[0] = 0.175 ... 0.250, same starts (supplement, outside the requested grid) |
| `schedule` | about 4200 | straight / corner schedules, two rounds on the validation starts, winner on the test starts |
| `per_vehicle` | 3300 | 33 values x 10 vehicles x 10 starts |

A lap takes about 25 s of one core, so the whole set is about 75 core-hours.
