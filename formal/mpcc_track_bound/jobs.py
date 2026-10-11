"""Sharded evaluation jobs: every shard is one formal run with its own manifest.

A stage (``sweep``, ``e3val``, ...) has a deterministic job list. Shard ``i/n`` drives the
jobs ``j`` with ``j % n == i`` and appends one JSON line per job to
``<OUTPUT>/mpcc_track_bound/<stage>_shard<i>of<n>/laps.jsonl``. ``load_stage`` reads every
shard of a stage back and checks that each job ran exactly once.

A copy of formal/mpcc_margin_schedule/jobs.py writing to this experiment's output folder (that
module is bound to its own experiment name and is left unchanged).
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from formal.common import manifest
from formal.common.paths import OUTPUT_ROOT, run_dir

from formal.mpcc_track_bound.bound import EXPERIMENT


def shard_dir(stage: str, shard: str) -> Path:
    index, count = (int(x) for x in shard.split("/"))
    if not 0 <= index < count:
        raise SystemExit("--shard must be i/n with 0 <= i < n")
    return run_dir(EXPERIMENT, f"{stage}_shard{index:02d}of{count:02d}")


def run_shard(stage: str, shard: str, jobs: list[dict], work, config: dict) -> None:
    """Drive this shard's jobs; ``work(job) -> dict`` returns the record to store."""
    index, count = (int(x) for x in shard.split("/"))
    out = shard_dir(stage, shard)
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    mine = [j for k, j in enumerate(jobs) if k % count == index]
    record = manifest.start(out, EXPERIMENT, dict(stage=stage, shard=shard, n_jobs_total=len(jobs),
                                                  n_jobs_shard=len(mine), **config))
    status, done, t0 = "failed", 0, time.monotonic()
    try:
        with (out / "laps.jsonl").open("a") as fh:
            for job in mine:
                t = time.monotonic()
                rec = work(job)
                rec = dict(job=job, wall_s=time.monotonic() - t, **rec)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done += 1
                print(f"[{stage} {shard}] {done}/{len(mine)} {job} "
                      f"012={rec.get('pass_012')} 017={rec.get('pass_017')} "
                      f"lap={rec.get('lap_time_interp_s')}", flush=True)
        status = "finished"
    except Exception:
        traceback.print_exc()
        raise
    finally:
        manifest.finish(out, record, status, jobs_done=done,
                        seconds_per_job=(time.monotonic() - t0) / max(done, 1))


def load_stage(stage: str, expected: list[dict] | None = None) -> list[dict]:
    """All records of a stage; with ``expected``, every job must be present exactly once."""
    root = OUTPUT_ROOT / EXPERIMENT
    recs = []
    for d in sorted(p for p in root.glob(f"{stage}_shard*of*") if p.is_dir()):  # not the .log files
        m = json.loads((d / "manifest.json").read_text())
        if m.get("status") != "finished":
            raise SystemExit(f"{d} has status {m.get('status')!r}, not 'finished'")
        recs += [json.loads(line) for line in (d / "laps.jsonl").read_text().splitlines()
                 if line.strip()]
    if expected is not None:
        key = lambda j: json.dumps(j, sort_keys=True)  # noqa: E731
        got = [key(r["job"]) for r in recs]
        want = sorted(key(j) for j in expected)
        if sorted(got) != want:
            missing = set(want) - set(got)
            extra = len(got) - len(set(got))
            raise SystemExit(f"stage {stage}: {len(missing)} jobs missing, {extra} duplicated")
    return recs


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")
