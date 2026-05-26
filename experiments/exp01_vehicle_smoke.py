"""Experiment 01 — Vehicle model smoke test (open-loop step steering).

Procedure:
  1. Load RCV default parameters.
  2. Construct DugoffTyre, PlanarDoubleTrackModel, Simulator.
  3. Apply a step steering input (delta_f = 0.05 rad) for 5 seconds.
  4. Plot X–Y trajectory and omega_z time series.

Output:
  <output_dir>/exp01_xy.png
  <output_dir>/exp01_omega_z.png

Usage:
  python experiments/exp01_vehicle_smoke.py --output-dir data/exp01_smoke/
"""

from __future__ import annotations

import argparse

from leap_ev.vehicle.params import VehicleParams
from leap_ev.vehicle.tyre import DugoffTyre
from leap_ev.vehicle.planar_dt import PlanarDoubleTrackModel
from leap_ev.vehicle.simulator import Simulator
from leap_ev.utils.plotting import plot_xy_trajectory, plot_yaw_rate_and_sideslip
from leap_ev.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Run open-loop 5-second step steering smoke test.

    TODO: implement (Phase 1)
    """
    args = _parse_args()
    logger.info("Starting exp01 — vehicle smoke test")

    # --- 1. Parameters ---
    params = VehicleParams.rcv_default()

    # --- 2. Model stack ---
    tyre = DugoffTyre(Calpha=params.Calpha, Ckappa=params.Ckappa)
    model = PlanarDoubleTrackModel(params=params, tyre=tyre)
    sim = Simulator(model=model, dt=0.01, method="rk4")

    # --- 3–4. Simulate and plot ---
    # TODO: build u_seq with constant delta_f = 0.05 rad, run sim.rollout,
    #       save plots to args.output_dir (Phase 1)
    raise NotImplementedError("exp01 not yet implemented — Phase 1")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Optional override YAML")
    parser.add_argument(
        "--output-dir", default="data/exp01_smoke/", help="Directory for output plots"
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
