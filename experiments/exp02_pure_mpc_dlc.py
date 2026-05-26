"""Experiment 02 — Pure MPC (OLTV) closed-loop DLC.

Procedure:
  1. Load vehicle params and MPC config.
  2. Generate DLC reference trajectory.
  3. Run closed-loop simulation with PureMPCController.
  4. Compute KPIs: passing_velocity, RMS tracking error, solver timing.
  5. Save plots and KPI summary.

Output:
  <output_dir>/exp02_xy.png
  <output_dir>/exp02_tracking.png
  <output_dir>/exp02_kpi.json

Usage:
  python experiments/exp02_pure_mpc_dlc.py --output-dir data/exp02_mpc_dlc/
"""

from __future__ import annotations

import argparse

from leap_ev.vehicle.params import VehicleParams
from leap_ev.vehicle.tyre import DugoffTyre
from leap_ev.vehicle.planar_dt import PlanarDoubleTrackModel
from leap_ev.vehicle.simulator import Simulator
from leap_ev.reference.dlc import generate_dlc_reference
from leap_ev.controllers.pure_mpc import PureMPCController
from leap_ev.metrics.kpi import passing_velocity, rms_tracking_error, solver_time_stats
from leap_ev.utils.logging import get_logger

logger = get_logger(__name__)

_DEFAULT_MPC_CONFIG = "configs/controllers/pure_mpc_oltv.yaml"
_DEFAULT_VX = 85.0 / 3.6  # ISO 3888-1 target: 85 km/h → m/s


def main() -> None:
    """Run pure MPC closed-loop DLC and report KPIs.

    TODO: implement (Phase 1)
    """
    args = _parse_args()
    logger.info("Starting exp02 — pure MPC DLC")

    params = VehicleParams.rcv_default()

    # TODO: build model, generate reference, instantiate controller,
    #       run closed-loop loop, compute KPIs, save outputs (Phase 1)
    raise NotImplementedError("exp02 not yet implemented — Phase 1")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=_DEFAULT_MPC_CONFIG)
    parser.add_argument("--vx-target", type=float, default=_DEFAULT_VX)
    parser.add_argument("--output-dir", default="data/exp02_mpc_dlc/")
    return parser.parse_args()


if __name__ == "__main__":
    main()
