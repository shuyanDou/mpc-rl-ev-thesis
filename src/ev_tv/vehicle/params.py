"""Vehicle parameter sets used by the compact and full-size EV models.

Coefficients are derived from the real EV in ``data_from_group/DefaultVehicle.m``.
All SI units unless noted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class VehicleParams:
    """Physical and actuator parameters of the four-motor passenger EV.

    The nominal chassis values come from ``data_from_group/DefaultVehicle.m`` and
    the tyre stiffnesses from ``data_from_group/tireForcesBrush.m``.  Motor limits
    follow the ``motorOnEachWheel`` drivetrain configuration.  The model deliberately
    keeps only planar states; wheel, roll, pitch, and suspension dynamics are outside
    the thesis scope.
    """

    # Chassis and geometry.
    m: float = 2287.2
    Iz: float = 3499.319
    lf: float = 1.357
    lr: float = 1.380
    track_width: float = 1.609
    cg_height: float = 0.5
    vehicle_length: float = 4.595
    vehicle_width: float = 2.097

    # Tyres and road (per-tyre stiffnesses).
    cornering_stiffness_front: float = 86845.0
    cornering_stiffness_rear: float = 79003.0
    longitudinal_stiffness_front: float = 114680.0
    longitudinal_stiffness_rear: float = 94294.0
    mu: float = 1.0
    wheel_radius: float = 0.340

    # Four identical in-wheel motors, after the fixed reduction gear.
    motor_torque_max: float = 125.0
    motor_power_max: float = 67_000.0
    gear_ratio: float = 10.0

    # Road-load and atmosphere.
    drag_coefficient: float = 0.304
    frontal_area: float = 2.58
    air_density: float = 1.225
    rolling_resistance_coefficient: float = 0.010

    # Actuator and stability limits.
    steering_angle_max: float = math.radians(40.0)
    steering_rate_max: float = 1.0
    yaw_moment_max: float = 6000.0
    beta_max: float = 0.15
    g: float = 9.81

    def __post_init__(self) -> None:
        positive = (
            "m",
            "Iz",
            "lf",
            "lr",
            "track_width",
            "vehicle_length",
            "vehicle_width",
            "cornering_stiffness_front",
            "cornering_stiffness_rear",
            "mu",
            "wheel_radius",
            "motor_torque_max",
            "gear_ratio",
            "steering_angle_max",
            "steering_rate_max",
            "yaw_moment_max",
            "g",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @property
    def wheelbase(self) -> float:
        return self.lf + self.lr

    @property
    def wheel_torque_max(self) -> float:
        """Peak wheel torque after the reduction gear [N m]."""
        return self.motor_torque_max * self.gear_ratio

    @property
    def wheel_force_max(self) -> float:
        """Peak longitudinal contact force implied by the motor limit [N]."""
        return self.wheel_torque_max / self.wheel_radius

    @property
    def static_normal_loads(self) -> tuple[float, float, float, float]:
        """Static normal loads in FL, FR, RL, RR order [N]."""
        front = self.m * self.g * self.lr / self.wheelbase / 2.0
        rear = self.m * self.g * self.lf / self.wheelbase / 2.0
        return (front, front, rear, rear)

    @property
    def aero_drag_factor(self) -> float:
        """Factor ``0.5*rho*Cd*A`` in ``F_drag = factor*v*abs(v)``."""
        return 0.5 * self.air_density * self.drag_coefficient * self.frontal_area

    def with_overrides(self, **changes: float) -> "VehicleParams":
        """Return a validated copy with selected fields replaced."""
        unknown = set(changes).difference(self.__dataclass_fields__)
        if unknown:
            raise AttributeError(f"unknown VehicleParams fields: {sorted(unknown)}")
        return replace(self, **changes)


@dataclass
class FrenetKinematicParams:
    """Lumped-parameter kinematic bicycle model in Frenet coordinates.

    This is the model used by the leap-c race_car example (PR #295), adapted to
    the real EV from ``data_from_group/DefaultVehicle.m``.

    State / control (mirrors race_car ``bicycle_model.py``):
        x = [s, n, alpha, v, D, delta]    u = [derD, derDelta]

    Continuous dynamics:
        Fxd = (Cm1 - Cm2 v) D - Cr2 v^2 - Cr0 tanh(5 v)
        s'     = v cos(alpha + C1 delta) / (1 - kappa(s) n)
        n'     = v sin(alpha + C1 delta)
        alpha' = v C2 delta - kappa(s) s'
        v'     = Fxd / m cos(C1 delta)

    The coefficients are *not* free numbers: the geometric ones come from the
    wheelbase, and the longitudinal ones from a power/resistance model (see
    :meth:`from_default_vehicle`). Simply dropping the real mass into the
    race_car numbers would leave the car unable to move.

    Fields
    ------
    m            : mass [kg]
    C1 = lr/L    : CoG-to-rear fraction [-]
    C2 = 1/L     : inverse wheelbase [1/m]
    Cm1, Cm2     : drive-force coefficients (Fxd model) [N], [N·s/m]
    Cr0          : rolling resistance [N]
    Cr2          : aero drag coefficient (Cr2 v^2) [N·s^2/m^2]

    Vehicle limits (constraint bounds; track geometry such as the lane
    half-width ``n_max`` lives on the track, not here):
    delta_max    : max steering angle [rad]
    ddelta_max   : max steering rate [rad/s]
    D_max        : throttle/duty-cycle bound [-]
    dD_max       : throttle rate bound [1/s]
    a_long_max   : longitudinal accel bound [m/s^2]
    a_lat_max    : lateral accel bound [m/s^2]
    """

    # --- model coefficients ---
    m: float
    C1: float
    C2: float
    Cm1: float
    Cm2: float
    Cr0: float
    Cr2: float

    # --- vehicle limits (used as OCP constraint bounds) ---
    delta_max: float = math.radians(40.0)  # DefaultVehicle.maxSteerAngle
    ddelta_max: float = 1.0                 # DefaultVehicle.maxSteerRate [rad/s]
    D_max: float = 1.0
    dD_max: float = 10.0
    a_long_max: float = 6.0
    a_lat_max: float = 6.0

    def to_dict(self) -> dict[str, float]:
        """Return the seven model coefficients as a dict (race_car convention)."""
        return {
            "m": self.m,
            "C1": self.C1,
            "C2": self.C2,
            "Cm1": self.Cm1,
            "Cm2": self.Cm2,
            "Cr0": self.Cr0,
            "Cr2": self.Cr2,
        }

    @classmethod
    def from_default_vehicle(
        cls,
        a_max: float = 6.0,
        f_roll: float = 0.01,
        rho_air: float = 1.225,
        **overrides: float,
    ) -> "FrenetKinematicParams":
        """Derive the Frenet coefficients from ``DefaultVehicle.m`` (passenger EV).

        Physical source values (DefaultVehicle.m / tireForcesLinear.m):
            mass            m  = 2287.2 kg
            CoG->front axle lf = 1.357 m
            CoG->rear  axle lr = 1.380 m
            drag coeff      Cd = 0.304
            frontal area    A  = 2.58 m^2

        Derivation
        ----------
        Geometry (kinematic bicycle):
            L  = lf + lr
            C1 = lr / L              (≈ 0.504; CoG near mid-wheelbase)
            C2 = 1 / L               (≈ 0.365; was 15.5 for the RC car)
        Powertrain / resistance:
            Cm1 = m * a_max          (peak drive force; pick a_max ≈ 5 m/s^2,
                                      or calibrate from init_drivetrain.m peak
                                      torque / wheel radius 0.34 m)
            Cm2 = 0                  (constant-power droop; refine from peak power)
            Cr0 = f_roll * m * g     (rolling resistance ≈ 224 N)
            Cr2 = 0.5 * rho * Cd * A (aero drag ≈ 0.48)

        Parameters
        ----------
        a_max : float
            Standstill peak acceleration used to size ``Cm1`` [m/s^2].
        f_roll : float
            Rolling-resistance coefficient [-].
        rho_air : float
            Air density [kg/m^3].
        **overrides
            Any field name (e.g. ``Cm2=90.0``, ``a_lat_max=6.0``) to override
            after derivation.
        """
        m = 2287.2
        lf, lr = 1.357, 1.380
        Cd, area = 0.304, 2.58
        g = 9.81

        L = lf + lr
        params = cls(
            m=m,
            C1=lr / L,
            C2=1.0 / L,
            Cm1=m * a_max,
            Cm2=0.0,
            Cr0=f_roll * m * g,
            Cr2=0.5 * rho_air * Cd * area,
        )
        for key, value in overrides.items():
            if not hasattr(params, key):
                raise AttributeError(f"FrenetKinematicParams has no field {key!r}")
            setattr(params, key, value)
        return params
