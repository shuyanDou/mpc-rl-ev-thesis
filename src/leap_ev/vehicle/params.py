"""Vehicle parameter dataclass for the planar double-track model.

Parameters follow Wenliang 2020 IEEE TVT, Section II.E (Table I).
All SI units unless noted.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VehicleParams:
    """Physical parameters of a four-wheel over-actuated electric vehicle.

    Attributes correspond directly to the symbols used in:
        Wenliang, et al. (2020) IEEE TVT, Section II.E, Table I.

    All values are in SI units:
        mass         [kg]
        length       [m]
        inertia      [kg·m²]
        stiffness    [N/rad] or [N/slip]
        friction     [-]
    """

    # --- Inertial properties ---
    m: float    # Total vehicle mass [kg]
    Iz: float   # Yaw moment of inertia about CoG [kg·m²]
    Iwi: float  # Wheel rotational inertia (single value, assumed equal) [kg·m²]

    # --- Geometry ---
    lf: float   # Distance from CoG to front axle [m]
    lr: float   # Distance from CoG to rear axle [m]
    hg: float   # Height of centre of gravity [m]

    # --- Tyre / road interaction ---
    Bf: float   # Front tyre stiffness factor in Dugoff model [N/rad]
    Br: float   # Rear  tyre stiffness factor in Dugoff model [N/rad]
    Calpha: float  # Cornering stiffness (same for all wheels) [N/rad]
    Ckappa: float  # Longitudinal slip stiffness (same for all wheels) [N/-]
    mu: float   # Road friction coefficient [-]  (default: 1.0 high-friction)
    re: float   # Effective (rolling) tyre radius [m]

    # --- Constants ---
    g: float = 9.81  # Gravitational acceleration [m/s²]

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def rcv_default(cls) -> "VehicleParams":
        """Return the RCV (Research Connected Vehicle) parameters from Table I.

        Source: Wenliang 2020 IEEE TVT, Section II.E, Table I.
        """
        return cls(
            m=1800.0,
            Iz=3270.0,
            Iwi=2.1,
            lf=1.4,
            lr=1.4,
            hg=0.53,
            Bf=6.0,
            Br=6.0,
            Calpha=80000.0,
            Ckappa=100000.0,
            mu=1.0,
            re=0.324,
            g=9.81,
        )

    @classmethod
    def from_yaml(cls, path: str) -> "VehicleParams":
        """Load parameters from a YAML file.

        Parameters
        ----------
        path : str
            Path to a YAML file with keys matching the dataclass field names.

        Returns
        -------
        VehicleParams
        """
        # TODO: implement YAML loading (Phase 1)
        raise NotImplementedError
