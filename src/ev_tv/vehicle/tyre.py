"""Tyre force models.

Implements the abstract TyreModel interface plus two concrete models:
  - DugoffTyre  : simplified combined-slip model used in Wenliang 2020, eq. (11)
  - PacejkaTyre : Magic Formula placeholder (Phase 3)

All models follow the sign convention of Wenliang 2020 IEEE TVT:
  alpha  – tyre slip angle  [rad], positive when velocity leans outward
  kappa  – longitudinal slip ratio [-]
  Fz     – normal load      [N],   always positive
  Fx/Fy  – longitudinal / lateral tyre force [N]
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class TyreModel(ABC):
    """Abstract base for all tyre force models."""

    @abstractmethod
    def forces(
        self,
        alpha: float | np.ndarray,
        kappa: float | np.ndarray,
        Fz: float | np.ndarray,
        mu: float,
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        """Compute combined-slip tyre forces.

        Parameters
        ----------
        alpha : float or np.ndarray
            Tyre slip angle [rad].
        kappa : float or np.ndarray
            Longitudinal slip ratio [-].
        Fz : float or np.ndarray
            Normal tyre load [N].
        mu : float
            Road–tyre friction coefficient [-].

        Returns
        -------
        Fx : longitudinal tyre force [N]
        Fy : lateral tyre force [N]
        """
        ...


class DugoffTyre(TyreModel):
    """Dugoff combined-slip tyre model.

    Implements Wenliang 2020 IEEE TVT, eq. (11).

    Parameters
    ----------
    Calpha : float
        Cornering stiffness [N/rad].
    Ckappa : float
        Longitudinal slip stiffness [N/-].
    """

    def __init__(self, Calpha: float, Ckappa: float) -> None:
        self.Calpha = Calpha
        self.Ckappa = Ckappa

    def forces(
        self,
        alpha: float | np.ndarray,
        kappa: float | np.ndarray,
        Fz: float | np.ndarray,
        mu: float,
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        """Compute Dugoff combined-slip forces (eq. 11).

        TODO: implement (Phase 1)
        """
        raise NotImplementedError


class PacejkaTyre(TyreModel):
    """Pacejka Magic Formula tyre model — Phase 3 placeholder."""

    def forces(
        self,
        alpha: float | np.ndarray,
        kappa: float | np.ndarray,
        Fz: float | np.ndarray,
        mu: float,
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        """Not implemented until Phase 3."""
        raise NotImplementedError("Phase 3")
