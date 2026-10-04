"""Canonical exp12 acceptance semantics with no solver or RL dependencies.

The primary gate is the absolute, all-plant-substep lateral bound ``|n| <= 0.17 m``.
The nominal ``0.12 m`` band and lateral acceleration are diagnostics only. Keeping this
module dependency-free lets the acceptance contract be tested without importing gym/acados.
"""
from __future__ import annotations

from math import inf

NOMINAL_N_MAX = 0.12
HARD_N_MAX = 0.17
ALAT_MAX = 4.0
BOUNDARY_EPS = 1e-12

HARD_MAX_ACCEPT_ORDER = [
    'completion', 'hard_boundary_substep_violation', 'timeout',
    'solver_failures', 'fallback_count', 'lap_time_interp_s',
]
NOMINAL_ACCEPT_ORDER = [
    'completion', 'hard_environment_violation', 'nominal_boundary_violations',
    'a_lat_violations', 'max_a_lat_excess', 'timeout', 'solver_failures',
    'fallback_count', 'lap_time_interp_s',
]

# Existing config writers use ACCEPT_ORDER. In exp12 it names the primary hard-max order.
ACCEPT_ORDER = HARD_MAX_ACCEPT_ORDER
N_ACCEPT_GATES = 8


def acceptance_key(result: dict, nominal_boundary: bool = True,
                   a_lat: bool | None = None) -> tuple:
    """Legacy nominal-band ordering, retained only as a reported diagnostic.

    New code must use :func:`hard_max_acceptance_key` for selection and gating.
    """
    if a_lat is None:
        a_lat = False
    lap = result.get('lap_time_interp_s')
    excess = result.get('max_a_lat_excess')
    if excess is None:
        excess = max(0.0, float(result.get('max_abs_a_lat', 0.0)) - ALAT_MAX)
    return (
        0 if result.get('completion') else 1,
        int(bool(result.get('hard_environment_violation', result.get('violation')))),
        int(result.get('nominal_boundary_violations', 0)) if nominal_boundary else 0,
        int(result.get('a_lat_violations', 0)) if a_lat else 0,
        float(excess) if a_lat else 0.0,
        int(bool(result.get('timeout'))),
        int(result.get('solver_failures', 0)),
        int(result.get('fallback_count', 0)),
        inf if lap is None else float(lap),
    )


def is_acceptable(result: dict, nominal_boundary: bool = True,
                  a_lat: bool | None = None) -> bool:
    """Legacy nominal-band verdict, retained for ``acceptable_nominal`` only."""
    return not any(acceptance_key(result, nominal_boundary, a_lat)[:N_ACCEPT_GATES])


def boundary_usage(result: dict) -> dict:
    """Report nominal-band usage and absolute hard-boundary excess."""
    steps = max(1, int(result.get('steps', 0)))
    nominal_steps = int(result.get('nominal_boundary_violations', 0))
    max_abs_n = float(result.get('max_abs_n', inf))
    return {
        'nominal_boundary_steps': nominal_steps,
        'nominal_boundary_fraction': nominal_steps / steps,
        'max_nominal_boundary_excess': max(0.0, max_abs_n - NOMINAL_N_MAX),
        'hard_boundary_excess': max(0.0, max_abs_n - HARD_N_MAX),
        'hard_boundary_substep_violation': bool(max_abs_n > HARD_N_MAX + BOUNDARY_EPS),
    }


def hard_max_acceptance_key(result: dict, a_lat: bool = False) -> tuple:
    """Primary ordering using all-substep ``max_abs_n <= 0.17 m``.

    ``a_lat=False`` is mandatory for the exp12 primary gate. The optional argument exists
    only to emit an explicitly named counterfactual diagnostic.
    """
    lap = result.get('lap_time_interp_s')
    max_abs_n = float(result.get('max_abs_n', inf))
    excess = result.get('max_a_lat_excess')
    if excess is None:
        excess = max(0.0, float(result.get('max_abs_a_lat', 0.0)) - ALAT_MAX)
    return (
        0 if result.get('completion') else 1,
        int(bool(result.get('hard_environment_violation', result.get('violation')))
            or max_abs_n > HARD_N_MAX + BOUNDARY_EPS),
        int(result.get('a_lat_violations', 0)) if a_lat else 0,
        float(excess) if a_lat else 0.0,
        int(bool(result.get('timeout'))),
        int(result.get('solver_failures', 0)),
        int(result.get('fallback_count', 0)),
        inf if lap is None else float(lap),
    )


def hard_max_is_acceptable(result: dict, a_lat: bool = False) -> bool:
    return not any(hard_max_acceptance_key(result, a_lat=a_lat)[:-1])


def annotate_acceptance(result: dict) -> dict:
    """Attach every required exp12 acceptance/reporting field in one place.

    ``acceptable`` and ``is_acceptable`` are compatibility aliases. Their exp12 meaning is
    the primary hard-max rule, never the legacy nominal-band or a_lat rule.
    """
    result.update(boundary_usage(result))
    result['acceptable_nominal'] = is_acceptable(result, a_lat=False)
    result['is_acceptable_hard_max'] = hard_max_is_acceptable(result, a_lat=False)
    result['acceptance_key_hard_max'] = list(hard_max_acceptance_key(result, a_lat=False))
    result['acceptable_a_lat_hard_diagnostic'] = hard_max_is_acceptable(result, a_lat=True)
    result['acceptance_key_a_lat_hard_diagnostic'] = list(
        hard_max_acceptance_key(result, a_lat=True))

    # Compatibility aliases are assigned only from the canonical hard-max verdict/key.
    result['acceptable'] = result['is_acceptable_hard_max']
    result['is_acceptable'] = result['is_acceptable_hard_max']
    result['acceptance_key'] = list(result['acceptance_key_hard_max'])
    return result
