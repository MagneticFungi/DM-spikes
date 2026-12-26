"""Reusable inverse-action table for a centered, infinite power-law halo.

Homogeneity removes the action-scale dimension. Only the shape coordinate
q=L/(J_r+L) is interpolated; every candidate is checked by direct quadrature
in exactly rescaled orbital units before it can be used by the DF.
"""

import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import betaln

from . import adiabatic_map as mapping
from .density_models import PowerLawPotential


class _UnitPowerLawPotential:
    radial_center_allowed = True
    central_potential = 0.0

    def __init__(self, exponent):
        self.exponent = exponent

    def __call__(self, radius):
        return float(radius)**self.exponent

    def prime(self, radius):
        return self.exponent * self(radius) / radius

    def second(self, radius):
        return (self.exponent - 1.0) * self.prime(radius) / radius

    def offset_from_center(self, radius):
        return self(radius)

    def circular_log_radius(self, angular_momentum):
        return (2.0 * math.log(angular_momentum) - math.log(self.exponent)) / (self.exponent + 2.0)


def _scaled_absolute(value, log_scale, name):
    value = mapping._finite_scalar(value, name)
    if value < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    if value == 0.0:
        return 0.0
    # Capping an overflowing absolute tolerance makes it stricter; it never
    # relaxes the requested tolerance. Relative tolerances are unchanged.
    return math.exp(min(math.log(value) - log_scale, math.log(np.finfo(float).max)))


class PowerLawActionTable:
    """Interpolate E_i(J_r,L), with the original action-conservation check.

    For a=2-gamma, b=2a/(a+2), S=J_r+L and S0=r0*sqrt(phi0),
    E_i = phi0 * (S/S0)**b * e(L/S). The stored e(q) is the inverse
    action of the dimensionless potential x**a at J_r=1-q and L=q.
    The scale relation is exact; the interpolation of e(q) is numerical.
    The same table covers every positive, representable action scale.
    """

    def __init__(self, potential, circularities, log_energies):
        if not isinstance(potential, PowerLawPotential):
            raise TypeError("power-law action tables require PowerLawPotential")
        self.potential = potential
        self.circularities = np.array(circularities, dtype=float, copy=True)
        self.log_energies = np.array(log_energies, dtype=float, copy=True)
        if (self.circularities.ndim != 1 or len(self.circularities) < 4
                or self.log_energies.shape != self.circularities.shape
                or not np.all(np.isfinite(self.circularities))
                or not np.all(np.isfinite(self.log_energies))
                or self.circularities[0] != 0.0 or self.circularities[-1] != 1.0
                or np.any(np.diff(self.circularities) <= 0.0)):
            raise ValueError("invalid power-law action table")
        self.circularities.setflags(write=False)
        self.log_energies.setflags(write=False)
        self._interpolator = CubicSpline(
            self.circularities, self.log_energies, extrapolate=False,
        )
        self._exponent = 2.0 * potential.exponent / (potential.exponent + 2.0)
        self._log_phi0 = math.log(potential.phi0)
        self._log_scale = math.log(potential.r0) + 0.5 * self._log_phi0
        self._normalized = _UnitPowerLawPotential(potential.exponent)
        self.accepted = 0
        self.fallback = 0

    def initial_energy(self, target_action, angular_momentum, *, options):
        target = mapping._finite_scalar(target_action, "target_action")
        momentum = mapping._finite_scalar(angular_momentum, "angular_momentum")
        if target < 0.0 or momentum < 0.0 or max(target, momentum) == 0.0:
            raise ValueError("actions must be nonnegative with J_r+L > 0")
        options = dict(options)
        allowed = {"E_bracket", "energy_xtol", "energy_rtol", "maxiter",
                   "action_match_atol", "action_match_rtol", "radial_action_kwargs",
                   "max_bracket_expansions"}
        if options.keys() - allowed:
            raise TypeError(f"unsupported action-map options: {sorted(options.keys() - allowed)}")
        mapping._validate_solver_tolerances(options.get("energy_xtol", 1e-12),
                                           options.get("energy_rtol", 1e-10),
                                           options.get("maxiter", 100))
        expansions = options.get("max_bracket_expansions", 2048)
        if not isinstance(expansions, (int, np.integer)) or expansions < 1:
            raise ValueError("max_bracket_expansions must be a positive integer")
        atol = mapping._finite_scalar(options.get("action_match_atol", 0.0), "action_match_atol")
        rtol = mapping._finite_scalar(options.get("action_match_rtol", 1e-7), "action_match_rtol")
        if atol < 0.0 or rtol < 0.0:
            raise ValueError("action-match tolerances must be nonnegative")
        action_options = options.get("radial_action_kwargs")
        if action_options is not None and not isinstance(action_options, dict):
            raise TypeError("radial_action_kwargs must be a dictionary or None")
        action_options = dict(action_options or {})
        if action_options.keys() & {"return_error", "_minimum_cache"}:
            raise ValueError("radial_action_kwargs cannot override internal action settings")

        # Normalized sums avoid overflow even when J_r+L itself exceeds float64.
        largest = max(target, momentum)
        total_scaled = target / largest + momentum / largest
        q = (momentum / largest) / total_scaled
        log_total = math.log(largest) + math.log(total_scaled)
        resolution = 8.0 * np.finfo(float).eps * largest
        unresolved = 0.0 < target <= resolution and atol + rtol * target < resolution
        # An explicit physical-energy bracket remains the direct solver's contract.
        # Let that solver also report actions below its float64 resolution limit.
        if options.get("E_bracket") is None and not unresolved:
            try:
                log_energy_scale = self._log_phi0 + self._exponent * (log_total - self._log_scale)
                energy_scale = math.exp(log_energy_scale)
                candidate = energy_scale * math.exp(float(self._interpolator(q)))
                if not math.isfinite(candidate) or candidate <= 0.0:
                    raise FloatingPointError("interpolated energy is not representable")
                if target > 0.0 and target / largest <= 1e-4 * total_scaled:
                    action_options["root_xtol"] = min(action_options.get("root_xtol", 1e-12), 1e-14)
                normalized_options = dict(action_options)
                normalized_options["epsabs"] = _scaled_absolute(
                    action_options.get("epsabs", 1e-10), log_total, "epsabs")
                for name in ("orbit_atol", "radicand_atol"):
                    normalized_options[name] = _scaled_absolute(
                        action_options.get(name, 0.0), log_energy_scale, name)
                action, error = mapping.radial_action(
                    candidate / energy_scale, q, self._normalized,
                    return_error=True, **normalized_options,
                )
                normalized_target = (target / largest) / total_scaled
                tolerance = _scaled_absolute(atol, log_total, "action_match_atol") + rtol * max(action, normalized_target)
                if (math.isfinite(action) and math.isfinite(error)
                        and (target == 0.0 or action > 0.0)
                        and abs(action - normalized_target) <= tolerance and error <= tolerance):
                    self.accepted += 1
                    return candidate
            except (ArithmeticError, RuntimeError, ValueError):
                # The original solver retains its refinement and error behavior.
                pass
        self.fallback += 1
        return mapping.solve_initial_energy(
            0.0, momentum, self.potential, self.potential, _target_action=target, **options,
        )

    def map(self, energy_prime, angular_momentum, final_potential, *, options):
        target = mapping.radial_action(
            energy_prime, angular_momentum, final_potential,
            **(options.get("radial_action_kwargs") or {}),
        )
        return self.initial_energy(target, angular_momentum, options=options)


def build_power_law_action_table(potential, *, circularity_points=129, on_progress=None):
    """Build once in dimensionless units, independently of any radial grid.

    Radial and circular endpoints have analytic energies. Interior samples
    use the numerical inverse-action solver. Workers need only the resulting
    node arrays, not a second construction. No file cache is used.
    """
    if not isinstance(potential, PowerLawPotential):
        raise TypeError("power-law action tables require PowerLawPotential")
    if type(circularity_points) is not int or circularity_points < 4:
        raise ValueError("circularity_points must be at least four")
    if on_progress is not None and not callable(on_progress):
        raise TypeError("on_progress must be callable or None")
    report = on_progress if on_progress is not None else lambda message: None
    a = potential.exponent
    b = 2.0 * a / (a + 2.0)
    normalized = _UnitPowerLawPotential(a)
    q = np.sin(np.linspace(0.0, 0.5 * math.pi, circularity_points))**2
    q[0], q[-1] = 0.0, 1.0
    log_energies = np.empty_like(q)
    # J_r(E,0) = sqrt(2)/(pi*a) * B(1/a,3/2) * E**(1/b).
    log_energies[0] = -b * (0.5 * math.log(2.0) - math.log(math.pi * a)
                            + float(betaln(1.0 / a, 1.5)))
    log_energies[-1] = math.log1p(a / 2.0) - a / (a + 2.0) * math.log(a)
    report(f"Tabla de acciones de ley de potencia: 0/{circularity_points} nodos")
    for index in range(1, circularity_points - 1):
        momentum = float(q[index])
        energy = mapping.solve_initial_energy(
            0.0, momentum, normalized, normalized, _target_action=1.0 - momentum,
            action_match_rtol=1e-9,
            radial_action_kwargs={"epsabs": 0.0, "epsrel": 1e-10},
        )
        log_energies[index] = math.log(energy)
        if index % 16 == 0:
            report(f"Tabla de acciones de ley de potencia: {index + 1}/{circularity_points} nodos")
    table = PowerLawActionTable(potential, q, log_energies)
    report(f"Tabla de acciones de ley de potencia lista: {circularity_points} nodos; "
           "se reutiliza en todos los radios e iteraciones")
    return table
