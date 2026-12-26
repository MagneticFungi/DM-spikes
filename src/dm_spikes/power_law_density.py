"""Finite, scaled density quadrature for an infinite power-law initial DF.

The infinite part is integrated analytically only after a potential comparison
bounds its error. No fit to sampled DF values, energy cutoff, or assumption of
an unchanged final DF is used. See docs/dm_spikes_power_law_density.md.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad_vec
from scipy.special import betainc, betaln, hyp2f1, logsumexp


@lru_cache(maxsize=8)
def _angular_rule(order):
    nodes, weights = leggauss(order)
    theta = (nodes + 1.0) * (math.pi / 4.0)
    return np.sin(theta), np.log(weights * (math.pi / 4.0) * np.sin(theta))


def _exp(value):
    try:
        result = math.exp(value)
    except OverflowError as exc:
        raise ArithmeticError("scaled power-law density exceeds float64") from exc
    if not math.isfinite(result):
        raise ArithmeticError("scaled power-law density is non-finite")
    return result


def _log_beta_fraction(p, x):
    # B_x(p,3/2) = x**p/p * 2F1(p,-1/2;p+1;x). Here x <= 1/2,
    # so the hypergeometric factor lies between sqrt(1-x) and 1.
    # Unlike betainc followed by log, this does not underflow for p near 200.
    if x > 0.5:
        return math.log(float(betainc(p, 1.5, x)))
    factor = float(hyp2f1(p, -0.5, p + 1.0, x))
    if not math.isfinite(factor) or factor <= 0.0:
        raise ArithmeticError("power-law tail beta integral is invalid")
    return p * math.log(x) - math.log(p) + math.log(factor) - float(betaln(p, 1.5))


def _integrate_positive(function, left, right, *, points, epsabs, epsrel, limit):
    """Finite Gauss-Kronrod quadrature without epsilon extrapolation.

    A narrow, finite endpoint contribution can resemble a divergent power
    to QUADPACK's extrapolation even while direct subdivision converges.
    Sum the resolved cells instead; retain both the local convergence check
    and the caller's independent budget for the complete density integral.
    ``workers=1`` prevents nested process pools inside radial workers.
    """
    if left == right:
        return 0.0, 0.0
    value, error, info = quad_vec(
        function, left, right, epsabs=epsabs, epsrel=epsrel, limit=limit,
        points=sorted(set(points)) or None, quadrature="gk21", workers=1,
        full_output=True,
    )
    value, error = float(value), float(error)
    if not all(math.isfinite(v) and v >= 0.0 for v in (value, error)):
        raise ArithmeticError("power-law density quadrature is invalid")
    if not info.success or error > max(epsabs, epsrel * value):
        raise ArithmeticError(
            f"power-law density quadrature did not converge on [{left:g}, {right:g}]: "
            f"{info.message}; error={error:.6g}, budget={max(epsabs, epsrel * value):.6g}"
        )
    return value, error


class PowerLawDensityIntegral:
    """Integrate a mapped DF with a certified *model* tail comparison.

    The caller supplies a globally valid bound
        |Phi_f(r) - (C*Phi_i(r) + B)| <= K/r,  r > 0.
    Poisson and action quadratures retain their own numerical tolerances;
    the comparison is not an interval-arithmetic certificate for roundoff.
    ``initial_energy`` must still perform the ordinary action map.
    """

    def __init__(self, initial, initial_energy, *, outer_scale, offset,
                 mass_bound, diagnostics=None):
        if (not math.isfinite(outer_scale) or outer_scale <= 0.0
                or not math.isfinite(offset)
                or not math.isfinite(mass_bound) or mass_bound < 0.0):
            raise ValueError("invalid power-law potential comparison")
        self.initial = initial
        self.initial_energy = initial_energy
        self.outer_scale = outer_scale
        self.offset = offset
        self.mass_bound = mass_bound  # K, including G and the central point mass
        self.diagnostics = diagnostics
        self.a = initial.exponent
        self.p = initial.gamma / self.a
        self.beta = self.p + 1.5
        self.b = 2.0 * self.a / (self.a + 2.0)
        self.log_kappa = -2.0 * math.log(outer_scale) / (self.a + 2.0)
        self.log_af = (math.log(initial.phi0) - self.a * math.log(initial.r0)
                       + math.log(outer_scale))
        self.last_diagnostics = None

    def _tail_bound(self, x, *, radius, q_min, capture_energy, scale):
        """Uniform |f_mapped/f_homogeneous-1| bound above this energy.

        Let q=E-B, r_E=(q/A_f)**(1/a), epsilon=K/(q*r_E).
        Both radial actions vanish beyond
        R*=r_E*(1+epsilon)**(1/a). The square-root inequality gives
        |J_f-J_0| <= 2*sqrt(2*K*R*)/pi. A positive lower bound on J_0
        is obtained by integrating only r/r_E in [1/4,1/2], uniformly
        over all locally accessible L. All bounds improve as q increases.
        """
        q = math.fsum((q_min, scale * ((1.0 - x) / x)))
        if not math.isfinite(q) or q <= 0.0:
            return math.inf
        log_q = math.log(q)
        log_re = (log_q - self.log_af) / self.a
        log_l2 = (math.log(2.0) + 2.0 * (math.log(radius) - log_re)
                  + math.log1p(abs(capture_energy - q_min) / q))
        if log_l2 >= 0.0:
            return math.inf
        gap = 2.0 * (-math.expm1(-self.a * math.log(2.0))) - 16.0 * math.exp(log_l2)
        if gap <= 0.0:
            return math.inf
        if self.mass_bound == 0.0:
            relative_action = 0.0
        else:
            log_epsilon = math.log(self.mass_bound) - log_q - log_re
            if log_epsilon >= 0.0:
                return math.inf
            log_radius_ratio = math.log1p(math.exp(log_epsilon)) / self.a
            log_relative = (math.log(8.0) + 0.5 * (
                math.log(2.0) + log_epsilon + log_radius_ratio - math.log(gap)))
            if log_relative >= 0.0:
                return math.inf
            relative_action = math.exp(log_relative)
        if relative_action >= 1.0:
            return math.inf
        # Homogeneity gives d log(J_0)/d log(q) >= 1/b. Consequently
        # E_i/(kappa*q) lies between (1-d)**b and (1+d)**b.
        lower = self.b * math.log1p(-relative_action)
        upper = self.b * math.log1p(relative_action)
        try:
            return max(abs(math.expm1(-self.beta * lower)),
                       abs(math.expm1(-self.beta * upper)))
        except OverflowError:
            return math.inf

    def _log_reference_tail(self, z, q_min):
        """Integral of sqrt(z)*(kappa*(z+q_min))**(-beta), fully normalized.

        Keep the energy offset exactly: dropping it would require absurdly
        large energies near gamma=2 even when the action perturbation is tiny.
        """
        normalization = math.log(self.initial.rho0) - self.beta * self.log_kappa
        if q_min > 0.0:
            return (normalization - self.p * (math.log(q_min) - math.log(self.initial.phi0))
                    + _log_beta_fraction(self.p, q_min / (q_min + z)))
        factor = float(hyp2f1(self.p, self.beta, self.p + 1.0, -q_min / z))
        if not math.isfinite(factor) or factor <= 0.0:
            raise ArithmeticError("power-law reference tail is invalid")
        return (normalization - self.p * (math.log(z) - math.log(self.initial.phi0))
                - math.log(self.p) - float(betaln(self.p, 1.5)) + math.log(factor))

    def __call__(self, radius, phi, capture_l, *, epsabs, epsrel, limit,
                 energy_scale=None):
        capture_speed = capture_l / radius
        capture_energy = 0.5 * capture_speed**2
        energy_min = math.fsum((phi, capture_energy))
        q_min = math.fsum((phi, -self.offset, capture_energy))
        outer_phi = _exp(self.log_af + self.a * math.log(radius))
        if self.mass_bound == 0.0:
            # Globally homogeneous potential: even with capture the complete
            # beta integral is exact. Avoid subtracting a large gauge offset.
            q_min = math.fsum((outer_phi, capture_energy))
        scale = ((abs(q_min) if q_min != 0.0 else outer_phi) if energy_scale is None
                 else float(energy_scale))
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("energy_scale must be positive and finite")
        log_scale = math.log(scale)
        log_a = (math.log(self.initial.rho0) - self.beta * self.log_kappa
                 - self.p * (log_scale - math.log(self.initial.phi0)))
        # Scale the *complete* integrand, not the DF alone. This also handles
        # initial density normalizations far above/below unity.
        log_density_scale = (math.log(self.initial.rho0)
                             - self.initial.gamma * (math.log(radius) - math.log(self.initial.r0)))
        log_prefactor = log_a - log_density_scale
        log_beta = float(betaln(self.p, 1.5))

        if self.mass_bound == 0.0:
            log_density = (math.log(self.initial.rho0) - self.beta * self.log_kappa
                           - self.p * (math.log(q_min) - math.log(self.initial.phi0)))
            value = _exp(log_density)
            if value == 0.0:
                raise ArithmeticError("power-law density is outside the positive float64 range")
            self._record(value, 0.0, 1.0, 0, 0)
            return value

        x_tail = 0.5
        for _ in range(512):
            tail_bound = self._tail_bound(
                x_tail, radius=radius, q_min=q_min,
                capture_energy=capture_energy, scale=scale,
            )
            if tail_bound <= epsrel / 32.0:
                break
            x_tail *= 0.5
        else:
            raise ArithmeticError("power-law density tail comparison did not meet tolerance")

        evaluations = 0
        asymptotic_evaluations = 0

        @lru_cache(maxsize=1024)
        def log_ratio(log_x, z):
            nonlocal evaluations, asymptotic_evaluations
            # Some steep power laws have apocenters outside float64 even at
            # moderate energies. Use the same uniform bound *before* asking
            # for an orbit, never as an exception-driven fallback.
            local_bound = self._tail_bound(
                math.exp(log_x), radius=radius, q_min=q_min,
                capture_energy=capture_energy, scale=scale,
            )
            if local_bound <= epsrel / 32.0:
                asymptotic_evaluations += 1
                q = math.fsum((q_min, z))
                return -self.beta * (math.log(q) - log_scale + log_x)
            energy = math.fsum((energy_min, z))
            angular_scale = radius * math.sqrt(2.0 * z)
            previous = None
            for order in (8, 16, 32, 64, 128, 256):
                sines, log_weights = _angular_rule(order)
                terms = []
                for sine, log_weight in zip(sines, log_weights):
                    momentum = math.hypot(capture_l, angular_scale * float(sine))
                    initial_energy = float(self.initial_energy(energy, momentum))
                    evaluations += 1
                    if not math.isfinite(initial_energy) or initial_energy <= 0.0:
                        raise ArithmeticError("power-law action map returned invalid initial energy")
                    log_q = (log_x + math.log(initial_energy) - log_scale
                             - self.log_kappa)
                    terms.append(float(log_weight) - self.beta * log_q)
                refined = float(logsumexp(terms))
                if previous is not None and abs(refined - previous) <= math.log1p(epsrel / 8.0):
                    return refined
                previous = refined
            raise ArithmeticError("power-law angular density quadrature did not converge")

        def low_integrand(u):
            if u == 0.0:
                return 0.0
            log_one_plus = math.log1p(u * u)
            return _exp(log_prefactor + log_ratio(-log_one_plus, scale * u * u) + math.log(2.0)
                        + 2.0 * math.log(u) - self.beta * log_one_plus - log_beta)

        def high_integrand(s):
            x = math.exp(-s)
            z = scale * math.expm1(s)
            return _exp(log_prefactor + log_ratio(-s, z) - self.p * s
                        + 0.5 * math.log1p(-x) - log_beta)

        absolute = (_exp(min(690.0, math.log(epsabs) - log_density_scale))
                    if epsabs else 0.0)

        # Resolve the narrow E-B~0 transition even when the local binding
        # energy is many orders above the halo scale (near the capture edge).
        # K/r=A_f*r**a sets a conservative transition energy. Without these
        # anchors a global rule can miss a thin boundary layer entirely.
        transition_energy = _exp((self.log_af + self.a * math.log(self.mass_bound))
                                 / (self.a + 1.0))
        low_points, high_points = [], []
        high_end = -math.log(x_tail)
        for multiplier in (-10.0, -1.0, 0.0, 1.0, 10.0):
            z = math.fsum((multiplier * transition_energy, -q_min))
            if z <= 0.0:
                continue
            ratio = z / scale
            if ratio < 1.0:
                low_points.append(math.sqrt(ratio))
            else:
                coordinate = math.log1p(ratio)
                if math.log(2.0) < coordinate < high_end:
                    high_points.append(coordinate)

        low, low_error = _integrate_positive(
            low_integrand, 0.0, 1.0, points=low_points,
            epsabs=absolute / 8.0, epsrel=epsrel / 8.0, limit=limit,
        )
        # The density tolerance applies to the sum, not to a potentially
        # negligible component in isolation. Keep a strict global check below.
        high_absolute = max(absolute, epsrel * low) / 8.0
        high, high_error = _integrate_positive(
            high_integrand, math.log(2.0), high_end, points=high_points,
            epsabs=high_absolute, epsrel=epsrel / 8.0, limit=limit,
        )
        z_tail = scale * ((1.0 - x_tail) / x_tail)
        tail = _exp(self._log_reference_tail(z_tail, q_min) - log_density_scale)
        total = math.fsum((low, high, tail))
        asymptotic_error = math.fsum((tail * tail_bound,
                                     (low + high) * epsrel / 32.0 if asymptotic_evaluations else 0.0))
        error = math.fsum((low_error, high_error, asymptotic_error))
        if total <= 0.0 or error > max(absolute, epsrel * total) / 2.0:
            raise ArithmeticError("power-law density exceeds its quadrature/tail error budget")
        value = _exp(log_density_scale + math.log(total))
        if value == 0.0:
            raise ArithmeticError("power-law density is outside the positive float64 range")
        self._record(value, value * (asymptotic_error / total), x_tail,
                     evaluations, asymptotic_evaluations)
        return value

    def _record(self, value, tail_error, x_tail, evaluations, asymptotic_evaluations):
        self.last_diagnostics = {
            "density": value, "tail_error_bound": tail_error,
            "tail_x": x_tail, "mapped_evaluations": evaluations,
            "asymptotic_evaluations": asymptotic_evaluations,
        }
        if self.diagnostics is not None:
            self.diagnostics["power_law_density_calls"] = self.diagnostics.get("power_law_density_calls", 0) + 1
            self.diagnostics["power_law_tail_error_bound"] = self.diagnostics.get("power_law_tail_error_bound", 0.0) + tail_error
