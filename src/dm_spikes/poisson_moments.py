"""Cumulative Poisson moments for a represented, infinite power-law halo.

Cells and interior validation samples are integrated once per halo update.
Interior queries then evaluate a cubic Hermite potential in log radius;
its derivative supplies the force and enclosed mass consistently. Empty
cells and the inner/outer continuations keep their analytic expressions.
"""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import hyp1f1

from ._diagnostics import timed_call
from .density_models import PowerLawPotential


@lru_cache(maxsize=2)
def _rule(order):
    nodes, weights = leggauss(order)
    return (nodes + 1.0) / 2.0, weights / 2.0


def _radius(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("radius must be positive and finite")
    return value


def _log_ratio(r, s):
    ratio = r / s
    return math.log1p((r - s) / s) if 0.5 < ratio < 2.0 else math.log(r) - math.log(s)


def _expm1_linear(x):
    """exp(x)-1-x without losing its quadratic leading term."""
    if abs(x) < 0.01:
        return x * x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (
            1.0 / 120.0 + x * (1.0 / 720.0 + x / 5040.0)))))
    return math.expm1(x) - x


def _expm1_linear_many(x):
    result = np.expm1(x) - x
    small = np.abs(x) < 0.01
    s = x[small]
    result[small] = s * s * (0.5 + s * (1.0 / 6.0 + s * (1.0 / 24.0 + s * (
        1.0 / 120.0 + s * (1.0 / 720.0 + s / 5040.0)))))
    return result


def _quadratic_minimum(c0, c1, c2):
    """Minimum on [0,1], including any interior stationary point."""
    result = np.minimum(c0, c0 + c1 + c2)
    positive = c2 > 0.0
    vertex = np.zeros_like(c0)
    np.divide(-c1, 2.0 * c2, out=vertex, where=positive)
    inside = positive & (vertex > 0.0) & (vertex < 1.0)
    result[inside] = np.minimum(result[inside],
                               c0[inside] + vertex[inside] * (c1[inside] + vertex[inside] * c2[inside]))
    return result


def _prefix(initial, increments):
    values = [initial]
    correction = 0.0
    for increment in increments:
        adjusted = float(increment) - correction
        updated = values[-1] + adjusted
        correction = (updated - values[-1]) - adjusted
        values.append(updated)
    return np.asarray(values)


class PowerLawMomentPotential:
    """Halo-only potential, with Phi(r_ref)=0 and positive cumulative mass.

    ``density`` is the solver's represented density: a PCHIP correction to
    ``initial`` with constant correction outside its grid. Transported tables
    are checked against the entire density state before reuse. No DF table is
    built, and the black hole must be added separately by the caller.
    """

    radial_center_allowed = True

    def __init__(self, density, initial, *, r_ref, rtol=1e-9,
                 diagnostics=None, table_data=None):
        if not isinstance(initial, PowerLawPotential):
            raise TypeError("Poisson moments require an exact power-law initial potential")
        if (getattr(getattr(density, "original", None), "power_law_parameters", None)
                != (initial.rho0, initial.r0, initial.gamma)):
            raise ValueError("represented density and initial power law do not match")
        if not math.isfinite(rtol) or not 2e-13 < rtol < 0.01:
            raise ValueError("moment rtol must lie between 2e-13 and 0.01")
        self.density = density
        self.initial = initial
        self.r_ref = _radius(r_ref)
        self.rtol = float(rtol)
        self.gravity = initial.gravity
        self.inner_scale = float(density.inner_scale)
        self.outer_scale = float(density.outer_scale)
        self.diagnostics = diagnostics
        self._log_phi0 = math.log(initial.phi0)
        self._log_r0 = math.log(initial.r0)
        digest = hashlib.sha256()
        for values in (density.radii, density.values,
                       [initial.rho0, initial.r0, initial.gamma, initial.gravity, self.r_ref]):
            digest.update(np.asarray(values, dtype="<f8").tobytes())
        self.signature = digest.hexdigest()
        if table_data is None:
            self._build()
        else:
            if (table_data.get("kind") != "power_law_moments"
                    or table_data.get("version") != 2
                    or table_data.get("signature") != self.signature
                    or table_data.get("rtol") != self.rtol):
                raise ValueError("Poisson moment table does not match the density state or tolerance")
            self._install(np.array(table_data["arrays"], dtype=float, copy=True))
            self.max_force_validation_error = float(table_data["max_force_validation_error"])
            if not 0.0 <= self.max_force_validation_error <= self.rtol / 8.0:
                raise ValueError("invalid cubic force validation error")
        self.central_potential = float(self.values[0] - self.centered_values[0])
        # The analytic reference for the bounded density tail (improvement 1).
        radius = float(self.radii[-1])
        initial_mass = initial.exponent * self._initial_phi(radius) * radius / self.gravity
        self.outer_mass_offset = float(self.masses[-1] - self.outer_scale * initial_mass)
        self.outer_offset = math.fsum((self.values[-1], -self.outer_scale * self._initial_phi(radius),
                                      self.gravity * self.outer_mass_offset / radius))
        self.tail_mass_bound = self.gravity * (self.masses[-1] + self.outer_scale * initial_mass)
        self._inside = lru_cache(maxsize=4096)(self._inside_uncached)

    def _initial_phi(self, radius):
        return math.exp(self._log_phi0 + self.initial.exponent * (math.log(radius) - self._log_r0))

    def _rho_many(self, log_radii):
        correction = self.density.correction(log_radii)
        if self.density.logarithmic:
            log_rho = (math.log(self.initial.rho0)
                       - self.initial.gamma * (log_radii - self._log_r0) + correction)
            values = np.exp(log_rho)
        else:
            values = (np.exp(math.log(self.initial.rho0)
                             - self.initial.gamma * (log_radii - self._log_r0))
                      * np.maximum(correction, 0.0))
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ArithmeticError("Poisson moment density is non-finite or negative")
        return values

    def _cell_many(self, left, right, order):
        """Vectorized mass, shell and positive potential-increment moments."""
        h = np.log1p((right - left) / left)
        nodes, weights = _rule(order)
        log_radii = np.log(left)[:, None] + h[:, None] * nodes
        radii = left[:, None] * np.exp(h[:, None] * nodes)
        shell = (4.0 * math.pi * h[:, None]) * weights * radii * radii * self._rho_many(log_radii)
        values = np.array([np.sum(shell * radii, axis=1), np.sum(shell, axis=1),
                           np.sum(shell * (-np.expm1(h[:, None] * (nodes - 1.0))), axis=1)]).T
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ArithmeticError("Poisson cell moments are invalid")
        return values

    def _cell(self, left, right, order):
        if left == right:
            return np.zeros(3)
        return self._cell_many(np.array([left]), np.array([right]), order)[0]

    def _build_cells(self, left, right, order):
        values = timed_call(self.diagnostics, "poisson", self._cell_many, left, right, order)
        if self.diagnostics is not None:
            # Report cell quadratures, rather than vectorized Python calls.
            self.diagnostics["poisson_calls"] += len(left) - 1
        return values

    def _build(self):
        grid = list(map(float, self.density.radii))
        if grid[0] < self.r_ref < grid[-1]:
            grid = sorted(set(grid + [self.r_ref]))
        radii = np.asarray(grid)
        depths = np.zeros(len(radii) - 1, dtype=int)
        phi_inner = self.inner_scale * self._initial_phi(radii[0])
        initial_mass = self.initial.exponent * phi_inner * radii[0] / self.gravity

        def bisect(refine, h):
            nonlocal radii, depths
            if np.any(depths[refine] >= 30) or len(h) + np.count_nonzero(refine) > 65536:
                raise ArithmeticError("cubic Poisson potential did not meet its interpolation/shape tolerance")
            left, right = radii[:-1][refine], radii[1:][refine]
            middle = np.exp(np.log(left) + 0.5 * h[refine])
            if np.any((middle <= left) | (middle >= right)):
                raise ArithmeticError("Poisson moment cell reached float64 radius resolution")
            depths = np.repeat(depths + refine, 1 + refine)
            radii = np.sort(np.r_[radii, middle])

        # Validation is performed in batches. Refining the internal potential
        # grid does not change any of the caller's output/density-grid radii.
        while True:
            left, right = radii[:-1], radii[1:]
            h = np.log(right) - np.log(left)
            close = (right - left) <= left
            h[close] = np.log1p((right[close] - left[close]) / left[close])
            smooth = h <= 0.5
            if self.density.logarithmic:
                changes = np.diff(self.density.correction(np.log(radii)))
                smooth &= np.abs(changes) + (3.0 - self.initial.gamma) * h <= 4.0
            if not np.all(smooth):
                bisect(~smooth, h)
                continue
            coarse = self._build_cells(left, right, 8)
            cells = self._build_cells(left, right, 16)
            accepted = np.all(np.abs(coarse - cells) <= self.rtol * np.abs(cells) / 16.0, axis=1)
            masses = _prefix(initial_mass, cells[:, 0])
            fl = self.gravity * masses[:-1] / left
            # Form local coefficients without subtracting large potential
            # values or nearly equal forces. p(t)=h*F_left*t+c2*t²+c3*t³.
            df = fl * np.expm1(-h) + self.gravity * cells[:, 0] / right
            excess = -fl * _expm1_linear_many(-h) + self.gravity * cells[:, 2]
            c2, c3 = 3.0 * excess - h * df, h * df - 2.0 * excess
            increments = fl * (-np.expm1(-h)) + self.gravity * cells[:, 2]
            vacuum = cells[:, 0] == 0.0
            # Positivity over the entire polynomial, not only the samples.
            force_min = _quadratic_minimum(fl, 2.0 * c2 / h, 3.0 * c3 / h)
            mass_slope_min = _quadratic_minimum(
                fl + 2.0 * c2 / h**2, 2.0 * c2 / h + 6.0 * c3 / h**2, 3.0 * c3 / h)
            roundoff = 64.0 * np.finfo(float).eps * np.maximum(fl, self.gravity * masses[1:] / right)
            if self.density.logarithmic:
                accepted &= vacuum | ((force_min >= 0.0) & (mass_slope_min >= -roundoff))
            max_error = 0.0
            for fraction in (0.21132486540518713, 0.5, 0.7886751345948129):
                sample = left * np.exp(h * fraction)
                part_coarse = self._build_cells(left, sample, 8)
                part = self._build_cells(left, sample, 16)
                accepted &= np.all(np.abs(part_coarse - part) <= self.rtol * np.abs(part) / 16.0, axis=1)
                reference_force = self.gravity * (masses[:-1] + part[:, 0]) / sample
                reference_increment = fl * (-np.expm1(-h * fraction)) + self.gravity * part[:, 2]
                force = fl + fraction * (2.0 * c2 + 3.0 * c3 * fraction) / h
                increment = fraction * (h * fl + fraction * (c2 + fraction * c3))
                force_error = np.abs(force - reference_force)
                increment_error = np.abs(increment - reference_increment)
                density_scale = 4.0 * math.pi * self.gravity * sample**2 * self._rho_many(np.log(sample))
                second_scaled = (2.0 * c2 + 6.0 * c3 * fraction) / h**2 - force
                curvature_error = np.abs(second_scaled - (density_scale - 2.0 * reference_force))
                valid = ((force_error <= self.rtol * reference_force / 8.0)
                         & (increment_error <= self.rtol * reference_increment / 8.0)
                         & (curvature_error <= self.rtol**(2.0 / 3.0) * (density_scale + 2.0 * reference_force)))
                if self.density.logarithmic:
                    accepted &= vacuum | valid
                relative = np.divide(force_error, reference_force, out=np.zeros_like(force_error), where=reference_force > 0.0)
                relative[vacuum | (not self.density.logarithmic)] = 0.0
                max_error = max(max_error, float(np.max(relative)))
            if np.all(accepted):
                self.max_force_validation_error = max_error
                break
            bisect(~accepted, h)
        shells = _prefix(0.0, cells[:, 1])
        centered = _prefix(phi_inner, increments)
        # Set temporary boundary arrays for the analytic exterior difference.
        self.radii, self.masses = radii, masses
        if self.r_ref <= radii[0]:
            value = self._inner_difference(radii[0], self.r_ref)
            values = _prefix(value, increments)
        elif self.r_ref >= radii[-1]:
            value = -self._outer_difference(self.r_ref, radii[-1])
            values = _prefix(value, -increments[::-1])[::-1]
        else:
            index = int(np.searchsorted(radii, self.r_ref))
            values = np.r_[_prefix(0.0, -increments[:index][::-1])[:0:-1],
                           _prefix(0.0, increments[index:])]
        self._install(np.vstack((radii, masses, shells, values, centered,
                                 np.r_[increments, 0.0], np.r_[c2, 0.0], np.r_[c3, 0.0],
                                 np.r_[vacuum.astype(float), 0.0])))
        if self.diagnostics is not None:
            for key, value in (("moment_table_builds", 1), ("moment_table_cells", len(cells))):
                self.diagnostics[key] = self.diagnostics.get(key, 0) + value

    def _install(self, arrays):
        if (arrays.ndim != 2 or arrays.shape[0] != 9 or arrays.shape[1] < 3
                or not np.all(np.isfinite(arrays)) or np.any(arrays[0] <= 0.0)
                or np.any(np.diff(arrays[0]) <= 0.0)
                or np.any(arrays[1:3] < 0.0) or np.any(np.diff(arrays[1:3], axis=1) < 0.0)
                or np.any(np.diff(arrays[3:5], axis=1) < 0.0)
                or np.any(arrays[5] < 0.0) or np.any((arrays[8] != 0.0) & (arrays[8] != 1.0))
                or arrays[0, 0] != self.density.radii[0]
                or arrays[0, -1] != self.density.radii[-1]):
            raise ValueError("invalid Poisson moment table")
        arrays.setflags(write=False)
        self._arrays = arrays
        (self.radii, self.masses, self.shells, self.values, self.centered_values,
         self.increments, self.c2, self.c3, self.vacuum) = arrays
        self._widths = np.log1p(np.diff(self.radii) / self.radii[:-1])
        self._forces = self.gravity * self.masses / self.radii

    def _inner_difference(self, upper, lower):
        if self.inner_scale == 0.0 or upper == lower:
            return 0.0
        return self.inner_scale * self._initial_phi(upper) * (-math.expm1(
            -self.initial.exponent * _log_ratio(upper, lower)))

    def _outer_force_scale(self, radius):
        """G*M(r)/r, evaluated without constructing a possibly enormous M(r)."""
        boundary = float(self.radii[-1])
        t = _log_ratio(radius, boundary)
        interior = self.gravity * (self.masses[-1] / boundary) * math.exp(-t)
        if self.outer_scale == 0.0:
            return interior
        return math.fsum((interior,
                         self.outer_scale * self.initial.exponent * self._initial_phi(radius)
                         * (-math.expm1(-(self.initial.exponent + 1.0) * t))))

    def _outer_difference(self, upper, lower):
        if upper == lower:
            return 0.0
        h = _log_ratio(upper, lower)
        a = self.initial.exponent
        interior = self._outer_force_scale(lower) * (-math.expm1(-h))
        if self.outer_scale == 0.0:
            return interior
        return math.fsum((interior,
                         self.outer_scale * self._initial_phi(lower)
                         * (_expm1_linear(a * h) + a * _expm1_linear(-h))))

    def _local(self, left, right):
        return timed_call(self.diagnostics, "poisson_local", self._cell, left, right, 16)

    def _inside_uncached(self, radius):
        if not self.density.logarithmic:
            # A Hermite potential cannot preserve positive mass at a hollow
            # core with Phi-Phi_edge ~ (log r-log r_edge)**4. In the presence
            # of zeros the represented density ratio is itself a cubic, so
            # its exponential-polynomial moments can be evaluated analytically.
            return self._inside_moments(radius, self._analytic_cell)
        index = int(np.searchsorted(self.radii, radius, side="right") - 1)
        if self.radii[index] == radius:
            return float(self.values[index]), float(self._forces[index]), float(self.centered_values[index])
        left, right = float(self.radii[index]), float(self.radii[index + 1])
        h = float(self._widths[index])
        x = _log_ratio(radius, left)
        fl, fr = float(self._forces[index]), float(self._forces[index + 1])
        if self.vacuum[index]:
            increment = fl * (-math.expm1(-x))
            force = fl * math.exp(-x)
            right_increment = fr * (-math.expm1(-_log_ratio(radius, right)))
        else:
            t, u = x / h, _log_ratio(radius, right) / h
            c2, c3 = float(self.c2[index]), float(self.c3[index])
            increment = t * (h * fl + t * (c2 + t * c3))
            right_increment = u * (h * fr + u * (c2 + 3.0 * c3 + u * c3))
            force = (fl + t * (2.0 * c2 + 3.0 * c3 * t) / h if t <= 0.5 else
                     fr + u * (2.0 * (c2 + 3.0 * c3) + 3.0 * c3 * u) / h)
        value = (self.values[index] + increment if self.values[index] >= 0.0 else
                 self.values[index + 1] + right_increment)
        return float(value), force, float(self.centered_values[index] + increment)

    def _inside_direct(self, radius):
        """Independent moment quadrature, retained for numerical validation."""
        return self._inside_moments(radius, self._local)

    def _analytic_cell(self, left, right):
        """Exact moments of the cubic density ratio; no query quadrature.

        For t=(log r-log left)/h, integral(t**n*exp(z*t),0,1)
        =hyp1f1(n+1,n+2,z)/(n+1). The positive shell factor uses an
        absolutely convergent exponential series, avoiding subtraction of
        nearly equal shell and mass moments. Here h<=0.5 and 0<a<2.
        """
        h = _log_ratio(right, left)
        if h == 0.0:
            return np.zeros(3)
        index = int(np.searchsorted(self.density.radii, left, side="right"))
        d = _log_ratio(left, float(self.density.radii[index - 1]))
        c3, c2, c1, c0 = self.density.correction.c[:, index]
        coefficients = np.array([c0 + d * (c1 + d * (c2 + d * c3)),
                                 c1 + d * (2.0 * c2 + 3.0 * d * c3),
                                 c2 + 3.0 * d * c3, c3])
        n = np.arange(4, dtype=float)
        coefficients *= h**n
        a = self.initial.exponent
        mass = float(coefficients @ (hyp1f1(n + 1.0, n + 2.0, (a + 1.0) * h) / (n + 1.0)))
        shell = float(coefficients @ (hyp1f1(n + 1.0, n + 2.0, a * h) / (n + 1.0)))
        j = np.arange(24, dtype=float)[:, None]
        powers = np.r_[1.0, np.cumprod(np.full(23, a * h) / np.arange(1.0, 24.0))]
        shell_weights = np.sum(powers[:, None] * h * hyp1f1(1.0, n + j + 3.0, -h)
                               / ((n + j + 1.0) * (n + j + 2.0)), axis=0)
        local = float(coefficients @ shell_weights)
        log_rho = math.log(self.initial.rho0) - self.initial.gamma * (math.log(left) - self._log_r0)
        scale = 4.0 * math.pi * h * math.exp(log_rho + 2.0 * math.log(left))
        return np.array([scale * left * mass, scale * shell, scale * local])

    def _inside_moments(self, radius, integrate):
        index = int(np.searchsorted(self.radii, radius, side="right") - 1)
        if self.radii[index] == radius:
            return (float(self.values[index]), self.gravity * self.masses[index] / radius,
                    float(self.centered_values[index]))
        left, right = map(float, self.radii[index:index + 2])
        mass_part, _, shell_part = integrate(left, radius)
        mass = self.masses[index] + mass_part
        increment = self.gravity * ((self.masses[index] / left)
                                    * (-math.expm1(-_log_ratio(radius, left))) + shell_part)
        centered = self.centered_values[index] + increment
        if self.values[index] >= 0.0:
            value = self.values[index] + increment
        else:
            _, _, remaining_shell = integrate(radius, right)
            remaining = self.gravity * ((mass / radius) * (-math.expm1(-_log_ratio(right, radius)))
                                        + remaining_shell)
            value = self.values[index + 1] - remaining
        return float(value), float(self.gravity * mass / radius), float(centered)

    def __call__(self, radius):
        radius = _radius(radius)
        if radius == self.r_ref:
            return 0.0
        if radius < self.radii[0]:
            if self.r_ref <= self.radii[0]:
                return math.copysign(self._inner_difference(max(radius, self.r_ref), min(radius, self.r_ref)),
                                     radius - self.r_ref)
            return float(self.values[0] - self._inner_difference(self.radii[0], radius))
        if radius > self.radii[-1]:
            if self.r_ref >= self.radii[-1]:
                return math.copysign(self._outer_difference(max(radius, self.r_ref), min(radius, self.r_ref)),
                                     radius - self.r_ref)
            return float(self.values[-1] + self._outer_difference(radius, self.radii[-1]))
        return self._inside(radius)[0]

    def prime(self, radius):
        radius = _radius(radius)
        if radius < self.radii[0]:
            return (self.inner_scale * self.initial.exponent * self._initial_phi(radius) / radius
                    if self.inner_scale else 0.0)
        if radius > self.radii[-1]:
            return self._outer_force_scale(radius) / radius
        return self._inside(radius)[1] / radius

    def log_circular_momentum_squared(self, log_radius):
        """log(G*M(<r)*r) for the monotone circular-orbit equation.

        The continuations use positive mass terms in log space, even when
        the physical enclosed mass or its product with r would overflow.
        """
        log_radius = float(log_radius)
        radius = _radius(math.exp(log_radius))
        if radius < self.radii[0]:
            return (math.log(self.inner_scale)
                    + self.initial.log_circular_momentum_squared(log_radius)
                    if self.inner_scale else -math.inf)
        if radius > self.radii[-1]:
            interior = (math.log(self.gravity) + math.log(self.masses[-1]) + log_radius
                        if self.masses[-1] else -math.inf)
            if self.outer_scale == 0.0:
                return interior
            t = _log_ratio(radius, float(self.radii[-1]))
            exterior = (math.log(self.outer_scale)
                        + self.initial.log_circular_momentum_squared(log_radius)
                        + math.log(-math.expm1(-(self.initial.exponent + 1.0) * t)))
            return float(np.logaddexp(interior, exterior))
        force_scale = self._inside(radius)[1]
        return math.log(force_scale) + 2.0 * log_radius if force_scale else -math.inf

    def mass(self, radius):
        radius = _radius(radius)
        if radius > self.radii[-1] and self.outer_scale == 0.0:
            return float(self.masses[-1])
        if radius < self.radii[0]:
            force_scale = self.inner_scale * self.initial.exponent * self._initial_phi(radius)
        elif radius > self.radii[-1]:
            force_scale = self._outer_force_scale(radius)
        else:
            force_scale = self._inside(radius)[1]
        value = (force_scale / self.gravity) * radius
        if not math.isfinite(value):
            raise ArithmeticError("enclosed mass exceeds float64")
        return value

    def second(self, radius):
        radius = _radius(radius)
        if self.density.logarithmic and self.radii[0] <= radius < self.radii[-1]:
            index = int(np.searchsorted(self.radii, radius, side="right") - 1)
            force = self._inside(radius)[1]
            if self.vacuum[index]:
                return -2.0 * force / radius / radius
            h = float(self._widths[index])
            t = _log_ratio(radius, float(self.radii[index])) / h
            slope = (2.0 * self.c2[index] + 6.0 * self.c3[index] * t) / h**2
            return float((slope - force) / radius / radius)
        return 4.0 * math.pi * self.gravity * self.density(radius) - 2.0 * self.prime(radius) / radius

    def offset_from_center(self, radius):
        radius = _radius(radius)
        if radius < self.radii[0]:
            return self.inner_scale * self._initial_phi(radius) if self.inner_scale else 0.0
        if radius > self.radii[-1]:
            return float(self.centered_values[-1] + self._outer_difference(radius, self.radii[-1]))
        return self._inside(radius)[2]

    def table_data(self):
        return {"kind": "power_law_moments", "version": 2, "signature": self.signature,
                "rtol": self.rtol, "arrays": self._arrays,
                "max_force_validation_error": self.max_force_validation_error}
