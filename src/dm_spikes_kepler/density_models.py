"""Importable factories for JSON profile jobs; all callables are built locally.

Initial densities, potentials and exact distribution functions use the scalar
API units (pc, Msun, km/s). The adiabatic action map remains numerical.
"""

import math

from scipy.special import betaln

from .constants import G


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def power_law(*, rho0, r0, gamma):
    """rho(r) = rho0 * (r/r0)**(-gamma), with 0 < gamma < 3."""
    rho0, r0 = _positive(rho0, "rho0"), _positive(r0, "r0")
    gamma = _positive(gamma, "gamma")
    if gamma >= 3:
        raise ValueError("gamma must be below 3 for locally integrable mass")

    def density(r):
        return rho0 * (r / r0) ** (-gamma)

    density.prime = lambda r: -gamma * density(r) / r
    density.second = lambda r: gamma * (gamma + 1) * density(r) / r / r
    return density


def power_law_potential(*, rho0, r0, gamma, G=G):
    """Potential of an infinite power-law halo, with phi(0)=0.

    This energy zero keeps central energy differences resolvable for shallow
    cusps. It is valid for 0 < gamma < 2; energies supplied to the initial
    distribution function must use this same zero.
    """
    rho0, r0 = _positive(rho0, "rho0"), _positive(r0, "r0")
    gamma, gravity = _positive(gamma, "gamma"), _positive(G, "G")
    if gamma >= 2.0:
        raise ValueError("gamma must be below 2 for a finite central potential")
    exponent = 2.0 - gamma
    scale = 4.0 * math.pi * gravity * rho0 * r0**2 / ((3.0 - gamma) * exponent)

    def potential(r):
        r = _positive(r, "r")
        return scale * (r / r0) ** exponent

    potential.prime = lambda r: exponent * potential(r) / r
    potential.second = lambda r: (exponent - 1.0) * potential.prime(r) / r
    potential.central_potential = 0.0
    return potential


def power_law_df(*, rho0, r0, gamma, G=G):
    """Exact isotropic DF for the infinite power law, with Phi(0)=0.

    For 0 < gamma < 2, phi0 = Phi(r0), p = gamma/(2-gamma), beta = p+3/2:

        f(E) = rho0/(2*pi*phi0)**(3/2) * Gamma(beta)/Gamma(p)
               * (phi0/E)**beta,  E > 0.

    f is in Msun pc^-3 (km/s)^-3. The log-beta identity evaluates the
    gamma ratio without large intermediate values. E <= 0 is outside the
    supported energy domain, as in the confining Eddington callable.
    """
    potential = power_law_potential(rho0=rho0, r0=r0, gamma=gamma, G=G)
    rho0, r0, gamma = float(rho0), float(r0), float(gamma)
    phi0 = _positive(potential(r0), "phi0")
    p = gamma / (2.0 - gamma)
    beta = p + 1.5
    log_phi0 = math.log(phi0)
    # Gamma(p+3/2)/Gamma(p) = Gamma(3/2)/B(p,3/2).
    log_normalization = (math.log(rho0) - 1.5 * log_phi0
                         - math.log(4.0 * math.pi * math.sqrt(2.0))
                         - float(betaln(p, 1.5)))

    def distribution(energy):
        energy = float(energy)
        if not math.isfinite(energy):
            raise ValueError("energy must be finite")
        if energy <= 0.0:
            return 0.0
        try:
            value = math.exp(log_normalization - beta * (math.log(energy) - log_phi0))
        except OverflowError as exc:
            raise ArithmeticError(f"power-law DF exceeds float64 at E={energy:g}") from exc
        if not math.isfinite(value) or value == 0.0:
            raise ArithmeticError(f"power-law DF is outside the positive float64 range at E={energy:g}")
        return value

    return distribution


def nfw(*, rho_s, r_s):
    """rho(r) = rho_s / [x (1+x)^2], x = r/r_s."""
    rho_s, r_s = _positive(rho_s, "rho_s"), _positive(r_s, "r_s")

    def density(r):
        x = r / r_s
        return rho_s / x / (1 + x) / (1 + x)

    density.prime = lambda r: density(r) * (-1 / r - 2 / (r_s + r))
    density.second = lambda r: density(r) * (
        2 / r / r + 4 / r / (r_s + r) + 6 / (r_s + r) ** 2
    )
    return density


def hernquist(*, total_mass, scale_radius):
    """rho(r) = total_mass*a / [2*pi*r*(r+a)^3], a = scale_radius."""
    total_mass = _positive(total_mass, "total_mass")
    a = _positive(scale_radius, "scale_radius")

    def density(r):
        return total_mass / (2 * math.pi) / r * (a / (r + a)) / (r + a) / (r + a)

    density.prime = lambda r: density(r) * (-1 / r - 3 / (a + r))
    density.second = lambda r: density(r) * (
        2 / r / r + 6 / r / (a + r) + 12 / (a + r) ** 2
    )
    return density


class NFWPotential:
    """Finite-escape potential of an untruncated NFW halo in pc and km/s."""

    radial_center_allowed = True

    def __init__(self, *, rho_s, r_s, G=G):
        self.rho_s = _positive(rho_s, "rho_s")
        self.r_s = _positive(r_s, "r_s")
        self.gravity = _positive(G, "G")
        self.scale = 4.0 * math.pi * self.gravity * self.rho_s * self.r_s**2
        self.central_potential = -self.scale
        self._log_r_s = math.log(self.r_s)
        self._log_g_mass = (math.log(4.0 * math.pi) + math.log(self.gravity)
                            + math.log(self.rho_s) + 3.0 * self._log_r_s)

    def log_circular_momentum_squared(self, log_radius):
        """Return log(G*M(<r)*r), resolving the NFW mass near the center."""
        log_radius = float(log_radius)
        if not math.isfinite(log_radius):
            raise ValueError("log_radius must be finite")
        log_x = log_radius - self._log_r_s
        if log_x < math.log(1e-3):
            x = math.exp(log_x)
            # log(1+x)-x/(1+x) = x**2 * (1/2-2*x/3+3*x**2/4-...).
            scaled_mass = 0.5 + x * (-2.0 / 3.0 + x * (
                0.75 + x * (-0.8 + x * (5.0 / 6.0 - 6.0 * x / 7.0))))
            log_mass = 2.0 * log_x + math.log(scaled_mass)
        elif log_x > 0.0:
            inverse_x = math.exp(-log_x)
            mass = log_x + math.log1p(inverse_x) - 1.0 / (1.0 + inverse_x)
            log_mass = math.log(mass)
        else:
            x = math.exp(log_x)
            log_mass = math.log(math.log1p(x) - x / (1.0 + x))
        return self._log_g_mass + log_radius + log_mass

    def _x(self, radius):
        radius = float(radius)
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("radius must be positive and finite")
        return radius / self.r_s

    def __call__(self, radius):
        x = self._x(radius)
        if x < 1e-3:
            ratio = 1.0 + x * (-0.5 + x * (1.0 / 3.0 + x * (
                -0.25 + x * (0.2 + x * (-1.0 / 6.0 + x / 7.0)))))
        else:
            ratio = math.log1p(x) / x
        return -self.scale * ratio

    def offset_from_center(self, radius):
        """Return Phi(r) - Phi(0) without subtracting two large potentials."""
        x = self._x(radius)
        if x < 1e-3:
            return self.scale * x * (
                0.5 + x * (-1.0 / 3.0 + x * (0.25 + x * (
                    -0.2 + x * (1.0 / 6.0 - x / 7.0)
                )))
            )
        return self.scale * (1.0 - math.log1p(x) / x)

    def prime(self, radius):
        x = self._x(radius)
        if x < 1e-3:
            derivative = 0.5 + x * (-2.0 / 3.0 + x * (
                0.75 + x * (-0.8 + x * (5.0 / 6.0 - 6.0 * x / 7.0))))
        else:
            derivative = (math.log1p(x) - x / (1.0 + x)) / x**2
        return self.scale * derivative / self.r_s

    def second(self, radius):
        x = self._x(radius)
        if x < 1e-3:
            derivative = -2.0 / 3.0 + x * (1.5 + x * (
                -2.4 + x * (10.0 / 3.0 - 30.0 * x / 7.0)))
        else:
            moment = math.log1p(x) - x / (1.0 + x)
            derivative = 1.0 / (x * (1.0 + x)**2) - 2.0 * moment / x**3
        return self.scale * derivative / self.r_s**2


class HernquistPotential:
    """Initial Hernquist potential, with a stable offset from its center."""

    radial_center_allowed = True

    def __init__(self, *, total_mass, scale_radius, G=G):
        self.total_mass = _positive(total_mass, "total_mass")
        self.scale_radius = _positive(scale_radius, "scale_radius")
        self.gravity = _positive(G, "G")
        self.gm = self.gravity * self.total_mass
        self.central_potential = -self.gm / self.scale_radius
        self._log_gm = math.log(self.gravity) + math.log(self.total_mass)
        self._log_scale_radius = math.log(self.scale_radius)

    def log_circular_momentum_squared(self, log_radius):
        """Return log(G*M(<r)*r) without overflowing r**3 or (r+a)**2."""
        log_radius = float(log_radius)
        if not math.isfinite(log_radius):
            raise ValueError("log_radius must be finite")
        log_x = log_radius - self._log_scale_radius
        log_fraction = (-math.log1p(math.exp(-log_x)) if log_x >= 0.0
                        else log_x - math.log1p(math.exp(log_x)))
        return self._log_gm + log_radius + 2.0 * log_fraction

    def __call__(self, radius):
        radius = _positive(radius, "radius")
        return -self.gm / (radius + self.scale_radius)

    def offset_from_center(self, radius):
        radius = _positive(radius, "radius")
        return -self.central_potential * (radius / (radius + self.scale_radius))

    def prime(self, radius):
        denominator = _positive(radius, "radius") + self.scale_radius
        return self.gm / denominator / denominator

    def second(self, radius):
        denominator = _positive(radius, "radius") + self.scale_radius
        return -2.0 * self.gm / denominator / denominator / denominator
