"""Importable factories for JSON profile jobs; all callables are built locally.

Initial densities and exact initial systems use pc, Msun and km/s. The
adiabatic action map remains numerical.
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
    density.power_law_parameters = (rho0, r0, gamma)
    return density


class PowerLawPotential:
    """Exact infinite power-law potential for 0 < gamma < 2, Phi(0)=0.

    The zero is shared with power_law_df. The final Poisson halo may use
    Phi(r_ref)=0: initial and final orbit energies each use their own potential.
    """

    radial_center_allowed = True
    central_potential = 0.0

    def __init__(self, *, rho0, r0, gamma, G=G):
        self.rho0 = _positive(rho0, "rho0")
        self.r0 = _positive(r0, "r0")
        self.gamma = _positive(gamma, "gamma")
        self.gravity = _positive(G, "G")
        if self.gamma >= 2.0:
            raise ValueError("exact power-law initial system requires 0 < gamma < 2")
        self.exponent = 2.0 - self.gamma
        self.phi0 = _positive(
            4.0 * math.pi * self.gravity * self.rho0 * self.r0**2
            / ((3.0 - self.gamma) * self.exponent), "phi0",
        )

    def __call__(self, radius):
        return self.phi0 * (_positive(radius, "radius") / self.r0)**self.exponent

    def offset_from_center(self, radius):
        return self(radius)

    def prime(self, radius):
        return self.exponent * self(radius) / radius

    def second(self, radius):
        return (self.exponent - 1.0) * self.prime(radius) / radius

    def circular_log_radius(self, angular_momentum):
        """Analytic r_c=[L**2/(a*A)]**(1/(a+2)), evaluated in logarithms."""
        momentum = _positive(angular_momentum, "angular_momentum")
        log_r0 = math.log(self.r0)
        return log_r0 + (2.0 * (math.log(momentum) - log_r0)
                         - math.log(self.exponent) - math.log(self.phi0)) / (self.exponent + 2.0)

    def log_circular_momentum_squared(self, log_radius):
        return (math.log(self.exponent) + math.log(self.phi0)
                + self.exponent * (float(log_radius) - math.log(self.r0)) + 2.0 * float(log_radius))


def power_law_df(*, rho0, r0, gamma, G=G):
    """Exact isotropic DF with Phi(0)=0, in Msun pc^-3 (km/s)^-3.

    beta=3/2+gamma/(2-gamma), phi0=Phi(r0), and for E>0:
    f(E)=rho0/(2*pi*phi0)**(3/2) * Gamma(beta)/Gamma(beta-3/2)
         * (phi0/E)**beta.
    """
    potential = PowerLawPotential(rho0=rho0, r0=r0, gamma=gamma, G=G)
    p = potential.gamma / potential.exponent
    beta = p + 1.5
    log_phi0 = math.log(potential.phi0)
    log_normalization = (math.log(potential.rho0) - 1.5 * log_phi0
                         - math.log(4.0 * math.pi * math.sqrt(2.0))
                         - float(betaln(p, 1.5)))

    def log_value(energy):
        energy = float(energy)
        if not math.isfinite(energy):
            raise ValueError("energy must be finite")
        if energy <= 0.0:
            return -math.inf
        return log_normalization - beta * (math.log(energy) - log_phi0)

    def distribution(energy):
        energy = float(energy)
        logarithm = log_value(energy)
        if logarithm == -math.inf:
            return 0.0
        try:
            value = math.exp(logarithm)
        except OverflowError as exc:
            raise ArithmeticError(f"power-law DF exceeds float64 at E={energy:g}") from exc
        if not math.isfinite(value) or value == 0.0:
            raise ArithmeticError(f"power-law DF is outside the positive float64 range at E={energy:g}")
        return value

    distribution.log_value = log_value
    distribution.power_law_potential = potential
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


class NFWPotential:
    """Finite-escape potential of an untruncated NFW halo in pc and km/s."""

    radial_center_allowed = True

    def __init__(self, *, rho_s, r_s, G=G):
        self.rho_s = _positive(rho_s, "rho_s")
        self.r_s = _positive(r_s, "r_s")
        self.gravity = _positive(G, "G")
        self.scale = 4.0 * math.pi * self.gravity * self.rho_s * self.r_s**2
        self.central_potential = -self.scale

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
