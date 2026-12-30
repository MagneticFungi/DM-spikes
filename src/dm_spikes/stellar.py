"""Fixed (non-responding) stellar potential added to the dark-matter problem.

Physical model
--------------
The stars are an *external, fixed* spherical potential Phi_*(r):

* they are present with the same profile before and after black-hole growth
  (the stellar cluster does not respond adiabatically to the black hole);
* the initial dark-matter distribution function is the Eddington inversion of
  the dark-matter density in the total initial potential Phi_DM + Phi_*;
* the final potential is P[rho_DM^(k)] + Phi_* - G M_bh / r;
* dynamical heating of the dark matter by the stars is NOT modelled.

The default profile is the spherical two-component Dehnen (gamma-model) fit of
Chatzopoulos et al. (2015, MNRAS 447, 948; arXiv:1403.5266, Eq. 4) to the
Milky Way nuclear star cluster star counts: gamma1 = 0.51, a1 = 99 arcsec,
gamma2 = 0.07, a2 = 2376 arcsec, M2/M1 = 105.45.  Its absolute normalisation
is the dynamical mass M_*(r < 100 arcsec) = 8.94e6 Msun at R0 = 8.27 kpc
(same paper, Eqs. 25 and 29).  Each Dehnen component has a closed-form
potential and finite mass, so no truncation radius is needed.
"""

from __future__ import annotations

import math

import numpy as np

from .constants import G as DEFAULT_G

ARCSEC_RAD = math.pi / (180.0 * 3600.0)


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _radius(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("radius must be positive and finite")
    return value


class DehnenPotential:
    """Dehnen (1993) gamma-model, 0 <= gamma < 2, in pc, Msun and km/s.

    rho = (3-g) M a / [4 pi r^g (r+a)^(4-g)],  M(<r) = M [r/(r+a)]^(3-g),
    Phi = -G M / a * {1 - [r/(r+a)]^(2-g)} / (2-g).
    """

    radial_center_allowed = True

    def __init__(self, *, total_mass, scale_radius, gamma, G=DEFAULT_G):
        self.total_mass = _positive(total_mass, "total_mass")
        self.scale_radius = _positive(scale_radius, "scale_radius")
        self.gamma = float(gamma)
        if not 0.0 <= self.gamma < 2.0:
            raise ValueError("gamma must lie in [0, 2) for a finite central potential")
        self.gravity = _positive(G, "G")
        self.gm = self.gravity * self.total_mass
        self.central_potential = -self.gm / (self.scale_radius * (2.0 - self.gamma))

    def _log_ratio(self, radius):
        # log[r/(r+a)] without cancellation for r << a or r >> a.
        return -math.log1p(self.scale_radius / radius)

    def density(self, radius):
        r = _radius(radius)
        a, g = self.scale_radius, self.gamma
        return ((3.0 - g) * self.total_mass * a / (4.0 * math.pi)
                * math.exp(-g * math.log(r) - (4.0 - g) * math.log(r + a)))


    def enclosed_mass(self, radius):
        r = _radius(radius)
        return self.total_mass * math.exp((3.0 - self.gamma) * self._log_ratio(r))

    def offset_from_center(self, radius):
        r = _radius(radius)
        return -self.central_potential * math.exp((2.0 - self.gamma) * self._log_ratio(r))

    def __call__(self, radius):
        r = _radius(radius)
        # 1 - x^(2-g) with x = r/(r+a): use expm1 for r << a.
        return self.central_potential * -math.expm1((2.0 - self.gamma) * self._log_ratio(r))

    def prime(self, radius):
        r = _radius(radius)
        return self.gravity * self.enclosed_mass(r) / (r * r)

    def second(self, radius):
        r = _radius(radius)
        a, g = self.scale_radius, self.gamma
        # d/dr [G M r^(1-g) (r+a)^(g-3)], without the 4 pi G rho - 2 Phi'/r cancellation.
        return (self.gm * ((1.0 - g) * a - 2.0 * r)
                * math.exp(-g * math.log(r) + (g - 4.0) * math.log(r + a)))

    def log_circular_momentum_squared(self, log_radius):
        """log(G M(<r) r), used for circular-orbit searches."""
        r = math.exp(log_radius)
        return (math.log(self.gm) + (3.0 - self.gamma) * self._log_ratio(r) + log_radius)


class CompositeStellarPotential:
    """Sum of fixed spherical components exposing the same interface."""

    radial_center_allowed = True

    def __init__(self, components):
        self.components = tuple(components)
        if not self.components:
            raise ValueError("at least one stellar component is required")
        self.central_potential = math.fsum(c.central_potential for c in self.components)
        self.total_mass = math.fsum(c.total_mass for c in self.components)

    def density(self, radius):
        return math.fsum(c.density(radius) for c in self.components)

    def enclosed_mass(self, radius):
        return math.fsum(c.enclosed_mass(radius) for c in self.components)

    def offset_from_center(self, radius):
        return math.fsum(c.offset_from_center(radius) for c in self.components)

    def __call__(self, radius):
        return math.fsum(c(radius) for c in self.components)

    def prime(self, radius):
        return math.fsum(c.prime(radius) for c in self.components)

    def second(self, radius):
        return math.fsum(c.second(radius) for c in self.components)

    def log_circular_momentum_squared(self, log_radius):
        values = [c.log_circular_momentum_squared(log_radius) for c in self.components]
        return float(np.logaddexp.reduce(values))


def dehnen_stars(*, total_mass, scale_radius, gamma, G=DEFAULT_G):
    """Single-component factory (useful for tests and sensitivity runs)."""
    return CompositeStellarPotential([
        DehnenPotential(total_mass=total_mass, scale_radius=scale_radius, gamma=gamma, G=G)
    ])


def chatzopoulos2015_nsc(*, mass_scale=1.0, distance_pc=8270.0,
                         normalisation_mass=8.94e6, normalisation_arcsec=100.0,
                         inner_gamma=0.51, G=DEFAULT_G):
    """Spherical two-component NSC model of Chatzopoulos et al. (2015), Eq. 4.

    ``mass_scale`` multiplies both components (sensitivity tests; 0 is not
    allowed, use no stellar potential instead).  ``inner_gamma`` replaces the
    inner slope 0.51 of the fit (sensitivity test only, e.g. 1.23 from
    Gallego-Cano et al. 2018); the normalisation is kept.  Scale radii are converted
    with ``distance_pc``; the normalisation is M_*(r < 100") = 8.94e6 Msun.
    """
    scale = _positive(mass_scale, "mass_scale")
    pc_per_arcsec = _positive(distance_pc, "distance_pc") * ARCSEC_RAD
    gamma1 = float(inner_gamma)
    if not 0.0 <= gamma1 < 2.0:
        raise ValueError("inner_gamma must be in [0, 2)")
    a1 = 99.0 * pc_per_arcsec
    gamma2, a2 = 0.07, 2376.0 * pc_per_arcsec
    ratio = 105.45
    r_norm = _positive(normalisation_arcsec, "normalisation_arcsec") * pc_per_arcsec
    m_norm = _positive(normalisation_mass, "normalisation_mass")
    g1_fit = 0.51
    fraction = ((r_norm / (r_norm + a1))**(3.0 - g1_fit)
                + ratio * (r_norm / (r_norm + a2))**(3.0 - gamma2))
    mass1 = m_norm / fraction            # fitted inner mass (gamma1 = 0.51)
    mass2 = ratio * mass1                # outer component, always as fitted
    if gamma1 != g1_fit:
        # Sensitivity variant: new inner slope, outer component unchanged,
        # inner mass renormalised so that M_*(r < r_norm) is still m_norm.
        inner = m_norm - mass2 * (r_norm / (r_norm + a2))**(3.0 - gamma2)
        mass1 = inner / (r_norm / (r_norm + a1))**(3.0 - gamma1)
    return CompositeStellarPotential([
        DehnenPotential(total_mass=scale * mass1, scale_radius=a1, gamma=gamma1, G=G),
        DehnenPotential(total_mass=scale * mass2, scale_radius=a2, gamma=gamma2, G=G),
    ])


class HaloWithStars:
    """Initial potential = halo (responding) + stars (fixed).

    ``halo_part`` is the dark-matter potential used as the inner continuation
    reference and as the first-iteration halo; ``stellar_part`` is added to
    every final potential.  The density hook ``total_density`` returns
    rho_DM + rho_* for the Poisson identity used by Eddington's inversion.
    """

    radial_center_allowed = True

    def __init__(self, halo, stellar):
        self.halo_part = halo
        self.stellar_part = stellar
        if not callable(getattr(halo, "prime", None)):
            raise TypeError("halo potential must expose prime")
        halo_center = getattr(halo, "central_potential", None)
        if halo_center is not None:
            self.central_potential = float(halo_center) + stellar.central_potential
        if callable(getattr(halo, "offset_from_center", None)) and halo_center is not None:
            self.offset_from_center = self._offset_from_center
        if callable(getattr(halo, "second", None)):
            self.second = self._second
        if callable(getattr(halo, "log_circular_momentum_squared", None)):
            self.log_circular_momentum_squared = self._log_circular_momentum_squared

    def __call__(self, radius):
        return math.fsum((self.halo_part(radius), self.stellar_part(radius)))

    def prime(self, radius):
        return self.halo_part.prime(radius) + self.stellar_part.prime(radius)

    def _second(self, radius):
        return self.halo_part.second(radius) + self.stellar_part.second(radius)

    def _offset_from_center(self, radius):
        return math.fsum((self.halo_part.offset_from_center(radius),
                          self.stellar_part.offset_from_center(radius)))

    def _log_circular_momentum_squared(self, log_radius):
        return float(np.logaddexp(self.halo_part.log_circular_momentum_squared(log_radius),
                                  self.stellar_part.log_circular_momentum_squared(log_radius)))


def halo_part(potential):
    return getattr(potential, "halo_part", potential)


def stellar_part(potential):
    return getattr(potential, "stellar_part", None)


__all__ = [
    "DehnenPotential", "CompositeStellarPotential", "HaloWithStars",
    "dehnen_stars", "chatzopoulos2015_nsc", "halo_part", "stellar_part",
]
