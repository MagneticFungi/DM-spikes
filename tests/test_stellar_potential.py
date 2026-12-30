"""Tests for the fixed stellar potential (dm_spikes.stellar)."""
import math
import numpy as np
import pytest

from dm_spikes.constants import G
from dm_spikes.stellar import DehnenPotential, chatzopoulos2015_nsc, HaloWithStars
from dm_spikes.density_models import HernquistPotential


@pytest.mark.parametrize("gamma", [0.0, 0.51, 1.0, 1.5])
def test_dehnen_derivatives_and_poisson(gamma):
    pot = DehnenPotential(total_mass=3e7, scale_radius=4.0, gamma=gamma, G=G)
    for r in [1e-6, 1e-3, 0.1, 1.0, 4.0, 50.0, 1e4]:
        h = 1e-5 * r
        numeric = (pot.offset_from_center(r + h) - pot.offset_from_center(r - h)) / (2 * h)
        assert math.isclose(pot.prime(r), numeric, rel_tol=1e-6)
        poisson = 4 * math.pi * G * pot.density(r)
        assert math.isclose(pot.second(r) + 2 * pot.prime(r) / r, poisson, rel_tol=1e-10)
        if r >= 1e-3:
            numeric2 = (pot.prime(r + h) - pot.prime(r - h)) / (2 * h)
            assert math.isclose(pot.second(r), numeric2, rel_tol=1e-5, abs_tol=1e-9 * pot.prime(r) / r)
        assert math.isclose(pot.central_potential + pot.offset_from_center(r), pot(r),
                            rel_tol=1e-12, abs_tol=1e-12 * abs(pot.central_potential))
        assert math.isclose(math.exp(pot.log_circular_momentum_squared(math.log(r))),
                            G * pot.enclosed_mass(r) * r, rel_tol=1e-12)
        # enclosed mass equals the integral of the density
    from scipy.integrate import quad
    m, _ = quad(lambda lr: 4 * math.pi * math.exp(3 * lr) * pot.density(math.exp(lr)),
                math.log(1e-12), math.log(10.0), epsrel=1e-11, limit=200)
    assert math.isclose(m, pot.enclosed_mass(10.0), rel_tol=1e-8)
    assert math.isclose(pot(1e12), -G * pot.total_mass / 1e12, rel_tol=1e-9)


def test_chatzopoulos_normalisation():
    stars = chatzopoulos2015_nsc(G=G)
    r100 = 100.0 * 8270.0 * math.pi / (180 * 3600)
    assert math.isclose(stars.enclosed_mass(r100), 8.94e6, rel_tol=1e-12)
    a1, a2 = (c.scale_radius for c in stars.components)
    assert math.isclose(a1, 99 * r100 / 100) and math.isclose(a2, 2376 * r100 / 100)
    m1, m2 = (c.total_mass for c in stars.components)
    assert math.isclose(m2 / m1, 105.45)
    half = chatzopoulos2015_nsc(mass_scale=0.5, G=G)
    assert math.isclose(half.enclosed_mass(1.0), 0.5 * stars.enclosed_mass(1.0), rel_tol=1e-12)


def test_halo_with_stars_sums_everything():
    halo = HernquistPotential(total_mass=1.276e11, scale_radius=8500.0, G=G)
    stars = chatzopoulos2015_nsc(G=G)
    total = HaloWithStars(halo, stars)
    for r in [1e-5, 0.3, 3.0, 300.0, 3e5]:
        assert math.isclose(total(r), halo(r) + stars(r), rel_tol=1e-14)
        assert math.isclose(total.prime(r), halo.prime(r) + stars.prime(r), rel_tol=1e-14)
        assert math.isclose(total.second(r), halo.second(r) + stars.second(r), rel_tol=1e-12)
        assert math.isclose(total.offset_from_center(r),
                            halo.offset_from_center(r) + stars.offset_from_center(r), rel_tol=1e-14)
    assert math.isclose(total.central_potential, halo.central_potential + stars.central_potential)
    assert total.halo_part is halo and total.stellar_part is stars
