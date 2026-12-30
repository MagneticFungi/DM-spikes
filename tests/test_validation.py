"""Validation tests for dm_spikes against known analytic results.

Run with:  python -m pip install -e ".[test]"  &&  python -m pytest -q
"""
import numpy as np
import pytest
from scipy.special import beta as B

from dm_spikes import alpha_gamma, g_gamma, gamma_spike, radial_action

# Gondolo & Silk (1999), PRL 83, 1719: published alpha_gamma table.
GS99_ALPHA = {0.05: 0.0733, 0.2: 0.120, 0.4: 0.140, 0.6: 0.142,
              0.8: 0.135, 1.0: 0.122, 1.2: 0.103, 1.4: 0.0818}


@pytest.mark.parametrize("gamma,ref", sorted(GS99_ALPHA.items()))
def test_alpha_reproduces_gs99_table(gamma, ref):
    # GS99 quote 3 significant figures.
    assert alpha_gamma(gamma) == pytest.approx(ref, rel=6e-3)


@pytest.mark.parametrize("gamma", [0.2, 1.0, 1.8])
def test_spike_slope(gamma):
    assert gamma_spike(gamma) == pytest.approx((9 - 2 * gamma) / (4 - gamma))


@pytest.mark.parametrize("gamma", [0.5, 1.0, 1.5])
def test_capture_function_limits_and_monotonicity(gamma):
    eta = np.linspace(0.0, 1.0, 41)
    g = np.array([g_gamma(e, gamma) for e in eta])
    assert g[0] == pytest.approx(1.0, abs=1e-12)
    assert g[-1] == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.diff(g) <= 1e-14)
    # The cubic GS fit (1-eta)^3 underestimates the exact capture function,
    # and so does the zeroth-order term (1-eta)^gamma_sp for eta <= 0.6.
    inner = eta[1:-1]
    assert np.all(g[1:-1] >= (1 - inner) ** 3 - 1e-12)
    low = inner <= 0.6
    assert np.all(g[1:-1][low] >= (1 - inner[low]) ** gamma_spike(gamma) - 1e-12)


@pytest.mark.parametrize("E,L", [(-0.5, 0.3), (-0.2, 1.0), (-1.0, 0.05)])
def test_kepler_radial_action(E, L):
    # I_r = G M / sqrt(-2E) - L for -G M / r, with G M = 1.
    Ir = radial_action(E, L, lambda r: -1.0 / r)
    assert Ir == pytest.approx(1.0 / np.sqrt(-2 * E) - L, rel=1e-8)


@pytest.mark.parametrize("gamma", [0.5, 1.0, 1.5])
def test_power_law_radial_orbit_action(gamma):
    # phi = r^(2-gamma) (phi0 = r0 = 1): I_r(E, 0) = sqrt(2E) r_E / b,
    # b = pi (2-gamma) / B(1/(2-gamma), 3/2), r_E = E^(1/(2-gamma)).
    E = 2.0
    rE = E ** (1 / (2 - gamma))
    b = np.pi * (2 - gamma) / B(1 / (2 - gamma), 1.5)
    Ir = radial_action(E, 0.0, lambda r: r ** (2 - gamma))
    assert Ir == pytest.approx(np.sqrt(2 * E) * rE / b, rel=1e-6)
