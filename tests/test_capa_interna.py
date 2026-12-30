"""Regression for 'enclosed mass shell did not converge' (NFW m=1e-3, iteration 2).

Uses the saved iteration-1 density of the failed server run (r_in = 4.001 R_S).
The failing Poisson piece is 2.8e-14 wide in ln r, next to the first grid radius.
Set DM_SPIKES_NFW_ITER1 to the .npz path (nfw_rhod_380mpc_20261227_043719_iter_001.npz).
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from dm_spikes.final_profile import _RadialDensity
from dm_spikes.initial_profile import make_initial_potential
from dm_spikes.density_models import nfw

DATA = Path(os.environ.get("DM_SPIKES_NFW_ITER1",
                           Path(__file__).with_name("nfw_rhod_380mpc_20261227_043719_iter_001.npz")))


@pytest.mark.skipif(not DATA.exists(), reason="iteration-1 snapshot not available")
def test_mass_at_failing_radius():
    data = np.load(DATA)
    config = json.loads(str(data["config_json"]))
    density = nfw(**config["density"]["parameters"])
    represented = _RadialDensity(data["radii"], data["rho_prime"], density)
    potential = make_initial_potential(represented, "finite_escape", G=config["G"])
    failing = 4.8858998291395084e-05          # radius from the server log
    below = float(data["radii"][0])
    m_failing = potential._mass(failing)      # raised ArithmeticError before the patch
    m_below = potential._mass(below)
    assert math.isclose(m_failing, m_below, rel_tol=1e-12)
    assert m_failing >= m_below
