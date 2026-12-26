"""Postprocess a fixed, unannihilated numerical halo using Vasiliev (2007), eq. 12.

No gravitational solver, plateau prescription, or extrapolation is used here.
Radii and densities have the project's pc and Msun/pc^3 units. Public particle
inputs are GeV/c^2, cm^3/s and Julian years. The 1/2 cusp is an assumed benchmark,
not a measurement of the velocity anisotropy of the supplied halo.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.constants import Julian_year, c, electron_volt, parsec
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq


SOLAR_MASS_KG = 1.98847e30
GEV_C2_TO_MSUN = 1e9 * electron_volt / c**2 / SOLAR_MASS_KG
CM3_S_TO_PC3_YR = Julian_year / (100.0 * parsec)**3


@dataclass(frozen=True)
class DiagnosticCriteria:
    """Operational diagnostics; these thresholds are not claims from the papers."""

    capture_separation: float = 10.0
    ann_separation: float = 10.0
    minimum_inner_decades: float = 1.0
    minimum_inner_points: int = 9
    maximum_bracket_dex: float = 0.1
    maximum_mass_ratio: float = 0.1
    maximum_potential_ratio: float = 0.1
    mass_derivative_tolerance: float = 0.05
    derivative_tolerance: float = 0.03
    spike_slope_tolerance: float = 0.10
    weak_slope_tolerance: float = 0.05


def particle_parameters(m_chi_GeV, sigmav_cm3_s, bh_age_yr):
    """Convert positive physical inputs and return rho_a in Msun/pc^3."""
    inputs = np.asarray([m_chi_GeV, sigmav_cm3_s, bh_age_yr], dtype=float)
    if not np.all(np.isfinite(inputs) & (inputs > 0)):
        raise ValueError("Mass, annihilation rate and age must be finite and positive")
    mass = float(m_chi_GeV * GEV_C2_TO_MSUN)
    rate = float(sigmav_cm3_s * CM3_S_TO_PC3_YR)
    if mass <= 0 or rate <= 0:
        raise ValueError("Converted particle inputs underflow float64")
    with np.errstate(over="ignore", under="ignore"):
        rho_a = float(np.exp(np.log(mass) - np.log(rate) - np.log(bh_age_yr)))
    if not np.isfinite(rho_a) or rho_a <= 0:
        raise ValueError("rho_a is outside the positive finite float64 range")
    return dict(m_chi_GeV=float(m_chi_GeV), m_chi_Msun=mass,
                sigmav_cm3_s=float(sigmav_cm3_s), sigmav_pc3_yr=rate,
                bh_age_yr=float(bh_age_yr), rho_a=rho_a)


def _arrays(radii, density, physical_mask=None):
    r, rho = np.asarray(radii, dtype=float), np.asarray(density, dtype=float)
    if (r.ndim != 1 or len(r) < 3 or rho.shape != r.shape
            or not np.all(np.isfinite(r) & (r > 0)) or np.any(np.diff(r) <= 0)):
        raise ValueError("Need matching one-dimensional arrays and increasing positive radii")
    mask = np.ones(r.shape, dtype=bool) if physical_mask is None else np.asarray(physical_mask, dtype=bool)
    if mask.shape != r.shape:
        raise ValueError("Physical mask must match the radial grid")
    if np.any(mask & (~np.isfinite(rho) | (rho < 0))):
        raise ValueError("Density in the physical domain must be finite and nonnegative")
    return r, rho, mask


def positive_runs(mask):
    """Contiguous runs: interpolation and derivatives never bridge zeros or holes."""
    indices = np.flatnonzero(mask)
    return [run for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
            if len(run)]


def find_annihilation_radius(radii, density, rho_a, physical_mask=None):
    """Bracket all downward crossings in log-log space and select the outermost.

    Endpoints, tangencies and crossings separated by zero/masked samples do not
    define an accepted radius. Failure returns NaN, a status and a reason.
    """
    r, rho, physical = _arrays(radii, density, physical_mask)
    if not np.isfinite(rho_a) or rho_a <= 0:
        raise ValueError("rho_a must be finite and positive")
    positive = physical & (rho > 0)
    roots, upward = [], 0
    for run in positive_runs(positive):
        if len(run) < 2:
            continue
        x, y = np.log(r[run]), np.log(rho[run])
        interpolation = PchipInterpolator(x, y, extrapolate=False)
        residual = y - np.log(rho_a)
        upward += int(np.count_nonzero((residual[:-1] < 0) & (residual[1:] >= 0)))
        for k in np.flatnonzero((residual[:-1] >= 0) & (residual[1:] <= 0)
                               & (np.diff(y) < 0)):
            if residual[k] == 0:
                root = x[k]
            elif residual[k + 1] == 0:
                root = x[k + 1]
            else:
                root = brentq(lambda coordinate: float(interpolation(coordinate)) - np.log(rho_a),
                              x[k], x[k + 1], xtol=1e-13, rtol=1e-14)
            # A node exactly at the level is accepted only inside its positive run.
            if root <= x[0] or root >= x[-1]:
                continue
            if float(interpolation.derivative()(root)) >= 0:
                continue
            roots.append(dict(r_ann_pc=float(np.exp(root)), bracket_index=int(run[k]),
                              bracket_dex=float((x[k + 1] - x[k]) / np.log(10)),
                              rho_at_root=float(np.exp(interpolation(root))),
                              gamma_original_at_root=float(-interpolation.derivative()(root)),
                              root_has_neighbors=bool(k >= 2 and k + 3 < len(run))))
    if roots:
        result = max(roots, key=lambda candidate: candidate["r_ann_pc"])
        result.update(root_status="cruce_exterior", root_reason="Cruce decreciente acotado, sin extrapolacion",
                      descending_crossings=len({round(np.log(item['r_ann_pc']), 11) for item in roots}),
                      ascending_crossings=upward)
        return result
    if not np.any(positive):
        status, reason = "sin_densidad_positiva", "No hay densidad positiva en el dominio fisico"
    elif rho_a > np.max(rho[positive]):
        status, reason = "rho_a_supera_maximo", "rho_a supera el maximo tabulado; no hay radio resuelto"
    elif rho_a < np.min(rho[positive]):
        status, reason = "cruce_fuera_malla_exterior", "rho_a es inferior a toda la densidad positiva tabulada"
    else:
        status, reason = "sin_cruce_decreciente_interior", "Solo hay un borde, tangencia, hueco o rama creciente"
    return dict(r_ann_pc=float("nan"), root_status=status, root_reason=reason,
                descending_crossings=0, ascending_crossings=upward)


def weak_cusp_density(radii, density, rho_a, r_ann_pc, physical_mask=None, gamma_wc=0.5):
    """Stable eq. 12. Preserve physical zeros and return NaN outside the mask.

    A scalar or an array can be evaluated, including exactly at r_ann. The weak
    cusp is never evaluated at a nonpositive radius or outside the input mask.
    """
    r, rho = np.broadcast_arrays(np.asarray(radii, dtype=float), np.asarray(density, dtype=float))
    mask = np.ones(r.shape, dtype=bool) if physical_mask is None else np.broadcast_to(
        np.asarray(physical_mask, dtype=bool), r.shape)
    if (not np.isfinite(rho_a) or rho_a <= 0 or not np.isfinite(r_ann_pc)
            or r_ann_pc <= 0 or not np.isfinite(gamma_wc) or gamma_wc <= 0):
        raise ValueError("rho_a, r_ann and gamma_wc must be positive and finite")
    if np.any(mask & (~np.isfinite(r) | (r <= 0) | ~np.isfinite(rho) | (rho < 0))):
        raise ValueError("Invalid physical radius or density")
    out = np.full(r.shape, np.nan, dtype=float)
    out[mask & (rho == 0)] = 0.0
    positive = mask & (rho > 0)
    log_f = np.log(rho[positive])
    log_wc = np.log(rho_a) - gamma_wc * (np.log(r[positive]) - np.log(r_ann_pc))
    # log(ab/(a+b)) = min(log(a),log(b)) - log(1+exp(-|log(a)-log(b)|)).
    out[positive] = np.exp(np.minimum(log_f, log_wc) - np.log1p(np.exp(-np.abs(log_f - log_wc))))
    return float(out) if out.ndim == 0 else out


def effective_slope(radii, density, physical_mask=None, *, minimum_radius=0.0, tolerance=0.03):
    """Three-point log derivative, checked against a five-point-width stencil.

    Remove two samples at each positive-run edge and disagreeing stencils. This
    is a local resolution diagnostic, not a bound on the gravitational solver.
    """
    r, rho, physical = _arrays(radii, density, physical_mask)
    gamma = np.full_like(r, np.nan)
    for run in positive_runs(physical & (rho > 0)):
        if len(run) < 5:
            continue
        x, y = np.log(r[run]), np.log(rho[run])
        narrow = -np.gradient(y, x, edge_order=2)
        wide = -(y[4:] - y[:-4]) / (x[4:] - x[:-4])
        middle = run[2:-2]
        good = (np.abs(narrow[2:-2] - wide) <= tolerance) & (r[middle] >= minimum_radius)
        gamma[middle[good]] = narrow[2:-2][good]
    return gamma


def prepare_gravity_diagnostics(profile, criteria):
    """Read the saved halo potential; do not reconstruct or update it.

    M(<r) = r/G dPhi_halo/dln(r). Removing the analytic BH term before
    differentiation avoids subtracting two BH-dominated forces. Compare this
    mass with the independently integrated *tabulated-domain* mass. The latter
    excludes the unmeasured region below r_min and is not called a total mass.
    """
    r, rho, physical = _arrays(profile['radii'], profile['rho_f'], profile['physical_mask'])
    gravity, mass = profile['G'], profile['M_bh']
    x = np.log(r)
    halo_phi = profile['potential'] + gravity * mass / r
    interpolator = PchipInterpolator(x, halo_phi, extrapolate=False)
    enclosed = r / gravity * interpolator.derivative()(x)
    wide_derivative = np.full_like(r, np.nan)
    wide_derivative[2:-2] = (halo_phi[4:] - halo_phi[:-4]) / (x[4:] - x[:-4])
    wide_mass = r / gravity * wide_derivative
    error = np.abs(enclosed - wide_mass) / np.maximum(np.abs(enclosed), np.finfo(float).tiny)
    reliable = (enclosed > 0) & np.isfinite(error) & (error < criteria.mass_derivative_tolerance)
    mass_tabulated = cumulative_trapezoid(4 * np.pi * r**3 * np.where(physical, rho, 0.0), x, initial=0)
    profile.update(halo_potential=halo_phi, halo_potential_interpolator=interpolator,
                   mass_halo_from_potential=enclosed, mass_derivative_reliable=reliable,
                   mass_tabulated=mass_tabulated,
                   gamma_original=effective_slope(r, rho, physical,
                       minimum_radius=criteria.capture_separation * profile['r_inner_pc'],
                       tolerance=criteria.derivative_tolerance))
    return profile


def postprocess_profile(profile, m_chi_GeV, sigmav_cm3_s, bh_age_yr, *, criteria, gamma_wc=0.5):
    """One particle benchmark on an already prepared, fixed gravitational halo."""
    parameters = particle_parameters(m_chi_GeV, sigmav_cm3_s, bh_age_yr)
    r, rho, mask = _arrays(profile['radii'], profile['rho_f'], profile['physical_mask'])
    root = find_annihilation_radius(r, rho, parameters['rho_a'], mask)
    result = dict(model=profile['model'], **parameters, **root, gamma_wc=gamma_wc,
                  r_ann_RS=float('nan'), status=root['root_status'], validity_reason=root['root_reason'])
    result.update(rho_ann=np.full_like(r, np.nan), gamma_eff=np.full_like(r, np.nan),
                  inner_mask=np.zeros_like(r, dtype=bool), criteria=asdict(criteria))
    if not np.isfinite(root['r_ann_pc']):
        return result
    ann = root['r_ann_pc']
    idx = root['bracket_index']
    corrected = weak_cusp_density(r, rho, parameters['rho_a'], ann, mask, gamma_wc)
    gamma = effective_slope(r, corrected, mask,
                            minimum_radius=criteria.capture_separation * profile['r_inner_pc'],
                            tolerance=criteria.derivative_tolerance)
    phi = profile['halo_potential_interpolator']
    enclosed = float(ann / profile['G'] * phi.derivative()(np.log(ann)))
    mass_reliable = bool(np.all(profile['mass_derivative_reliable'][idx:idx + 2]))
    mass_ratio = enclosed / profile['M_bh'] if mass_reliable else float('nan')
    potential_ratio = float(abs(phi(np.log(ann))) * ann / (profile['G'] * profile['M_bh']))
    lower = criteria.capture_separation * profile['r_inner_pc']
    upper = ann / criteria.ann_separation
    inner = mask & np.isfinite(gamma) & (r >= lower) & (r <= upper)
    count = int(inner.sum())
    decades = float(np.log10(r[inner][-1] / r[inner][0])) if count >= 2 else 0.0
    resolved = root['root_has_neighbors'] and root['bracket_dex'] <= criteria.maximum_bracket_dex
    separated = ann / profile['r_inner_pc'] >= criteria.capture_separation
    bh_dominated = bool(mass_reliable and mass_ratio <= criteria.maximum_mass_ratio
                        and potential_ratio <= criteria.maximum_potential_ratio)
    asymptotic_resolved = count >= criteria.minimum_inner_points and decades >= criteria.minimum_inner_decades
    flags = []
    if not resolved:
        flags.append('cruce_con_resolucion_limitada')
    if not separated:
        flags.append('proximo_a_captura')
    if not mass_reliable:
        flags.append('masa_encerrada_no_resuelta')
    elif not bh_dominated:
        flags.append('fuera_criterio_dominio_BH')
    if not asymptotic_resolved:
        flags.append('intervalo_wc_limitado')
    result.update(rho_ann=corrected, gamma_eff=gamma, inner_mask=inner,
        r_ann_RS=float(ann / profile['R_S']), r_ann_over_inner=float(ann / profile['r_inner_pc']),
        root_resolved=bool(resolved), capture_separated=bool(separated),
        mass_halo_over_BH=mass_ratio, mass_diagnostic_reliable=mass_reliable,
        mass_tabulated_over_BH=float(np.interp(np.log(ann), np.log(r), profile['mass_tabulated']) / profile['M_bh']),
        abs_phi_halo_over_phi_BH=potential_ratio, bh_dominated=bh_dominated,
        inner_decades=decades, inner_points=count, asymptotic_resolved=bool(asymptotic_resolved),
        gamma_inner_median=float(np.median(gamma[inner])) if count else float('nan'),
        gamma_inner_max_error=float(np.max(np.abs(gamma[inner] - gamma_wc))) if count else float('nan'),
        crossing_relative_error=float(abs(root['rho_at_root'] / parameters['rho_a'] - 1)),
        half_density_relative_error=float(abs(weak_cusp_density(ann, root['rho_at_root'],
            parameters['rho_a'], ann, gamma_wc=gamma_wc) / (parameters['rho_a'] / 2) - 1)),
        status='valido' if not flags else '; '.join(flags),
        validity_reason='Cruce y dominio BH comprobados; intervalo interior de al menos una decada'
            if not flags else '; '.join(flags))
    return result
