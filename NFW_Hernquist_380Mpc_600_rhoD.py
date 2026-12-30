"""Calcula NFW y Hernquist autoconsistentes con 600 radios por defecto.

Los perfiles se ejecutan en secuencia y guardan un NPZ por iteración y otro
final. La normalización fija rho(r_s) = rho(a) = rho_D.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import time

import numpy as np

from dm_spikes.constants import C_LIGHT, G
from dm_spikes.final_profile import schwarzschild_radius
from dm_spikes.profile_jobs import run_profile


M_BH = 2.6e6  # Msun
RHO_D = 0.0062 * (1.0 - 1.0 / 3.0)  # Msun/pc^3
SCALE_RADIUS = 8_500.0  # pc
NFW_RHO_S = 4.0 * RHO_D  # Msun/pc^3
M_HALO = 16.0 * np.pi * SCALE_RADIUS**3 * RHO_D  # Msun
OUTER_RADIUS = 380.0e6  # pc
DENSITY_EPSREL = 1e-5


def _positive_int(raw):
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return value


def _iterations_limit(raw):
    value = _positive_int(raw)
    if value > 100:
        raise argparse.ArgumentTypeError("max-iterations cannot exceed 100")
    return value


def _positive_float(raw):
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive finite number") from exc
    if not np.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError("value must be a positive finite number")
    return value


def _tolerance(raw):
    value = _positive_float(raw)
    if value >= 1.0:
        raise argparse.ArgumentTypeError("rtol must be between zero and one")
    return value


def _log(message, label="nfw_hernquist_rhod_600"):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[{stamp}] [{label}] {message}", flush=True)


def _specifications(count, rtol, max_iterations):
    radii = np.geomspace(
        4.001 * schwarzschild_radius(M_BH, G=G, clight=C_LIGHT), OUTER_RADIUS, count,
    ).tolist()
    models = (
        ("nfw", {"rho_s": NFW_RHO_S, "r_s": SCALE_RADIUS},
         -4.0 * np.pi * G * NFW_RHO_S * SCALE_RADIUS**2),
        ("hernquist", {"total_mass": M_HALO, "scale_radius": SCALE_RADIUS},
         -G * M_HALO / SCALE_RADIUS),
    )
    return [{
        "id": f"{name}_rhod_380mpc_600", "engine": "numerical", "M_bh": M_BH,
        "G": G, "clight": C_LIGHT, "radii": list(radii),
        "density": {"factory": f"dm_spikes.density_models:{name}", "parameters": params},
        "boundary": "finite_escape", "eddington": {"central_potential": central},
        "tabulation": {
            "initial_df_rtol": 1e-6, "initial_action": True,
            "final_potential": True, "potential_rtol": 1e-7,
        },
        "solver": {"rtol": rtol, "epsrel": DENSITY_EPSREL,
                   "max_iterations": max_iterations},
    } for name, params, central in models]


def _save_npz(path, **arrays):
    temporary = path.with_name(path.name + ".part")
    if path.exists():
        raise FileExistsError(path)
    with temporary.open("xb") as stream:
        try:
            np.savez_compressed(stream, **arrays)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        if path.exists():
            raise FileExistsError(path)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _run_model(config, destination, run_stamp, started_at, args):
    label = config["id"]
    params = config["density"]["parameters"]
    _log(f"INICIO; normalización={params}; rho_D={RHO_D:.12g} Msun/pc^3; "
         f"Phi_i(0)={config['eddington']['central_potential']:.12g} (km/s)^2; "
         f"{len(config['radii'])} radios de {config['radii'][0]:.12g} a "
         f"{config['radii'][-1]:g} pc", label)
    started = time.perf_counter()

    def on_iteration(state):
        record = state.history[-1]
        iteration = record["iteration"]
        path = destination / f"{label}_{run_stamp}_iter_{iteration:03d}.npz"
        _save_npz(
            path, radii=state.radii, rho_prime=state.density, iteration=iteration,
            max_relative_density_change=record["max_relative_density_change"],
            converged=state.converged, elapsed_seconds=time.perf_counter() - started,
            started_at=started_at, history_json=json.dumps(state.history),
            config_json=json.dumps(config), radius_unit="pc", density_unit="Msun/pc^3",
        )
        _log(f"ITERACIÓN {iteration:03d} terminada; cambio máximo "
             f"{record['max_relative_density_change']:.6g}; convergencia={state.converged}; "
             f"densidad={record['density_seconds']:.1f} s; "
             f"Poisson={record['poisson_update_seconds']:.1f} s; "
             f"total={record['iteration_seconds']:.1f} s; guardado en {path}", label)

    try:
        result = run_profile(
            config, max_workers=args.workers, block_size=args.block_size,
            inner_threads=args.inner_threads, on_iteration=on_iteration,
            return_on_max_iterations=True, on_progress=lambda message: _log(message, label),
            diagnostics=True, progress_interval=args.progress_interval,
        )
    except (Exception, KeyboardInterrupt) as exc:
        _log(f"CÁLCULO DETENIDO: {type(exc).__name__}: {exc}; "
             f"los archivos guardados quedan en {destination}", label)
        raise
    state = result["self_consistent"]
    elapsed = time.perf_counter() - started
    path = destination / f"{label}_{run_stamp}_final.npz"
    _save_npz(
        path, radii=result["radii"], rho_prime=result["rho_prime"],
        potential=state["potential_grid"], density_potential=state["density_potential_grid"],
        converged=state["converged"], iterations=len(state["history"]),
        elapsed_seconds=elapsed, started_at=started_at, config_json=json.dumps(config),
        history_json=json.dumps(state["history"]), radius_unit="pc",
        density_unit="Msun/pc^3", potential_unit="(km/s)^2",
    )
    _log(f"COMPLETO Y GUARDADO: convergencia={state['converged']}; "
         f"iteraciones={len(state['history'])}; tiempo={timedelta(seconds=round(elapsed))}; "
         f"archivo={path}", label)
    totals = {}
    for item in state.get("diagnostics", {}).get("iterations", []):
        for key, value in item.get("totals", {}).items():
            totals[key] = totals.get(key, 0) + value
    _log("Diagnósticos totales: " + json.dumps(totals, allow_nan=False), label)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radii-count", type=_positive_int, default=600)
    parser.add_argument("--rtol", type=_tolerance, default=1e-4)
    parser.add_argument("--max-iterations", type=_iterations_limit, default=100)
    parser.add_argument("--workers", type=_positive_int,
                        help="procesos para bloques radiales; por defecto, modo serial")
    parser.add_argument("--block-size", type=_positive_int, default=1)
    parser.add_argument("--inner-threads", type=_positive_int, default=1)
    parser.add_argument("--progress-interval", type=_positive_float, default=10.0,
                        help="segundos entre mensajes de espera")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.radii_count < 3:
        parser.error("at least three radii are required")
    if DENSITY_EPSREL > args.rtol / 8.0:
        parser.error("rtol must be at least 8e-5 with density epsrel=1e-5")

    configs = _specifications(args.radii_count, args.rtol, args.max_iterations)
    run_started = datetime.now().astimezone()
    run_stamp = run_started.strftime("%Y%m%d_%H%M%S")
    destination = args.output_dir or Path("NFW_Hernquist_380Mpc_600_rhoD_results")
    destination.mkdir(parents=True, exist_ok=True)
    _log(f"INICIO; NFW y Hernquist autoconsistentes; salida={destination.resolve()}")
    _log(f"M_bh={M_BH:.12g} Msun; G={G:.12g}; c={C_LIGHT:.12g} km/s; "
         f"R_S={schwarzschild_radius(M_BH, G=G, clight=C_LIGHT):.12g} pc")
    _log(f"rho_D={RHO_D:.12g} Msun/pc^3; r_s=a={SCALE_RADIUS:g} pc; "
         f"rho_s={NFW_RHO_S:.12g} Msun/pc^3; M_halo={M_HALO:.12g} Msun")
    _log(f"radios={args.radii_count}; workers={args.workers}; block_size={args.block_size}; "
         f"hilos internos={args.inner_threads}; espera={args.progress_interval:g} s; "
         f"rtol={args.rtol:g}; epsrel={DENSITY_EPSREL:g}; "
         f"max_iterations={args.max_iterations}; boundary=finite_escape")
    _log("DF inicial de Eddington y tabla de acciones activadas. "
         "Potencial final tabulado con rtol=1e-7.")
    started = time.perf_counter()
    for config in configs:
        _run_model(config, destination, run_stamp, run_started.isoformat(), args)
    _log(f"Lote terminado en {timedelta(seconds=round(time.perf_counter() - started))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
