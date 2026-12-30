"""Compute the self-consistent Hernquist profile from 4.001 R_S to 380 Mpc.

This normalization sets rho(a) = rho_D at a = 8.5 kpc.
The black hole mass is 1.276e8 Msun.

NPZ names include the local date and time at the start of the run.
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


RHO_D = 0.0062 * (1.0 - 1.0 / 3.0)  # Msun/pc^3
SCALE_RADIUS = 8_500.0  # pc = 8.5 kpc
M_HALO = 16.0 * np.pi * SCALE_RADIUS**3 * RHO_D  # Msun; rho_hernquist(a) = RHO_D
M_BH = 1.276e8  # Msun
OUTER_RADIUS = 380.0e6  # pc = 380 Mpc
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
    value = float(raw)
    if not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError("rtol must be between zero and one")
    return value


def _log(message):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[{stamp}] [hernquist_rhod_380mpc_mbh1p276e8] {message}", flush=True)


def _specification(count, rtol, max_iterations):
    return {
        "id": "hernquist_rhod_380mpc_mbh1p276e8", "engine": "numerical", "M_bh": M_BH,
        "G": G, "clight": C_LIGHT,
        "radii": np.geomspace(
            4.001 * schwarzschild_radius(M_BH, G=G, clight=C_LIGHT),
            OUTER_RADIUS, count,
        ).tolist(),
        "density": {
            "factory": "dm_spikes.density_models:hernquist",
            "parameters": {"total_mass": M_HALO, "scale_radius": SCALE_RADIUS},
        },
        "boundary": "finite_escape",
        # Hernquist: Phi_i(r) = -G M_halo / (r + a), so Phi_i(0) = -G M_halo / a.
        # The library uses the analytic initial potential and numerical Poisson
        # for the updated halo in subsequent iterations.
        "eddington": {"central_potential": -G * M_HALO / SCALE_RADIUS},
        "tabulation": {
            "initial_df_rtol": 1e-6, "initial_action": True,
            "final_potential": True, "potential_rtol": 1e-7,
        },
        "solver": {
            "rtol": rtol, "epsrel": DENSITY_EPSREL,
            "max_iterations": max_iterations,
        },
    }


def _save_npz(path, **arrays):
    """Publish a complete NPZ after writing it to a temporary file."""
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


def _save_iteration(destination, state, config, elapsed_seconds, run_stamp, started_at):
    record = state.history[-1]
    iteration = record["iteration"]
    path = destination / f"hernquist_rhod_380mpc_mbh1p276e8_{run_stamp}_iter_{iteration:03d}.npz"
    return _save_npz(
        path,
        radii=state.radii, rho_prime=state.density,
        iteration=iteration,
        max_relative_density_change=record["max_relative_density_change"],
        converged=state.converged,
        elapsed_seconds=elapsed_seconds, started_at=started_at,
        history_json=json.dumps(state.history), config_json=json.dumps(config),
        radius_unit="pc", density_unit="Msun/pc^3",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radii-count", type=_positive_int, default=1200)
    parser.add_argument("--rtol", type=_tolerance, default=1e-4)
    parser.add_argument("--max-iterations", type=_iterations_limit, default=100)
    parser.add_argument("--workers", type=_positive_int,
                        help="CPU processes for radial blocks; omitted means serial")
    parser.add_argument("--block-size", type=_positive_int, default=1)
    parser.add_argument("--inner-threads", type=_positive_int, default=1)
    parser.add_argument("--progress-interval", type=_positive_float, default=10.0,
                        help="segundos entre mensajes de espera (10)")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.radii_count < 3:
        parser.error("at least three radii are required")
    if DENSITY_EPSREL > args.rtol / 8.0:
        parser.error("rtol must be at least 8e-5 with density epsrel=1e-5")

    config = _specification(args.radii_count, args.rtol, args.max_iterations)
    run_started = datetime.now().astimezone()
    run_stamp = run_started.strftime("%Y%m%d_%H%M%S")
    started_at = run_started.isoformat()
    destination = args.output_dir or Path("H_380Mpc_1200_MBH1p276e8_results")
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"hernquist_rhod_380mpc_mbh1p276e8_{run_stamp}_final.npz"
    mode = f"{args.workers} workers" if args.workers is not None else "modo serial"
    r_s = schwarzschild_radius(M_BH, G=G, clight=C_LIGHT)
    _log("INICIO; perfil Hernquist autoconsistente")
    _log(f"Salida: {destination.resolve()}")
    _log(f"M_bh={M_BH:.12g} Msun; G={G:.12g} pc (km/s)^2/Msun; "
         f"c={C_LIGHT:.12g} km/s; R_S={r_s:.12g} pc")
    _log(f"Normalización: a={SCALE_RADIUS:g} pc; rho_D={RHO_D:.12g} Msun/pc^3; "
         f"M_halo={M_HALO:.12g} Msun; Phi_i(0)={config['eddington']['central_potential']:.12g} (km/s)^2")
    _log(f"{args.radii_count} radios logarítmicos en "
         f"[{config['radii'][0]:.12g}, {config['radii'][-1]:g}] pc (4.001 R_S a 380 Mpc)")
    _log(f"Procesos solicitados={args.workers}; modo={mode}; block_size={args.block_size}; "
         f"hilos internos={args.inner_threads}; espera={args.progress_interval:g} s")
    _log(f"Solver: rtol={args.rtol:g}; densidad epsrel={DENSITY_EPSREL:g}; "
         f"max_iterations={args.max_iterations}; boundary=finite_escape")
    _log("Preparación: DF inicial de Eddington tabulada (rtol=1e-6); "
         "tabla de acciones inicial activada; potencial final tabulado (rtol=1e-7). "
         "Cada iteración actualiza densidad y potencial de Poisson.")
    started = time.perf_counter()

    def on_iteration(state):
        saved = _save_iteration(
            destination, state, config, time.perf_counter() - started,
            run_stamp, started_at,
        )
        record = state.history[-1]
        _log(f"ITERACIÓN {record['iteration']:03d} terminada; cambio máximo "
             f"{record['max_relative_density_change']:.6g}; convergencia={state.converged}; "
             f"densidad={record['density_seconds']:.1f} s; "
             f"Poisson={record['poisson_update_seconds']:.1f} s; "
             f"total={record['iteration_seconds']:.1f} s; guardado en {saved}")

    try:
        result = run_profile(
            config, max_workers=args.workers, block_size=args.block_size,
            inner_threads=args.inner_threads, on_iteration=on_iteration,
            return_on_max_iterations=True, on_progress=_log,
            diagnostics=True, progress_interval=args.progress_interval,
        )
    except (Exception, KeyboardInterrupt) as exc:
        _log(f"CÁLCULO DETENIDO: {type(exc).__name__}: {exc}; "
             f"los checkpoints completados quedan en {destination}")
        raise
    state = result["self_consistent"]
    elapsed = time.perf_counter() - started
    _save_npz(
        path,
        radii=result["radii"], rho_prime=result["rho_prime"],
        potential=state["potential_grid"],
        density_potential=state["density_potential_grid"],
        converged=state["converged"], iterations=len(state["history"]),
        elapsed_seconds=elapsed, started_at=started_at,
        config_json=json.dumps(config), history_json=json.dumps(state["history"]),
        radius_unit="pc", density_unit="Msun/pc^3", potential_unit="(km/s)^2",
    )
    if state["converged"]:
        status = f"Hernquist convergió en {len(state['history'])} iteraciones"
    else:
        status = f"Hernquist alcanzó el límite de {args.max_iterations} iteraciones sin converger"
    _log(f"COMPLETO Y GUARDADO: {status}; tiempo={timedelta(seconds=round(elapsed))} "
         f"({elapsed:.1f} s); archivo={path}")
    iteration_totals = {}
    for item in state.get("diagnostics", {}).get("iterations", []):
        for key, value in item.get("totals", {}).items():
            iteration_totals[key] = iteration_totals.get(key, 0) + value
    _log("Diagnósticos totales: " + json.dumps(iteration_totals, allow_nan=False))
    _log("Nota: el tiempo de Poisson está incluido en los tiempos de mapa/DF.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
