"""Calcula los perfiles de ley de potencia autoconsistentes pendientes.

Ejemplo en el servidor:
    python -u SC_PL.py --workers 32 --block-size 1

Gamma: de 0.11 a 1.99, en pasos de 0.01, excepto los ya calculados:
0.2, 0.4, 0.6, 0.8, 1, 1.2 y 1.4 (182 perfiles pendientes).
D=8500 pc; rho0=0.0062*(1-gamma/3) Msun/pc^3; Mbh=2.6e6 Msun.
Por defecto: 600 radios logaritmicos desde 4.001 R_S hasta 380 Mpc (3.8e8 pc).
Los gammas se ejecutan en secuencia; los radios se reparten entre workers.

Cada iteracion completa se guarda en iteraciones/<perfil>/.
Todos los perfiles convergidos se reunen en convergidos/.
Al agotar las iteraciones, el ultimo estado queda en no_convergidos/ y
se continua con el siguiente gamma. Un error numerico detiene la ejecucion
y conserva los archivos de las iteraciones ya terminadas.
Este script crea una carpeta nueva por ejecucion; no reanuda archivos previos.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np

from dm_spikes.constants import C_LIGHT, G
from dm_spikes.final_profile import schwarzschild_radius
from dm_spikes.profile_jobs import run_profile


CALCULATED_HUNDREDTHS = frozenset((5, 20, 40, 60, 80, 100, 120, 140))
FIRST_GAMMA_HUNDREDTH = 11
GAMMAS = tuple(hundredth / 100.0 for hundredth in range(FIRST_GAMMA_HUNDREDTH, 200)
               if hundredth not in CALCULATED_HUNDREDTHS)
D_PC = 8500.0
OUTER_RADIUS_PC = 380.0e6  # pc = 380 Mpc


def _positive_float(raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError("debe ser positivo y finito")
    return value


def _positive_int(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("debe ser un entero positivo")
    return value


def _specifications(mass, count, rtol, max_iterations, epsrel):
    lower = 4.001 * schwarzschild_radius(mass, G=G, clight=C_LIGHT)
    if not math.isfinite(lower) or not 0.0 < lower < OUTER_RADIUS_PC:
        raise ValueError("4.001 R_S debe ser positivo y menor que 380 Mpc")
    grid = np.geomspace(lower, OUTER_RADIUS_PC, count).tolist()
    return [{
        "id": f"power_law_gamma_{gamma:g}".replace(".", "p"),
        "engine": "numerical", "M_bh": mass, "G": G, "clight": C_LIGHT,
        "radii": list(grid),
        "density": {
            "factory": "dm_spikes.density_models:power_law",
            "parameters": {"rho0": 0.0062 * (1.0 - gamma / 3.0),
                           "r0": D_PC, "gamma": gamma},
        },
        "boundary": "confining", "r_ref": D_PC,
        "tabulation": {"initial_action": True, "action_circularity_points": 129,
                       "final_potential": True, "potential_rtol": 1e-9},
        "solver": {"rtol": rtol, "epsrel": epsrel, "max_iterations": max_iterations},
    } for gamma in GAMMAS]


def _json(value):
    return json.dumps(value, allow_nan=False)


def _save_npz(path, **arrays):
    """Publica el NPZ terminado, sin sobrescribir resultados anteriores."""
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".part")
    created = False
    try:
        with temporary.open("xb") as stream:
            created = True
            np.savez_compressed(stream, **arrays,
                                radius_unit="pc", density_unit="Msun/pc^3",
                                potential_unit="(km/s)^2", library="dm_spikes")
        if path.exists():
            raise FileExistsError(path)
        temporary.replace(path)
    finally:
        if created:
            temporary.unlink(missing_ok=True)
    return path


def _save_iteration(destination, state, config, elapsed_seconds):
    record = state.history[-1]
    return _save_npz(
        destination / f"iter_{record['iteration']:03d}.npz",
        radii=state.radii, rho_prime=state.density,
        iteration=record["iteration"], converged=state.converged,
        max_relative_density_change=record["max_relative_density_change"],
        elapsed_seconds=elapsed_seconds, config_json=_json(config),
        history_json=_json(state.history), diagnostics_json=_json(state.diagnostics),
    )


def _save_result(destination, result):
    state = result["self_consistent"]
    folder = destination / ("convergidos" if state["converged"] else "no_convergidos")
    folder.mkdir(exist_ok=True)
    return _save_npz(
        folder / f"{result['id']}.npz",
        radii=result["radii"], rho_prime=result["rho_prime"],
        radial_grid=state["radial_grid"], density_grid=state["density_grid"],
        potential=state["potential_grid"], density_potential=state["density_potential_grid"],
        converged=state["converged"], iteration=state["history"][-1]["iteration"],
        max_relative_density_change=state["history"][-1]["max_relative_density_change"],
        config_json=_json(result["config"]), history_json=_json(state["history"]),
        diagnostics_json=_json(state["diagnostics"]),
        initial_system_json=_json(state["initial_system"]),
        execution_json=_json(result["execution"]), parallel_json=_json(result.get("parallel", {})),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m-bh", type=_positive_float, default=2.6e6,
                        help="masa del agujero negro en Msun (2.6e6)")
    parser.add_argument("--radii-count", type=_positive_int, default=600,
                        help="numero de radios de salida y de Poisson (600)")
    parser.add_argument("--rtol", type=_positive_float, default=1e-4,
                        help="tolerancia relativa de autoconsistencia (1e-4)")
    parser.add_argument("--epsrel", type=_positive_float, default=1e-5,
                        help="tolerancia relativa de la integral de densidad (1e-5)")
    parser.add_argument("--max-iterations", type=_positive_int, default=100)
    parser.add_argument("--workers", type=_positive_int, default=1,
                        help="procesos por perfil (1); usar 32 o 64 segun disponibilidad")
    parser.add_argument("--block-size", type=_positive_int, default=1)
    parser.add_argument("--inner-threads", type=_positive_int, default=1)
    parser.add_argument("--progress-interval", type=_positive_float, default=10.0,
                        help="segundos entre mensajes de espera de workers (10)")
    parser.add_argument("--output-dir", type=Path,
                        help="carpeta nueva de salida; por defecto results/FECHA_self_consistent_power_laws")
    args = parser.parse_args(argv)
    if args.radii_count < 3:
        parser.error("se requieren al menos tres radios")
    if not 0.0 < args.rtol < 1.0:
        parser.error("--rtol debe estar entre 0 y 1")
    if not 2e-13 < args.epsrel <= args.rtol / 8.0:
        parser.error("--epsrel debe superar 2e-13 y ser menor o igual que --rtol/8")
    try:
        configs = _specifications(args.m_bh, args.radii_count, args.rtol,
                                  args.max_iterations, args.epsrel)
    except ValueError as exc:
        parser.error(str(exc))
    destination = args.output_dir or Path(__file__).resolve().parent / "results" / (
        datetime.now().strftime("%Y%m%d_%H%M%S") + "_self_consistent_power_laws"
    )
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "convergidos").mkdir()
    print(f"Lote dm_spikes: {len(configs)} perfiles; gamma = "
          + ", ".join(f"{gamma:g}" for gamma in GAMMAS), flush=True)
    print(f"Salida: {destination.resolve()}", flush=True)
    print(f"Procesos={args.workers}; block_size={args.block_size}; "
          f"hilos internos={args.inner_threads}; espera={args.progress_interval:g} s", flush=True)
    print(f"Autoconsistencia: rtol={args.rtol:g}; max_iterations={args.max_iterations}; "
          f"densidad: epsrel={args.epsrel:g}", flush=True)
    print("Potencial y DF iniciales exactos; tabla inicial verificada por cuadratura; "
          "halo por momentos de Poisson e interpolacion cubica validada. "
          "Phi_i(0)=0; Phi_h(D)=0 al actualizar el halo.", flush=True)
    print("La malla de Poisson coincide con los radios de salida. Fuera de ella se "
          "mantiene constante rho_final/rho_inicial, sin truncar las orbitas.", flush=True)

    converged_count = 0
    for number, config in enumerate(configs, start=1):
        started = time.perf_counter()
        parameters = config["density"]["parameters"]
        label = config["id"]
        iterations = destination / "iteraciones" / label
        iterations.mkdir(parents=True)
        print(f"[{number}/{len(configs)}] {label}: gamma={parameters['gamma']:g}, "
              f"M_bh={config['M_bh']:.8g} Msun, D={D_PC:g} pc, "
              f"rho0={parameters['rho0']:.12g} Msun/pc^3; "
              f"{len(config['radii'])} radios en [{config['radii'][0]:.12g}, "
              f"{config['radii'][-1]:g}] pc", flush=True)

        def report(message):
            print(f"[{label}] {message}", flush=True)

        def on_iteration(state):
            saved = _save_iteration(iterations, state, config, time.perf_counter() - started)
            report(f"Iteracion {state.history[-1]['iteration']} guardada: {saved}")

        result = run_profile(
            config, max_workers=args.workers, block_size=args.block_size,
            inner_threads=args.inner_threads, on_progress=report,
            on_iteration=on_iteration, diagnostics=True,
            progress_interval=args.progress_interval, return_on_max_iterations=True,
        )
        saved = _save_result(destination, result)
        state = result["self_consistent"]
        converged_count += int(state["converged"])
        status = "CONVERGIDO" if state["converged"] else "NO CONVERGIDO: limite de iteraciones"
        report(f"{status}; iteraciones={len(state['history'])}; "
               f"cambio={state['history'][-1]['max_relative_density_change']:.6g}; "
               f"tiempo={time.perf_counter() - started:.1f} s; guardado: {saved}")
    print(f"Lote terminado: {converged_count}/{len(configs)} perfiles convergidos. "
          f"Carpeta comun: {destination / 'convergidos'}", flush=True)
    return 0 if converged_count == len(configs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
