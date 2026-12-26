"""Compute Kepler power-law profiles for eight tabulated gamma values.

The gamma values are 0.05, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2 and 1.4.

Example:
    python all_kepler_pl.py --workers 32 --block-size 1

Uses D=8.5 kpc and rho0=0.0062*(1-gamma/3) Msun/pc^3 from
dm_spikes_kepler.power_law_profile. Every radial grid spans 4.001 R_S to 250 pc.
The initial potential and DF are exact power-law expressions with Phi(0)=0;
the initial radial action and final density remain numerical quadratures.
Progress and per-radius timings are printed and saved in execution_json.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import numpy as np

from dm_spikes_kepler.final_profile import schwarzschild_radius
from dm_spikes_kepler.power_law_profile import D, rho_D
from dm_spikes_kepler.profile_jobs import run_profile, run_profile_radial


GAMMAS = (1.2, 1.4)
OUTER_RADIUS_PC = 250.0


def _positive_float(raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive and finite")
    return value


def _positive_int(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return value


def _specifications(mass, count):
    lower = 4.001 * schwarzschild_radius(mass)
    if not math.isfinite(lower) or lower <= 0.0 or lower >= OUTER_RADIUS_PC:
        raise ValueError("4.001 R_S must be positive and below 250 pc")
    configs = []
    for gamma in GAMMAS:
        rho0 = float(rho_D(gamma))
        label = f"power_law_gamma_{gamma:g}".replace(".", "p")
        configs.append({
            "id": label, "engine": "numerical", "M_bh": mass,
            "radii": np.geomspace(lower, OUTER_RADIUS_PC, count).tolist(),
            "density": {"factory": "dm_spikes_kepler.density_models:power_law",
                        "parameters": {"rho0": rho0, "r0": float(D), "gamma": gamma}},
            "boundary": "confining",
            "initial_potential": {
                "factory": "dm_spikes_kepler.density_models:power_law_potential",
                "parameters": {"rho0": rho0, "r0": float(D), "gamma": gamma},
            },
            "initial_df": {
                "factory": "dm_spikes_kepler.density_models:power_law_df",
                "parameters": {"rho0": rho0, "r0": float(D), "gamma": gamma},
            },
        })
    return configs


def _report_progress(event):
    prefix = (f"[{event['id']}] {event['completed']}/{event['total']} radios; "
              f"transcurrido={event['elapsed_seconds']:.1f}s")
    kind = event["event"]
    if kind == "start":
        print(f"{prefix}; procesos={event['workers']}", flush=True)
    elif kind == "radius_started":
        print(f"{prefix}; evaluando indice={event['index']}, r={event['radius']:.8g} pc", flush=True)
    elif kind == "radius":
        print(f"{prefix}; indice={event['index']}, r={event['radius']:.8g} pc, "
              f"pid={event['pid']}, radio={event['radius_seconds']:.3f}s, "
              f"mapa={event['map_seconds']:.3f}s/{event['map_calls']} llamadas, "
              f"DF={event['df_seconds']:.6f}s/{event['df_calls']} llamadas", flush=True)
    elif kind == "waiting":
        print(f"{prefix}; esperando resultados; "
              f"bloques pendientes={event['pending_blocks']}", flush=True)
    elif kind == "error":
        print(f"{prefix}; ERROR: {event['error']}", file=sys.stderr, flush=True)
        if event.get("waiting_for_workers"):
            print("El perfil ha fallado. Se cancelan tareas pendientes; el cierre espera "
                  "a las tareas que ya estaban ejecutandose.", file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m-bh", type=_positive_float, default=2.6e6,
                        help="black-hole mass in Msun (default: 2.6e6)")
    parser.add_argument("--radii-count", type=_positive_int, default=600,
                        help="log-spaced radii per profile (default: 600)")
    parser.add_argument("--workers", type=_positive_int,
                        help="CPU processes for each profile's radial grid; omit for serial")
    parser.add_argument("--block-size", type=_positive_int, default=1)
    parser.add_argument("--inner-threads", type=_positive_int, default=1)
    parser.add_argument("--progress-interval", type=_positive_float, default=10.0,
                        help="seconds between reports when no parallel block finishes (default: 10)")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.radii_count < 3:
        parser.error("at least three radii are required")
    if args.workers is None and (args.block_size != 1 or args.inner_threads != 1):
        parser.error("--block-size and --inner-threads require --workers")

    configs = _specifications(args.m_bh, args.radii_count)
    destination = args.output_dir or Path("results") / (
        "kepler_power_laws_tabulated_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    destination.mkdir(parents=True, exist_ok=False)
    selected = ", ".join(f"{gamma:g}" for gamma in GAMMAS)
    print(f"Lote: {len(configs)} perfiles; gamma = {selected}. "
          f"Salida: {destination}", flush=True)
    for profile_number, config in enumerate(configs, start=1):
        print(f"Perfil {profile_number}/{len(configs)}", flush=True)
        parameters = config["density"]["parameters"]
        print(f"Calculating {config['id']}: gamma={parameters['gamma']:g}, "
              f"M_bh={config['M_bh']:.8g} Msun, D={parameters['r0']:g} pc, "
              f"rho0={parameters['rho0']:.10g} Msun/pc^3, "
              f"r=[{config['radii'][0]:.10g}, {config['radii'][-1]:.10g}] pc; "
              "DF inicial exacta, Phi(0)=0, accion radial por cuadratura.", flush=True)
        if args.workers is None:
            result = run_profile(config, progress=_report_progress, diagnostics=True)
        else:
            result = run_profile_radial(config, max_workers=args.workers,
                                        block_size=args.block_size,
                                        inner_threads=args.inner_threads,
                                        progress=_report_progress, diagnostics=True,
                                        progress_interval=args.progress_interval)
        path = destination / f"{config['id']}.npz"
        np.savez_compressed(
            path, radii=result["radii"], rho_prime=result["rho_prime"],
            config_json=json.dumps(config, allow_nan=False),
            execution_json=json.dumps(result["execution"], allow_nan=False),
            radius_unit="pc", density_unit="Msun/pc^3",
        )
        totals = result["execution"]["diagnostics"]["totals"]
        print(f"{config['id']}: {path}; duracion={result['execution']['seconds']:.1f}s. "
              f"Tiempos acumulados en procesos: mapa={totals['map_seconds']:.1f}s, "
              f"DF={totals['df_seconds']:.6f}s. "
              "Los tiempos acumulados pueden superar la duracion en paralelo.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
