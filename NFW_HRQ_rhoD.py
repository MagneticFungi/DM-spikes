"""Calcula NFW y Hernquist con dm_spikes_kepler y normalización rho_D.

Ejemplo en el servidor:
    python -u NFW_HRQ_rhoD.py --workers 32 --block-size 1

Normalizaciones nuevas:
rho_D=0.0062*(1-1/3) Msun/pc^3; r_s=a=8500 pc.
NFW: rho_s=4*rho_D; Hernquist: M_halo=16*pi*a^3*rho_D.
M_bh=2.6e6 Msun; 1200 radios logaritmicos de 4.001 R_S a 380 Mpc.

El potencial final es -G*M_bh/r; no hay iteraciones de autoconsistencia.
Los perfiles se ejecutan en secuencia y los radios se reparten entre workers.
Se imprimen la preparacion de tablas, cada radio terminado, las esperas y
los diagnosticos. Un NPZ se guarda en perfiles/ al terminar cada perfil.
Un error detiene el lote y conserva los perfiles ya guardados. Cada ejecucion
crea una carpeta nueva; no reanuda resultados ni guarda radios parciales.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np

from dm_spikes_kepler.constants import C_LIGHT, G
from dm_spikes_kepler.final_profile import schwarzschild_radius
from dm_spikes_kepler.profile_jobs import run_profile_radial


M_BH = 2.6e6  # Msun
RHO_D = 0.0062 * (1.0 - 1.0 / 3.0)  # Msun/pc^3
NFW_R_S = 8_500.0  # pc = 8.5 kpc
NFW_RHO_S = 4.0 * RHO_D  # Msun/pc^3; rho_NFW(r_s) = rho_D
SCALE_RADIUS = 8_500.0  # pc = 8.5 kpc
M_HALO = 16.0 * math.pi * SCALE_RADIUS**3 * RHO_D  # Msun; rho_Hernquist(a) = rho_D
OUTER_RADIUS_PC = 380.0e6  # pc = 380 Mpc
DENSITY_EPSREL = 1e-5  # Same density tolerance as the reference runs.


def _positive_int(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("debe ser un entero positivo")
    return value


def _positive_float(raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError("debe ser positivo y finito")
    return value


def _specifications(count, epsrel):
    lower = 4.001 * schwarzschild_radius(M_BH, G=G, clight=C_LIGHT)
    radii = np.geomspace(lower, OUTER_RADIUS_PC, count).tolist()
    models = (
        ("nfw", {"rho_s": NFW_RHO_S, "r_s": NFW_R_S},
         -4 * math.pi * G * NFW_RHO_S * NFW_R_S**2),
        ("hernquist", {"total_mass": M_HALO, "scale_radius": SCALE_RADIUS},
         -G * M_HALO / SCALE_RADIUS),
    )
    return [{
        "id": f"{name}_rhod_380mpc", "engine": "numerical",
        "M_bh": M_BH, "G": G, "clight": C_LIGHT, "radii": list(radii),
        "density": {"factory": f"dm_spikes_kepler.density_models:{name}",
                    "parameters": parameters},
        "boundary": "finite_escape",
        "density_derivatives": True, "potential_derivatives": True,
        "eddington": {"central_potential": central},
        "tabulation": {
            "initial_df": True, "initial_df_rtol": 1e-6,
            "initial_df_max_points": 4097, "initial_df_logit_range": 20.0,
            "initial_action": True, "action_points_per_decade": 12,
            "action_circularity_points": 49,
        },
        "final": {
            "epsabs": 0.0, "epsrel": epsrel, "limit": 100,
            "map_kwargs": {
                "action_match_rtol": 1e-7, "action_match_atol": 0.0,
                "radial_action_kwargs": {
                    "epsabs": 1e-10, "epsrel": 1e-10, "root_xtol": 1e-12,
                },
            },
        },
    } for name, parameters, central in models]


def _json(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False)


def _report(message, label=None):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    prefix = f"[{stamp}]" + (f" [{label}]" if label else "")
    print(f"{prefix} {message}", flush=True)


def _report_progress(event):
    kind = event["event"]
    progress = (f"completados={event['completed']}/{event['total']}; "
                f"transcurrido={event['elapsed_seconds']:.1f} s")
    if kind == "start":
        message = f"INICIO; procesos efectivos={event['workers']}; {progress}"
    elif kind == "initial_tables":
        message = f"TABLAS: {event['message']}; {progress}"
    elif kind == "radius_started":
        message = (f"Evaluando radio {event['index'] + 1}/{event['total']}; "
                   f"r={event['radius']:.12g} pc; {progress}")
    elif kind == "radius":
        message = (
            f"Radio {event['index'] + 1}/{event['total']} terminado; "
            f"indice={event['index']}; r={event['radius']:.12g} pc; "
            f"pid={event['pid']}; tiempo_radio={event['radius_seconds']:.3f} s; "
            f"mapa={event['map_seconds']:.3f} s/{event['map_calls']} llamadas; "
            f"DF={event['df_seconds']:.6f} s/{event['df_calls']} llamadas; "
            f"accion_tabla={event['action_table_accepted']}, "
            f"corregidas={event['action_table_corrected']}, "
            f"directas={event['action_table_fallback']}; "
            f"DF_tabla={event['df_table_accepted']}, directas={event['df_table_fallback']}; "
            f"{progress}"
        )
    elif kind == "waiting":
        message = (f"Esperando resultados; bloques pendientes={event['pending_blocks']}; "
                   f"{progress}")
    elif kind == "error":
        message = f"ERROR: {event['error']}; {progress}"
        if event.get("waiting_for_workers"):
            message += "; el cierre espera a los workers que ya estaban ejecutandose"
    elif kind == "complete":
        message = f"CALCULO TERMINADO; {progress}; preparando guardado del NPZ"
    else:
        return
    _report(message, event["id"])


def _save_result(folder, result, started_at, elapsed_seconds):
    path = folder / f"{result['id']}.npz"
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".part")
    created = False
    try:
        with temporary.open("xb") as stream:
            created = True
            np.savez_compressed(
                stream, radii=result["radii"], rho_prime=result["rho_prime"],
                config_json=_json(result["config"]),
                execution_json=_json(result["execution"]),
                elapsed_seconds=elapsed_seconds, started_at=started_at,
                finished_at=datetime.now().astimezone().isoformat(),
                radius_unit="pc", density_unit="Msun/pc^3", library="dm_spikes_kepler",
            )
        if path.exists():
            raise FileExistsError(path)
        temporary.replace(path)
    finally:
        if created:
            temporary.unlink(missing_ok=True)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--radii-count", type=_positive_int, default=1200,
                        help="radios logaritmicos por perfil (1200)")
    parser.add_argument("--epsrel", type=_positive_float, default=DENSITY_EPSREL,
                        help="tolerancia relativa de la integral de densidad (1e-5)")
    parser.add_argument("--workers", type=_positive_int, default=1,
                        help="procesos por perfil (1); usar 32 o 64 segun disponibilidad")
    parser.add_argument("--block-size", type=_positive_int, default=1)
    parser.add_argument("--inner-threads", type=_positive_int, default=1)
    parser.add_argument("--progress-interval", type=_positive_float, default=10.0,
                        help="segundos entre mensajes de espera y avance de tablas (10)")
    parser.add_argument("--output-dir", type=Path,
                        help="carpeta nueva; por defecto results/FECHA_kepler_nfw_hernquist")
    args = parser.parse_args(argv)
    if args.radii_count < 3:
        parser.error("se requieren al menos tres radios")
    if not 5e-14 < args.epsrel < 1.0:
        parser.error("--epsrel debe ser mayor que 5e-14 y menor que 1")

    configs = _specifications(args.radii_count, args.epsrel)
    run_started = datetime.now().astimezone()
    destination = args.output_dir or Path(__file__).resolve().parent / "results" / (
        run_started.strftime("%Y%m%d_%H%M%S") + "_kepler_nfw_hernquist_rhod"
    )
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    profiles = destination / "perfiles"
    profiles.mkdir()
    execution_options = {name: getattr(args, name) for name in (
        "workers", "block_size", "inner_threads", "progress_interval",
    )}
    with (destination / "configurations.json").open("x", encoding="utf-8") as stream:
        json.dump({"library": "dm_spikes_kepler", "started_at": run_started.isoformat(),
                   "execution_options": execution_options, "profiles": configs},
                  stream, allow_nan=False, ensure_ascii=False, indent=2)

    _report("Lote dm_spikes_kepler: 2 perfiles; orden=NFW, Hernquist")
    _report(f"Salida: {destination}")
    _report(f"Procesos solicitados={args.workers}; block_size={args.block_size}; "
            f"hilos internos={args.inner_threads}; espera={args.progress_interval:g} s")
    _report(f"M_bh={M_BH:.12g} Msun; G={G:.12g} pc (km/s)^2/Msun; "
            f"c={C_LIGHT:.12g} km/s; R_S={schwarzschild_radius(M_BH):.12g} pc")
    _report(f"Normalización de referencia: rho_D={RHO_D:.12g} Msun/pc^3; "
            f"r_s=a={NFW_R_S:g} pc; rho_s=4*rho_D={NFW_RHO_S:.12g} Msun/pc^3; "
            f"M_halo=16*pi*a^3*rho_D={M_HALO:.12g} Msun")
    _report("Potencial inicial y derivadas analiticos; Phi_i(infinito)=0; "
            "DF inicial por Eddington tabulada; accion inicial por cuadratura verificada. "
            "Potencial final=-G*M_bh/r; accion final kepleriana explicita; sin autoconsistencia.")
    _report(f"Densidad: epsrel={args.epsrel:g}, epsabs=0, limit=100; "
            "accion: epsrel=1e-10, epsabs=1e-10, root_xtol=1e-12; "
            "conservacion: rtol=1e-7, atol=0")
    _report("Tablas: DF rtol=1e-6, max_points=4097, logit_range=20; "
            "accion: 12 nodos por decada y 49 circularidades. "
            "Las consultas fuera de tabla usan el calculo directo.")
    _report("Cada NPZ se guarda al completar su perfil. Los tiempos de mapa y DF "
            "son acumulados entre workers; corregidas es un subconjunto de accion_tabla. "
            "Los radios se notifican al terminar su bloque.")

    batch_started = time.perf_counter()
    saved_count = 0
    for number, config in enumerate(configs, start=1):
        label = config["id"]
        parameters = config["density"]["parameters"]
        normalization = (f"rho_s={parameters['rho_s']:.12g} Msun/pc^3, "
                         f"r_s={parameters['r_s']:g} pc" if number == 1 else
                         f"M_halo={parameters['total_mass']:.12g} Msun, "
                         f"a={parameters['scale_radius']:g} pc")
        _report(f"[{number}/{len(configs)}] {normalization}; "
                f"Phi_i(0)={config['eddington']['central_potential']:.12g} (km/s)^2; "
                f"{len(config['radii'])} radios logaritmicos en "
                f"[{config['radii'][0]:.12g}, {config['radii'][-1]:g}] pc "
                "(4.001 R_S a 380 Mpc)", label)
        started_at = datetime.now().astimezone().isoformat()
        started = time.perf_counter()
        try:
            result = run_profile_radial(
                config, max_workers=args.workers, block_size=args.block_size,
                inner_threads=args.inner_threads, progress_interval=args.progress_interval,
                progress=_report_progress, diagnostics=True,
            )
            saved = _save_result(profiles, result, started_at, time.perf_counter() - started)
        except (Exception, KeyboardInterrupt) as exc:
            _report(f"LOTE DETENIDO: {type(exc).__name__}: {exc}; "
                    f"perfiles guardados={saved_count}/{len(configs)} en {profiles}", label)
            raise
        saved_count += 1
        execution = result["execution"]
        totals = execution["diagnostics"]["totals"]
        _report(f"COMPLETADO Y GUARDADO: {saved}; "
                f"tiempo={time.perf_counter() - started:.1f} s; "
                f"preparacion={execution['initial_setup_seconds']:.1f} s; "
                f"mapa_acumulado={totals['map_seconds']:.3f} s; "
                f"DF_acumulada={totals['df_seconds']:.6f} s", label)
        _report(f"Sistema inicial: {_json(execution['initial_system'])}", label)
        _report(f"Diagnosticos totales: {_json(totals)}", label)
    _report(f"Lote terminado: {saved_count}/{len(configs)} perfiles guardados; "
            f"tiempo total={time.perf_counter() - batch_started:.1f} s; carpeta comun: {profiles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
