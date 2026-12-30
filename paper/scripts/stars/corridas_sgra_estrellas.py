"""Sgr A* (M_bh = 4.3e6 Msun) con y sin potencial estelar fijo.

Ejecutar desde la raíz de una COPIA del repo cuyo src/ tenga el parche
(PYTHONPATH=src). No modifica los scripts del repo: los carga y cambia solo
M_BH, la tabla de la DF y, si se pide, añade config["stellar"].

uso: python3 corridas_sgra_estrellas.py {nfw|hernquist} {none|nsc|nscgrow|nscsteep} [mass_scale]
     nscsteep: como nsc pero con pendiente interna 1.23 (Gallego-Cano+2018), misma normalización
     nscgrow: las estrellas solo entran en el potencial final (crecen junto con el BH) [-- args del script]
     p.ej.  python3 corridas_sgra_estrellas.py nfw nsc 1.0 --workers 32
"""
import importlib.util
import sys
from pathlib import Path

M_SGRA = 4.3e6  # Msun (GRAVITY 2022 redondeado; el paper hasta v19 usa 2.6e6)


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    model, stars = sys.argv[1], sys.argv[2]
    rest = sys.argv[3:]
    scale = 1.0
    if rest and not rest[0].startswith("--"):
        scale = float(rest.pop(0))
    script = {"nfw": "NFW_380Mpc_1200_rhoD.py", "hernquist": "H_380Mpc_1200.py"}[model]
    H = load(script)
    H.M_BH = M_SGRA
    original = H._specification

    def specification(count, rtol, max_iterations):
        config = original(count, rtol, max_iterations)
        # La DF en halo+estrellas necesita ~2100 nodos para rtol 1e-6.
        config["tabulation"]["initial_df_max_points"] = 8193
        if stars == "nscgrow":
            config["stellar"] = {
                "factory": "dm_spikes.stellar:chatzopoulos2015_nsc",
                "parameters": {"mass_scale": scale}, "in_initial": False,
            }
        elif stars in ("nsc", "nscsteep"):
            params = {"mass_scale": scale}
            if stars == "nscsteep":
                params["inner_gamma"] = 1.23
            # El central_potential fijado por el script (H_380Mpc_1200.py) es
            # solo del halo y el script lo imprime: se sustituye por halo + NSC.
            if "central_potential" in config.get("eddington", {}):
                from dm_spikes.stellar import chatzopoulos2015_nsc
                nsc = chatzopoulos2015_nsc(**params, G=config["G"])
                config["eddington"]["central_potential"] += nsc.central_potential
            config["stellar"] = {
                "factory": "dm_spikes.stellar:chatzopoulos2015_nsc",
                "parameters": params,
            }
        elif stars != "none":
            raise SystemExit("stars must be none, nsc, nscgrow or nscsteep")
        return config

    H._specification = specification
    tag = f"{model}_sgra_{stars}" + (f"_x{scale:g}" if stars != "none" and scale != 1.0 else "")
    print(f"{tag}: M_bh = {H.M_BH:.6g} Msun; estrellas = {stars} (escala {scale:g})", flush=True)
    out = Path("results/sgra") / tag
    return H.main(["--radii-count", "1200", "--output-dir", str(out)] + rest)


if __name__ == "__main__":
    raise SystemExit(main())
