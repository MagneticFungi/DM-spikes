# Código y datos del paper (versión v26)

Este paquete parte del repositorio de Luis Asto,
https://github.com/MagneticFungi/DM-spikes, en el commit `cec1321` (Ver8).
Sobre esa base se aplicó el parche del potencial estelar y de la capa interna, y
se agregaron los scripts y los datos de las corridas que usa el paper.

## Qué cambia respecto de `cec1321`

El parche está en `paper/parche_estrellas_capa_interna.patch` y ya viene aplicado
en `src/`. Toca cuatro archivos de `src/dm_spikes/`:

| Archivo | Cambio |
|---|---|
| `stellar.py` (nuevo, 242 líneas) | Potencial fijo del cúmulo nuclear: dos componentes de Dehnen (Chatzopoulos et al. 2015) con `mass_scale` e `inner_gamma`. |
| `final_profile.py` | Potencial total = halo + estrellas − GM•/r. La opción `stellar_in_initial` elige si las estrellas ya están en el estado inicial (`nsc`) o crecen con el agujero negro (`nscgrow`). |
| `profile_jobs.py` | Pasa la configuración estelar a los workers. |
| `initial_profile.py` | Cuadratura de Gauss–Legendre de 5 puntos en tramos de ancho ≤1e-9 relativo, para arreglar la falla de la capa interna. |

Sin estrellas, el solver da el mismo resultado que el original, bit a bit.

## Estructura

```
src/                     paquetes dm_spikes y dm_spikes_kepler (con el parche)
tests/                   27 pruebas (pytest)
paper/
  parche_estrellas_capa_interna.patch
  scripts/
    solver_runs/         corridas del barrido de masa, MacMillan-Henriksen y cuadro J
    stars/               corridas de Sgr A* con estrellas, J y figuras 12-13
    validation_qhs95/    comparación con Quinlan, Hernquist y Sigurdsson (1995)
    closed_form_J/       serie de la función de captura, α_γ y J
    figures/             figuras centrales, de ley de potencias y B(θ)
    audit/               chequeo de las cifras del texto
  data/
    luis_runs/           perfiles del barrido de masa y de MacMillan-Henriksen
    stars/               perfiles de Sgr A* con y sin estrellas, curvas de supresión
    validation_qhs95/    corridas y curvas digitalizadas de QHS95
results/, *_results/     corridas de Luis incluidas en cec1321
plots/                   figuras de Luis
```

## Cómo correr

```
pip install -e .
PYTHONPATH=src python -m pytest -q tests      # 27 passed
```

Las corridas de 1200 radios usan `ProcessPoolExecutor`. En el servidor, con 32
workers, cada una toma de 1 a 5 h.

## Qué no está en este zip

- `old/` (67 MB) y `results/SC_PL/` (409 MB): siguen en GitHub, en `cec1321`.
  La figura de ley de potencias usa `results/SC_PL`.
- Las salidas completas de las corridas con estrellas (`results/sgra/`) están en
  el servidor, en `~/DM-spikes-estrellas`. Aquí van solo los perfiles en texto
  y los J que usa el paper.
- Las figuras de Luis (`alfa_vs_gs`, `capturas`, `rhoCF`, `CF_vs_GS`,
  `perfiles_CF_vs_K`, `capturanum_vs_cerrada`) se hicieron con sus notebooks,
  que están en la raíz.
- La licencia MIT y `CITATION.cff` son una propuesta: falta que el equipo los
  confirme. El DOI de Zenodo también está pendiente.
