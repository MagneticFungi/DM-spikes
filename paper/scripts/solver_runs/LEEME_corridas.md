# Corridas pendientes del paper: qué correr y cómo

Copiar `scripts/paper_runs.py` y `scripts/analyze_paper_runs.py` a la carpeta `scripts/` del repositorio y correr desde la raíz, en el servidor:

| # | Qué | Comando | Corridas | Para qué sección |
| --- | --- | --- | --- | --- |
| 1 | Cuadro J con el solver corregido | `python scripts/paper_runs.py jtable --workers N` | 2 (NFW, Hernquist) | Sec. 7, cuadro 2 |
| 2 | Convergencia en malla | `python scripts/paper_runs.py resolution --workers N` | 3 (600, 1200, 2400 radios) | Sec. 5, "Numerical accuracy" |
| 3 | Convergencia en tolerancia | `python scripts/paper_runs.py tolerance --workers N` | 2 (rtol 1e-3, 1e-5) | Sec. 5 |
| 4 | Barrido M•/M_halo | `python scripts/paper_runs.py scan --workers N` | 4 (1e-5 … 1e-2, Hernquist) | Sec. 5, "Dependence on the mass ratio" |
| 5 | MacMillan y Henriksen | `python scripts/paper_runs.py mh --workers N` | 3 (m_bh = 0.001, 0.01, 0.1) | Sec. 5, "Validation" |

Luego:
```
python scripts/analyze_paper_runs.py jtable NFW=results/paper/jtable/nfw/nfw_380mpc.npz HERNQUIST=results/paper/jtable/hernquist/<archivo final>.npz
python scripts/analyze_paper_runs.py converge results/paper/resolution/radii_600/nfw_380mpc.npz results/paper/resolution/radii_1200/nfw_380mpc.npz results/paper/resolution/radii_2400/nfw_380mpc.npz
python scripts/analyze_paper_runs.py converge results/paper/tolerance/rtol_1e-03/nfw_380mpc.npz results/paper/tolerance/rtol_1e-05/nfw_380mpc.npz
python scripts/analyze_paper_runs.py scan results/paper/scan/*/<archivo final>.npz
python scripts/analyze_paper_runs.py slope results/paper/mh/*/nfw_380mpc.npz
```
Pegar la salida en el hilo y lleno el preprint con esos números.

Notas:
- El análisis ya se probó con las corridas de octubre del repositorio y reproduce el cuadro J actual exactamente (NFW 2,238e25; Hernquist 2,081e25 para B1), la pendiente interior de NFW (−2,331 frente a −7/3) y la convergencia 600/1200.
- Para MacMillan y Henriksen el script da la pendiente interior y R_sp; para comparar perfiles hay que digitalizar su Fig. 4 (por ejemplo con WebPlotDigitizer) y superponerla.
- El script mantiene la captura de GS (L_c = 2cR_S); MacMillan y Henriksen no la tienen, así que la comparación vale para r ≫ 4R_S.
- Las corridas del barrido con M•/M_halo = 1e-2 tienen R_sp comparable a a = 40 kpc: es justo el régimen donde se espera el efecto de la retroacción.
- rtol 1e-5 en NFW: bajar también la tolerancia de la cuadratura de densidad ("epsrel" en "solver", como hace el script de Hernquist con 1e-5) a 1e-6; si no, la iteración puede no bajar de 1e-5 por ruido de cuadratura.
