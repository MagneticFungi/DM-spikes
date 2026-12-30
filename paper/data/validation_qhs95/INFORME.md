# Validación de dm_spikes contra Quinlan, Hernquist & Sigurdsson (1995)

Fecha: 28 dic 2026. Código: DM-spikes, commit cec1321 (sin cambios).

## Referencia
- QHS95 = Quinlan, Hernquist & Sigurdsson 1995, ApJ 440, 554 (arXiv:astro-ph/9407005). Mismo método que Young (1980): iteración autoconsistente de Poisson con conservación de acciones, DF isótropa, sin captura.
- Datos de referencia: Σ(R) de la Fig. 4a (Hernquist, γ=1) y Fig. 2a (isócrona, núcleo analítico como el de Young). Las curvas se **extrajeron como vectores del PDF de arXiv** (no digitalizadas a mano). Calibración de ejes comprobada con las marcas de década (error < 2e-4 dex).
- Unidades de Heggie & Mathieu: G = M = 1, E = −1/4 ⇒ Hernquist a = 1/3, isócrona b = (3π−8)/6 (ambos verificados numéricamente). M•/M = 0.001, 0.003, 0.01, 0.03, 0.1.
- Control: la Σ del Hernquist inicial analítico coincide con la curva punteada de QHS95 a 1e-4 dex.

## Configuración
`profile_jobs.run_profile`, 40 radios log 1e-5–1e2, rtol 1e-4, epsrel 1e-5, finite_escape, captura desactivada (clight = 1e12). Isócrona: densidad y potencial analíticos propios (scripts/qmodels.py). Proyección: Σ(R) = 2∫ρ r dr/√(r²−R²).

## Resultados (Δ = log Σ_nuestro − log Σ_QHS, 10⁻⁴ ≤ R ≤ 3)
| Modelo | M•/M | iteraciones | máx |Δ| convergido | máx |Δ| iteración 1 (sin retroacción) |
|---|---|---|---|---|
| Hernquist | 0.001–0.1 (5) | 9–11 | ≤ 0.0010 dex (0.24 %) | hasta 0.10 dex (26 %) |
| Isócrona | 0.01, 0.03, 0.1 | 10–12 | ≤ 0.0068 dex (1.6 %) | hasta 0.13 dex (35 %) |

- En la isócrona, la **Σ inicial analítica ya está 0.006 dex por encima** de la curva inicial de QHS95; el residuo convergido es casi todo ese desfase heredado (pequeña diferencia de normalización o de trazado en su figura), no del solver.
- Malla: Hernquist M•=0.01 con 80 radios (1e-6–1e3) cambia ρ ≤ 0.11 % y Σ ≤ 0.0004 dex.
- La prueba discrimina: sin retroacción del halo (iteración 1) la diferencia es 25–100 veces mayor que el residuo final.

## Conclusión
El solver autoconsistente reproduce a QHS95 (y por ende el esquema de Young 1980) al nivel de ~0.2 % en un sistema con cúspide y ~1 % en uno con núcleo. **El factor ~1.5 frente a la Fig. 4 de MacMillan & Henriksen (2002) no se explica por el algoritmo de iteración del solver.** Quedan como causas posibles el lado de MH02 (normalización o unidades de su figura, o su DF inicial si no es isótropa) o nuestra lectura de esa figura; no se verificó cuál.

Límites: sin captura y sin aniquilación (QHS95 no las tiene); halos de masa finita (no NFW); Young (1980) no se comparó directamente (su esfera isoterma no está en el código y sus figuras son escaneos), sino a través de QHS95, que lo reprodujo.

## Archivos
scripts/ (run_qhs2.py, sigma.py, qmodels.py, compare.py, fig.py, extract.py), fig*.json (curvas extraídas), corridas/ (npz por iteración y logs), validacion_qhs95.png.
