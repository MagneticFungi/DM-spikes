"""J_sp de las corridas Sgr A* con y sin estrellas (solo numpy).

uso: python3 j_sgra.py DIR [DIR ...]   (cada DIR con *_final.npz o *_iter_NNN.npz)
Usa ec. sat de la v19: rho_sp = rho' rho_sat/(rho'+rho_sat), t = 1e10 yr,
J = 4 pi / D^2 int_{r_in}^{r_max} rho_sp^2 r^2 dr con D = 8.28 kpc (GRAVITY).
Reporta r_max = 2 pc y 20 pc (J está dominado por r ~ r_cut ~ 1e-3--1e-2 pc).
"""
import glob
import json
import sys

import numpy as np

GEV_PER_MSUN = 1.11543e57
CM_PER_PC = 3.08568e18
RHO_UNIT = GEV_PER_MSUN / CM_PER_PC**3          # (Msun/pc^3) -> GeV/cm^3
YEAR = 3.15576e7
T_BH = 1e10 * YEAR
D_PC = 8280.0
BENCH = {"B1": (100.0, 3e-26), "B2": (1000.0, 3e-26), "B3": (100.0, 3e-28)}


def load(directory):
    finals = sorted(glob.glob(f"{directory}/*_final.npz"))
    files = finals or sorted(glob.glob(f"{directory}/*_iter_*.npz"))
    if not files:
        return None
    data = np.load(files[-1])
    tag = "final" if finals else files[-1].rsplit("_", 1)[-1].replace(".npz", "")
    conv = bool(data["converged"]) if "converged" in data.files else None
    hist = json.loads(str(data["history_json"])) if "history_json" in data.files else []
    change = hist[-1]["max_relative_density_change"] if hist else float("nan")
    return np.asarray(data["radii"], float), np.asarray(data["rho_prime"], float), tag, conv, change, len(hist)


def jfactor(r, rho, m, sv, rmax, d_pc=D_PC):
    rho_sat = m / (sv * T_BH) / RHO_UNIT        # Msun/pc^3
    keep = rho > 0
    lr, lrho = np.log(r[keep]), np.log(rho[keep])
    x = np.linspace(lr[0], np.log(rmax), 200001)
    rp = np.exp(np.interp(x, lr, lrho))
    rs = rp * rho_sat / (rp + rho_sat)
    integrand = rs**2 * np.exp(3 * x)              # rho^2 r^3 d ln r  (pc units)
    val = np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(x))
    j = 4 * np.pi / (d_pc * CM_PER_PC)**2 * val * RHO_UNIT**2 * CM_PER_PC**3
    above = np.nonzero(np.exp(lrho) >= rho_sat)[0]
    rcut = float("nan")
    if above.size and above[-1] + 1 < lrho.size:
        i = above[-1]
        t = (np.log(rho_sat) - lrho[i]) / (lrho[i + 1] - lrho[i])
        rcut = float(np.exp(lr[i] + t * (lr[i + 1] - lr[i])))
    return j, rcut


def main(dirs):
    for d in dirs:
        loaded = load(d)
        if loaded is None:
            print(f"{d}: sin archivos"); continue
        r, rho, tag, conv, change, nit = loaded
        print(f"\n{d}  [{tag}; iteraciones={nit}; convergió={conv}; último cambio={change:.3g}]")
        for name, (m, sv) in BENCH.items():
            parts = []
            for rmax in (2.0, 20.0):
                j, rcut = jfactor(r, rho, m, sv, rmax)
                parts.append(f"J(<{rmax:g}pc)={j:.4e}")
            print(f"  {name}: r_cut={rcut:.4e} pc  " + "  ".join(parts))
        for rr in (1e-3, 1e-2, 0.1, 1.0, 10.0):
            print(f"  rho'({rr:g} pc) = {np.exp(np.interp(np.log(rr), np.log(r), np.log(rho))):.4e} Msun/pc^3")


if __name__ == "__main__":
    main(sys.argv[1:])
