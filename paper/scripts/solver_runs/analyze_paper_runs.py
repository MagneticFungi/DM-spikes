"""Analyse self-consistent runs for the paper: J-factor table, convergence,
mass-ratio scan and comparison with MacMillan & Henriksen (2002).

Usage examples (from the repository root):
  python scripts/analyze_paper_runs.py jtable  NFW=results/NFW_selfconsistent_1200/nfw_380mpc.npz \
         HERNQUIST=results/Hernquist_test_1200/hernquist_380mpc_20261007_223006_final.npz
  python scripts/analyze_paper_runs.py converge A.npz B.npz [C.npz ...]
  python scripts/analyze_paper_runs.py scan  results/paper/scan/*/hernquist*.npz
  python scripts/analyze_paper_runs.py slope results/paper/mh/*/nfw*.npz

Units: pc, Msun, km/s. J in GeV^2 cm^-5.
"""
import json, math, sys
import numpy as np

G = 4.30091e-3            # pc (km/s)^2 / Msun
C = 299792.458            # km/s
MSUN_GEV = 1.115e57       # GeV
PC_CM = 3.0857e18         # cm
YR_S = 3.156e7            # s
ALPHA1 = 0.1219           # closed form, gamma = 1 (GS99 table: 0.122)
BENCH = {"B1": (100.0, 3e-26), "B2": (1000.0, 3e-26), "B3": (100.0, 3e-28)}
C73 = 0.492               # C(gamma_sp = 7/3)


def load(path):
    d = np.load(path, allow_pickle=False)
    cfg = json.loads(str(d["config_json"]))
    r, rho = np.asarray(d["radii"], float), np.asarray(d["rho_prime"], float)
    return r, rho, cfg


def cusp_norm(cfg):
    """rho0*r0 of the inner r^-1 cusp of the initial halo (Msun/pc^2)."""
    spec = cfg["density"]
    p, f = spec["parameters"], spec["factory"].split(":")[1]
    if f == "nfw":
        return p["rho_s"] * p["r_s"]
    if f == "hernquist":
        return p["total_mass"] / (2 * math.pi * p["scale_radius"] ** 2)
    if f == "power_law" and abs(p["gamma"] - 1) < 1e-12:
        return p["rho0"] * p["r0"]
    raise ValueError("cusp normalization defined only for gamma = 1 cusps")


def initial_density(cfg, r):
    spec = cfg["density"]
    p, f = spec["parameters"], spec["factory"].split(":")[1]
    if f == "nfw":
        x = r / p["r_s"]; return p["rho_s"] / (x * (1 + x) ** 2)
    if f == "hernquist":
        a = p["scale_radius"]; return p["total_mass"] / (2 * math.pi) * a / (r * (r + a) ** 3)
    if f == "power_law":
        return p["rho0"] * (r / p["r0"]) ** (-p["gamma"])
    raise ValueError(f)


def rho_sat(m, sv, t=1e10):
    return m / (sv * t * YR_S) / MSUN_GEV * PC_CM ** 3      # Msun/pc^3


def j_from_profile(r, rho, m, sv, D, r_max):
    rs = rho * rho_sat(m, sv) / (rho + rho_sat(m, sv))
    s = (rho > 0) & (r <= r_max)
    lr = np.log(r[s])
    jv = 4 * math.pi / D ** 2 * np.trapezoid(rs[s] ** 2 * r[s] ** 3, lr)
    return jv * MSUN_GEV ** 2 / PC_CM ** 5


def r_cut_from_profile(r, rho, m, sv):
    s = rho > 0
    lr, lrho = np.log(r[s]), np.log(rho[s])
    k = np.argmax(lrho)               # search outside the capture region
    target = math.log(rho_sat(m, sv))
    lr2, lrho2 = lr[k:], lrho[k:]
    if lrho2[0] < target:
        return float("nan")
    i = np.where(lrho2 < target)[0][0]
    return math.exp(np.interp(target, lrho2[i:i - 2:-1] if i > 1 else lrho2[[i, i - 1]], lr2[[i, i - 1]]))


def gs_formula(rho0r0, M, m, sv, D, alpha=ALPHA1):
    Rsp = alpha * math.sqrt(M / rho0r0); rhoR = rho0r0 / Rsp
    rcut = Rsp * (rhoR / rho_sat(m, sv)) ** (3 / 7)
    J = 4 * math.pi / D ** 2 * C73 * rho_sat(m, sv) ** 2 * rcut ** 3 * MSUN_GEV ** 2 / PC_CM ** 5
    return rcut, J, Rsp


def inner_amplitude(r, rho, M, r_lo_RS=1e3, r_hi=0.1):
    """A = rho' r^(7/3), median over 1e3 R_S < r < r_hi (pc), in the saturation-free
    adiabatic profile. For gamma = 1, R_sp follows from A = rho0r0 R_sp^(4/3)."""
    RS = 2 * G * M / C ** 2
    s = (r > r_lo_RS * RS) & (r < r_hi) & (rho > 0)
    return float(np.median(rho[s] * r[s] ** (7 / 3)))


def spike_radius(r, rho, cfg):
    """R_sp^num from the inner amplitude: A = (rho0 r0) R_sp^(4/3) (gamma = 1)."""
    return (inner_amplitude(r, rho, cfg["M_bh"]) / cusp_norm(cfg)) ** 0.75


def cmd_jtable(args, D=8500.0):
    print("profile  rho0r0  bench  r_cut[pc]  J[GeV2cm-5]  J/J_GS(same rho0r0)")
    for item in args:
        name, path = item.split("=", 1)
        r, rho, cfg = load(path)
        M, n = cfg["M_bh"], cusp_norm(cfg)
        for b, (m, sv) in BENCH.items():
            J = j_from_profile(r, rho, m, sv, D, r_max=10.0)
            rc = r_cut_from_profile(r, rho, m, sv)
            rc0, J0, _ = gs_formula(n, M, m, sv, D)
            print(f"{name:9s} {n:6.1f}  {b}  {rc:.4g}  {J:.4g}  {J / J0:.4f}")


def cmd_converge(paths):
    runs = [load(p) for p in paths]
    rb, pb, _ = runs[-1]
    print("reference:", paths[-1])
    bands = [(1e-6, 1e-4), (1e-4, 1.0), (1.0, 1e3), (1e3, 1e9)]
    for p, (r, rho, cfg) in zip(paths[:-1], runs[:-1]):
        s = rho > 0
        ref = np.exp(np.interp(np.log(r[s]), np.log(rb[pb > 0]), np.log(pb[pb > 0])))
        rel = np.abs(rho[s] / ref - 1)
        out = [f"[{lo:g},{hi:g}] pc: {rel[(r[s] > lo) & (r[s] < hi)].max():.2e}"
               for lo, hi in bands if ((r[s] > lo) & (r[s] < hi)).any()]
        Js = [j_from_profile(r, rho, *BENCH[b], 8500.0, 10.0) / j_from_profile(rb, pb, *BENCH[b], 8500.0, 10.0) - 1 for b in BENCH]
        print(p, "| max rel. density diff", "; ".join(out), "| dJ/J =", ", ".join(f"{x:+.1e}" for x in Js))


def cmd_scan(paths):
    print("M_bh  M_bh/M_halo  R_sp^num[pc] (from inner amplitude)  R_sp^GS[pc]  ratio  rho_SC/rho_GS at 0.1 R_sp^GS, 0.01 R_sp^GS")
    for p in paths:
        r, rho, cfg = load(p)
        M, n = cfg["M_bh"], cusp_norm(cfg)
        mh = cfg["density"]["parameters"].get("total_mass", float("nan"))
        _, _, Rgs = gs_formula(n, M, 100.0, 3e-26, 8500.0)
        A_gs = (n / Rgs) * Rgs ** (7 / 3)
        Rn = spike_radius(r, rho, cfg)
        vals = []
        for f in (0.1, 0.01):
            x = f * Rgs
            rs = math.exp(np.interp(math.log(x), np.log(r[rho > 0]), np.log(rho[rho > 0])))
            vals.append(rs / (A_gs * x ** (-7 / 3)))
        print(f"{M:.3g}  {M / mh:.1e}  {Rn:.4g}  {Rgs:.4g}  {Rn / Rgs:.3f}  {vals[0]:.3f}, {vals[1]:.3f}")


def cmd_slope(paths):
    for p in paths:
        r, rho, cfg = load(p)
        M = cfg["M_bh"]; RS = 2 * G * M / C ** 2
        Rn = spike_radius(r, rho, cfg)
        s = (r > 1e3 * RS) & (r < 0.01 * Rn) & (rho > 0)
        slope = np.polyfit(np.log(r[s]), np.log(rho[s]), 1)[0] if s.sum() > 3 else float("nan")
        print(f"{p}: M_bh={M:.3g}  R_sp^num={Rn:.4g} pc  inner slope (1e3 R_S - 0.01 R_sp) = {slope:.4f}  (GS/MH: -2.3333)")


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"jtable": cmd_jtable, "converge": cmd_converge, "scan": cmd_scan, "slope": cmd_slope}[cmd](rest)
