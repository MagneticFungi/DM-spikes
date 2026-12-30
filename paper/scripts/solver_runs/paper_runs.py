"""Run the self-consistent calculations still needed for the paper.

Run from the repository root, on a machine with many cores, e.g.
  python scripts/paper_runs.py scan        --workers 32
  python scripts/paper_runs.py tolerance   --workers 32
  python scripts/paper_runs.py resolution  --workers 32
  python scripts/paper_runs.py mh          --workers 32
  python scripts/paper_runs.py jtable      --workers 32   # NFW + Hernquist, final solver
Each run reuses NFW_380Mpc_1200.py / HRNQ_380Mpc_1200.py and writes to
results/paper/<set>/<name>/. Then analyse with scripts/analyze_paper_runs.py.

Reference cost: NFW with 1200 radii took ~0.5 h (8 iterations) on the
machine used for the October runs; with 4 cores, 60 radii and 2 iterations
take ~5 min.
"""
import argparse, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import NFW_380Mpc_1200 as nfw_run      # noqa: E402
import HRNQ_380Mpc_1200 as hern_run    # noqa: E402

OUT = Path("results") / "paper"


def run(module, name, overrides, radii, rtol, workers, subdir):
    for key, value in overrides.items():
        setattr(module, key, value)
    dest = OUT / subdir / name
    if (dest / "done").exists():
        print("skip", dest); return
    if dest.exists():
        raise SystemExit(f"{dest} exists without a 'done' marker: inspect or delete it")
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = ["--radii-count", str(radii), "--rtol", repr(rtol), "--output-dir", str(dest)]
    if workers:
        args += ["--workers", str(workers)]
    module.main(args)
    (dest / "done").touch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["scan", "tolerance", "resolution", "mh", "jtable"])
    ap.add_argument("--workers", type=int)
    ap.add_argument("--radii", type=int, default=1200)
    ap.add_argument("--norm", choices=["cusp", "local"], default="cusp",
                    help="jtable only: cusp = same rho0*r0 (recommended); local = same density at D")
    a = ap.parse_args()
    W = a.workers
    if a.set == "scan":
        # Hernquist halo of the paper (M_halo = 6.06e11 Msun, a = 40 kpc);
        # M_bh / M_halo = 1e-5 ... 1e-2 (compare Kamermans & Wierda 2024).
        for ratio in (1e-5, 1e-4, 1e-3, 1e-2):
            M = ratio * hern_run.M_HALO
            run(hern_run, f"ratio_{ratio:.0e}", {"M_BH": M}, a.radii, 1e-4, W, "scan")
    elif a.set == "tolerance":
        for rtol in (1e-3, 1e-5):
            run(nfw_run, f"rtol_{rtol:.0e}", {}, a.radii, rtol, W, "tolerance")
    elif a.set == "resolution":
        for n in (600, 1200, 2400):
            run(nfw_run, f"radii_{n}", {}, n, 1e-4, W, "resolution")
    elif a.set == "mh":
        # MacMillan & Henriksen (2002), sec. 3.2: NFW with rho0 = 30 Msun/pc^3,
        # r0 = 500 pc, m_bh = M / (4 pi rho0 r0^3) = 0.001, 0.01, 0.1.
        rho0, r0 = 30.0, 500.0
        for m in (1e-3, 1e-2, 1e-1):
            M = m * 4 * math.pi * rho0 * r0 ** 3
            run(nfw_run, f"mbh_{m:.0e}", {"M_BH": M, "NFW_RHO_S": rho0, "NFW_R_S": r0},
                a.radii, 1e-4, W, "mh")
    elif a.set == "jtable":
        D, rho_D = 8500.0, 0.0062 * (1 - 1 / 3)
        K = rho_D * D            # cusp normalization of the GS power law, 35.13 Msun/pc^2
        if a.norm == "cusp":
            # Option A (recommended): same inner cusp, rho0 r0 = rho_s r_s = M/(2 pi a^2) = K.
            nfw = {"NFW_R_S": D, "NFW_RHO_S": K / D}                       # rho_s = rho_D
            hern = {"SCALE_RADIUS": D, "M_HALO": 2 * math.pi * D ** 2 * K}  # 1.595e10 Msun
        else:
            # Option B (agreed 2026-12-26): same density at D. Cusps differ (x4 NFW, x8 Hernquist).
            nfw = {"NFW_R_S": D, "NFW_RHO_S": 4 * rho_D}
            hern = {"SCALE_RADIUS": D, "M_HALO": 16 * math.pi * D ** 3 * rho_D}
        run(nfw_run, f"nfw_{a.norm}", nfw, a.radii, 1e-4, W, "jtable")
        run(hern_run, f"hernquist_{a.norm}", hern, a.radii, 1e-4, W, "jtable")

if __name__ == "__main__":
    main()
