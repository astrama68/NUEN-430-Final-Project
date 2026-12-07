"""
run_verification.py
Known-answer verification test on a homogeneous square fuel core
plus a quick heterogeneous sanity check for both reflector options.

Usage:
    python run_verification.py
    python run_verification.py --show
"""

import argparse
import math
import time
import numpy as np
import matplotlib.pyplot as plt

from config import (
    FIGURES_DIR,
    FUEL_ID,
    FUEL_MATERIAL,
    VERIFY_MESH_SIZES,
    VERIFY_SIDE_LENGTH,
)
from solver import solve_eigenvalue, solve_from_material_ids


def run_homogeneous_verification(show_plot: bool = False) -> None:
    a = VERIFY_SIDE_LENGTH
    D = FUEL_MATERIAL["D"]
    Ea = FUEL_MATERIAL["Sigma_a"]
    Ef = FUEL_MATERIAL["nu_Sigma_f"]

    # Analytical fundamental-mode buckling and eigenvalue for an a x a square
    Bg2 = 2.0 * (math.pi ** 2) / (a ** 2)
    k_exact = Ef / (Ea + D * Bg2)

    N_array = np.array(VERIFY_MESH_SIZES, dtype=int)
    h_array = a / N_array
    k_errors = []
    phi_errors = []

    print(f"Homogeneous Square Verification (a = {a:.1f} cm, k_exact = {k_exact:.8f})")
    print("-" * 82)
    print(f"{'Mesh':>9} | {'k_num':>11} | {'|k - k_ex|':>11} | {'phi L2 err':>11} | {'Iters':>5} | {'rho':>7}")
    print("-" * 82)

    t0 = time.perf_counter()
    for N in N_array:
        D_map = np.full((N, N), D, dtype=float)
        Ea_map = np.full((N, N), Ea, dtype=float)
        Ef_map = np.full((N, N), Ef, dtype=float)

        # Tighten iteration tolerance well below O(h^2) discretization error at N=256
        res = solve_eigenvalue(
            D_map, Ea_map, Ef_map,
            side_length=a,
            bc="dirichlet",
            tol_k=1e-10,
            tol_phi=1e-9,
        )

        k_err = abs(res["k_eff"] - k_exact)
        k_errors.append(k_err)

        # Analytical cell-centered flux shape sin(pi*x/a) * sin(pi*y/a)
        Delta = a / N
        centers = (np.arange(N) + 0.5) * Delta
        X, Y = np.meshgrid(centers, centers)
        phi_exact = np.sin(math.pi * X / a) * np.sin(math.pi * Y / a)
        phi_exact /= np.max(phi_exact)
        phi_err = np.linalg.norm(res["phi"] - phi_exact) / np.linalg.norm(phi_exact)
        phi_errors.append(phi_err)

        rho_str = f"{res['dominance_ratio']:.4f}" if not np.isnan(res["dominance_ratio"]) else "    n/a"
        print(
            f"{N:4d}x{N:<4d} | {res['k_eff']:11.8f} | {k_err:11.4e} | "
            f"{phi_err:11.4e} | {res['iterations']:5d} | {rho_str:>7}"
        )

    elapsed = time.perf_counter() - t0
    print("-" * 82)

    # Compute observed order of convergence over asymptotic meshes (N >= 8)
    k_errors = np.array(k_errors)
    asymp_mask = N_array >= 8
    observed_order, _ = np.polyfit(
        np.log(h_array[asymp_mask]),
        np.log(k_errors[asymp_mask]),
        1,
    )
    print(f"Observed convergence order (N >= 8): p = {observed_order:.4f} (expected: 2.0000)")
    print(f"Total runtime (N=1..256): {elapsed:.2f} s\n")

    # Generate and save verification figure
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "fig1_verification.png"

    fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=200)
    ax.loglog(h_array, k_errors, marker="o", linewidth=1.8, label=f"Observed Error (p = {observed_order:.2f})")

    # O(h^2) reference slope anchored at the finest mesh
    ref_line = k_errors[-1] * (h_array / h_array[-1]) ** 2
    ax.loglog(h_array, ref_line, linestyle="--", color="gray", label=r"$O(h^2)$ Reference")

    ax.set_xlabel("Grid Spacing h = a / N [cm]")
    ax.set_ylabel(r"Absolute Eigenvalue Error $|k_{\mathrm{num}} - k_{\mathrm{exact}}|$")
    ax.set_title("Homogeneous Square Verification: 2D Cell-Centered FV")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Saved verification plot to: {out_path}")

    if show_plot:
        plt.show()
    plt.close(fig)


def run_reflector_sanity_check() -> None:
    """
    Verify heterogeneous interface handling for both 'water' and 'graphite'
    reflectors on a simple centered 50% fuel / 50% reflector square (64x64).
    """
    N = 64
    a = 30.0
    mat_ids = np.zeros((N, N), dtype=int)
    mat_ids[N // 4 : 3 * N // 4, N // 4 : 3 * N // 4] = FUEL_ID

    print("\nHeterogeneous Reflector Sanity Check (64x64 centered fuel, a = 30.0 cm)")
    print("-" * 68)
    for refl in ("water", "graphite"):
        res = solve_from_material_ids(mat_ids, side_length=a, reflector_type=refl)
        print(
            f"Reflector: {refl:8s} | k_eff = {res['k_eff']:.6f} | "
            f"iters = {res['iterations']:3d} | rho = {res['dominance_ratio']:.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 2D diffusion solver verification.")
    parser.add_argument("--show", action="store_true", help="Display plots interactively.")
    args = parser.parse_args()

    run_homogeneous_verification(show_plot=args.show)
    run_reflector_sanity_check()