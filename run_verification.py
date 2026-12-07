r"""
run_verification.py
===================
Spatial discretization verification and heterogeneous interface sanity check
for the 2D one-group neutron diffusion eigenvalue solver.

Verification Strategy
---------------------
1. **Homogeneous Square Known-Answer Benchmark (`run_homogeneous_verification`):**
   Solves the one-group diffusion equation on a uniform square fuel domain
   $[0, a] \times [0, a]$ with zero-flux Dirichlet boundaries across a dyadic
   sequence of grid resolutions $N \in \{1, 2, 4, 8, 16, 32, 64, 128, 256\}$.
   Compares the numerical eigenvalue $k_{\text{num}}(h)$ and cell-centered flux
   $\phi_{\text{num}}$ against the analytical fundamental-mode solution:
       $$B_g^2 = \frac{2\pi^2}{a^2}, \qquad
         k_{\text{exact}} = \frac{\nu\Sigma_f}{\Sigma_a + D B_g^2}, \qquad
         \varphi_{\text{exact}}(x, y) = \sin\!\left(\frac{\pi x}{a}\right)\sin\!\left(\frac{\pi y}{a}\right)$$
   Fitting the asymptotic log-log slope over $N \ge 8$ verifies that the
   cell-centered finite-volume scheme achieves second-order spatial accuracy
   $O(h^2)$ ($p \approx 2.00$).

2. **Heterogeneous Reflector Sanity Check (`run_reflector_sanity_check`):**
   Tests `solve_from_material_ids` on a $64 \times 64$ two-region square core
   containing a centered $(N/2) \times (N/2)$ fuel block surrounded by either
   light water or graphite, confirming smooth execution of harmonic-mean face
   diffusion coefficients across step material discontinuities.

Deliverables Generated
----------------------
- `output/figures/fig1_verification.png` : Log-log eigenvalue error $|k_{\text{num}} - k_{\text{exact}}|$ vs. $h$

Usage
-----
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
    r"""
    Benchmark the 2D finite-volume solver against the exact homogeneous square solution.

    Sweeps grid sizes `VERIFY_MESH_SIZES` on a uniform fuel square of side length
    `VERIFY_SIDE_LENGTH` with zero-flux Dirichlet boundaries, computes both
    eigenvalue error $|k_{\text{num}} - k_{\text{exact}}|$ and relative $L_2$
    scalar flux error, fits the asymptotic order of convergence $p$ for $N \ge 8$,
    and saves `fig1_verification.png`.

    Args:
        show_plot: If True, display the verification plot interactively after saving.
    """
    a = VERIFY_SIDE_LENGTH
    D = FUEL_MATERIAL["D"]
    Ea = FUEL_MATERIAL["Sigma_a"]
    Ef = FUEL_MATERIAL["nu_Sigma_f"]

    # Analytical fundamental-mode geometric buckling B_g^2 = (pi/a)^2 + (pi/a)^2
    # and exact effective multiplication factor k_exact = nu*Sigma_f / (Sigma_a + D*B_g^2)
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
        # Populate uniform cross-section maps across the N x N finite-volume grid
        D_map = np.full((N, N), D, dtype=float)
        Ea_map = np.full((N, N), Ea, dtype=float)
        Ef_map = np.full((N, N), Ef, dtype=float)

        # Tighten iterative tolerances well below the O(h^2) truncation error at N = 256
        # so algebraic iteration error does not contaminate the spatial convergence slope
        res = solve_eigenvalue(
            D_map, Ea_map, Ef_map,
            side_length=a,
            bc="dirichlet",
            tol_k=1e-10,
            tol_phi=1e-9,
        )

        k_err = abs(res["k_eff"] - k_exact)
        k_errors.append(k_err)

        # Evaluate exact fundamental eigenfunction sin(pi*x/a) * sin(pi*y/a) at cell centers
        Delta = a / N
        centers = (np.arange(N) + 0.5) * Delta
        X, Y = np.meshgrid(centers, centers)
        phi_exact = np.sin(math.pi * X / a) * np.sin(math.pi * Y / a)
        phi_exact /= np.max(phi_exact)

        # Compute relative L2 norm error between peak-normalized numerical and exact fluxes
        phi_err = np.linalg.norm(res["phi"] - phi_exact) / np.linalg.norm(phi_exact)
        phi_errors.append(phi_err)

        # Note: N = 1 has only a single degree of freedom, so dominance ratio rho is NaN
        rho_str = f"{res['dominance_ratio']:.4f}" if not np.isnan(res["dominance_ratio"]) else "    n/a"
        print(
            f"{N:4d}x{N:<4d} | {res['k_eff']:11.8f} | {k_err:11.4e} | "
            f"{phi_err:11.4e} | {res['iterations']:5d} | {rho_str:>7}"
        )

    elapsed = time.perf_counter() - t0
    print("-" * 82)

    # Fit log(|k_num - k_exact|) = p * log(h) + C over asymptotic meshes (N >= 8)
    k_errors = np.array(k_errors)
    asymp_mask = N_array >= 8
    observed_order, _ = np.polyfit(
        np.log(h_array[asymp_mask]),
        np.log(k_errors[asymp_mask]),
        1,
    )
    print(f"Observed convergence order (N >= 8): p = {observed_order:.4f} (expected: 2.0000)")
    print(f"Total runtime (N=1..256): {elapsed:.2f} s\n")

    # Generate and save log-log spatial convergence figure
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "fig1_verification.png"

    fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=200)
    ax.loglog(h_array, k_errors, marker="o", linewidth=1.8, label=f"Observed Error (p = {observed_order:.2f})")

    # Overlay ideal O(h^2) slope anchored at the finest grid spacing h_min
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
    Verify two-region interface handling for both 'water' and 'graphite' reflectors.

    Constructs a 64 x 64 domain (a = 30.0 cm) with a centered 32 x 32 fuel block
    (spanning half the domain width in each direction, 25% of total area) surrounded
    by reflector, confirming that `solve_from_material_ids` and harmonic-mean face
    diffusion coefficients converge cleanly for both reflector materials.
    """
    N = 64
    a = 30.0
    mat_ids = np.zeros((N, N), dtype=int)
    # Assign central quarter-area square [N/4 : 3N/4, N/4 : 3N/4] as fuel (ID = 1)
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