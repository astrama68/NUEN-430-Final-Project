"""
run_iteration_study.py
======================
Iterative solver verification and stopping-criterion study for the 2D Texas A&M
"Block T" neutron diffusion eigenvalue solver.

In power iteration, any initial flux guess expands into the reactor's spatial
eigenmodes, and each generation damps higher harmonics relative to the
fundamental mode by the dominance ratio $\rho = k_2 / k_1 < 1$. Asymptotically,
iteration error decays geometrically as $O(\rho^m)$, which causes single-step
changes ($|\Delta k^{(m)}|$ and $\|\Delta\phi^{(m)}\|_\infty$) to underestimate
the true error relative to the converged solution by the amplification factor
$\frac{1}{1 - \rho}$.

This script runs tight-tolerance power iterations across independently
rasterized mesh resolutions ($64\times 64$, $128\times 128$, $256\times 256$)
to verify:
1. Geometric convergence of absolute and relative eigenvalue steps vs. true error.
2. Mesh-independence of the asymptotic convergence rate and dominance ratio $\rho$.
3. Premature termination risks of $k$-only stopping criteria compared against a
   combined $(\text{tol}_k, \text{tol}_\phi)$ criterion.

Deliverables Generated
----------------------
- `output/figures/fig4_iteration_convergence.png` : 3-panel error & dominance ratio plot
- `output/results/stopping_criteria.csv`          : Quantitative stopping-criteria table

Usage
-----
    python run_iteration_study.py
    python run_iteration_study.py --resolutions 64 128 256 --reflector water
    python run_iteration_study.py --reflector graphite --show
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from config import DEFAULT_BC, FIGURES_DIR, LOGO_IMAGE_PATH
from geometry import (
    DEFAULT_LOGO_FILL_FRACTION,
    DEFAULT_REDNESS_THRESHOLD,
    generate_logo_material_map,
)
from solver import solve_from_material_ids

RESULTS_DIR = FIGURES_DIR.parent / "results"

# Default dyadic mesh sequence used to verify mesh-independence of dominance ratio rho
DEFAULT_ITER_RESOLUTIONS = [64, 128, 256]

# Reference domain side length [cm] yielding a supercritical core (k_eff ~ 1.31)
DEFAULT_SIDE_LENGTH = 60.0  # [cm]


def estimate_asymptotic_rho(history: dict) -> float:
    """
    Extract a clean asymptotic dominance ratio $\rho = k_2 / k_1$ from iteration history.

    During early iterations, fast-decaying higher harmonics ($k_3, k_4, \dots$)
    depress the apparent ratio $\|\Delta\phi^{(m)}\|_2 / \|\Delta\phi^{(m-1)}\|_2$.
    Near machine precision ($\|\Delta\phi\|_2 \lesssim 10^{-11}$), floating-point
    roundoff introduces noise. Filtering to $\|\Delta\phi\|_2 \in (10^{-10}, 10^{-2})$
    isolates the pure two-mode asymptotic regime and takes the median of the final
    five valid iterates.

    Args:
        history: Diagnostic dictionary returned by `solve_from_material_ids`
            containing per-iteration `rho` and `diff_phi_l2` arrays.

    Returns:
        float: Estimated asymptotic dominance ratio $\rho \in (0, 1)$, or `NaN`
            if no finite estimates were recorded.
    """
    rho = history["rho"]
    dphi = history["diff_phi_l2"]

    # Window into the asymptotic regime after initial transients and before roundoff
    mask = np.isfinite(rho) & (dphi > 1e-10) & (dphi < 1e-2)
    valid = rho[mask]
    if valid.size >= 5:
        return float(np.median(valid[-5:]))

    finite = rho[np.isfinite(rho)]
    return float(finite[-1]) if finite.size > 0 else float("nan")


def evaluate_stopping_criteria(
    history: dict, k_ref: float, rho_est: float
) -> list[dict]:
    """
    Benchmark candidate stopping criteria against a tightly converged reference solution.

    Evaluates $k$-only, $\phi$-only, and combined $(|\Delta k|, \|\Delta\phi\|_\infty)$
    thresholds on the same iteration trajectory. Because geometric error decay
    satisfies $\|\phi^{(m)} - \phi^*\|_\infty \approx \frac{\|\Delta\phi^{(m)}\|_\infty}{1 - \rho}$,
    when $\rho \approx 0.95$ the true flux error is ~20x larger than the single-step
    flux change, causing loose $k$-only criteria to stop while the spatial flux
    tilt between the "A", "T", and "M" islands is still unconverged.

    Args:
        history: Per-iteration convergence history from a tight-tolerance solve.
        k_ref: Tightly converged reference multiplication factor $k^*$.
        rho_est: Asymptotic dominance ratio $\rho$ used to compute error amplification.

    Returns:
        list[dict]: List of row dictionaries summarizing stop iteration, step residuals,
            true eigenvalue error $|k - k^*|$, and estimated true flux error for each criterion.
    """
    criteria = [
        ("k-only loose (|dk| < 1e-5)", 1e-5, np.inf),
        ("k-only medium (|dk| < 1e-7)", 1e-7, np.inf),
        ("k-only tight (|dk| < 1e-9)", 1e-9, np.inf),
        ("phi-only (||dphi||_inf < 1e-5)", np.inf, 1e-5),
        ("Combined default (|dk|<1e-8 & ||dphi||<1e-7)", 1e-8, 1e-7),
    ]

    dk = history["diff_k"]
    rdk = history["rel_diff_k"]
    dphi = history["diff_phi_inf"]
    k_arr = history["k"]

    # Asymptotic geometric series amplification factor 1 / (1 - rho)
    amp = (
        1.0 / (1.0 - rho_est)
        if (np.isfinite(rho_est) and rho_est < 1.0)
        else np.nan
    )
    rows = []

    for label, tk, tphi in criteria:
        # Find the first iteration step where both eigenvalue and flux tolerances hold
        hits = np.where((dk < tk) & (dphi < tphi))[0]
        if hits.size == 0:
            idx = len(k_arr) - 1
            met = False
        else:
            idx = int(hits[0])
            met = True

        rows.append({
            "criterion": label,
            "met": met,
            "stop_iter": idx + 1,
            "k_at_stop": float(k_arr[idx]),
            "abs_dk": float(dk[idx]),
            "rel_dk": float(rdk[idx]),
            "true_k_err": float(abs(k_arr[idx] - k_ref)),
            "dphi_inf": float(dphi[idx]),
            "est_true_phi_err": float(dphi[idx] * amp) if np.isfinite(amp) else np.nan,
        })
    return rows


def plot_iteration_diagnostics(
    runs: list[dict],
    side_length: float,
    reflector_type: str,
    save_path: Path,
    show: bool = False,
) -> None:
    """
    Generate the three-panel power iteration verification figure.

    Panels:
        (a) Absolute step $|\Delta k^{(m)}|$, relative step $|\Delta k^{(m)}|/k^{(m)}$,
            and true eigenvalue error $|k^{(m)} - k^*|$ on the finest mesh.
        (b) Infinity-norm flux change $\|\Delta\phi^{(m)}\|_\infty$ across all mesh
            resolutions alongside the amplified true-error estimate $\frac{\|\Delta\phi\|_\infty}{1-\rho}$.
        (c) Dominance ratio estimate $\rho^{(m)} = \|\Delta\phi^{(m)}\|_2 / \|\Delta\phi^{(m-1)}\|_2$
            versus iteration step across mesh resolutions.

    Args:
        runs: List of result dictionaries ordered from coarsest to finest mesh.
        side_length: Physical square domain side length $a$ [cm].
        reflector_type: Reflector material name (`"water"` or `"graphite"`).
        save_path: Output file path for saving the PNG figure.
        show: If True, open an interactive Matplotlib window.
    """
    colors = ["#500000", "#1f77b4", "#2ca02c", "#d62728"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), constrained_layout=True)

    # Panel (a): Absolute vs. relative k-step and true error relative to converged k*
    ax_k = axes[0]
    finest = runs[-1]
    h_fin = finest["history"]
    iters_fin = np.arange(1, len(h_fin["k"]) + 1)
    true_k_err_fin = np.abs(h_fin["k"] - finest["k_eff"])

    ax_k.semilogy(
        iters_fin,
        h_fin["diff_k"],
        "-",
        color="#500000",
        lw=1.8,
        label=r"Abs. step $|\Delta k^{(m)}|$",
    )
    ax_k.semilogy(
        iters_fin,
        h_fin["rel_diff_k"],
        "--",
        color="#e67e22",
        lw=1.6,
        label=r"Rel. step $|\Delta k^{(m)}|/k^{(m)}$",
    )
    mask_t = true_k_err_fin > 0
    ax_k.semilogy(
        iters_fin[mask_t],
        true_k_err_fin[mask_t],
        ":",
        color="black",
        lw=1.8,
        label=r"True error $|k^{(m)} - k^*|$",
    )
    ax_k.axhline(
        1e-8,
        color="gray",
        linestyle="-.",
        lw=1.0,
        alpha=0.7,
        label=r"Default $\mathrm{tol}_k = 10^{-8}$",
    )
    ax_k.set_title(f"(a) Eigenvalue Error ({finest['N']}x{finest['N']})")
    ax_k.set_xlabel("Power Iteration Step m")
    ax_k.set_ylabel("Error Magnitude")
    ax_k.grid(True, which="both", linestyle="--", alpha=0.45)
    ax_k.legend(fontsize=8.5)

    # Panel (b): Flux residual decay across mesh refinements + 1/(1 - rho) error bound
    ax_p = axes[1]
    for idx, run in enumerate(runs):
        hist = run["history"]
        m = np.arange(1, len(hist["diff_phi_inf"]) + 1)
        c = colors[idx % len(colors)]
        ax_p.semilogy(
            m,
            hist["diff_phi_inf"],
            color=c,
            lw=1.7,
            label=f"{run['N']}x{run['N']} $\\|\\Delta\\phi\\|_\\infty$",
        )

    rho_f = finest["rho_asymp"]
    if np.isfinite(rho_f) and rho_f < 1.0:
        ax_p.semilogy(
            iters_fin,
            h_fin["diff_phi_inf"] / (1.0 - rho_f),
            "--",
            color="black",
            lw=1.3,
            label=rf"Est. true flux err $\frac{{\|\Delta\phi\|_\infty}}{{1-\rho}}$",
        )
    ax_p.axhline(
        1e-7,
        color="gray",
        linestyle="-.",
        lw=1.0,
        alpha=0.7,
        label=r"Default $\mathrm{tol}_\phi = 10^{-7}$",
    )
    ax_p.set_title("(b) Flux Convergence Across Meshes")
    ax_p.set_xlabel("Power Iteration Step m")
    ax_p.set_ylabel("Flux Error Norm")
    ax_p.grid(True, which="both", linestyle="--", alpha=0.45)
    ax_p.legend(fontsize=8.5)

    # Panel (c): Dominance ratio plateau across resolutions (confirming physical invariance)
    ax_r = axes[2]
    for idx, run in enumerate(runs):
        hist = run["history"]
        m = np.arange(1, len(hist["rho"]) + 1)
        # Mask out sub-1e-11 iterates where floating-point roundoff distorts the ratio
        clean = np.isfinite(hist["rho"]) & (hist["diff_phi_l2"] > 1e-11)
        c = colors[idx % len(colors)]
        ax_r.plot(
            m[clean],
            hist["rho"][clean],
            color=c,
            lw=1.7,
            label=f"{run['N']}x{run['N']} ($\\rho \\approx {run['rho_asymp']:.4f}$)",
        )
    ax_r.set_title("(c) Dominance Ratio Estimate")
    ax_r.set_xlabel("Power Iteration Step m")
    ax_r.set_ylabel(
        r"Dominance Ratio $\rho^{(m)} = \|\Delta\phi^{(m)}\|_2 / \|\Delta\phi^{(m-1)}\|_2$"
    )
    ax_r.set_ylim(0.0, 1.05)
    ax_r.grid(True, linestyle="--", alpha=0.45)
    ax_r.legend(fontsize=8.5, loc="lower right")

    fig.suptitle(
        f"Power Iteration Verification: Error Decay & Dominance Ratio "
        f"(a = {side_length:.1f} cm, {reflector_type.title()} Reflector)",
        fontsize=12.5,
        fontweight="bold",
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    print(f"Saved iteration diagnostics plot to: {save_path}")

    if show:
        plt.show()
    plt.close(fig)


def save_stopping_table(rows: list[dict], csv_path: Path) -> None:
    """Write the stopping-criteria benchmark table to a CSV file for the report."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved stopping-criteria comparison table to: {csv_path}")


def main() -> None:
    """CLI entry point to run power iteration convergence and stopping-criteria diagnostics."""
    parser = argparse.ArgumentParser(
        description="Analyze power iteration behavior and dominance ratio."
    )
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=DEFAULT_ITER_RESOLUTIONS,
        help="Independent N x N resolutions to compare (default: 64 128 256).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=LOGO_IMAGE_PATH,
        help=f"Path to source logo image (default: {LOGO_IMAGE_PATH}).",
    )
    parser.add_argument(
        "--fill",
        type=float,
        default=DEFAULT_LOGO_FILL_FRACTION,
        help=f"Logo fill fraction inside square domain (default: {DEFAULT_LOGO_FILL_FRACTION}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_REDNESS_THRESHOLD,
        help=f"Maroon red-excess threshold (default: {DEFAULT_REDNESS_THRESHOLD}).",
    )
    parser.add_argument(
        "--side-length",
        type=float,
        default=DEFAULT_SIDE_LENGTH,
        help=f"Physical domain side length a [cm] (default: {DEFAULT_SIDE_LENGTH}).",
    )
    parser.add_argument(
        "--reflector",
        type=str,
        default="water",
        choices=["water", "graphite"],
        help="Reflector material (default: water).",
    )
    parser.add_argument(
        "--bc",
        type=str,
        default=DEFAULT_BC,
        choices=["dirichlet", "neumann"],
        help=f"Boundary condition (default: {DEFAULT_BC}).",
    )
    parser.add_argument(
        "--show", action="store_true", help="Display figures interactively."
    )
    args = parser.parse_args()

    runs = []
    print(
        f"Power Iteration Verification (a = {args.side_length:.1f} cm, "
        f"reflector = {args.reflector}, bc = {args.bc})"
    )
    print("-" * 74)
    print(
        f"{'Mesh':>9} | {'k_ref':>12} | {'Total Iters':>11} | {'rho_asymp':>10} | {'1/(1-rho)':>10}"
    )
    print("-" * 74)

    # Solve each resolution down to near machine precision (tol_k=1e-13, tol_phi=1e-12)
    # to establish a ground-truth trajectory for evaluating looser stopping tolerances
    for N in sorted(set(args.resolutions)):
        mat_map, _ = generate_logo_material_map(
            resolution=N,
            image_path=args.image,
            logo_fill_fraction=args.fill,
            redness_threshold=args.threshold,
            save_to_disk=True,
        )
        res = solve_from_material_ids(
            mat_map,
            side_length=args.side_length,
            reflector_type=args.reflector,
            bc=args.bc,
            tol_k=1e-13,
            tol_phi=1e-12,
            max_iter=20000,
        )
        rho_asymp = estimate_asymptotic_rho(res["history"])
        amp = 1.0 / (1.0 - rho_asymp) if rho_asymp < 1.0 else float("inf")
        runs.append({
            "N": N,
            "k_eff": res["k_eff"],
            "iterations": res["iterations"],
            "rho_asymp": rho_asymp,
            "history": res["history"],
        })
        print(
            f"{N:4d}x{N:<4d} | {res['k_eff']:12.8f} | {res['iterations']:11d} | "
            f"{rho_asymp:10.5f} | {amp:10.2f}"
        )

    print("-" * 74)

    # Benchmark stopping criteria on the finest mesh trajectory
    finest = runs[-1]
    stop_rows = evaluate_stopping_criteria(
        finest["history"], k_ref=finest["k_eff"], rho_est=finest["rho_asymp"]
    )
    print(
        f"\nStopping Criteria Comparison on {finest['N']}x{finest['N']} Mesh "
        f"(rho = {finest['rho_asymp']:.4f}):"
    )
    print("-" * 106)
    print(
        f"{'Criterion':<44} | {'Iter':>4} | {'|dk|':>9} | {'|k - k*|':>9} | "
        f"{'||dphi||_inf':>12} | {'Est. phi err':>12}"
    )
    print("-" * 106)
    for row in stop_rows:
        print(
            f"{row['criterion']:<44} | {row['stop_iter']:4d} | {row['abs_dk']:9.2e} | "
            f"{row['true_k_err']:9.2e} | {row['dphi_inf']:12.2e} | {row['est_true_phi_err']:12.2e}"
        )
    print("-" * 106 + "\n")

    save_stopping_table(stop_rows, RESULTS_DIR / "stopping_criteria.csv")
    plot_iteration_diagnostics(
        runs,
        side_length=args.side_length,
        reflector_type=args.reflector,
        save_path=FIGURES_DIR / "fig4_iteration_convergence.png",
        show=args.show,
    )


if __name__ == "__main__":
    main()