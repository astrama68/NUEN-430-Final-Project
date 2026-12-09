"""
run_logo_study.py
=================
Mesh refinement and spatial convergence study for the 2D Texas A&M "Block T"
neutron diffusion reactor model.

For each grid resolution $N \in \{64, 128, 256, 512\}$, this script generates an
*independent* $(N \times N)$ material map directly from `TAMU_LOGO.png` via
area-averaged downsampling, solves the steady-state one-group diffusion eigenvalue
problem using cell-centered finite volumes and sparse-LU power iteration, and
tracks $k_{\text{eff}}(N)$, discretized fuel area fraction, dominance ratio $\rho$,
and wall-clock runtime.

Because re-rasterizing a bitmap onto finer Cartesian grids causes boundary pixels
to cross the 50% fuel-area threshold, each resolution solves a slightly
perturbed physical core. Plotting discretized Fuel Area % alongside $k_{\text{eff}}(N)$
separates true spatial discretization error from fuel-mass quantization shifts.

Deliverables Generated
----------------------
- `output/figures/fig2_flux_heatmaps.png` : Geometry & normalized flux maps per resolution
- `output/figures/fig3_k_convergence.png` : $k_{\text{eff}}$ & Fuel Area % vs. $N$, and $|\Delta k|$ vs. $h$
- `output/results/logo_refinement.csv`    : Summary table for the report

Usage
-----
    python run_logo_study.py
    python run_logo_study.py --reflector graphite --side-length 60.0 --resolutions 64 128 256 512
    python run_logo_study.py --bc neumann --show
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from config import DEFAULT_BC, FIGURES_DIR, LOGO_IMAGE_PATH
from geometry import (
    DEFAULT_LOGO_FILL_FRACTION,
    DEFAULT_REDNESS_THRESHOLD,
    generate_logo_material_map,
)
from solver import solve_from_material_ids

RESULTS_DIR = FIGURES_DIR.parent / "results"

# Default dyadic refinement sequence (powers of 2 avoid grid-phase offsets)
DEFAULT_RESOLUTIONS = [16, 64, 128, 256, 512]

# Reference square domain side length [cm] yielding a supercritical core (k_eff ~ 1.31)
DEFAULT_STUDY_SIDE_LENGTH = 25.0  # [cm]


def estimate_richardson(resolutions: list[int], k_vals: list[float]) -> dict:
    """
    Attempt Richardson extrapolation on the finest dyadic triplet $(N, 2N, 4N)$.

    For a smooth asymptotic expansion $k(h) = k^* + C h^p + O(h^{p+1})$ on a
    fixed physical geometry, three grids with spacing ratio 2 yield observed order
        $p_{\text{obs}} = \log_2\left(\frac{k(2N) - k(N)}{k(4N) - k(2N)}\right)$
    and extrapolated limit
        $k_{\text{Rich}} = k(4N) + \frac{k(4N) - k(2N)}{2^{p_{\text{obs}}} - 1}$.

    When independent image re-rasterization causes small non-monotonic fluctuations
    in fuel area across grids, `signed_ratio <= 1.0` triggers and the function
    gracefully returns `{"available": False}` so downstream plots fall back to
    comparing against the finest mesh $k_{N_{\max}}$.

    Args:
        resolutions: Sorted list of integer grid dimensions $N$.
        k_vals: Corresponding converged multiplication factors $k_{\text{eff}}(N)$.

    Returns:
        dict: Contains `"available": True`, `"triplet"`, `"p_obs"`, and `"k_rich"`
            when monotonic asymptotic convergence holds; otherwise `{"available": False}`.
    """
    k_by_n = dict(zip(resolutions, k_vals))
    triplets = []
    for n in sorted(resolutions):
        if (2 * n) in k_by_n and (4 * n) in k_by_n:
            triplets.append((n, 2 * n, 4 * n))

    if not triplets:
        return {"available": False}

    # Select the finest available dyadic triplet (N, 2N, 4N)
    n1, n2, n4 = triplets[-1]
    k1, k2, k4 = k_by_n[n1], k_by_n[n2], k_by_n[n4]
    diff12 = k2 - k1
    diff24 = k4 - k2

    if diff12 == 0.0 or diff24 == 0.0:
        return {"available": False}

    # Require monotonic approach (signed_ratio > 1) for a valid positive convergence order
    signed_ratio = diff12 / diff24
    if signed_ratio <= 1.0:
        return {"available": False}

    p_obs = math.log(signed_ratio) / math.log(2.0)
    if p_obs < 0.25:
        return {"available": False}

    k_rich = k4 + (k4 - k2) / (2.0**p_obs - 1.0)
    return {
        "available": True,
        "triplet": (n1, n2, n4),
        "p_obs": p_obs,
        "k_rich": k_rich,
    }


def plot_flux_heatmaps(
    records: list[dict],
    side_length: float,
    reflector_type: str,
    bc: str,
    save_path: Path,
    show: bool = False,
) -> None:
    """
    Plot discretized core geometry (top row) and normalized scalar flux (bottom row).

    Overlays the 50% fuel-interface contour in white onto each $\phi/\phi_{\max}$
    heatmap to verify that peak flux concentrates in the wide central stem of
    the "T" while thinner strokes in the "A" and "M" experience higher transverse
    leakage, and that the global flux profile is visually invariant across meshes.

    Args:
        records: List of per-resolution result dictionaries from `main()`.
        side_length: Physical square domain side length $a$ [cm].
        reflector_type: Reflector material key (`"water"` or `"graphite"`).
        bc: Outer domain boundary condition (`"dirichlet"` or `"neumann"`).
        save_path: Destination path for the output PNG figure.
        show: If True, open an interactive Matplotlib window.
    """
    n_cols = len(records)
    geom_cmap = ListedColormap(["#DCE6F2", "#500000"])

    fig, axes = plt.subplots(
        2, n_cols, figsize=(3.9 * n_cols, 7.6), constrained_layout=True
    )
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    last_im = None
    for col, rec in enumerate(records):
        N = rec["N"]
        mat_map = rec["mat_map"]
        phi = rec["phi"]
        k_eff = rec["k_eff"]
        fuel_pct = rec["fuel_fraction"] * 100.0
        h = side_length / N

        # Cell-center coordinates aligned with origin="upper" (row 0 at y = side_length)
        x_centers = (np.arange(N) + 0.5) * h
        y_centers = side_length - (np.arange(N) + 0.5) * h

        # Row 0: Discrete material ID map (0 = reflector, 1 = TAMU maroon fuel)
        ax_g = axes[0, col]
        ax_g.imshow(
            mat_map,
            cmap=geom_cmap,
            vmin=0,
            vmax=1,
            interpolation="nearest",
            extent=[0.0, side_length, 0.0, side_length],
            origin="upper",
        )
        ax_g.set_title(
            f"Geometry: {N}x{N}\n(h = {h:.3f} cm, Fuel = {fuel_pct:.2f}%)",
            fontsize=10.0,
        )
        ax_g.set_xlabel("x [cm]")
        if col == 0:
            ax_g.set_ylabel("y [cm]")

        # Row 1: Peak-normalized scalar flux heatmap with fuel-boundary contour
        ax_f = axes[1, col]
        last_im = ax_f.imshow(
            phi,
            cmap="inferno",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            extent=[0.0, side_length, 0.0, side_length],
            origin="upper",
        )
        ax_f.contour(
            x_centers,
            y_centers,
            mat_map,
            levels=[0.5],
            colors="white",
            linewidths=0.7,
            alpha=0.85,
        )
        ax_f.set_title(
            f"Normalized Flux ({N}x{N})\n"
            f"$k_{{\\mathrm{{eff}}}}$ = {k_eff:.6f}",
            fontsize=10.5,
        )
        ax_f.set_xlabel("x [cm]")
        if col == 0:
            ax_f.set_ylabel("y [cm]")

    cbar = fig.colorbar(
        last_im,
        ax=axes[1, :],
        shrink=0.92,
        pad=0.02,
        label=r"Normalized Scalar Flux $\phi / \phi_{\max}$",
    )
    cbar.ax.tick_params(labelsize=9)

    fig.suptitle(
        f"Texas A&M Logo Reactor: Geometry & Fundamental Flux "
        f"(a = {side_length:.1f} cm, {reflector_type.title()} Reflector, {bc.title()} BC)",
        fontsize=12.5,
        fontweight="bold",
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    print(f"Saved flux heat maps to: {save_path}")

    if show:
        plt.show()
    plt.close(fig)


def plot_k_convergence(
    records: list[dict],
    rich: dict,
    side_length: float,
    reflector_type: str,
    save_path: Path,
    show: bool = False,
) -> None:
    """
    Generate the two-panel eigenvalue convergence diagnostic figure.

    Panels:
        Left  : Dual-axis plot of $k_{\text{eff}}(N)$ (left y-axis) and discretized
                Fuel Area % (right y-axis) versus grid resolution $N$, demonstrating
                that small eigenvalue fluctuations correlate with boundary pixel
                quantization rather than numerical instability.
        Right : Log-log plot of estimated error $|k(h) - k_{\text{ref}}|$ versus
                cell width $h = a/N$ alongside $O(h^2)$ and $O(h^1)$ reference slopes.

    Args:
        records: List of per-resolution result dictionaries ordered by increasing $N$.
        rich: Output dictionary from `estimate_richardson`.
        side_length: Physical square domain side length $a$ [cm].
        reflector_type: Reflector material key (`"water"` or `"graphite"`).
        save_path: Destination path for the output PNG figure.
        show: If True, open an interactive Matplotlib window.
    """
    Ns = np.array([r["N"] for r in records], dtype=float)
    hs = side_length / Ns
    ks = np.array([r["k_eff"] for r in records], dtype=float)
    fuel_pcts = np.array([r["fuel_fraction"] * 100.0 for r in records], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)

    # Panel 1: Computed k_eff (left axis) overlaid with discretized Fuel Area % (right axis)
    maroon = "#500000"
    fuel_blue = "#1f77b4"

    ax1.plot(
        Ns,
        ks,
        marker="o",
        linewidth=1.9,
        color=maroon,
        label=r"Computed $k_{\mathrm{eff}}(N)$",
    )
    if rich.get("available") and np.isfinite(rich["k_rich"]):
        ax1.axhline(
            rich["k_rich"],
            linestyle="--",
            color="gray",
            linewidth=1.3,
            label=f"Richardson limit ({rich['k_rich']:.6f})",
        )

    ax1_fuel = ax1.twinx()
    ax1_fuel.plot(
        Ns,
        fuel_pcts,
        marker="d",
        linestyle="--",
        linewidth=1.6,
        color=fuel_blue,
        label="Discretized Fuel Area [%]",
    )

    # Add symmetric vertical padding so data markers clear plot borders and legend
    k_span = max(float(np.ptp(ks)), 1e-5)
    ax1.set_ylim(ks.min() - 0.22 * k_span, ks.max() + 0.32 * k_span)
    f_span = max(float(np.ptp(fuel_pcts)), 1e-3)
    ax1_fuel.set_ylim(fuel_pcts.min() - 0.22 * f_span, fuel_pcts.max() + 0.32 * f_span)

    ax1.set_xticks(Ns)
    ax1.set_xticklabels([f"{int(n)}x{int(n)}" for n in Ns])
    ax1.set_xlabel("Mesh Resolution (N x N)")
    ax1.set_ylabel(r"Effective Multiplication Factor $k_{\mathrm{eff}}$", color=maroon)
    ax1.tick_params(axis="y", colors=maroon)
    ax1_fuel.set_ylabel("Discretized Fuel Area [%]", color=fuel_blue)
    ax1_fuel.tick_params(axis="y", colors=fuel_blue)
    ax1.set_title(
        f"$k_{{\\mathrm{{eff}}}}$ & Fuel Area vs. Resolution ({reflector_type.title()}, a = {side_length:.1f} cm)"
    )
    ax1.grid(True, linestyle="--", alpha=0.5)

    handles_1, labels_1 = ax1.get_legend_handles_labels()
    handles_2, labels_2 = ax1_fuel.get_legend_handles_labels()
    ax1.legend(handles_1 + handles_2, labels_1 + labels_2, loc="upper right", fontsize=8.5)

    # Panel 2: Log-log convergence error vs. grid spacing h = a / N
    if rich.get("available") and np.isfinite(rich["k_rich"]):
        k_ref = rich["k_rich"]
        h_plot = hs
        err_plot = np.abs(ks - k_ref)
        ref_label = r"$|k(h) - k_{\mathrm{Rich}}|$"
        p_fit = rich["p_obs"]
    else:
        # Use finest mesh solution as reference when re-rasterization is non-monotonic
        k_ref = ks[-1]
        h_plot = hs[:-1]
        err_plot = np.abs(ks[:-1] - k_ref)
        ref_label = f"$|k(h) - k_{{{int(Ns[-1])}}}|$"
        valid_fit = err_plot > 0
        p_fit = (
            np.polyfit(np.log(h_plot[valid_fit]), np.log(err_plot[valid_fit]), 1)[0]
            if np.sum(valid_fit) >= 2
            else np.nan
        )

    valid = err_plot > 0
    lbl = (
        f"{ref_label} (p ≈ {p_fit:.2f})"
        if (np.isfinite(p_fit) and p_fit > 0)
        else ref_label
    )
    ax2.loglog(
        h_plot[valid],
        err_plot[valid],
        marker="s",
        linewidth=1.8,
        color=maroon,
        label=lbl,
    )
    if np.any(valid):
        # Overlay O(h^2) and O(h^1) guide slopes anchored at the finest plotted error
        h_v = h_plot[valid]
        e_v = err_plot[valid]
        ax2.loglog(
            h_v, e_v[-1] * (h_v / h_v[-1]) ** 2, "--", color="gray", label=r"$O(h^2)$ Reference"
        )
        ax2.loglog(
            h_v, e_v[-1] * (h_v / h_v[-1]) ** 1, ":", color="steelblue", label=r"$O(h^1)$ Reference"
        )

    ax2.set_xlabel("Grid Spacing h = a / N [cm]")
    ax2.set_ylabel(r"Estimated Eigenvalue Error $|\Delta k|$")
    ax2.set_title("Spatial Convergence on Re-Rasterized Logo")
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    print(f"Saved k convergence plot to: {save_path}")

    if show:
        plt.show()
    plt.close(fig)


def save_csv(
    records: list[dict],
    side_length: float,
    reflector_type: str,
    bc: str,
    csv_path: Path,
) -> None:
    """Export mesh refinement metrics (h, fuel fraction, k_eff, iterations, rho, runtime) to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "resolution",
            "h_cm",
            "side_length_cm",
            "reflector",
            "bc",
            "fuel_fraction",
            "k_eff",
            "iterations",
            "dominance_ratio",
            "runtime_s",
        ])
        for r in records:
            writer.writerow([
                r["N"],
                f"{side_length / r['N']:.6f}",
                f"{side_length:.4f}",
                reflector_type,
                bc,
                f"{r['fuel_fraction']:.6f}",
                f"{r['k_eff']:.10f}",
                r["iterations"],
                f"{r['dominance_ratio']:.6f}",
                f"{r['runtime_s']:.4f}",
            ])
    print(f"Saved refinement table to: {csv_path}")


def main() -> None:
    """CLI entry point for the multi-resolution TAMU logo mesh refinement study."""
    parser = argparse.ArgumentParser(
        description="Run mesh refinement study on the TAMU logo reactor."
    )
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=DEFAULT_RESOLUTIONS,
        help="List of independent N x N resolutions (default: 64 128 256 512).",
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
        default=DEFAULT_STUDY_SIDE_LENGTH,
        help=f"Physical domain side length a [cm] (default: {DEFAULT_STUDY_SIDE_LENGTH}).",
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
        help=f"Outer boundary condition (default: {DEFAULT_BC}).",
    )
    parser.add_argument(
        "--tol-k", type=float, default=1e-10, help="Eigenvalue stopping tolerance."
    )
    parser.add_argument(
        "--tol-phi", type=float, default=1e-9, help="Flux stopping tolerance."
    )
    parser.add_argument(
        "--show", action="store_true", help="Display figures interactively."
    )
    args = parser.parse_args()

    resolutions = sorted(set(args.resolutions))
    records = []

    print(
        f"TAMU Logo Mesh Refinement Study "
        f"(a = {args.side_length:.1f} cm, reflector = {args.reflector}, bc = {args.bc})"
    )
    print("-" * 95)
    print(
        f"{'Mesh':>9} | {'h [cm]':>8} | {'Fuel %':>7} | {'k_eff':>12} | "
        f"{'Iters':>5} | {'rho':>8} | {'Time [s]':>8}"
    )
    print("-" * 95)

    # Sweep each resolution independently: rasterize from image, solve eigenvalue problem, and time
    for N in resolutions:
        mat_map, meta = generate_logo_material_map(
            resolution=N,
            image_path=args.image,
            logo_fill_fraction=args.fill,
            redness_threshold=args.threshold,
            save_to_disk=True,
        )
        t0 = time.perf_counter()
        res = solve_from_material_ids(
            mat_map,
            side_length=args.side_length,
            reflector_type=args.reflector,
            bc=args.bc,
            tol_k=args.tol_k,
            tol_phi=args.tol_phi,
        )
        dt = time.perf_counter() - t0
        if not res["converged"]:
            print(f"WARNING: {N}x{N} did not reach tolerance within max_iter.")

        fuel_frac = float(meta["fuel_area_fraction"])
        records.append({
            "N": N,
            "mat_map": mat_map,
            "fuel_fraction": fuel_frac,
            "phi": res["phi"],
            "k_eff": res["k_eff"],
            "iterations": res["iterations"],
            "dominance_ratio": res["dominance_ratio"],
            "runtime_s": dt,
        })
        print(
            f"{N:4d}x{N:<4d} | {args.side_length / N:8.4f} | {fuel_frac * 100:6.2f}% | "
            f"{res['k_eff']:12.8f} | {res['iterations']:5d} | "
            f"{res['dominance_ratio']:8.5f} | {dt:8.2f}"
        )

    print("-" * 95)
    rich = estimate_richardson(resolutions, [r["k_eff"] for r in records])
    if rich.get("available"):
        n1, n2, n4 = rich["triplet"]
        print(
            f"Richardson triplet ({n1}, {n2}, {n4}): "
            f"observed order p = {rich['p_obs']:.4f}, "
            f"extrapolated k_inf_mesh = {rich['k_rich']:.8f}\n"
        )

    save_csv(
        records,
        args.side_length,
        args.reflector,
        args.bc,
        RESULTS_DIR / "logo_refinement.csv",
    )
    plot_flux_heatmaps(
        records,
        side_length=args.side_length,
        reflector_type=args.reflector,
        bc=args.bc,
        save_path=FIGURES_DIR / "fig2_flux_heatmaps.png",
        show=args.show,
    )
    plot_k_convergence(
        records,
        rich=rich,
        side_length=args.side_length,
        reflector_type=args.reflector,
        save_path=FIGURES_DIR / "fig3_k_convergence.png",
        show=args.show,
    )


if __name__ == "__main__":
    main()