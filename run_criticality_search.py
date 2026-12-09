"""
run_criticality_search.py
=========================
Criticality size search ($k_{\text{eff}} = 1.0$) and reflector physics study
for the 2D Texas A&M "Block T" reactor core.

For a fixed material cross-section set with $k_\infty > 1$, neutron leakage
scales inversely with the square of the physical core dimension ($B_g^2 \propto 1/a^2$).
This script wraps the 2D diffusion eigenvalue solver inside an automatic
bracketing and Brent root-finding loop (`scipy.optimize.brentq`) to determine
the exact square domain side length $a_c$ [cm]—and corresponding physical logo
dimensions—required to achieve exact criticality ($k_{\text{eff}}(a_c) = 1.0$).

When a configuration has no critical root (for example, a low-absorption graphite
reflector with zero-current reflective Neumann outer boundaries where $k_{\text{eff}} > 1$
for all $a > 0$), the script gracefully falls back to evaluating the core at a
fixed reference side length so $k_{\text{eff}}(a)$ sweeps and flux comparison
plots still render without error.

Deliverables Generated
----------------------
- `output/figures/fig5_criticality_search.png`       : $k_{\text{eff}}$ vs. domain size $a$ and logo width
- `output/figures/fig6_critical_flux_comparison.png` : Critical / reference 2D flux maps & 1D slices
- `output/results/criticality_summary.json`          : Tabulated critical dimensions, $k_{\text{eff}}$, and $\rho$

Usage
-----
    python run_criticality_search.py
    python run_criticality_search.py --resolution 128 --reflectors water graphite
    python run_criticality_search.py --bc neumann --show
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from config import DEFAULT_BC, FIGURES_DIR, FUEL_ID, LOGO_IMAGE_PATH
from geometry import (
    DEFAULT_LOGO_FILL_FRACTION,
    DEFAULT_REDNESS_THRESHOLD,
    generate_logo_material_map,
)
from solver import solve_from_material_ids

RESULTS_DIR = FIGURES_DIR.parent / "results"
DEFAULT_FALLBACK_SIDE_LENGTH = 26.19  # [cm] reference size when no k_eff = 1.0 root exists


def find_critical_side_length(
    mat_map: np.ndarray,
    reflector_type: str,
    bc: str = DEFAULT_BC,
    target_k: float = 1.0,
    tol_a: float = 1e-4,
    tol_k: float = 1e-9,
    tol_phi: float = 1e-8,
) -> dict:
    """
    Determine the physical square side length $a_c$ [cm] at which $k_{\text{eff}}(a_c) = \text{target\_k}$.

    Uses automatic exponential bracketing to locate an interval $[a_{\text{low}}, a_{\text{high}}]$
    straddling $k_{\text{eff}} = \text{target\_k}$, followed by Brent's safeguarded
    root-finding algorithm (`scipy.optimize.brentq`) and a final tight-tolerance
    eigenvalue solve at $a_c$.
    """
    cache: dict[float, dict] = {}

    def eval_k(a: float) -> float:
        """Objective function $f(a) = k_{\text{eff}}(a) - k_{\text{target}}$ for Brent's solver."""
        res = solve_from_material_ids(
            mat_map,
            side_length=a,
            reflector_type=reflector_type,
            bc=bc,
            tol_k=tol_k,
            tol_phi=tol_phi,
        )
        cache[a] = res
        return res["k_eff"] - target_k

    # Step 1: Shrink `a_low` until leakage/capture dominates and the core is subcritical (f_low < 0)
    a_low = 5.0
    f_low = eval_k(a_low)
    while f_low >= 0.0 and a_low > 1e-3:
        a_low *= 0.5
        f_low = eval_k(a_low)

    if f_low >= 0.0:
        raise RuntimeError(
            f"System remains supercritical (k = {f_low + target_k:.4f}) even at a = {a_low:.4f} cm "
            f"for reflector='{reflector_type}', bc='{bc}'. "
            "(With reflective Neumann BCs and low reflector absorption, k > 1 for all sizes.)"
        )

    # Step 2: Expand `a_high` until leakage drops enough for supercriticality (f_high > 0)
    a_high = max(20.0, a_low * 2.0)
    f_high = eval_k(a_high)
    while f_high <= 0.0 and a_high < 5000.0:
        a_high *= 1.8
        f_high = eval_k(a_high)

    if f_high <= 0.0:
        raise RuntimeError(
            f"System remains subcritical (k = {f_high + target_k:.4f}) even at a = {a_high:.1f} cm."
        )

    # Step 3: Solve f(a) = 0 on [a_low, a_high] via Brent's method
    a_crit = brentq(eval_k, a_low, a_high, xtol=tol_a, rtol=1e-6, maxiter=50)

    # Step 4: Perform a final high-precision solve at `a_crit` for clean flux and dominance ratio
    crit_res = solve_from_material_ids(
        mat_map,
        side_length=a_crit,
        reflector_type=reflector_type,
        bc=bc,
        tol_k=1e-10,
        tol_phi=1e-9,
    )

    return {
        "reflector": reflector_type,
        "bc": bc,
        "has_critical_root": True,
        "a_crit_cm": float(a_crit),
        "k_eff": float(crit_res["k_eff"]),
        "iterations": int(crit_res["iterations"]),
        "dominance_ratio": float(crit_res["dominance_ratio"]),
        "phi": crit_res["phi"],
    }


def sweep_k_vs_size(
    mat_map: np.ndarray,
    reflector_type: str,
    side_lengths: np.ndarray,
    bc: str = DEFAULT_BC,
) -> np.ndarray:
    """Evaluate $k_{\text{eff}}(a)$ across an array of physical domain side lengths."""
    k_vals = []
    for a in side_lengths:
        res = solve_from_material_ids(
            mat_map,
            side_length=float(a),
            reflector_type=reflector_type,
            bc=bc,
            tol_k=1e-8,
            tol_phi=1e-7,
        )
        k_vals.append(res["k_eff"])
    return np.array(k_vals)


def plot_criticality_curves(
    sweep_a: np.ndarray,
    sweep_results: dict[str, np.ndarray],
    crit_results: dict[str, dict],
    meta: dict,
    resolution: int,
    bc: str,
    save_path: Path,
    show: bool = False,
) -> None:
    """Plot $k_{\text{eff}}$ versus square domain side length $a$ and physical logo width."""
    logo_w_frac = meta.get("logo_width_fraction", 0.75)
    palette = {"water": "#1f77b4", "graphite": "#500000"}

    fig, ax = plt.subplots(figsize=(7.6, 5.0), constrained_layout=True)

    for refl, k_vals in sweep_results.items():
        color = palette.get(refl, "black")
        crit = crit_results[refl]
        a_c = crit["a_crit_cm"]
        w_c = a_c * logo_w_frac

        if crit.get("has_critical_root", True):
            label = f"{refl.title()} Reflector ($a_c$ = {a_c:.2f} cm, Logo W = {w_c:.2f} cm)"
        else:
            label = f"{refl.title()} Reflector (always supercritical, $k > 1$)"

        ax.plot(
            sweep_a,
            k_vals,
            marker="o",
            markersize=4.5,
            lw=2.0,
            color=color,
            label=label,
        )
        if crit.get("has_critical_root", True):
            ax.scatter([a_c], [1.0], color=color, edgecolor="black", s=70, zorder=5)
            ax.vlines(
                a_c, ymin=0.0, ymax=1.0, colors=color, linestyles=":", lw=1.3, alpha=0.8
            )

    ax.axhline(
        1.0,
        color="black",
        linestyle="--",
        lw=1.2,
        label=r"Critical ($k_{\mathrm{eff}} = 1.0$)",
    )
    ax.set_xlabel("Square Domain Side Length a [cm]")
    ax.set_ylabel(r"Effective Multiplication Factor $k_{\mathrm{eff}}$")
    ax.set_title(
        f"Criticality Search: TAMU Logo Core ({resolution}x{resolution} Mesh, {bc.title()} BC)"
    )
    ax.set_ylim(0.0, 1.55)
    ax.set_xlim(sweep_a[0], sweep_a[-1])
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=9)

    secax = ax.secondary_xaxis(
        "top", functions=(lambda x: x * logo_w_frac, lambda x: x / logo_w_frac)
    )
    secax.set_xlabel("Physical TAMU Logo Width [cm]")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    print(f"Saved criticality search plot to: {save_path}")

    if show:
        plt.show()
    plt.close(fig)


def plot_critical_flux_comparison(
    mat_map: np.ndarray,
    crit_results: dict[str, dict],
    resolution: int,
    bc: str,
    save_path: Path,
    show: bool = False,
) -> None:
    """Compare critical / reference 2D flux maps and 1D centerline profiles across reflectors."""
    reflectors = list(crit_results.keys())
    n_refl = len(reflectors)
    N = mat_map.shape[0]
    mid = N // 2
    norm_coord = (np.arange(N) + 0.5) / N

    fig, axes = plt.subplots(
        2, max(2, n_refl), figsize=(11.2, 8.6), constrained_layout=True
    )

    for idx, refl in enumerate(reflectors):
        ax = axes[0, idx]
        crit = crit_results[refl]
        a_c = crit["a_crit_cm"]
        is_crit = crit.get("has_critical_root", True)
        h = a_c / N
        x_c = (np.arange(N) + 0.5) * h
        y_c = a_c - (np.arange(N) + 0.5) * h

        im = ax.imshow(
            crit["phi"],
            cmap="inferno",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            extent=[0.0, a_c, 0.0, a_c],
            origin="upper",
        )
        ax.contour(
            x_c, y_c, mat_map, levels=[0.5], colors="white", linewidths=0.8, alpha=0.9
        )
        ax.axhline(a_c * 0.5, color="cyan", linestyle="--", lw=0.8, alpha=0.75)
        ax.axvline(a_c * 0.5, color="lime", linestyle="--", lw=0.8, alpha=0.75)

        header = "Critical Core" if is_crit else "Supercritical Ref."
        size_sym = "a_c" if is_crit else "a"
        ax.set_title(
            f"{header}: {refl.title()} Reflector\n"
            f"${size_sym}$ = {a_c:.2f} cm, $k_{{\\mathrm{{eff}}}}$ = {crit['k_eff']:.6f}, "
            f"$\\rho$ = {crit['dominance_ratio']:.4f}"
        )
        ax.set_xlabel("x [cm]")
        ax.set_ylabel("y [cm]")
        fig.colorbar(im, ax=ax, shrink=0.85, label=r"$\phi / \phi_{\max}$")

    if n_refl == 1:
        axes[0, 1].axis("off")

    palette = {"water": "#1f77b4", "graphite": "#500000"}

    # Bottom-left: Horizontal centerline slice (y / a = 0.5)
    ax_h = axes[1, 0]
    fuel_h = mat_map[mid, :] == FUEL_ID
    ax_h.fill_between(
        norm_coord,
        0.0,
        1.05,
        where=fuel_h,
        color="#500000",
        alpha=0.14,
        label="Fuel Region",
    )
    for refl in reflectors:
        crit = crit_results[refl]
        sym = "a_c" if crit.get("has_critical_root", True) else "a"
        ax_h.plot(
            norm_coord,
            crit["phi"][mid, :],
            lw=2.0,
            color=palette.get(refl, "black"),
            label=f"{refl.title()} (${sym}$ = {crit['a_crit_cm']:.1f} cm)",
        )
    ax_h.set_title("Horizontal Centerline Flux Slice (y / a = 0.5)")
    ax_h.set_xlabel("Normalized Position x / a")
    ax_h.set_ylabel(r"Normalized Flux $\phi / \phi_{\max}$")
    ax_h.set_ylim(0.0, 1.05)
    ax_h.grid(True, linestyle="--", alpha=0.45)
    ax_h.legend(fontsize=8.5)

    # Bottom-right: Vertical centerline slice (x / a = 0.5)
    ax_v = axes[1, 1]
    fuel_v = mat_map[::-1, mid] == FUEL_ID
    ax_v.fill_between(
        norm_coord,
        0.0,
        1.05,
        where=fuel_v,
        color="#500000",
        alpha=0.14,
        label="Fuel Region",
    )
    for refl in reflectors:
        crit = crit_results[refl]
        sym = "a_c" if crit.get("has_critical_root", True) else "a"
        ax_v.plot(
            norm_coord,
            crit["phi"][::-1, mid],
            lw=2.0,
            color=palette.get(refl, "black"),
            label=f"{refl.title()} (${sym}$ = {crit['a_crit_cm']:.1f} cm)",
        )
    ax_v.set_title("Vertical Centerline Flux Slice (x / a = 0.5)")
    ax_v.set_xlabel("Normalized Position y / a (Bottom to Top)")
    ax_v.set_ylabel(r"Normalized Flux $\phi / \phi_{\max}$")
    ax_v.set_ylim(0.0, 1.05)
    ax_v.grid(True, linestyle="--", alpha=0.45)
    ax_v.legend(fontsize=8.5)

    fig.suptitle(
        f"Flux Distribution & Reflector Comparison ({resolution}x{resolution} Mesh, {bc.title()} BC)",
        fontsize=12.5,
        fontweight="bold",
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    print(f"Saved critical flux comparison plot to: {save_path}")

    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    """CLI entry point for the criticality search and reflector comparison study."""
    parser = argparse.ArgumentParser(description="Find critical logo scale (k_eff = 1).")
    parser.add_argument(
        "--resolution",
        type=int,
        default=128,
        help="Independent N x N mesh resolution for criticality search (default: 128).",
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
        "--reflectors",
        type=str,
        nargs="+",
        default=["water", "graphite"],
        choices=["water", "graphite"],
        help="Reflector materials to compare (default: water graphite).",
    )
    parser.add_argument(
        "--bc",
        type=str,
        default=DEFAULT_BC,
        choices=["dirichlet", "neumann"],
        help=f"Outer boundary condition (default: {DEFAULT_BC}).",
    )
    parser.add_argument(
        "--fallback-size",
        type=float,
        default=DEFAULT_FALLBACK_SIDE_LENGTH,
        help=f"Reference side length a [cm] used if no k_eff = 1 root exists (default: {DEFAULT_FALLBACK_SIDE_LENGTH}).",
    )
    parser.add_argument(
        "--show", action="store_true", help="Display figures interactively."
    )
    args = parser.parse_args()

    mat_map, meta = generate_logo_material_map(
        resolution=args.resolution,
        image_path=args.image,
        logo_fill_fraction=args.fill,
        redness_threshold=args.threshold,
        save_to_disk=True,
    )
    logo_w_frac = meta.get("logo_width_fraction", 0.75)
    logo_h_frac = meta.get("logo_height_fraction", 0.75)

    crit_results: dict[str, dict] = {}
    summary_export: dict[str, dict] = {}
    notes: list[str] = []

    print(
        f"Criticality Search (k_eff = 1.0, {args.resolution}x{args.resolution} mesh, "
        f"fuel = {meta['fuel_area_fraction']*100:.2f}%, bc = {args.bc})"
    )
    print("-" * 92)
    print(
        f"{'Reflector':<10} | {'a_crit [cm]':>11} | {'Logo W [cm]':>11} | "
        f"{'Logo H [cm]':>11} | {'k_eff':>10} | {'rho':>7} | {'Iters':>5}"
    )
    print("-" * 92)

    for refl in args.reflectors:
        try:
            res = find_critical_side_length(mat_map, reflector_type=refl, bc=args.bc)
        except RuntimeError as exc:
            notes.append(f"[{refl}] {exc} Evaluated at reference a = {args.fallback_size:.2f} cm.")
            fallback = solve_from_material_ids(
                mat_map,
                side_length=args.fallback_size,
                reflector_type=refl,
                bc=args.bc,
                tol_k=1e-10,
                tol_phi=1e-9,
            )
            res = {
                "reflector": refl,
                "bc": args.bc,
                "has_critical_root": False,
                "a_crit_cm": float(args.fallback_size),
                "k_eff": float(fallback["k_eff"]),
                "iterations": int(fallback["iterations"]),
                "dominance_ratio": float(fallback["dominance_ratio"]),
                "phi": fallback["phi"],
            }

        crit_results[refl] = res
        a_c = res["a_crit_cm"]
        w_c = a_c * logo_w_frac
        h_c = a_c * logo_h_frac
        is_crit = res.get("has_critical_root", True)

        summary_export[refl] = {
            "resolution": args.resolution,
            "bc": args.bc,
            "has_critical_root": is_crit,
            "fuel_area_fraction": float(meta["fuel_area_fraction"]),
            "a_crit_cm": a_c if is_crit else None,
            "reference_a_cm": a_c,
            "logo_width_cm": w_c,
            "logo_height_cm": h_c,
            "k_eff": res["k_eff"],
            "dominance_ratio": res["dominance_ratio"],
            "iterations": res["iterations"],
        }
        size_str = f"{a_c:11.4f}" if is_crit else f"{a_c:9.2f} *"
        print(
            f"{refl:<10} | {size_str} | {w_c:11.4f} | {h_c:11.4f} | "
            f"{res['k_eff']:10.7f} | {res['dominance_ratio']:7.4f} | {res['iterations']:5d}"
        )

    print("-" * 92)
    for note in notes:
        print("* Note:", note)
    print()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "criticality_summary.json"
    json_path.write_text(json.dumps(summary_export, indent=2), encoding="utf-8")
    print(f"Saved criticality summary to: {json_path}")

    max_a_crit = max(r["a_crit_cm"] for r in crit_results.values())
    sweep_a = np.linspace(10.0, max(120.0, round(max_a_crit * 1.6, -1)), 18)
    sweep_results = {
        refl: sweep_k_vs_size(
            mat_map, reflector_type=refl, side_lengths=sweep_a, bc=args.bc
        )
        for refl in args.reflectors
    }

    plot_criticality_curves(
        sweep_a=sweep_a,
        sweep_results=sweep_results,
        crit_results=crit_results,
        meta=meta,
        resolution=args.resolution,
        bc=args.bc,
        save_path=FIGURES_DIR / "fig5_criticality_search.png",
        show=args.show,
    )
    plot_critical_flux_comparison(
        mat_map=mat_map,
        crit_results=crit_results,
        resolution=args.resolution,
        bc=args.bc,
        save_path=FIGURES_DIR / "fig6_critical_flux_comparison.png",
        show=args.show,
    )


if __name__ == "__main__":
    main()