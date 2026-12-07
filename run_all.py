"""
run_all.py
==========
Master end-to-end reproduction driver for the 2D Texas A&M "Block T" neutron
diffusion reactor project (NUEN 430).

Executes the complete five-stage computational pipeline sequentially using the
active Python interpreter (`sys.executable`) and fail-fast error handling
(`check=True`), regenerating all rasterized material maps, verification
benchmarks, study figures, and numerical summary tables from scratch in a
single command.

Pipeline Stages & Generated Deliverables
----------------------------------------
1. `geometry.py`
   - `data/tamu_logo_{64,128,256,512}.npy` & `_meta.json`
   - `output/figures/fig0_geometry_check.png`
2. `run_verification.py`
   - `output/figures/fig1_verification.png` (Homogeneous $O(h^2)$ benchmark)
3. `run_logo_study.py`
   - `output/figures/fig2_flux_heatmaps.png`
   - `output/figures/fig3_k_convergence.png`
   - `output/results/logo_refinement.csv`
4. `run_iteration_study.py`
   - `output/figures/fig4_iteration_convergence.png`
   - `output/results/stopping_criteria.csv`
5. `run_criticality_search.py`
   - `output/figures/fig5_criticality_search.png`
   - `output/figures/fig6_critical_flux_comparison.png`
   - `output/results/criticality_summary.json`

Usage
-----
    python run_all.py
"""

import subprocess
import sys

# Ordered sequence of pipeline stages executed via the current Python environment
# (`sys.executable` ensures virtual/conda environment consistency across subprocesses).
COMMANDS = [
    [sys.executable, "geometry.py"],               # Stage 1: Independent N x N logo rasterization
    [sys.executable, "run_verification.py"],       # Stage 2: Analytical O(h^2) & interface checks
    [sys.executable, "run_logo_study.py"],         # Stage 3: Multi-resolution mesh refinement study
    [sys.executable, "run_iteration_study.py"],    # Stage 4: Power iteration & dominance ratio study
    [sys.executable, "run_criticality_search.py"], # Stage 5: Brent's method k_eff = 1.0 search
]


def main() -> None:
    """
    Run all pipeline scripts sequentially and halt immediately on any error.

    Uses `subprocess.run(..., check=True)` so that a non-zero exit code in any
    upstream stage raises `subprocess.CalledProcessError` and prevents stale
    downstream figures or tables from being mistaken for fresh results.
    """
    for cmd in COMMANDS:
        print("\n" + "=" * 72)
        print("Running:", " ".join(cmd))
        print("=" * 72)
        subprocess.run(cmd, check=True)

    print("\nAll data, figures, and tables regenerated successfully.")


if __name__ == "__main__":
    main()