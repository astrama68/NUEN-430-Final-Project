r"""
config.py
=========
Centralized physical constants, material cross-section libraries, solver
tolerances, verification parameters, and repository file paths for the 2D
one-group neutron diffusion Texas A&M "Block T" reactor solver.

Physical Constants & Units
--------------------------
All macroscopic cross-sections and diffusion parameters follow standard
nuclear engineering CGS conventions:
    - Diffusion coefficient $D$               : $[\text{cm}]$
    - Macroscopic absorption $\Sigma_a$        : $[\text{cm}^{-1}]$
    - Neutron production $\nu\Sigma_f$         : $[\text{cm}^{-1}]$
    - Diffusion length $L = \sqrt{D/\Sigma_a}$ : $[\text{cm}]$
    - Infinite multiplication $k_\infty = \nu\Sigma_f / \Sigma_a$ : $[-]$

Centralizing all physical constants, convergence tolerances, and I/O paths
in one module guarantees strict consistency across verification benchmarks,
mesh-refinement sweeps, iterative convergence diagnostics, and criticality
searches.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Material Constants (One-Group Diffusion)
# ---------------------------------------------------------------------------
# Homogenized light-water reactor (LWR) fuel region (assigned to maroon logo pixels):
#   - Infinite multiplication factor: k_inf = nu_Sigma_f / Sigma_a = 0.15 / 0.10 = 1.50
#     (k_inf > 1 ensures a finite, leaking core can achieve criticality k_eff = 1.0)
#   - Diffusion length: L_fuel = sqrt(D / Sigma_a) = sqrt(1.00 / 0.10) = 3.1623 cm
FUEL_MATERIAL = {
    "name": "LWR Homogenized Fuel (1-Group)",
    "D": 1.00,          # Diffusion coefficient [cm]
    "Sigma_a": 0.10,    # Macroscopic absorption cross-section [1/cm]
    "nu_Sigma_f": 0.15, # Neutron production cross-section [1/cm]
}

# Non-multiplying reflector options (nu_Sigma_f = 0.0) from Lamarsh & Baratta,
# *Introduction to Nuclear Engineering*, Table 5.2 (ANL-5800 values at 20 C):
#   - Light Water: Small D (0.16 cm) and short diffusion length (L = 2.85 cm)
#     scatter neutrons tightly back into the fuel even in thin reflector layers,
#     but higher capture (Sigma_a = 0.0197 1/cm) limits asymptotic albedo.
#   - Graphite: 5.25x larger D (0.84 cm) and long diffusion length (L = 59.16 cm)
#     allow neutrons to stream through thin margins, but 82x lower absorption
#     (Sigma_a = 2.4e-4 1/cm) yields superior reflection in thick reflectors.
REFLECTOR_MATERIALS = {
    "water": {
        "name": "Light Water Reflector (20 C)",
        "D": 0.16,          # [cm], L = sqrt(0.16 / 0.0197) = 2.85 cm
        "Sigma_a": 0.0197,  # [1/cm]
        "nu_Sigma_f": 0.0,  # [1/cm] (non-fissionable reflector)
    },
    "graphite": {
        "name": "Graphite Reflector (20 C)",
        "D": 0.84,          # [cm], L = sqrt(0.84 / 2.4e-4) = 59.16 cm
        "Sigma_a": 2.4e-4,  # [1/cm]
        "nu_Sigma_f": 0.0,  # [1/cm] (non-fissionable reflector)
    },
}

# Integer material IDs used throughout 2D rasterized geometry maps
REFLECTOR_ID = 0
FUEL_ID = 1


def get_material_dict(reflector_type: str = "water") -> dict:
    """
    Build the material lookup dictionary `{0: reflector, 1: fuel}` for a given reflector.

    Args:
        reflector_type: Case-insensitive reflector key (`"water"` or `"graphite"`).

    Returns:
        dict: Mapping from integer material ID (`REFLECTOR_ID = 0`, `FUEL_ID = 1`)
            to its one-group cross-section dictionary (`name`, `D`, `Sigma_a`, `nu_Sigma_f`).

    Raises:
        ValueError: If `reflector_type` is not registered in `REFLECTOR_MATERIALS`.
    """
    key = reflector_type.strip().lower()
    if key not in REFLECTOR_MATERIALS:
        valid = ", ".join(sorted(REFLECTOR_MATERIALS.keys()))
        raise ValueError(
            f"Unknown reflector_type '{reflector_type}'. Choose from: {valid}"
        )
    return {
        REFLECTOR_ID: REFLECTOR_MATERIALS[key],
        FUEL_ID: FUEL_MATERIAL,
    }


# ---------------------------------------------------------------------------
# 2. Default Solver Settings
# ---------------------------------------------------------------------------
# Outer domain boundary condition:
#   - 'dirichlet': zero scalar flux (phi = 0 on boundary, vacuum/non-reentrant model)
#   - 'neumann'  : zero normal current (dphi/dn = 0, reflective symmetry boundary)
DEFAULT_BC = "dirichlet"

# Dual power-iteration stopping criteria (both must be satisfied simultaneously).
# Because high dominance ratios (rho ~ 0.95) amplify single-step residuals by
# 1 / (1 - rho) ~ 20, pairing ||dphi||_inf < 1e-7 with |dk| < 1e-8 prevents
# premature termination while spatial flux tilts are still converging.
DEFAULT_TOL_K = 1e-8       # Absolute eigenvalue step tolerance |k_new - k_old|
DEFAULT_TOL_PHI = 1e-7     # Infinity-norm flux step tolerance max |phi_new - phi_old|
DEFAULT_MAX_ITER = 10000   # Safety cap on fission generations to prevent infinite loops

# ---------------------------------------------------------------------------
# 3. Verification Settings
# ---------------------------------------------------------------------------
# Parameters for the analytical homogeneous-square known-answer benchmark:
# Fundamental geometric buckling B_g^2 = 2 * (pi / a)^2 = 0.197392 cm^-2 gives
# k_exact = nu_Sigma_f / (Sigma_a + D * B_g^2) = 1.15617315.
VERIFY_SIDE_LENGTH = 10.0  # Homogeneous square domain side length a [cm]

# Dyadic grid sequence (2^0 through 2^8) used to verify O(h^2) spatial convergence
VERIFY_MESH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]

# ---------------------------------------------------------------------------
# 4. File & Output Paths
# ---------------------------------------------------------------------------
LOGO_IMAGE_PATH = Path("TAMU_LOGO.png")    # High-resolution input image of the Block T logo
DATA_DIR = Path("data")                    # Cached N x N material ID maps (.npy) and metadata (.json)
FIGURES_DIR = Path("output/figures")       # Output directory for publication-quality PNG figures