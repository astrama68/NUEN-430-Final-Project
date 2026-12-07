"""
config.py
Centralized physical constants, material options, and solver settings
for the 2D one-group neutron diffusion Texas A&M logo reactor solver.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Material Constants (One-Group Diffusion)
# ---------------------------------------------------------------------------
# Fuel: Option B (matches original Verifier.py homogeneous fuel constants)
# k_inf = nu_Sigma_f / Sigma_a = 1.50, L = sqrt(D / Sigma_a) = 3.162 cm
FUEL_MATERIAL = {
    "name": "LWR Homogenized Fuel (1-Group)",
    "D": 1.00,          # Diffusion coefficient [cm]
    "Sigma_a": 0.10,    # Macroscopic absorption cross-section [1/cm]
    "nu_Sigma_f": 0.15, # Neutron production cross-section [1/cm]
}

# Reflectors: Lamarsh & Baratta, Table 5.2 (ANL-5800) at 20 C
REFLECTOR_MATERIALS = {
    "water": {
        "name": "Light Water Reflector (20 C)",
        "D": 0.16,          # [cm], L = 2.85 cm
        "Sigma_a": 0.0197,  # [1/cm]
        "nu_Sigma_f": 0.0,  # [1/cm]
    },
    "graphite": {
        "name": "Graphite Reflector (20 C)",
        "D": 0.84,          # [cm], L = 59.16 cm
        "Sigma_a": 2.4e-4,  # [1/cm]
        "nu_Sigma_f": 0.0,  # [1/cm]
    },
}

# Integer IDs used in 2D geometry maps
REFLECTOR_ID = 0
FUEL_ID = 1


def get_material_dict(reflector_type: str = "water") -> dict:
    """
    Return the material property mapping {0: reflector, 1: fuel}
    for the requested reflector option ('water' or 'graphite').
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
DEFAULT_BC = "dirichlet"   # 'dirichlet' (zero-flux) or 'neumann' (reflective)
DEFAULT_TOL_K = 1e-8       # Stopping tolerance on |k_new - k_old|
DEFAULT_TOL_PHI = 1e-7     # Stopping tolerance on max |phi_new - phi_old|
DEFAULT_MAX_ITER = 10000   # Iteration cap to prevent infinite loops

# ---------------------------------------------------------------------------
# 3. Verification Settings
# ---------------------------------------------------------------------------
VERIFY_SIDE_LENGTH = 10.0  # Homogeneous square side length [cm]
VERIFY_MESH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]

# ---------------------------------------------------------------------------
# 4. File & Output Paths
# ---------------------------------------------------------------------------
LOGO_IMAGE_PATH = Path("TAMU_LOGO.png")
DATA_DIR = Path("data")
FIGURES_DIR = Path("output/figures")