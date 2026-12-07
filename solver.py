"""
solver.py
2D cell-centered finite-volume discretization and instrumented power iteration
for the steady-state one-group neutron diffusion k-eigenvalue problem.
"""

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu

from config import (
    DEFAULT_BC,
    DEFAULT_MAX_ITER,
    DEFAULT_TOL_K,
    DEFAULT_TOL_PHI,
    FUEL_ID,
    REFLECTOR_ID,
    get_material_dict,
)


def build_material_arrays(
    material_id_map: np.ndarray,
    reflector_type: str = "water",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a 2D binary material ID grid (0 = reflector, 1 = fuel)
    into 2D spatial arrays (D_map, Ea_map, Ef_map).
    """
    mat_ids = np.asarray(material_id_map, dtype=int)
    if mat_ids.ndim != 2:
        raise ValueError(f"material_id_map must be 2D, got shape {mat_ids.shape}")
    if not np.all(np.isin(mat_ids, [REFLECTOR_ID, FUEL_ID])):
        raise ValueError(
            f"material_id_map must contain only {REFLECTOR_ID} (reflector) "
            f"and {FUEL_ID} (fuel)."
        )

    mats = get_material_dict(reflector_type)
    refl = mats[REFLECTOR_ID]
    fuel = mats[FUEL_ID]

    D_map = np.where(mat_ids == FUEL_ID, fuel["D"], refl["D"]).astype(float)
    Ea_map = np.where(mat_ids == FUEL_ID, fuel["Sigma_a"], refl["Sigma_a"]).astype(float)
    Ef_map = np.where(mat_ids == FUEL_ID, fuel["nu_Sigma_f"], refl["nu_Sigma_f"]).astype(float)
    return D_map, Ea_map, Ef_map


def harmonic_mean(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """
    Harmonic-mean diffusion coefficient at an interior cell face:
        D_{P,Q} = 2 * D_P * D_Q / (D_P + D_Q)
    Preserves continuity of neutron current J = -D * grad(phi) across
    heterogeneous material interfaces.
    """
    return 2.0 * d1 * d2 / (d1 + d2)


def assemble_diffusion_matrix(
    D_map: np.ndarray,
    Ea_map: np.ndarray,
    side_length: float,
    bc: str = DEFAULT_BC,
) -> csc_matrix:
    """
    Assemble the sparse 2D cell-centered FV diffusion-absorption operator A
    on an N x N square domain of physical side length `side_length` [cm].

    Boundary conditions:
        - 'dirichlet': zero-flux (phi = 0 on outer boundary -> +2*D/Delta^2)
        - 'neumann'  : reflective / zero-current (dphi/dn = 0 -> +0)
    """
    Ny, Nx = D_map.shape
    if Ny != Nx:
        raise ValueError(f"Expected a square N x N grid, got shape {D_map.shape}")
    if Ea_map.shape != D_map.shape:
        raise ValueError("D_map and Ea_map must have identical shapes.")
    if side_length <= 0.0:
        raise ValueError(f"side_length must be positive, got {side_length}")

    N = Ny
    Delta = side_length / N
    inv_d2 = 1.0 / (Delta ** 2)
    num_cells = N * N

    rows = []
    cols = []
    vals = []

    # Diagonal starts with local macroscopic absorption
    diag = Ea_map.astype(float).copy()

    if N > 1:
        # 1. Interior horizontal faces: between (i, j) and (i, j+1)
        D_horiz = harmonic_mean(D_map[:, :-1], D_map[:, 1:]) * inv_d2
        idx_left = (np.arange(N)[:, None] * N + np.arange(N - 1)[None, :]).ravel()
        idx_right = idx_left + 1
        d_h = D_horiz.ravel()

        rows.extend([idx_left, idx_right])
        cols.extend([idx_right, idx_left])
        vals.extend([-d_h, -d_h])

        diag[:, :-1] += D_horiz
        diag[:, 1:] += D_horiz

        # 2. Interior vertical faces: between (i, j) and (i+1, j)
        D_vert = harmonic_mean(D_map[:-1, :], D_map[1:, :]) * inv_d2
        idx_top = (np.arange(N - 1)[:, None] * N + np.arange(N)[None, :]).ravel()
        idx_bot = idx_top + N
        d_v = D_vert.ravel()

        rows.extend([idx_top, idx_bot])
        cols.extend([idx_bot, idx_top])
        vals.extend([-d_v, -d_v])

        diag[:-1, :] += D_vert
        diag[1:, :] += D_vert

    # 3. Outer boundary faces
    bc_key = bc.strip().lower()
    if bc_key == "dirichlet":
        # Ghost-cell zero-flux extrapolation adds 2 * D_cell / Delta^2 per boundary face
        diag[:, 0] += 2.0 * D_map[:, 0] * inv_d2    # Left boundary
        diag[:, -1] += 2.0 * D_map[:, -1] * inv_d2  # Right boundary
        diag[0, :] += 2.0 * D_map[0, :] * inv_d2    # Top boundary
        diag[-1, :] += 2.0 * D_map[-1, :] * inv_d2  # Bottom boundary
    elif bc_key == "neumann":
        # Zero-current reflective faces contribute 0 to leakage
        pass
    else:
        raise ValueError(f"Unsupported bc '{bc}'. Choose 'dirichlet' or 'neumann'.")

    # 4. Append cell diagonals and convert to CSC for sparse LU factorization
    idx_diag = np.arange(num_cells)
    rows.append(idx_diag)
    cols.append(idx_diag)
    vals.append(diag.ravel())

    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(num_cells, num_cells),
    ).tocsc()
    return A


def solve_eigenvalue(
    D_map: np.ndarray,
    Ea_map: np.ndarray,
    Ef_map: np.ndarray,
    side_length: float,
    bc: str = DEFAULT_BC,
    tol_k: float = DEFAULT_TOL_K,
    tol_phi: float = DEFAULT_TOL_PHI,
    max_iter: int = DEFAULT_MAX_ITER,
    initial_phi: np.ndarray | None = None,
) -> dict:
    """
    Solve A * phi = (1 / k) * F * phi via power iteration with a pre-factorized
    sparse LU decomposition of A.

    Returns a dictionary containing:
        - k_eff           : converged effective multiplication factor
        - phi             : 2D normalized scalar flux (max(phi) == 1.0)
        - converged       : bool indicating whether both stopping criteria were met
        - iterations      : total number of power iterations executed
        - dominance_ratio : final estimate of k_2 / k_1 from consecutive flux norms
        - history         : dict of NumPy arrays logging per-iteration diagnostics
    """
    N = D_map.shape[0]
    num_cells = N * N
    Ef_flat = Ef_map.astype(float).ravel()

    if np.all(Ef_flat <= 0.0):
        raise ValueError("Grid contains no fissionable material (nu_Sigma_f == 0 everywhere).")

    # Assemble operator A once and pre-factorize with sparse LU
    A = assemble_diffusion_matrix(D_map, Ea_map, side_length, bc=bc)
    lu = splu(A)

    # Initialize flux and eigenvalue
    if initial_phi is None:
        phi = np.ones(num_cells, dtype=float)
    else:
        phi = np.asarray(initial_phi, dtype=float).ravel().copy()
        if phi.size != num_cells:
            raise ValueError(f"initial_phi size {phi.size} does not match grid size {num_cells}.")
        phi /= np.max(np.abs(phi))

    k_old = 1.0

    k_hist = []
    diff_k_hist = []
    rel_diff_k_hist = []
    diff_phi_inf_hist = []
    diff_phi_l2_hist = []
    rho_hist = []

    prev_diff_phi_l2 = None
    converged = False

    for _ in range(max_iter):
        # Fission source vector b = (1 / k_old) * nu_Sigma_f * phi
        b = (Ef_flat / k_old) * phi

        # Fast back-substitution using pre-factorized sparse LU
        phi_new = lu.solve(b)

        # Update k_eff from ratio of total neutron production rates
        prod_new = float(np.sum(Ef_flat * phi_new))
        prod_old = float(np.sum(Ef_flat * phi))
        k_new = k_old * (prod_new / prod_old)

        # Normalize flux peak to 1.0
        phi_new = phi_new / np.max(phi_new)

        # Compute iteration errors
        diff_k = abs(k_new - k_old)
        rel_diff_k = diff_k / abs(k_new)
        phi_delta = phi_new - phi
        diff_phi_inf = float(np.max(np.abs(phi_delta)))
        diff_phi_l2 = float(np.linalg.norm(phi_delta))

        # Estimate dominance ratio rho = ||dphi^(m)||_2 / ||dphi^(m-1)||_2
        if prev_diff_phi_l2 is not None and prev_diff_phi_l2 > 0.0:
            rho = diff_phi_l2 / prev_diff_phi_l2
        else:
            rho = np.nan

        k_hist.append(k_new)
        diff_k_hist.append(diff_k)
        rel_diff_k_hist.append(rel_diff_k)
        diff_phi_inf_hist.append(diff_phi_inf)
        diff_phi_l2_hist.append(diff_phi_l2)
        rho_hist.append(rho)

        prev_diff_phi_l2 = diff_phi_l2
        phi = phi_new
        k_old = k_new

        if diff_k < tol_k and diff_phi_inf < tol_phi:
            converged = True
            break

    return {
        "k_eff": k_old,
        "phi": phi.reshape((N, N)),
        "converged": converged,
        "iterations": len(k_hist),
        "dominance_ratio": rho_hist[-1] if rho_hist else np.nan,
        "history": {
            "k": np.array(k_hist),
            "diff_k": np.array(diff_k_hist),
            "rel_diff_k": np.array(rel_diff_k_hist),
            "diff_phi_inf": np.array(diff_phi_inf_hist),
            "diff_phi_l2": np.array(diff_phi_l2_hist),
            "rho": np.array(rho_hist),
        },
    }


def solve_from_material_ids(
    material_id_map: np.ndarray,
    side_length: float,
    reflector_type: str = "water",
    **solver_kwargs,
) -> dict:
    """
    Convenience wrapper: build (D, Sigma_a, nu_Sigma_f) arrays from a binary
    material map and reflector choice ('water' or 'graphite'), then solve.
    """
    D_map, Ea_map, Ef_map = build_material_arrays(
        material_id_map, reflector_type=reflector_type
    )
    return solve_eigenvalue(
        D_map, Ea_map, Ef_map, side_length=side_length, **solver_kwargs
    )