r"""
solver.py
=========
2D cell-centered finite-volume discretization and instrumented power iteration
solver for the steady-state one-group neutron diffusion $k$-eigenvalue problem:

    $$-\nabla \cdot \big(D(x, y)\nabla\varphi(x, y)\big) + \Sigma_a(x, y)\varphi(x, y)
      = \frac{1}{k}\,\nu\Sigma_f(x, y)\varphi(x, y)$$

Numerical Architecture
----------------------
1. **Cell-Centered Finite Volume (FV) Discretization:**
   Integrates the neutron balance over each square cell $(i, j)$ of width
   $\Delta = a / N$, yielding a symmetric positive-definite 5-point sparse
   diffusion-absorption operator $A \in \mathbb{R}^{N^2 \times N^2}$.
2. **Heterogeneous Interface Continuity:**
   Evaluates face diffusion coefficients via the harmonic mean
   $D_{P,Q} = \frac{2 D_P D_Q}{D_P + D_Q}$, enforcing exact continuity of
   normal neutron current $J = -D\nabla\varphi$ across step jumps between
   fuel and reflector cells.
3. **Pre-Factorized Sparse-LU Power Iteration:**
   Because the material cross-sections and grid geometry remain fixed during
   an eigenvalue solve, $A$ is factored *once* via SuperLU (`scipy.sparse.linalg.splu`).
   Each fission generation then executes a fast sparse triangular solve
   $\boldsymbol{\phi}^{(m+1)} = A^{-1}\!\left(\frac{1}{k^{(m)}} F \boldsymbol{\phi}^{(m)}\right)$,
   updates $k_{\text{eff}}$ from total fission neutron production, tracks the
   dominance ratio $\rho^{(m)} = \|\Delta\boldsymbol{\phi}^{(m)}\|_2 / \|\Delta\boldsymbol{\phi}^{(m-1)}\|_2$,
   and terminates when both $|\Delta k| < \text{tol}_k$ and $\|\Delta\boldsymbol{\phi}\|_\infty < \text{tol}_\phi$.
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
    Map a 2D integer material ID grid (0 = reflector, 1 = fuel) to macroscopic
    one-group cross-section arrays $(D, \Sigma_a, \nu\Sigma_f)$.

    Args:
        material_id_map: 2D array of shape (N, N) containing only `REFLECTOR_ID` (0)
            and `FUEL_ID` (1).
        reflector_type: Reflector material key (`"water"` or `"graphite"`).

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]:
            - `D_map`: Diffusion coefficient $D(x, y)$ [cm], shape (N, N).
            - `Ea_map`: Macroscopic absorption cross-section $\Sigma_a(x, y)$ [$\text{cm}^{-1}$], shape (N, N).
            - `Ef_map`: Neutron production cross-section $\nu\Sigma_f(x, y)$ [$\text{cm}^{-1}$], shape (N, N).

    Raises:
        ValueError: If `material_id_map` is not 2D or contains unrecognized IDs.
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

    # Broadcast scalar material constants onto the 2D finite-volume grid
    D_map = np.where(mat_ids == FUEL_ID, fuel["D"], refl["D"]).astype(float)
    Ea_map = np.where(mat_ids == FUEL_ID, fuel["Sigma_a"], refl["Sigma_a"]).astype(float)
    Ef_map = np.where(mat_ids == FUEL_ID, fuel["nu_Sigma_f"], refl["nu_Sigma_f"]).astype(float)
    return D_map, Ea_map, Ef_map


def harmonic_mean(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    r"""
    Compute the harmonic-mean diffusion coefficient across an interior cell face:

        $$D_{P,Q} = \frac{2 D_P D_Q}{D_P + D_Q}$$

    Derived by equating one-sided diffusive currents $-D_P \frac{\varphi_f - \varphi_P}{\Delta/2}$
    and $-D_Q \frac{\varphi_Q - \varphi_f}{\Delta/2}$ at the shared face $f$ and
    eliminating the unknown face flux $\varphi_f$, this weighting preserves exact
    normal current continuity across abrupt fuel–reflector material interfaces.

    Args:
        d1: Diffusion coefficients [cm] on one side of each interior face.
        d2: Diffusion coefficients [cm] on the opposite side of each interior face.

    Returns:
        np.ndarray: Effective face diffusion coefficients [cm].
    """
    return 2.0 * d1 * d2 / (d1 + d2)


def assemble_diffusion_matrix(
    D_map: np.ndarray,
    Ea_map: np.ndarray,
    side_length: float,
    bc: str = DEFAULT_BC,
) -> csc_matrix:
    r"""
    Assemble the sparse 2D cell-centered finite-volume diffusion-absorption matrix $A$.

    Dividing the integrated cell balance by cell area $\Delta^2$ gives, for each
    cell $P = (i, j)$ with row-major linear index $p = i N + j$:

        $$\sum_{Q \in \mathcal{N}(P)} \frac{D_{P,Q}}{\Delta^2}(\varphi_P - \varphi_Q)
          + L_{\text{bc}, P}\,\varphi_P + \Sigma_{a, P}\varphi_P
          = \frac{1}{k}\nu\Sigma_{f, P}\varphi_P$$

    Boundary Conditions:
        - `'dirichlet'` ($\varphi = 0$ on $\partial\Omega$): The distance from a
          boundary cell center to the domain edge is $\Delta / 2$, so zero-flux
          extrapolation contributes $L_{\text{bc}} = +\frac{2 D_P}{\Delta^2}$ per
          outer boundary face.
        - `'neumann'` ($\nabla\varphi \cdot \mathbf{n} = 0$): Zero net leakage
          across reflective boundaries ($L_{\text{bc}} = 0$).

    Args:
        D_map: 2D array of cell diffusion coefficients $D$ [cm], shape (N, N).
        Ea_map: 2D array of cell absorption cross-sections $\Sigma_a$ [$\text{cm}^{-1}$], shape (N, N).
        side_length: Physical side length $a$ [cm] of the square domain.
        bc: Outer boundary condition (`"dirichlet"` or `"neumann"`).

    Returns:
        csc_matrix: Sparse $(N^2 \times N^2)$ symmetric positive-definite matrix $A$
            in Compressed Sparse Column format ready for `scipy.sparse.linalg.splu`.

    Raises:
        ValueError: If grids are non-square/mismatched, `side_length <= 0`, or `bc` is invalid.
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

    # COO triplet buffers (row index, col index, entry value)
    rows = []
    cols = []
    vals = []

    # Diagonal starts with local macroscopic removal/absorption Sigma_a
    diag = Ea_map.astype(float).copy()

    if N > 1:
        # 1. Interior horizontal (east-west) faces between (i, j) and (i, j + 1)
        D_horiz = harmonic_mean(D_map[:, :-1], D_map[:, 1:]) * inv_d2
        idx_left = (np.arange(N)[:, None] * N + np.arange(N - 1)[None, :]).ravel()
        idx_right = idx_left + 1
        d_h = D_horiz.ravel()

        # Symmetric off-diagonal couplings (-D_{P,Q} / Delta^2)
        rows.extend([idx_left, idx_right])
        cols.extend([idx_right, idx_left])
        vals.extend([-d_h, -d_h])

        # Outward leakage contributions to both adjacent cell diagonals
        diag[:, :-1] += D_horiz
        diag[:, 1:] += D_horiz

        # 2. Interior vertical (north-south) faces between (i, j) and (i + 1, j)
        D_vert = harmonic_mean(D_map[:-1, :], D_map[1:, :]) * inv_d2
        idx_top = (np.arange(N - 1)[:, None] * N + np.arange(N)[None, :]).ravel()
        idx_bot = idx_top + N
        d_v = D_vert.ravel()

        # Symmetric off-diagonal couplings (-D_{P,Q} / Delta^2)
        rows.extend([idx_top, idx_bot])
        cols.extend([idx_bot, idx_top])
        vals.extend([-d_v, -d_v])

        # Outward leakage contributions to both adjacent cell diagonals
        diag[:-1, :] += D_vert
        diag[1:, :] += D_vert

    # 3. Outer domain boundary faces
    bc_key = bc.strip().lower()
    if bc_key == "dirichlet":
        # Half-cell distance (Delta / 2) to zero-flux boundary adds +2 * D / Delta^2
        # Corner cells naturally receive contributions from two outer edges
        diag[:, 0] += 2.0 * D_map[:, 0] * inv_d2    # Left boundary (x = 0)
        diag[:, -1] += 2.0 * D_map[:, -1] * inv_d2  # Right boundary (x = a)
        diag[0, :] += 2.0 * D_map[0, :] * inv_d2    # Top boundary (y = a)
        diag[-1, :] += 2.0 * D_map[-1, :] * inv_d2  # Bottom boundary (y = 0)
    elif bc_key == "neumann":
        # Zero-current reflective faces have zero net diffusive leakage
        pass
    else:
        raise ValueError(f"Unsupported bc '{bc}'. Choose 'dirichlet' or 'neumann'.")

    # 4. Append main diagonal entries and convert COO triplets to CSC format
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
    r"""
    Solve the generalized matrix eigenvalue problem $A\boldsymbol{\phi} = \frac{1}{k} F\boldsymbol{\phi}$
    via fission-source power iteration with a pre-factorized sparse LU solver.

    At generation $m$:
        1. Compute fission source $\mathbf{b}^{(m)} = \frac{1}{k^{(m)}} F \boldsymbol{\phi}^{(m)}$.
        2. Solve $A\tilde{\boldsymbol{\phi}}^{(m+1)} = \mathbf{b}^{(m)}$ via sparse LU back-substitution.
        3. Update $k^{(m+1)} = k^{(m)} \frac{\sum_p \nu\Sigma_{f,p}\tilde{\phi}_p^{(m+1)}}{\sum_p \nu\Sigma_{f,p}\phi_p^{(m)}}$.
        4. Normalize $\boldsymbol{\phi}^{(m+1)} = \tilde{\boldsymbol{\phi}}^{(m+1)} / \max_p \tilde{\phi}_p^{(m+1)}$.
        5. Estimate dominance ratio $\rho^{(m+1)} = \|\boldsymbol{\phi}^{(m+1)} - \boldsymbol{\phi}^{(m)}\|_2 / \|\boldsymbol{\phi}^{(m)} - \boldsymbol{\phi}^{(m-1)}\|_2$.

    Args:
        D_map: 2D cell diffusion coefficient array [cm], shape (N, N).
        Ea_map: 2D cell absorption cross-section array [$\text{cm}^{-1}$], shape (N, N).
        Ef_map: 2D cell neutron production cross-section array [$\text{cm}^{-1}$], shape (N, N).
        side_length: Physical side length $a$ [cm] of the square domain.
        bc: Outer boundary condition (`"dirichlet"` or `"neumann"`).
        tol_k: Absolute eigenvalue convergence tolerance $|\Delta k| < \text{tol}_k$.
        tol_phi: Infinity-norm flux convergence tolerance $\|\Delta\boldsymbol{\phi}\|_\infty < \text{tol}_\phi$.
        max_iter: Maximum allowed power iterations before terminating.
        initial_phi: Optional initial flux guess (N, N) or flattened $(N^2,)$; defaults to uniform 1.0.

    Returns:
        dict: Dictionary containing:
            - `k_eff` (float): Converged effective multiplication factor $k_{\text{eff}}$.
            - `phi` (np.ndarray): 2D peak-normalized fundamental scalar flux ($\max\phi = 1.0$), shape (N, N).
            - `converged` (bool): True if both `tol_k` and `tol_phi` were satisfied within `max_iter`.
            - `iterations` (int): Total power iterations executed.
            - `dominance_ratio` (float): Final estimate of $\rho = k_2 / k_1$.
            - `history` (dict): Per-iteration NumPy arrays (`k`, `diff_k`, `rel_diff_k`,
              `diff_phi_inf`, `diff_phi_l2`, `rho`).

    Raises:
        ValueError: If `Ef_map` has no fissionable cells or `initial_phi` size mismatches $N^2$.
    """
    N = D_map.shape[0]
    num_cells = N * N
    Ef_flat = Ef_map.astype(float).ravel()

    if np.all(Ef_flat <= 0.0):
        raise ValueError("Grid contains no fissionable material (nu_Sigma_f == 0 everywhere).")

    # Assemble operator A once and pre-factorize via SuperLU (amortized over all iterations)
    A = assemble_diffusion_matrix(D_map, Ea_map, side_length, bc=bc)
    lu = splu(A)

    # Initialize positive fundamental-mode guess and starting eigenvalue k^(0) = 1.0
    if initial_phi is None:
        phi = np.ones(num_cells, dtype=float)
    else:
        phi = np.asarray(initial_phi, dtype=float).ravel().copy()
        if phi.size != num_cells:
            raise ValueError(f"initial_phi size {phi.size} does not match grid size {num_cells}.")
        phi /= np.max(np.abs(phi))

    k_old = 1.0

    # Diagnostic history buffers for iterative convergence and dominance ratio analysis
    k_hist = []
    diff_k_hist = []
    rel_diff_k_hist = []
    diff_phi_inf_hist = []
    diff_phi_l2_hist = []
    rho_hist = []

    prev_diff_phi_l2 = None
    converged = False

    for _ in range(max_iter):
        # 1. Construct fission neutron source vector b = (1 / k_old) * nu_Sigma_f * phi
        b = (Ef_flat / k_old) * phi

        # 2. Solve A * phi_new = b using pre-computed sparse LU factors
        phi_new = lu.solve(b)

        # 3. Update k_eff from the ratio of total fission neutron production rates
        #    (cell area Delta^2 cancels between numerator and denominator)
        prod_new = float(np.sum(Ef_flat * phi_new))
        prod_old = float(np.sum(Ef_flat * phi))
        k_new = k_old * (prod_new / prod_old)

        # 4. Normalize peak scalar flux to unity to prevent overflow/underflow
        phi_new = phi_new / np.max(phi_new)

        # 5. Compute step residuals and asymptotic dominance ratio estimate
        diff_k = abs(k_new - k_old)
        rel_diff_k = diff_k / abs(k_new)
        phi_delta = phi_new - phi
        diff_phi_inf = float(np.max(np.abs(phi_delta)))
        diff_phi_l2 = float(np.linalg.norm(phi_delta))

        # Ratio of consecutive L2 flux step norms converges to dominance ratio rho = k_2 / k_1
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

        # Require BOTH eigenvalue and flux norms to satisfy tolerances before stopping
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
    Convenience wrapper to solve the 2D diffusion eigenvalue problem directly from
    a binary material ID map and reflector selection.

    Args:
        material_id_map: 2D array of shape (N, N) with values in {0, 1}.
        side_length: Physical side length $a$ [cm] of the square domain.
        reflector_type: Reflector material key (`"water"` or `"graphite"`).
        **solver_kwargs: Optional keyword arguments forwarded to `solve_eigenvalue`
            (e.g., `bc`, `tol_k`, `tol_phi`, `max_iter`, `initial_phi`).

    Returns:
        dict: Output dictionary from `solve_eigenvalue`.
    """
    D_map, Ea_map, Ef_map = build_material_arrays(
        material_id_map, reflector_type=reflector_type
    )
    return solve_eigenvalue(
        D_map, Ea_map, Ef_map, side_length=side_length, **solver_kwargs
    )