"""Discrete-consistent perturbation of a Reynolds solution.

For a film ``h = sum_j c_j phi_j + ...`` with the nodal basis ``Phi`` and the
generalised forces ``Q = S^T (p - p_ref)``, ``S = M Phi``, the factor of the
converged inactive-set matrix gives, for each basis function ``phi_j``:

    stiffness RHS:  b_j = df/dc_j - (dA/dc_j) p0
    squeeze RHS:    m_j = -M Phi_j = -S_j

both held at zero on Dirichlet and cavitated nodes. With ``dp_j = A^-1 b_j``
and ``dpc_j = A^-1 m_j``:

    K3_ij = -S_i^T dp_j      (-K3 is the exact Jacobian dQ/dc)
    C3_ij = -S_i^T dpc_j     (= S^T A^-1 S, exactly symmetric)

The viscosity is frozen in the normalised cross-film coordinate, so
``dF2/dh = 3 F2 / h`` and ``d(h - F1/F0)/dh = (h - F1/F0) / h`` (Lund 1964;
Klit and Lund 1986). The incompressible film is frequency independent: the
complex response to ``c_j = e^{i w t}`` is ``dp_j + i w dpc_j``.

Deformable surface (TEHD coefficients). When the film surface deflects with
the pressure, ``dh = Phi_j + C_p dp`` with a compliance ``C_p``
(``n_nodes x n_nodes``, quasi-static: no inertia of the bending), the
linearised Reynolds equation at the whirl frequency ``w`` reads, with the
dense film operator ``L = df/dh - (dA/dh) p0`` (:func:`film_operator`, so that
``b_j = L Phi_j``)::

    (A - (L - i w M) C_p) dp = (L - i w M) Phi_j

which is frequency dependent. Its expansion to first order in ``i w``,
``dp = dp_k + i w dpc``, gives the stiffness and damping that this module
returns::

    (A - L C_p) dp_k = L Phi_j
    (A - L C_p) dpc  = -M Phi_j - M C_p dp_k

(the second term is the squeeze of the deflection velocity). Both share the
dense matrix ``A - L C_p`` (one dense LU per pad; the banded factor of ``A``
is reused for ``A^-1 L C_p``). ``C3`` is then no longer exactly symmetric.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from ross.bearings.film import _kernels
from ross.bearings.film.loops import count_factorization

__all__ = ["Perturbation", "perturbation", "film_operator"]


@dataclass(frozen=True)
class Perturbation:
    """Perturbation solution of one film state in a basis ``Phi``.

    Parameters
    ----------
    stiffness : numpy.ndarray
        ``(m, m)`` matrix ``K3 = -dQ/dc``.
    damping : numpy.ndarray
        ``(m, m)`` matrix ``C3 = -dQ/d(dc/dt)``, symmetric.
    dp_stiffness : numpy.ndarray
        ``(n_nodes, m)`` pressure derivatives ``dp/dc_j``.
    dp_damping : numpy.ndarray
        ``(n_nodes, m)`` pressure derivatives ``dp/d(dc_j/dt)``.
    """

    stiffness: np.ndarray
    damping: np.ndarray
    dp_stiffness: np.ndarray
    dp_damping: np.ndarray

    @property
    def jacobian(self):
        """Newton Jacobian ``dQ/dc = -K3``."""
        return -self.stiffness


def film_operator(problem, solution):
    """Dense operator ``L = df/dh - (dA/dh) p0`` on nodal film perturbations.

    Column ``b`` is the stiffness right-hand side of a unit film change at
    node ``b``; :func:`perturbation` uses ``L Phi_j``. Rows of the fixed
    (Dirichlet and cavitated) nodes are zero.

    Parameters
    ----------
    problem : ReynoldsProblem
        The problem that produced ``solution``.
    solution : ReynoldsSolution
        Converged film state.

    Returns
    -------
    numpy.ndarray
        ``(n_nodes, n_nodes)``.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> from ross.bearings.film.reynolds import ReynoldsProblem
    >>> mesh = StructuredMesh.sector(0.05, 0.1, 0.8, 7, 9)
    >>> Phi = mesh.basis((0.075, 0.48))
    >>> problem = ReynoldsProblem(mesh, speed=300.0)
    >>> sol = problem.solve(Phi @ np.array([50e-6, -1e-4, 0.0]), 0.03)
    >>> L = film_operator(problem, sol)
    >>> pert = perturbation(problem, sol, Phi)
    >>> bool(np.allclose(sol.factor.solve(L @ Phi), pert.dp_stiffness, rtol=1e-10, atol=0.0))
    True
    """
    mesh = problem.mesh
    coef = solution.coefficients
    L = _kernels.film_operator(
        mesh.conn,
        mesh.couette_kernel,
        mesh.stiffness_kernel,
        np.ascontiguousarray(mesh.coefficient_interpolation, dtype=float),
        np.ascontiguousarray(coef.dcouette_dh, dtype=float),
        np.ascontiguousarray(coef.dflow_dh, dtype=float),
        np.ascontiguousarray(solution.p, dtype=float),
        float(problem.speed),
        mesh.n_nodes,
    )
    L[solution.fixed] = 0.0
    return L


def perturbation(
    problem, solution, basis, load_vectors=None, compliance=None, damping=True
):
    """Stiffness and damping matrices of a film state in a nodal basis.

    Parameters
    ----------
    problem : ReynoldsProblem
        The problem that produced ``solution``.
    solution : ReynoldsSolution
        Converged film state (its factor and inactive set are reused).
    basis : array_like
        ``(n_nodes, m)`` nodal values ``Phi`` of the basis functions
        (``dh/dc_j`` at the nodes).
    load_vectors : array_like, optional
        ``(n_nodes, m)`` ``S = M Phi``; computed when not given.
    compliance : array_like, optional
        ``(n_nodes, n_nodes)`` compliance ``C_p`` of a deformable film
        surface, m/Pa: the film follows the pressure perturbation,
        ``dh = Phi_j + C_p dp`` (TEHD coefficients, see the module
        docstring). Default None (rigid surface).
    damping : bool, optional
        Solve the squeeze right-hand sides. False returns ``damping`` and
        ``dp_damping`` as None (a Newton iterate needs only the Jacobian
        ``-K3``). Default is True.

    Returns
    -------
    Perturbation
        ``K3``, ``C3`` and the pressure derivatives.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> from ross.bearings.film.reynolds import ReynoldsProblem
    >>> mesh = StructuredMesh.sector(0.05, 0.1, 0.8, 7, 9)
    >>> Phi = mesh.basis((0.075, 0.48))
    >>> h = Phi @ np.array([50e-6, -1e-4, 0.0])
    >>> problem = ReynoldsProblem(mesh, speed=300.0)
    >>> pert = perturbation(problem, problem.solve(h, 0.03), Phi)
    >>> bool(np.allclose(pert.damping, pert.damping.T, rtol=1e-12, atol=0.0))
    True
    >>> bool(pert.stiffness[0, 0] > 0 and pert.damping[0, 0] > 0)
    True
    """
    mesh = problem.mesh
    Phi = np.asarray(basis, dtype=float).reshape(mesh.n_nodes, -1)
    S = (
        mesh.load_vectors(Phi)
        if load_vectors is None
        else np.asarray(load_vectors, dtype=float)
    )
    coef = solution.coefficients
    fixed = solution.fixed
    m = Phi.shape[1]
    B = np.empty((mesh.n_nodes, m))
    for j in range(m):
        phi_g = mesh.to_gauss(np.ascontiguousarray(Phi[:, j]), coefficient=True)
        df = problem.speed * _kernels.assemble_vector(
            mesh.conn, mesh.couette_kernel, coef.dcouette_dh * phi_g, mesh.n_nodes
        )
        dAp = _kernels.apply_elements(
            mesh.conn, mesh.stiffness_kernel, coef.dflow_dh * phi_g, solution.p
        )
        B[:, j] = df - dAp
    B[fixed] = 0.0
    if not damping and compliance is None:
        dp = solution.factor.solve(B)
        dp[fixed] = 0.0
        return Perturbation(
            stiffness=-S.T @ dp, damping=None, dp_stiffness=dp, dp_damping=None
        )
    Sr = -S.copy()
    Sr[fixed] = 0.0
    # stiffness and squeeze right-hand sides in one triangular solve
    X = solution.factor.solve(np.hstack([B, Sr]))
    X[fixed] = 0.0
    dp, dpc = X[:, :m], X[:, m:]
    if compliance is not None:
        Cp = np.asarray(compliance, dtype=float)
        if Cp.shape != (mesh.n_nodes, mesh.n_nodes):
            raise ValueError(
                f"compliance must be ({mesh.n_nodes}, {mesh.n_nodes}), got {Cp.shape}"
            )
        L = film_operator(problem, solution)
        # (A - L C_p) dp = A (I - A^-1 L C_p) dp: banded solves, one dense LU
        X = solution.factor.solve(L @ Cp)
        X[fixed] = 0.0
        lu = lu_factor(np.eye(mesh.n_nodes) - X, check_finite=False)
        count_factorization("dense")
        dp = lu_solve(lu, dp, check_finite=False)
        dp[fixed] = 0.0
        rhs = -mesh.mass_matvec(Cp @ dp)
        rhs[fixed] = 0.0
        dpc = lu_solve(lu, dpc + solution.factor.solve(rhs), check_finite=False)
        dpc[fixed] = 0.0
    K3 = -S.T @ dp
    C3 = -S.T @ dpc
    return Perturbation(stiffness=K3, damping=C3, dp_stiffness=dp, dp_damping=dpc)
