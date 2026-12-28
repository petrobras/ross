"""Reynolds equation: assembly, banded Cholesky and the cavitation LCP.

Weak form on a :class:`~ross.bearings.film.mesh.StructuredMesh` (polar shown;
Cartesian replaces ``omega`` by ``U`` and drops the metric)::

    int F2 (dp/dr dw/dr + r^-2 dp/dtheta dw/dtheta) dA
        = int omega (h - F1/F0) dw/dtheta dA - int hdot w dA

with ``dA = r dr dtheta``. For an isoviscous laminar film ``F2 = h^3/(12 mu)``
and ``h - F1/F0 = h/2``. The film coefficients are evaluated at the Gauss
points from nodal ``h`` and nodal fluidity ``1/mu``. The matrix is symmetric
positive definite (the Couette term is on the right-hand side), assembled in
lower band storage and factorised with LAPACK ``dpbtrf``.

Pressures are gauge. Dirichlet values are set per named edge; an edge given
``None`` is natural (zero flux). Cavitation is the discrete Swift-Stieber
condition, the linear complementarity problem ``p >= p_cav``,
``A p - f >= 0``, ``(p - p_cav)(A p - f) = 0``, solved by the primal-dual
active-set method (Hintermueller, Ito and Kunisch 2002): each iteration
factorises ``A`` on the inactive set and solves once.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import lapack

from ross.bearings.film import _kernels
from ross.bearings.film.loops import ConvergenceRecord, count_factorization
from ross.bearings.film.mesh import EDGES

__all__ = [
    "BandedCholesky",
    "FilmCoefficients",
    "ReynoldsProblem",
    "ReynoldsSolution",
    "laminar_coefficients",
    "generalized_forces",
    "solve_lcp",
    "projected_sor",
]


class BandedCholesky:
    """Cholesky factor of a symmetric positive definite band matrix.

    Parameters
    ----------
    band : numpy.ndarray
        ``(n, kd + 1)`` lower band storage, ``band[j, i - j] = A[i, j]``. It
        is not modified.

    Examples
    --------
    >>> import numpy as np
    >>> band = np.array([[4.0, 1.0], [4.0, 1.0], [4.0, 0.0]])  # tridiagonal 1, 4, 1
    >>> x = BandedCholesky(band).solve(np.array([5.0, 6.0, 5.0]))
    >>> np.round(x, 12).tolist()
    [1.0, 1.0, 1.0]
    """

    def __init__(self, band):
        ab = np.array(band, dtype=float, order="C").T  # Fortran-ordered (kd+1, n)
        c, info = lapack.dpbtrf(ab, lower=1, overwrite_ab=1)
        count_factorization("reynolds")
        if info != 0:
            raise np.linalg.LinAlgError(
                f"band matrix is not positive definite (dpbtrf info {info}); "
                "check the film thickness and the boundary conditions"
            )
        self._c = c
        self.n = c.shape[1]

    def solve(self, b):
        """Solve ``A x = b``.

        Parameters
        ----------
        b : array_like
            ``(n,)`` or ``(n, k)`` right-hand side(s).

        Returns
        -------
        numpy.ndarray
            Solution, same shape as ``b``.
        """
        b = np.asarray(b, dtype=float)
        rhs = b.reshape(self.n, -1)
        x, info = lapack.dpbtrs(self._c, rhs, lower=1)
        if info != 0:
            raise np.linalg.LinAlgError(f"dpbtrs failed (info {info})")
        return x.reshape(b.shape)


@dataclass(frozen=True)
class FilmCoefficients:
    """Film coefficients at the Gauss points (``n_elements x 4`` each).

    Parameters
    ----------
    h : numpy.ndarray
        Film thickness, m.
    flow : numpy.ndarray
        Pressure-flow coefficient ``F2``, m^3/(Pa s).
    couette : numpy.ndarray
        Couette thickness ``h - F1/F0``, m.
    dflow_dh : numpy.ndarray
        ``dF2/dh`` at frozen viscosity, ``3 F2 / h``.
    dcouette_dh : numpy.ndarray
        ``d(h - F1/F0)/dh`` at frozen viscosity, ``(h - F1/F0) / h``.
    F0 : numpy.ndarray, optional
        ``F0 = int_0^h dy / mu_e``, m/(Pa s) (``h / mu`` for a laminar
        film); needed by the shear and dissipation of the energy equation.
    """

    h: np.ndarray
    flow: np.ndarray
    couette: np.ndarray
    dflow_dh: np.ndarray
    dcouette_dh: np.ndarray
    F0: np.ndarray = None


def laminar_coefficients(mesh, h, viscosity):
    """Laminar film coefficients from nodal film thickness and viscosity.

    ``F2 = h^3 / (12 mu)`` and ``h - F1/F0 = h/2`` at the Gauss points, with
    ``h`` and the fluidity ``1/mu`` interpolated from the nodes (or taken at
    the element centroid for ``quadrature="centroid"``).

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh.
    h : array_like
        Film thickness, m: ``(n_nodes,)`` nodal values (interpolated with the
        film-coefficient interpolation) or ``(n_elements, 4)`` values at the
        coefficient points (for example an element-constant step film).
    viscosity : float or array_like
        Dynamic viscosity, Pa*s, scalar or ``(n_nodes,)``.

    Returns
    -------
    FilmCoefficients
        Coefficients at the Gauss points.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.rectangle(1.0, 1.0, 2, 2)
    >>> c = laminar_coefficients(mesh, np.full(4, 1e-4), 0.01)
    >>> round(float(c.flow[0, 0] * 12 * 0.01 / 1e-12), 12), round(float(c.couette[0, 0]), 12)
    (1.0, 5e-05)
    """
    h = np.asarray(h, dtype=float)
    if h.shape == (mesh.n_elements, 4):
        hg = np.array(h)
    else:
        hg = mesh.to_gauss(h, coefficient=True)
    if not np.all(hg > 0.0):
        raise ValueError(
            "the film thickness must be positive at every quadrature point "
            f"(minimum {np.nanmin(hg):.3e} m)"
        )
    mu = np.asarray(viscosity, dtype=float)
    if mu.ndim == 0:
        if not mu > 0.0:
            raise ValueError("viscosity must be positive")
        fluidity = np.full_like(hg, 1.0 / float(mu))
    else:
        if not np.all(mu > 0.0):
            raise ValueError("viscosity must be positive")
        fluidity = mesh.to_gauss(1.0 / mu, coefficient=True)
    flow = hg**3 * fluidity / 12.0
    couette = 0.5 * hg
    return FilmCoefficients(
        h=hg,
        flow=flow,
        couette=couette,
        dflow_dh=3.0 * flow / hg,
        dcouette_dh=np.full_like(hg, 0.5),
        F0=hg * fluidity,
    )


def generalized_forces(load_vectors, p, reference_pressure=0.0):
    """Generalised forces ``Q = S^T (p - p_ref)``.

    Parameters
    ----------
    load_vectors : array_like
        ``(n_nodes, m)`` load vectors ``S = M Phi``.
    p : array_like
        ``(n_nodes,)`` gauge pressure, Pa.
    reference_pressure : float, optional
        Pressure acting on the back of both surfaces (housing), Pa. Default 0.

    Returns
    -------
    numpy.ndarray
        ``(m,)`` forces (load, moments) of the pressure above ``p_ref``.

    Examples
    --------
    >>> import numpy as np
    >>> generalized_forces(np.ones((2, 1)), np.array([3.0, 5.0]), 1.0).tolist()
    [6.0]
    """
    return np.asarray(load_vectors).T @ (np.asarray(p) - reference_pressure)


@dataclass
class ReynoldsSolution:
    """Pressure solution of one film state.

    Parameters
    ----------
    p : numpy.ndarray
        ``(n_nodes,)`` gauge pressure, Pa.
    inactive : numpy.ndarray
        Boolean mask of the unknown nodes that are not cavitated.
    cavitated : numpy.ndarray
        Boolean mask of the cavitated (active-constraint) nodes.
    fixed : numpy.ndarray
        Boolean mask of the nodes held fixed (Dirichlet and cavitated).
    factor : BandedCholesky
        Factor of the matrix restricted to ``inactive``; perturbation solves
        reuse it.
    band : numpy.ndarray
        Unrestricted Reynolds matrix (lower band).
    rhs : numpy.ndarray
        Unrestricted right-hand side.
    coefficients : FilmCoefficients
        Film coefficients of this state.
    multiplier : numpy.ndarray
        ``A p - f`` (non-negative on cavitated nodes at convergence).
    record : ConvergenceRecord
        Active-set record (residual history: number of set changes).
    """

    p: np.ndarray
    inactive: np.ndarray
    cavitated: np.ndarray
    fixed: np.ndarray
    factor: BandedCholesky
    band: np.ndarray
    rhs: np.ndarray
    coefficients: FilmCoefficients
    multiplier: np.ndarray
    record: ConvergenceRecord

    @property
    def converged(self):
        """Whether the active-set iteration converged."""
        return self.record.converged

    @property
    def iterations(self):
        """Number of active-set iterations (factorisations)."""
        return self.record.iterations


def solve_lcp(
    band,
    rhs,
    dirichlet,
    dirichlet_values,
    lower=None,
    initial_cavitated=None,
    max_iterations=50,
):
    """Solve ``A p = f`` with Dirichlet nodes and the bound ``p >= lower``.

    Primal-dual active set: a node leaves the inactive set when its pressure
    falls below ``lower`` and re-enters when its multiplier ``(A p - f)_i``
    becomes negative. Each iteration is one banded factorisation.

    Parameters
    ----------
    band : numpy.ndarray
        ``(n, kd + 1)`` lower band of the symmetric positive definite matrix.
    rhs : numpy.ndarray
        ``(n,)`` right-hand side.
    dirichlet : numpy.ndarray
        Boolean mask of Dirichlet nodes.
    dirichlet_values : numpy.ndarray
        ``(n,)`` values used on the Dirichlet nodes.
    lower : float, optional
        Lower bound (cavitation pressure). None solves the plain linear
        problem.
    initial_cavitated : numpy.ndarray, optional
        Boolean mask of nodes assumed cavitated at the start (warm start).
    max_iterations : int, optional
        Active-set iteration cap. Default is 50.

    Returns
    -------
    p : numpy.ndarray
        Solution.
    cavitated : numpy.ndarray
        Boolean mask of the nodes at the bound.
    factor : BandedCholesky
        Factor on the final inactive set.
    multiplier : numpy.ndarray
        ``A p - f``.
    record : ConvergenceRecord
        Iteration record.

    Examples
    --------
    >>> import numpy as np
    >>> band = np.array([[2.0, -1.0], [2.0, -1.0], [2.0, 0.0]])
    >>> d = np.zeros(3, bool)
    >>> p, cav, _, _, rec = solve_lcp(band, np.array([1.0, -4.0, 1.0]), d, np.zeros(3), 0.0)
    >>> p.round(12).tolist(), cav.tolist(), rec.converged
    ([0.5, 0.0, 0.5], [False, True, False], True)
    """
    n = rhs.shape[0]
    dirichlet = np.asarray(dirichlet, dtype=bool)
    free = ~dirichlet
    if lower is None:
        cavitated = np.zeros(n, dtype=bool)
    elif initial_cavitated is None:
        cavitated = np.zeros(n, dtype=bool)
    else:
        cavitated = np.asarray(initial_cavitated, dtype=bool) & free
    record = ConvergenceRecord("lcp")
    p = factor = multiplier = None
    for it in range(1, max_iterations + 1):
        fixed = dirichlet | cavitated
        values = np.where(dirichlet, dirichlet_values, 0.0)
        if lower is not None:
            values = np.where(cavitated, lower, values)
        r = rhs - _kernels.band_matvec(band, values)
        r[fixed] = 0.0
        factor = BandedCholesky(_kernels.restrict_band(band, fixed))
        p = factor.solve(r) + values
        multiplier = _kernels.band_matvec(band, p) - rhs
        record.iterations = it
        if lower is None:
            record.residual_history.append(0.0)
            record.converged, record.reason = True, "converged"
            break
        if not np.all(np.isfinite(p)):
            record.residual_history.append(float("nan"))
            record.reason = "nan"
            break
        new = free & ((cavitated & (multiplier > 0.0)) | (~cavitated & (p < lower)))
        changes = int(np.count_nonzero(new != cavitated))
        record.residual_history.append(float(changes))
        if changes == 0:
            record.converged, record.reason = True, "converged"
            break
        cavitated = new
    else:
        record.reason = "max_iterations"
    return p, cavitated, factor, multiplier, record


def projected_sor(
    band,
    rhs,
    dirichlet,
    dirichlet_values,
    lower,
    relaxation=1.8,
    tol=1e-14,
    max_sweeps=200_000,
):
    """Reference LCP solver by projected SOR (Christopherson 1941; Cryer 1971).

    Used to verify :func:`solve_lcp`; much slower.

    Parameters
    ----------
    band : numpy.ndarray
        ``(n, kd + 1)`` lower band of the matrix.
    rhs : numpy.ndarray
        ``(n,)`` right-hand side.
    dirichlet : numpy.ndarray
        Boolean mask of Dirichlet nodes.
    dirichlet_values : numpy.ndarray
        ``(n,)`` values on the Dirichlet nodes.
    lower : float
        Lower bound.
    relaxation : float, optional
        Over-relaxation factor. Default is 1.8.
    tol : float, optional
        Stop when the largest update is below ``tol`` times ``max |p|``.
        Default is 1e-14.
    max_sweeps : int, optional
        Sweep cap. Default is 200000.

    Returns
    -------
    p : numpy.ndarray
        Solution.
    sweeps : int
        Sweeps performed.
    """
    x0 = np.where(dirichlet, dirichlet_values, max(lower, 0.0)).astype(float)
    return _kernels.projected_sor(
        np.ascontiguousarray(band),
        np.ascontiguousarray(rhs, dtype=float),
        np.ascontiguousarray(dirichlet, dtype=np.bool_),
        float(lower),
        x0,
        float(relaxation),
        float(tol),
        int(max_sweeps),
    )


class ReynoldsProblem:
    """Reynolds problem of one film: mesh, speed and boundary conditions.

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh.
    speed : float
        Surface speed: rad/s for polar meshes (surface velocity ``omega r``),
        m/s for Cartesian meshes. The surface moves toward increasing ``s2``.
    boundary : dict, optional
        Gauge pressure (Pa) per edge ``inner``, ``outer``, ``leading``,
        ``trailing``; ``None`` makes the edge natural (zero flux). Missing
        edges are Dirichlet at 0. Corner nodes take the ``leading`` or
        ``trailing`` value when that edge is Dirichlet.
    cavitation_pressure : float or None, optional
        Gauge cavitation pressure, Pa, at most the smallest Dirichlet value.
        None solves without cavitation (the pressure may go negative).
        Default is 0.
    max_iterations : int, optional
        Active-set iteration cap. Default is 50.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.rectangle(0.05, 0.05, 9, 9)
    >>> problem = ReynoldsProblem(mesh, speed=10.0)
    >>> h = 100e-6 - 50e-6 * mesh.s2_nodes / 0.05   # converging slider
    >>> sol = problem.solve(h, 0.03)
    >>> sol.converged, bool(sol.p.max() > 0), int(sol.cavitated.sum())
    (True, True, 0)
    """

    def __init__(
        self, mesh, speed, boundary=None, cavitation_pressure=0.0, max_iterations=50
    ):
        self.mesh = mesh
        self.speed = float(speed)
        values = dict.fromkeys(EDGES, 0.0)
        if boundary is not None:
            unknown = set(boundary) - set(EDGES)
            if unknown:
                raise ValueError(
                    f"unknown edges {sorted(unknown)}; legal: {list(EDGES)}"
                )
            values.update(boundary)
        self.boundary = dict(values)
        dirichlet = np.zeros(mesh.n_nodes, dtype=bool)
        dvalues = np.zeros(mesh.n_nodes)
        for edge in ("inner", "outer", "leading", "trailing"):
            v = values[edge]
            if v is None:
                continue
            mask = mesh.edges[edge]
            dirichlet |= mask
            dvalues[mask] = float(v)
        if not dirichlet.any():
            raise ValueError("at least one edge must have a Dirichlet pressure")
        self.dirichlet = dirichlet
        self.dirichlet_values = dvalues
        given = [float(v) for v in values.values() if v is not None]
        if cavitation_pressure is not None and cavitation_pressure > min(given):
            raise ValueError(
                f"cavitation_pressure ({cavitation_pressure}) must not exceed the "
                f"boundary pressures (minimum {min(given)})"
            )
        self.cavitation_pressure = cavitation_pressure
        self.max_iterations = int(max_iterations)
        for arr in (self.dirichlet, self.dirichlet_values):
            arr.flags.writeable = False

    def assemble(self, coefficients, hdot=None):
        """Reynolds matrix and right-hand side of a film state.

        Parameters
        ----------
        coefficients : FilmCoefficients
            Film coefficients at the Gauss points.
        hdot : array_like, optional
            Squeeze velocity ``dh/dt`` (m/s): ``(n_nodes,)`` nodal values
            (interpolated bilinearly) or ``(n_elements, 4)`` Gauss-point
            values. Default is None (steady).

        Returns
        -------
        band : numpy.ndarray
            Lower band of the matrix.
        rhs : numpy.ndarray
            Right-hand side.
        """
        m = self.mesh
        band = _kernels.assemble_band(
            m.conn, m.stiffness_kernel, coefficients.flow, m.half_bandwidth, m.n_nodes
        )
        rhs = self.speed * _kernels.assemble_vector(
            m.conn, m.couette_kernel, coefficients.couette, m.n_nodes
        )
        if hdot is not None:
            hdot = np.asarray(hdot, dtype=float)
            hdot_g = m.to_gauss(hdot) if hdot.ndim == 1 else np.ascontiguousarray(hdot)
            rhs -= _kernels.assemble_vector(m.conn, m.source_kernel, hdot_g, m.n_nodes)
        return band, rhs

    def solve(self, h, viscosity, hdot=None, initial_cavitated=None):
        """Solve the Reynolds problem for nodal ``h`` and viscosity.

        Parameters
        ----------
        h : array_like
            Film thickness, m: ``(n_nodes,)`` nodal values or
            ``(n_elements, 4)`` values at the coefficient points (see
            :func:`laminar_coefficients`).
        viscosity : float, array_like or object
            Dynamic viscosity, Pa*s, scalar or ``(n_nodes,)``; or an object
            with a method ``coefficients(mesh, h)`` returning
            :class:`FilmCoefficients` (for example a
            :class:`~ross.bearings.film.columns.TurbulentFilm`).
        hdot : array_like, optional
            Squeeze velocity, see :meth:`assemble`.
        initial_cavitated : numpy.ndarray, optional
            Cavitated-node mask of a previous solution (warm start).

        Returns
        -------
        ReynoldsSolution
            Pressure, active set and factor.
        """
        if hasattr(viscosity, "coefficients"):
            coefficients = viscosity.coefficients(self.mesh, h)
        else:
            coefficients = laminar_coefficients(self.mesh, h, viscosity)
        return self.solve_coefficients(coefficients, hdot, initial_cavitated)

    def solve_coefficients(self, coefficients, hdot=None, initial_cavitated=None):
        """Solve the Reynolds problem for given film coefficients.

        Parameters
        ----------
        coefficients : FilmCoefficients
            Film coefficients at the Gauss points.
        hdot : array_like, optional
            Squeeze velocity, see :meth:`assemble`.
        initial_cavitated : numpy.ndarray, optional
            Cavitated-node mask of a previous solution (warm start).

        Returns
        -------
        ReynoldsSolution
            Pressure, active set and factor.
        """
        band, rhs = self.assemble(coefficients, hdot)
        p, cav, factor, multiplier, record = solve_lcp(
            band,
            rhs,
            self.dirichlet,
            self.dirichlet_values,
            self.cavitation_pressure,
            initial_cavitated,
            self.max_iterations,
        )
        fixed = self.dirichlet | cav
        return ReynoldsSolution(
            p=p,
            inactive=~fixed,
            cavitated=cav,
            fixed=fixed,
            factor=factor,
            band=band,
            rhs=rhs,
            coefficients=coefficients,
            multiplier=multiplier,
            record=record,
        )
