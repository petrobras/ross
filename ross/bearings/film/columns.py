"""Cross-film columns: generalised Reynolds coefficients and turbulence.

With an effective (laminar plus eddy) viscosity ``mu_e(y)`` across the film,
``y = 0`` on the stationary pad and ``y = h`` on the moving surface, the
generalised Reynolds equation (Dowson 1962; Safar and Szeri 1974) uses

    F0 = int_0^h dy / mu_e,   F1 = int_0^h y dy / mu_e,
    F2 = int_0^h y (y - F1/F0) dy / mu_e,

with the pressure-flow coefficient ``F2``, the Couette thickness
``h - F1/F0`` and the shear stress, linear across the film for any
``mu_e``::

    tau(y) = grad p (y - F1/F0) + U / F0 e_U.

A laminar film has ``F0 = h/mu``, ``F2 = h^3/(12 mu)`` and ``h - F1/F0 = h/2``.

**Turbulence.** The eddy viscosity is Reichardt's (1951),
``eps/nu = kappa (y+ - delta tanh(y+/delta))`` with ``kappa = 0.4`` and
``delta = 8.8`` (:data:`REICHARDT_KAPPA`, :data:`REICHARDT_DELTA`; the
journal engine passes the same constants to its kernels), with ``y`` measured from the nearer
wall and the wall unit of the column: ``y+ = y sqrt(rho tau_*) / mu`` with
``tau_* = sqrt((|tau_pad|^2 + |tau_collar|^2) / 2)``, the rms of the two wall
shear stresses. (With the shear of each wall in its own ``y+``, as the journal
engine does, the eddy viscosity near a wall vanishes where that wall's shear
reverses, at ``h^2 |grad p| / (mu U)`` about 2 at the trailing edge and in the
inlet region, and the column has two solutions there: ``mu F0 / h`` jumps by up
to 0.47 between them, and the outer fixed point stalls. The rms shear equals
the wall shear of Couette and of Poiseuille flow and makes the column a smooth,
unique function of ``Re`` and the pressure gradient.) The effective viscosity is ``mu_e = mu (1 + s eps/nu)`` with the
per-node blend ``s = (Re - Re_l) / (Re_t - Re_l)`` clipped to ``[0, 1]`` on
the local ``Re = rho U h / mu`` (``U = omega r``); a node with
``Re <= Re_l`` is laminar (``s = 0``, closed-form coefficients).

Each node has its own column. The wall shears depend on ``F0`` and ``F1``,
which depend on the eddy viscosity, so a column is a small fixed point in
two unknowns (``F1/F0`` stays ``h/2`` for a viscosity symmetric across the
film, which is the case here; the kernel is general), solved per node in numba (damped iteration with secant
acceleration, started from the turbulent Couette column of the node or from
a previous state). In wall units the column depends only on ``Re``, the blend
and the scaled pressure gradient ``h^2 grad p / (mu U)``. The integrals use
Gauss-Legendre points on each side of the mid-plane (the eddy viscosity has a
kink there), 16 per side by default; they are exact for a uniform viscosity.
Against 400 points per side, 16 per side are within 5e-5 on ``F0`` and ``F2``
up to ``Re = 5000`` and 0.35 % at ``Re = 20000``.

The columns enter the Reynolds problem through nodal factors that are frozen
in the normalised coordinate ``y/h`` (Lund 1964)::

    F0 = g0 h / mu,   h - F1/F0 = a h,   F2 = g2 h^3 / (12 mu)

(``g0 = 1``, ``a = 1/2``, ``g2 = 1`` laminar), interpolated to the Gauss points
with the nodal fluidity like the laminar coefficients, so
``dF2/dh = 3 F2/h`` and ``d(h - F1/F0)/dh = (h - F1/F0)/h`` hold exactly and
the Newton Jacobian and the perturbation of
:mod:`ross.bearings.film.perturb` stay discrete-consistent at frozen
factors. The factors are updated by an outer fixed point (the thrust
solver). A film whose nodes are all laminar returns
:func:`~ross.bearings.film.reynolds.laminar_coefficients` itself, so a
laminar film is computed by the same code path as with turbulence off.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

from ross.bearings.film import _kernels
from ross.bearings.film.reynolds import FilmCoefficients, laminar_coefficients
from ross.bearings.film.turbulence import (
    REICHARDT_DELTA,
    REICHARDT_KAPPA,
    TURBULENT_PRANDTL,
)

__all__ = [
    "REICHARDT_KAPPA",
    "REICHARDT_DELTA",
    "TURBULENT_PRANDTL",
    "COLUMN_POINTS",
    "reichardt",
    "blend_factor",
    "column_points",
    "column_integrals",
    "wall_shear",
    "solve_column",
    "nodal_gradient",
    "TurbulentFilm",
    "turbulent_film",
    "eddy_viscosity_profile",
    "fluidity_moments",
    "ColumnFilm",
]

#: Default number of cross-film points per column (half on each side).
COLUMN_POINTS = 32


def reichardt(y_plus, kappa=REICHARDT_KAPPA, delta=REICHARDT_DELTA):
    """Reichardt eddy viscosity ``eps/nu = kappa (y+ - delta tanh(y+/delta))``.

    Parameters
    ----------
    y_plus : float or array_like
        Wall distance in wall units, ``>= 0``.
    kappa : float, optional
        Von Karman constant. Default is 0.4.
    delta : float, optional
        Sublayer constant. Default is 8.8.

    Returns
    -------
    float or numpy.ndarray
        Eddy viscosity over the molecular kinematic viscosity.

    Examples
    --------
    >>> round(float(reichardt(8.8)), 9)  # 0.4 * 8.8 * (1 - tanh(1))
    0.839188571
    >>> float(reichardt(0.0))
    0.0
    """
    y = np.asarray(y_plus, dtype=float)
    eps = kappa * (y - delta * np.tanh(y / delta))
    return eps if eps.ndim else float(eps)


def blend_factor(reynolds, re_laminar, re_turbulent):
    """Per-node laminar-turbulent blend ``s``, linear in ``Re``.

    Parameters
    ----------
    reynolds : float or array_like
        Local Reynolds number ``rho U h / mu``.
    re_laminar : float
        At or below it the film is laminar (``s = 0``).
    re_turbulent : float
        At or above it the film is fully turbulent (``s = 1``).

    Returns
    -------
    float or numpy.ndarray
        Blend in ``[0, 1]``.

    Examples
    --------
    >>> blend_factor([500.0, 750.0, 1000.0, 2000.0], 500.0, 1000.0).tolist()
    [0.0, 0.5, 1.0, 1.0]
    """
    if not re_laminar < re_turbulent:
        raise ValueError("re_laminar must be smaller than re_turbulent")
    re = np.asarray(reynolds, dtype=float)
    s = np.clip((re - re_laminar) / (re_turbulent - re_laminar), 0.0, 1.0)
    s = np.where(re <= re_laminar, 0.0, s)  # Re == re_laminar is laminar (B15)
    return s if s.ndim else float(s)


def column_points(n_points=COLUMN_POINTS, split=0.5):
    """Gauss-Legendre points across the film, half on each side of ``split``.

    Parameters
    ----------
    n_points : int, optional
        Total number of points (even). Default is 32.
    split : float, optional
        Normalised position ``y/h`` that separates the two sides. Default 0.5.

    Returns
    -------
    eta : numpy.ndarray
        Normalised positions ``y/h`` in ``(0, 1)``, increasing.
    weights : numpy.ndarray
        Quadrature weights on ``[0, 1]`` (they sum to 1).

    Examples
    --------
    >>> eta, w = column_points(4)
    >>> round(float(w.sum()), 15), bool(np.all(np.diff(eta) > 0))
    (1.0, True)
    """
    n = int(n_points)
    if n < 2 or n % 2:
        raise ValueError("n_points must be an even number >= 2")
    if not 0.0 < split < 1.0:
        raise ValueError("split must be in (0, 1)")
    t, w = np.polynomial.legendre.leggauss(n // 2)
    t, w = 0.5 * (t + 1.0), 0.5 * w
    eta = np.concatenate([split * t, split + (1.0 - split) * t])
    weights = np.concatenate([split * w, (1.0 - split) * w])
    return eta, weights


def column_integrals(h, eta, weights, effective_viscosity):
    """Cross-film integrals ``F0``, ``F1``, ``F2`` of one column.

    Parameters
    ----------
    h : float
        Film thickness, m.
    eta : array_like
        Normalised positions ``y/h`` of the quadrature points.
    weights : array_like
        Quadrature weights on ``[0, 1]``.
    effective_viscosity : float or array_like
        ``mu_e`` at the points, Pa*s.

    Returns
    -------
    F0 : float
        ``int dy / mu_e``, m/(Pa*s).
    F1 : float
        ``int y dy / mu_e``, m^2/(Pa*s).
    F2 : float
        ``int y (y - F1/F0) dy / mu_e``, m^3/(Pa*s).

    Examples
    --------
    >>> eta, w = column_points(8)
    >>> F0, F1, F2 = column_integrals(1e-4, eta, w, 0.02)
    >>> round(F2 * 12 * 0.02 / 1e-12, 12), round(F1 / F0 / 1e-4, 12)
    (1.0, 0.5)
    """
    eta = np.asarray(eta, dtype=float)
    f = np.broadcast_to(1.0 / np.asarray(effective_viscosity, dtype=float), eta.shape)
    w = np.asarray(weights, dtype=float)
    I0 = float(w @ f)
    I1 = float(w @ (eta * f))
    ybar = I1 / I0
    I2c = float(w @ ((eta - ybar) ** 2 * f))
    return h * I0, h**2 * I1, h**3 * I2c


def wall_shear(h, F0, F1, surface_velocity, grad_r, grad_t):
    """Shear stress vectors on the pad (``y = 0``) and on the moving surface (``y = h``).

    Parameters
    ----------
    h : float
        Film thickness, m.
    F0, F1 : float
        Cross-film integrals of the column.
    surface_velocity : float
        Speed of the moving surface ``U``, m/s (along the second coordinate).
    grad_r, grad_t : float
        Pressure gradient across and along the motion, Pa/m.

    Returns
    -------
    pad, collar : numpy.ndarray
        ``(2,)`` shear stresses ``mu_e du/dy`` (across, along), Pa.

    Examples
    --------
    >>> pad, collar = wall_shear(1e-4, 1e-4 / 0.02, 0.5e-8 / 0.02, 10.0, 0.0, 0.0)
    >>> float(pad[1]), float(collar[1])  # mu U / h on both walls
    (2000.0, 2000.0)
    """
    ybar = F1 / F0
    couette = surface_velocity / F0
    pad = np.array([-grad_r * ybar, -grad_t * ybar + couette])
    collar = np.array([grad_r * (h - ybar), grad_t * (h - ybar) + couette])
    return pad, collar


# ---------------------------------------------------------------------------
# compiled column kernel (dimensionless: h = mu = U = 1, rho = Re)


@njit(cache=True)
def _column_map(e1, i0, re, gt, gr, blend, t, w, kappa, delta, out):
    """One evaluation of the column map; writes ``(I0, I1, I2c, e1_new, i0_new)``."""
    inv = 1.0 / i0
    tp_t = -gt * e1 + inv
    tp_r = -gr * e1
    tc_t = gt * (1.0 - e1) + inv
    tc_r = gr * (1.0 - e1)
    # friction velocity of the rms wall shear (see the module notes)
    tau = np.sqrt(0.5 * (tp_t * tp_t + tp_r * tp_r + tc_t * tc_t + tc_r * tc_r))
    a = np.sqrt(re * tau)
    b = a
    es = 0.5
    I0 = 0.0
    I1 = 0.0
    I2 = 0.0
    n = t.shape[0]
    for side in range(2):
        for k in range(n):
            if side == 0:
                eta = es * t[k]
                wk = es * w[k]
                yp = eta * a
            else:
                eta = 1.0 - (1.0 - es) * t[k]
                wk = (1.0 - es) * w[k]
                yp = (1.0 - eta) * b
            f = 1.0 / (1.0 + blend * kappa * (yp - delta * np.tanh(yp / delta)))
            I0 += wk * f
            I1 += wk * eta * f
            I2 += wk * eta * eta * f
    out[0] = I0
    out[1] = I1
    out[2] = I2 - I1 * I1 / I0
    out[3] = I1 / I0
    out[4] = I0


@njit(cache=True)
def _column_solve(
    e1,
    i0,
    re,
    gt,
    gr,
    blend,
    t,
    w,
    kappa,
    delta,
    rtol,
    max_iterations,
    relax,
    accel,
    out,
):
    """Damped fixed point of one column from ``(e1, i0)``; returns (iterations, converged)."""
    fp_e = 0.0
    fp_i = 0.0
    xp_e = 0.0
    xp_i = 0.0
    nprev = np.inf
    have = False
    for it in range(1, max_iterations + 1):
        _column_map(e1, i0, re, gt, gr, blend, t, w, kappa, delta, out)
        f_e = out[3] - e1
        f_i = out[4] - i0
        nrm = max(abs(f_e), abs(f_i) / i0)
        if not np.isfinite(nrm):
            return it, False
        if nrm < rtol:
            return it, True
        ne = e1 + relax * f_e
        ni = i0 + relax * f_i
        if accel and have and nrm < nprev:
            df_e = f_e - fp_e
            df_i = f_i - fp_i
            dd = df_e * df_e + df_i * df_i
            if dd > 0.0:
                gam = (df_e * f_e + df_i * f_i) / dd
                ae = ne - gam * (e1 - xp_e + relax * df_e)
                ai = ni - gam * (i0 - xp_i + relax * df_i)
                if 0.0 < ae < 1.0 and ai > 0.0:
                    ne = ae
                    ni = ai
        if not (0.0 < ne < 1.0 and ni > 0.0):
            ne = e1 + 0.25 * f_e
            ni = i0 + 0.25 * f_i
            if not (0.0 < ne < 1.0 and ni > 0.0):
                return it, False
        fp_e = f_e
        fp_i = f_i
        xp_e = e1
        xp_i = i0
        nprev = nrm
        have = True
        e1 = ne
        i0 = ni
    return max_iterations, False


@njit(cache=True)
def _columns(
    re,
    gt,
    gr,
    blend,
    e1_0,
    i0_0,
    t,
    w,
    kappa,
    delta,
    rtol,
    max_iterations,
    g0,
    a,
    g2,
    its,
    ok,
):
    """Columns of every node (laminar nodes get the closed form)."""
    out = np.zeros(5)
    for i in range(re.shape[0]):
        if not blend[i] > 0.0:
            g0[i] = 1.0
            a[i] = 0.5
            g2[i] = 1.0
            its[i] = 0
            ok[i] = True
            continue
        total = 0
        e1 = e1_0[i]
        i0 = i0_0[i]
        warm = np.isfinite(e1) and np.isfinite(i0) and 0.0 < e1 < 1.0 and i0 > 0.0
        conv = False
        if warm:
            n_it, conv = _column_solve(
                e1,
                i0,
                re[i],
                gt[i],
                gr[i],
                blend[i],
                t,
                w,
                kappa,
                delta,
                rtol,
                max_iterations,
                0.5,
                True,
                out,
            )
            total += n_it
        if not conv:
            # turbulent Couette column of the node, then the full column
            n_it, c_ok = _column_solve(
                0.5,
                1.0,
                re[i],
                0.0,
                0.0,
                blend[i],
                t,
                w,
                kappa,
                delta,
                rtol,
                max_iterations,
                0.5,
                True,
                out,
            )
            total += n_it
            ce, ci = out[3], out[4]
            if not c_ok:
                ce, ci = 0.5, 1.0
            n_it, conv = _column_solve(
                ce,
                ci,
                re[i],
                gt[i],
                gr[i],
                blend[i],
                t,
                w,
                kappa,
                delta,
                rtol,
                max_iterations,
                0.5,
                True,
                out,
            )
            total += n_it
            if not conv:
                n_it, conv = _column_solve(
                    ce,
                    ci,
                    re[i],
                    gt[i],
                    gr[i],
                    blend[i],
                    t,
                    w,
                    kappa,
                    delta,
                    rtol,
                    2 * max_iterations,
                    0.25,
                    False,
                    out,
                )
                total += n_it
        g0[i] = out[0]
        a[i] = 1.0 - out[1] / out[0]
        g2[i] = 12.0 * out[2]
        its[i] = total
        ok[i] = conv


def solve_column(
    reynolds,
    pressure_gradient=(0.0, 0.0),
    blend=1.0,
    n_points=COLUMN_POINTS,
    kappa=REICHARDT_KAPPA,
    delta=REICHARDT_DELTA,
    rtol=1e-10,
    max_iterations=200,
):
    """Self-consistent turbulent column in film units.

    Parameters
    ----------
    reynolds : float
        Local Reynolds number ``rho U h / mu``.
    pressure_gradient : tuple of float, optional
        Scaled gradient ``h^2 grad p / (mu U)`` along and across the motion.
        Default (0, 0) (Couette flow).
    blend : float, optional
        Laminar-turbulent blend ``s`` in ``[0, 1]``. Default is 1.
    n_points : int, optional
        Cross-film points (even). Default is 32.
    kappa, delta : float, optional
        Reichardt constants. Defaults 0.4, 8.8.
    rtol : float, optional
        Tolerance of the column fixed point. Default is 1e-10.
    max_iterations : int, optional
        Iteration cap. Default is 200.

    Returns
    -------
    dict
        ``g0`` (``mu F0 / h``), ``couette`` (``(h - F1/F0)/h``), ``g2``
        (``12 mu F2 / h^3``), ``iterations``, ``converged``.

    Examples
    --------
    >>> col = solve_column(1000.0)
    >>> round(col["couette"], 12), col["converged"], bool(col["g2"] < 1.0)
    (0.5, True, True)
    >>> solve_column(1000.0, blend=0.0)["g2"]
    1.0
    """
    t, w = np.polynomial.legendre.leggauss(int(n_points) // 2)
    t = np.ascontiguousarray(0.5 * (t + 1.0))
    w = np.ascontiguousarray(0.5 * w)
    arr = lambda v: np.array([float(v)])  # noqa: E731
    g0, a, g2 = np.empty(1), np.empty(1), np.empty(1)
    its, ok = np.empty(1, dtype=np.int64), np.empty(1, dtype=np.bool_)
    _columns(
        arr(reynolds),
        arr(pressure_gradient[0]),
        arr(pressure_gradient[1]),
        arr(blend),
        arr(np.nan),
        arr(np.nan),
        t,
        w,
        float(kappa),
        float(delta),
        float(rtol),
        int(max_iterations),
        g0,
        a,
        g2,
        its,
        ok,
    )
    return {
        "g0": float(g0[0]),
        "couette": float(a[0]),
        "g2": float(g2[0]),
        "iterations": int(its[0]),
        "converged": bool(ok[0]),
    }


def nodal_gradient(mesh, p):
    """Physical pressure gradient at the nodes (lumped L2 recovery).

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh.
    p : array_like
        ``(n_nodes,)`` pressure, Pa.

    Returns
    -------
    numpy.ndarray
        ``(n_nodes, 2)``: across the motion (``dp/dr`` on a polar mesh) and
        along it (``r^-1 dp/dtheta``), Pa/m. Exact for a linear field.

    Examples
    --------
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.rectangle(1.0, 2.0, 3, 4)
    >>> g = nodal_gradient(mesh, 3.0 * mesh.s1_nodes - 2.0 * mesh.s2_nodes)
    >>> np.allclose(g, [3.0, -2.0])
    True
    """
    grad = _kernels.gauss_gradient(
        mesh.conn,
        mesh.gradient_s1,
        mesh.gradient_s2,
        np.ascontiguousarray(p, dtype=float),
    )
    lumped = _kernels.assemble_vector(
        mesh.conn, mesh.source_kernel, np.ones((mesh.n_elements, 4)), mesh.n_nodes
    )
    out = np.empty((mesh.n_nodes, 2))
    out[:, 0] = _kernels.assemble_vector(
        mesh.conn, mesh.source_kernel, np.ascontiguousarray(grad[:, :, 0]), mesh.n_nodes
    )
    out[:, 1] = _kernels.assemble_vector(
        mesh.conn,
        mesh.source_kernel,
        np.ascontiguousarray(mesh.metric_s2 * grad[:, :, 1]),
        mesh.n_nodes,
    )
    return out / lumped[:, None]


@dataclass(frozen=True)
class TurbulentFilm:
    """Film viscosity with frozen cross-film factors (laminar plus eddy).

    Passed in place of the viscosity to
    :meth:`~ross.bearings.film.reynolds.ReynoldsProblem.solve`, it gives the
    film coefficients ``F0 = g0 h / mu``, ``h - F1/F0 = a h`` and
    ``F2 = g2 h^3 / (12 mu)`` with the nodal factors frozen.

    Parameters
    ----------
    viscosity : float or numpy.ndarray
        Laminar (molecular) viscosity, Pa*s, scalar or ``(n_nodes,)``.
    g0 : numpy.ndarray, optional
        ``(n_nodes,)`` shear factor ``mu F0 / h`` (1 laminar).
    couette : numpy.ndarray, optional
        ``(n_nodes,)`` Couette factor ``(h - F1/F0) / h`` (1/2 laminar).
    g2 : numpy.ndarray, optional
        ``(n_nodes,)`` flow factor ``12 mu F2 / h^3`` (1 laminar).
    turbulent : numpy.ndarray, optional
        ``(n_nodes,)`` mask of the nodes above ``re_laminar``. None (default)
        means every node is laminar.
    reynolds : numpy.ndarray, optional
        ``(n_nodes,)`` local Reynolds numbers of the state that produced the
        factors.
    converged : bool, optional
        Whether every column converged. Default True.
    iterations : int, optional
        Largest number of column iterations over the nodes. Default 0.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.rectangle(1.0, 1.0, 3, 3)
    >>> film = TurbulentFilm.laminar(0.02, mesh.n_nodes)
    >>> c = film.coefficients(mesh, np.full(mesh.n_nodes, 1e-4))
    >>> bool(np.array_equal(c.flow, laminar_coefficients(mesh, np.full(9, 1e-4), 0.02).flow))
    True
    """

    viscosity: object
    g0: np.ndarray = None
    couette: np.ndarray = None
    g2: np.ndarray = None
    turbulent: np.ndarray = None
    reynolds: np.ndarray = None
    converged: bool = True
    iterations: int = 0

    @classmethod
    def laminar(cls, viscosity, n_nodes):
        """Laminar film (every factor at its laminar value).

        Parameters
        ----------
        viscosity : float or array_like
            Viscosity, Pa*s.
        n_nodes : int
            Number of film nodes.

        Returns
        -------
        TurbulentFilm
        """
        n = int(n_nodes)
        return cls(
            viscosity=viscosity,
            g0=np.ones(n),
            couette=np.full(n, 0.5),
            g2=np.ones(n),
            turbulent=np.zeros(n, dtype=bool),
            reynolds=np.zeros(n),
        )

    @property
    def is_laminar(self):
        """Whether every node is laminar."""
        return self.turbulent is None or not np.any(self.turbulent)

    @property
    def turbulent_fraction(self):
        """Fraction of the nodes above ``re_laminar``."""
        return 0.0 if self.turbulent is None else float(np.mean(self.turbulent))

    @property
    def state(self):
        """Factors as one vector ``(g0, couette, g2)`` (the outer fixed point)."""
        return np.concatenate([self.g0, self.couette, self.g2])

    def with_state(self, state):
        """Same film with the factors of a state vector.

        Parameters
        ----------
        state : array_like
            ``(3 n_nodes,)`` vector ``(g0, couette, g2)``.

        Returns
        -------
        TurbulentFilm
        """
        x = np.asarray(state, dtype=float)
        n = x.size // 3
        g0, a, g2 = x[:n].copy(), x[n : 2 * n].copy(), x[2 * n :].copy()
        lam = (g0 == 1.0) & (a == 0.5) & (g2 == 1.0)
        return TurbulentFilm(
            viscosity=self.viscosity,
            g0=g0,
            couette=a,
            g2=g2,
            turbulent=~lam,
            reynolds=self.reynolds,
            converged=self.converged,
            iterations=self.iterations,
        )

    def coefficients(self, mesh, h):
        """Film coefficients at the Gauss points with the factors frozen.

        Parameters
        ----------
        mesh : StructuredMesh
            Film mesh.
        h : array_like
            Film thickness, m, nodal or ``(n_elements, 4)`` (see
            :func:`~ross.bearings.film.reynolds.laminar_coefficients`).

        Returns
        -------
        FilmCoefficients
            ``laminar_coefficients`` itself when every node is laminar.
        """
        if self.is_laminar:
            return laminar_coefficients(mesh, h, self.viscosity)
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
        mu = np.broadcast_to(np.asarray(self.viscosity, dtype=float), (mesh.n_nodes,))
        if not np.all(mu > 0.0):
            raise ValueError("viscosity must be positive")
        flow = hg**3 * mesh.to_gauss(self.g2 / mu, coefficient=True) / 12.0
        couette = hg * mesh.to_gauss(self.couette, coefficient=True)
        F0 = hg * mesh.to_gauss(self.g0 / mu, coefficient=True)
        return FilmCoefficients(
            h=hg,
            flow=flow,
            couette=couette,
            dflow_dh=3.0 * flow / hg,
            dcouette_dh=couette / hg,
            F0=F0,
        )


def turbulent_film(
    mesh,
    h,
    p,
    viscosity,
    density,
    speed,
    re_laminar,
    re_turbulent,
    initial=None,
    n_points=COLUMN_POINTS,
    kappa=REICHARDT_KAPPA,
    delta=REICHARDT_DELTA,
    rtol=1e-10,
    max_iterations=200,
):
    """Turbulent columns of every node of a film state.

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh.
    h : array_like
        ``(n_nodes,)`` film thickness, m.
    p : array_like
        ``(n_nodes,)`` pressure, Pa.
    viscosity : float or array_like
        Molecular viscosity, Pa*s, scalar or nodal.
    density : float or array_like
        Density, kg/m^3, scalar or nodal.
    speed : float
        Surface speed (rad/s on a polar mesh, m/s on a Cartesian one).
    re_laminar, re_turbulent : float
        Limits of the per-node blend.
    initial : TurbulentFilm, optional
        Previous columns; their factors start the column iterations.
    n_points : int, optional
        Cross-film points per column. Default is 32.
    kappa, delta : float, optional
        Reichardt constants. Defaults 0.4, 8.8.
    rtol : float, optional
        Column tolerance. Default is 1e-10.
    max_iterations : int, optional
        Column iteration cap. Default is 200.

    Returns
    -------
    TurbulentFilm
        Factors, turbulent-node mask, local Reynolds numbers, convergence.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.sector(0.1, 0.2, 0.8, 5, 7)
    >>> h = np.full(mesh.n_nodes, 100e-6)
    >>> film = turbulent_film(mesh, h, np.zeros(mesh.n_nodes), 0.005, 860.0, 600.0, 500.0, 1000.0)
    >>> bool(film.turbulent.all()), bool(np.all(film.g2 < 1.0)), film.converged
    (True, True, True)
    """
    n = mesh.n_nodes
    h = np.broadcast_to(np.asarray(h, dtype=float), (n,))
    mu = np.broadcast_to(np.asarray(viscosity, dtype=float), (n,))
    rho = np.broadcast_to(np.asarray(density, dtype=float), (n,))
    U = speed * (mesh.s1_nodes if mesh.coordinates == "polar" else np.ones(n))
    U = np.abs(U)
    re = rho * U * h / mu
    s = np.asarray(blend_factor(re, re_laminar, re_turbulent), dtype=float).reshape(n)
    turbulent = s > 0.0
    if not turbulent.any():
        film = TurbulentFilm.laminar(viscosity, n)
        return TurbulentFilm(
            viscosity=viscosity,
            g0=film.g0,
            couette=film.couette,
            g2=film.g2,
            turbulent=film.turbulent,
            reynolds=re,
        )
    grad = nodal_gradient(mesh, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(U > 0.0, h**2 / (mu * U), 0.0)
    if speed < 0.0:
        grad[:, 1] = -grad[:, 1]  # the column is written for motion toward +s2
    gt = np.ascontiguousarray(grad[:, 1] * scale)
    gr = np.ascontiguousarray(grad[:, 0] * scale)
    if initial is not None and initial.g0 is not None:
        e1_0 = 1.0 - np.asarray(initial.couette, dtype=float)
        i0_0 = np.asarray(initial.g0, dtype=float)
    else:
        e1_0 = np.full(n, np.nan)
        i0_0 = np.full(n, np.nan)
    t, w = np.polynomial.legendre.leggauss(int(n_points) // 2)
    t = np.ascontiguousarray(0.5 * (t + 1.0))
    w = np.ascontiguousarray(0.5 * w)
    g0, a, g2 = np.empty(n), np.empty(n), np.empty(n)
    its, ok = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.bool_)
    _columns(
        np.ascontiguousarray(re),
        gt,
        gr,
        np.ascontiguousarray(s),
        np.ascontiguousarray(e1_0),
        np.ascontiguousarray(i0_0),
        t,
        w,
        float(kappa),
        float(delta),
        float(rtol),
        int(max_iterations),
        g0,
        a,
        g2,
        its,
        ok,
    )
    return TurbulentFilm(
        viscosity=viscosity,
        g0=g0,
        couette=a,
        g2=g2,
        turbulent=turbulent,
        reynolds=re,
        converged=bool(np.all(ok)),
        iterations=int(its.max()),
    )


def eddy_viscosity_profile(
    film,
    mesh,
    h,
    p,
    density,
    speed,
    re_laminar,
    re_turbulent,
    eta,
    kappa=REICHARDT_KAPPA,
    delta=REICHARDT_DELTA,
):
    """Eddy viscosity ``mu_t = rho eps`` of frozen columns at given cross-film points.

    Evaluates the closure of :func:`turbulent_film` (Reichardt from the nearer
    wall, wall unit of the rms wall shear, per-node blend) with the shear of
    the columns' factors, at the points ``eta = y/h`` (for example those of the
    marched energy equation, :func:`~ross.bearings.film.energy.solve_marched`,
    which adds ``c_p mu_t / Pr_t`` to the conductivity).

    Parameters
    ----------
    film : TurbulentFilm
        Columns of the film state (factors, molecular viscosity).
    mesh : StructuredMesh
        Film mesh.
    h : array_like
        ``(n_nodes,)`` film thickness, m.
    p : array_like
        ``(n_nodes,)`` pressure, Pa.
    density : float or array_like
        Density, kg/m^3, scalar or nodal.
    speed : float
        Surface speed (rad/s polar, m/s Cartesian).
    re_laminar, re_turbulent : float
        Limits of the per-node blend.
    eta : array_like
        ``(m,)`` normalised positions ``y/h``.
    kappa, delta : float, optional
        Reichardt constants. Defaults 0.4, 8.8.

    Returns
    -------
    numpy.ndarray
        ``(n_nodes, m)`` eddy viscosity, Pa*s (zero at laminar nodes and on
        both walls).

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.sector(0.1, 0.2, 0.8, 5, 7)
    >>> h, p = np.full(mesh.n_nodes, 100e-6), np.zeros(mesh.n_nodes)
    >>> film = turbulent_film(mesh, h, p, 0.005, 860.0, 600.0, 500.0, 1000.0)
    >>> mu_t = eddy_viscosity_profile(film, mesh, h, p, 860.0, 600.0, 500.0, 1000.0,
    ...                               np.linspace(0.0, 1.0, 11))
    >>> bool(np.all(mu_t[:, [0, -1]] == 0.0) and np.all(mu_t[:, 5] > 0.005))
    True
    """
    n = mesh.n_nodes
    eta = np.asarray(eta, dtype=float)
    out = np.zeros((n, eta.size))
    if film.is_laminar:
        return out
    h = np.broadcast_to(np.asarray(h, dtype=float), (n,))
    mu = np.broadcast_to(np.asarray(film.viscosity, dtype=float), (n,))
    rho = np.broadcast_to(np.asarray(density, dtype=float), (n,))
    U = np.abs(speed * (mesh.s1_nodes if mesh.coordinates == "polar" else np.ones(n)))
    re = rho * U * h / mu
    s = np.asarray(blend_factor(re, re_laminar, re_turbulent), dtype=float).reshape(n)
    grad = nodal_gradient(mesh, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(U > 0.0, h**2 / (mu * U), 0.0)
    if speed < 0.0:
        grad[:, 1] = -grad[:, 1]
    gt = grad[:, 1] * scale
    gr = grad[:, 0] * scale
    e1 = 1.0 - np.asarray(film.couette, dtype=float)
    inv = 1.0 / np.asarray(film.g0, dtype=float)
    tau = np.sqrt(
        0.5
        * (
            (-gt * e1 + inv) ** 2
            + (gr * e1) ** 2
            + (gt * (1.0 - e1) + inv) ** 2
            + (gr * (1.0 - e1)) ** 2
        )
    )
    a = np.sqrt(re * tau)
    wall = np.minimum(eta, 1.0 - eta)
    y_plus = wall[None, :] * a[:, None]
    eps = reichardt(y_plus, kappa, delta)
    turbulent = s > 0.0
    out[turbulent] = (mu * s)[turbulent, None] * eps[turbulent]
    return out


def fluidity_moments(eta, viscosity):
    """Cross-film moments of a fluidity that is linear between the column points.

    With ``f = 1/mu`` linear between the points ``eta`` (as in
    :func:`~ross.bearings.film.energy.cross_film_flow`), the exact integrals over ``[0, 1]`` are
    ``m0 = int f``, ``m1 = int eta f`` and ``m2 = int eta^2 f``. The film
    coefficients of a column of thickness ``h`` follow as ``F0 = h m0``,
    ``h - F1/F0 = h (1 - m1/m0)`` and ``F2 = h^3 (m2 - m1^2/m0)``.

    Parameters
    ----------
    eta : array_like
        ``(m,)`` column points from 0 to 1.
    viscosity : array_like
        ``(n, m)`` viscosity at the points, Pa*s.

    Returns
    -------
    numpy.ndarray
        ``(n, 3)`` moments ``m0``, ``m1``, ``m2``.

    Examples
    --------
    >>> import numpy as np
    >>> m = fluidity_moments(np.linspace(0.0, 1.0, 5), np.full((1, 5), 0.02))
    >>> np.round(m[0] * 0.02, 12).tolist()  # 1, 1/2, 1/3
    [1.0, 0.5, 0.333333333333]
    """
    eta = np.asarray(eta, dtype=float)
    if (
        eta.ndim != 1
        or eta.size < 2
        or eta[0] != 0.0
        or eta[-1] != 1.0
        or np.any(np.diff(eta) <= 0.0)
    ):
        raise ValueError("eta must increase from 0 to 1")
    f = 1.0 / np.asarray(viscosity, dtype=float)
    if f.ndim != 2 or f.shape[1] != eta.size or not np.all(f > 0.0):
        raise ValueError(
            "viscosity must be a positive (n, m) array on the column points"
        )
    a = eta[:-1]
    d = np.diff(eta)
    fa, fb = f[:, :-1], f[:, 1:]
    s = fb - fa
    m0 = np.sum(d * (fa + 0.5 * s), axis=1)
    m1 = np.sum(d * (a * fa + 0.5 * (a * s + d * fa) + d * s / 3.0), axis=1)
    m2 = np.sum(
        d
        * (
            a * a * fa
            + 0.5 * (a * a * s + 2.0 * a * d * fa)
            + (2.0 * a * d * s + d * d * fa) / 3.0
            + 0.25 * d * d * s
        ),
        axis=1,
    )
    return np.column_stack([m0, m1, m2])


#: Blend ``s`` over which :meth:`ColumnFilm.merged` fades the cross-film
#: viscosity correction of a node that turns turbulent (continuity at
#: ``re_laminar``; at the default ``re_laminar``, ``re_turbulent`` of the thrust
#: bearing, 500 and 1000, it is a band of 50 in ``Re``).
COLUMN_TRANSITION = 0.1


@dataclass(frozen=True)
class ColumnFilm:
    """Film with a viscosity that varies across the film, frozen in ``y/h``.

    Passed in place of the viscosity to
    :meth:`~ross.bearings.film.reynolds.ReynoldsProblem.solve`. The nodal
    factors are the fluidity moments of the column (:func:`fluidity_moments`):
    ``F0 = h m0``, ``h - F1/F0 = h (1 - m1/m0)``, ``F2 = h^3 (m2 - m1^2/m0)``,
    interpolated to the Gauss points as the laminar fluidity is in
    :func:`~ross.bearings.film.reynolds.laminar_coefficients`. For a viscosity
    uniform across the film they are ``h/mu``, ``h/2`` and ``h^3/(12 mu)``. As
    for :class:`TurbulentFilm`, ``dF2/dh = 3 F2/h`` and
    ``d(h - F1/F0)/dh = (h - F1/F0)/h`` (frozen in the normalised coordinate).

    Parameters
    ----------
    fluidity : numpy.ndarray
        ``(n_nodes,)`` ``m0 = F0/h``, 1/(Pa s).
    couette : numpy.ndarray
        ``(n_nodes,)`` ``(h - F1/F0)/h``.
    flow : numpy.ndarray
        ``(n_nodes,)`` ``F2/h^3``, 1/(Pa s).

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.rectangle(1.0, 1.0, 3, 3)
    >>> film = ColumnFilm.from_viscosity(np.linspace(0, 1, 5), np.full((9, 5), 0.02))
    >>> c = film.coefficients(mesh, np.full(9, 1e-4))
    >>> ref = laminar_coefficients(mesh, np.full(9, 1e-4), 0.02)
    >>> bool(np.allclose(c.flow, ref.flow, rtol=1e-14) and np.allclose(c.couette, ref.couette))
    True
    """

    fluidity: np.ndarray
    couette: np.ndarray
    flow: np.ndarray

    @classmethod
    def from_viscosity(cls, eta, viscosity):
        """Column film of a viscosity given at the cross-film points.

        Parameters
        ----------
        eta : array_like
            ``(m,)`` points ``y/h`` from 0 (pad) to 1 (moving surface).
        viscosity : array_like
            ``(n_nodes, m)`` viscosity, Pa*s.

        Returns
        -------
        ColumnFilm
        """
        m = fluidity_moments(eta, viscosity)
        m0, m1, m2 = m[:, 0], m[:, 1], m[:, 2]
        return cls(fluidity=m0, couette=1.0 - m1 / m0, flow=m2 - m1 * m1 / m0)

    @property
    def viscosity(self):
        """``(n_nodes,)`` equivalent viscosity ``h/F0`` (harmonic cross-film mean), Pa*s."""
        return 1.0 / self.fluidity

    def merged(self, film, blend=None):
        """This column film with the turbulent nodes of a :class:`TurbulentFilm`.

        At the nodes where ``film`` is turbulent its frozen factors (computed
        with a viscosity uniform across the film, ``film.viscosity``) give the
        turbulent values; elsewhere the column values are kept. With
        ``blend`` (the per-node laminar-turbulent blend ``s`` of
        :func:`blend_factor`) a turbulent node also keeps the cross-film
        viscosity correction of its column (the column value less the
        uniform-viscosity laminar value) with a weight that falls linearly
        from 1 at ``s = 0`` to 0 at ``s = COLUMN_TRANSITION`` (0.1), so the
        merged film is a continuous function of the state across
        ``re_laminar``: a node that turns turbulent (``s -> 0``, factors ->
        laminar) keeps its column values. (Without the blend the film jumps
        there by that correction, and the full thermal loop could lock into a
        limit cycle on a node at ``re_laminar``.) Nodes with ``s >=
        COLUMN_TRANSITION`` take the turbulent values, as without the blend.
        With no turbulent node the column film itself is returned.

        Parameters
        ----------
        film : TurbulentFilm
            Turbulent columns of the same nodes.
        blend : array_like, optional
            ``(n_nodes,)`` blend ``s`` in ``[0, 1]``. Default None (1 at the
            turbulent nodes).

        Returns
        -------
        ColumnFilm
        """
        if film.is_laminar:
            return self
        t = np.asarray(film.turbulent, dtype=bool)
        mu = np.broadcast_to(np.asarray(film.viscosity, dtype=float), t.shape)
        s = (
            np.ones(t.shape)
            if blend is None
            else np.clip(np.asarray(blend, dtype=float).reshape(t.shape), 0.0, 1.0)
        )
        s = np.where(t, s, 0.0)

        # weight of the cross-film viscosity correction: 1 at s = 0, fading
        # linearly to 0 at s = COLUMN_TRANSITION
        w = np.clip(1.0 - s / COLUMN_TRANSITION, 0.0, 1.0)

        def mix(column, turbulent, laminar):
            # the turbulent value plus w times the cross-film viscosity
            # correction of the column (column - uniform-viscosity laminar)
            return np.where(t, turbulent + w * (column - laminar), column)

        return ColumnFilm(
            fluidity=mix(self.fluidity, film.g0 / mu, 1.0 / mu),
            couette=mix(self.couette, film.couette, 0.5),
            flow=mix(self.flow, film.g2 / (12.0 * mu), 1.0 / (12.0 * mu)),
        )

    def coefficients(self, mesh, h):
        """Film coefficients at the Gauss points with the column factors frozen.

        Parameters
        ----------
        mesh : StructuredMesh
            Film mesh.
        h : array_like
            Film thickness, m, nodal or ``(n_elements, 4)``.

        Returns
        -------
        FilmCoefficients
        """
        h = np.asarray(h, dtype=float)
        hg = (
            np.array(h)
            if h.shape == (mesh.n_elements, 4)
            else mesh.to_gauss(h, coefficient=True)
        )
        if not np.all(hg > 0.0):
            raise ValueError(
                "the film thickness must be positive at every quadrature point "
                f"(minimum {np.nanmin(hg):.3e} m)"
            )
        flow = hg**3 * mesh.to_gauss(self.flow, coefficient=True)
        couette = hg * mesh.to_gauss(self.couette, coefficient=True)
        return FilmCoefficients(
            h=hg,
            flow=flow,
            couette=couette,
            dflow_dh=3.0 * flow / hg,
            dcouette_dh=couette / hg,
            F0=hg * mesh.to_gauss(self.fluidity, coefficient=True),
        )
