"""Film flow, shear, dissipation and the adiabatic film energy equation.

From a Reynolds solution (pressure ``p`` and film coefficients ``F0``, ``F2``,
``h - F1/F0`` at the Gauss points) this module derives

- the flow per unit width ``q = -F2 grad p + U (h - F1/F0) e_s2``, m^2/s;
- the dissipation per unit area ``Phi = U^2 / F0 + F2 |grad p|^2``, W/m^2 (exact
  for any cross-film viscosity ``mu_e(y)``: the cross term integrates to zero;
  isoviscous ``mu U^2 / h + h^3 |grad p|^2 / (12 mu)``);
- the shear stress on the moving surface ``tau = U / F0 + (h - F1/F0) dp/ds``
  (``mu U / h + h/2 dp/ds`` isoviscous) and its power ``U tau``;
- the consistent boundary flow of every node, ``Q_i = -(A p - f)_i`` (outflow
  positive): the Reynolds residual at a Dirichlet node is minus the flow
  leaving through the boundary around that node, so the node flows of a film
  without cavitation sum to zero to round-off.

The adiabatic (film-averaged) energy equation

    rho c_p q . grad T = Phi

is discretised with SUPG Q4 elements on the Reynolds mesh, with ``T`` given on
the inflow boundary nodes and natural outflow. The advective operator uses the
same ``q . grad N_b dA`` at the same Gauss points as the Reynolds residual, so
for constant ``rho c_p`` its column sums are ``rho c_p Q_b`` and the energy
balance ``int Phi dA = sum_b rho c_p Q_b T_b`` holds up to the residual of the
equations replaced by the inflow values. The matrix is not symmetric; it is
assembled in general band storage and solved by banded LU (LAPACK ``gbsv``).

**Theta-marched film energy** (:func:`solve_marched`). With the temperature
resolved across the film, the energy equation is (Ettles 1976; Kim, Tanaka and
Hori 1983)::

    rho c_p (u_s2 g dT/ds2 + u_s1 dT/ds1 + v dT/dy)
        = d/dy(k_e dT/dy) + mu_e [(du_s2/dy)^2 + (du_s1/dy)^2]

(``g = 1/r`` and ``s2 = theta``, ``s1 = r`` on a polar mesh), with
``k_e = k + c_p mu_t / Pr_t`` (``mu_t = rho eps`` the eddy viscosity,
``Pr_t = 0.769``). Conduction along the film is dropped (parabolic
approximation), so the equation is marched along the motion, one implicit
``(s1, eta)`` solve per station ``s2_j`` of the Reynolds mesh
(``eta = y/h``). The discretisation is a finite-volume one: dual cells of the
Reynolds nodes in ``(s1, s2)`` (half cells on the edges) times vertex cells
across the film (half cells on the walls). The face fluxes are the exact
cross-film integrals of the generalised Reynolds velocity profiles
(:func:`cross_film_flow`); the across-motion face fluxes of each station get the
smallest correction that makes every column divergence-free, and the
cross-film face fluxes follow from continuity cell by cell, so the volume
fluxes are conserved to round-off and, for a constant ``rho c_p``, so is the
enthalpy: outflow = dissipation + wall heat, exactly. Face temperatures are
second-order upwind (linear extrapolation from the two upstream cells) along
and across the motion; across the film they are centred, or upwind when the
cell Peclet number exceeds 2. Where the flow along the motion is reversed
(near the pad at a strongly converging inlet) the face takes the downstream
cell of the previous sweep, and the march is repeated until the temperatures
stop changing. Walls take a temperature, a heat flux into the film or a
convection condition (:class:`WallCondition`). The leading-edge inflow
carries the inlet temperature; inflow through the other edges carries the
fresh-oil temperature (upwind face value), as in the adiabatic model.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import lapack, solve_banded

from ross.bearings.film import _kernels
from ross.bearings.film.columns import TURBULENT_PRANDTL, fluidity_moments
from ross.bearings.film.loops import (
    ConvergenceRecord,
    anderson_fixed_point,
    count_factorization,
)
from ross.bearings.film.mesh import graded_nodes

__all__ = [
    "FilmFlow",
    "film_flow",
    "dissipation",
    "edge_masks",
    "edge_flows",
    "solve_adiabatic",
    "adiabatic_responses",
    "WallCondition",
    "cross_film_points",
    "CrossFilmFlow",
    "cross_film_flow",
    "MarchedFilm",
    "MarchedSystem",
    "solve_marched",
]


@dataclass(frozen=True)
class FilmFlow:
    """Flow, shear and dissipation of one Reynolds solution.

    Parameters
    ----------
    advection : numpy.ndarray
        ``(n_elements, 4, 2)`` parametric advective velocity ``b`` at the Gauss
        points (``b . grad_s N = q . grad N``).
    flux : numpy.ndarray
        ``(n_elements, 4, 2)`` physical flow per unit width ``(q_s1, q_s2)``
        (radial and circumferential for a polar mesh), m^2/s.
    dissipation : numpy.ndarray
        ``(n_elements, 4)`` ``Phi``, W/m^2.
    shear_power : numpy.ndarray
        ``(n_elements, 4)`` ``U tau`` on the moving surface, W/m^2.
    node_flow : numpy.ndarray
        ``(n_nodes,)`` consistent boundary flow ``-(A p - f)``, m^3/s, outflow
        positive; zero at free nodes, the cavitation multiplier (with a minus
        sign) at cavitated nodes.
    boundary : numpy.ndarray
        Boolean mask of the Dirichlet (boundary) nodes of the Reynolds
        problem.
    """

    advection: np.ndarray
    flux: np.ndarray
    dissipation: np.ndarray
    shear_power: np.ndarray
    node_flow: np.ndarray
    boundary: np.ndarray

    @property
    def inflow(self):
        """Boundary nodes where oil enters the film (``Q_i < 0``)."""
        return self.boundary & (self.node_flow < 0.0)

    @property
    def outflow(self):
        """Boundary nodes where oil leaves the film (``Q_i > 0``)."""
        return self.boundary & (self.node_flow > 0.0)


def _parametric_gradient(mesh, p):
    return _kernels.gauss_gradient(
        mesh.conn,
        mesh.gradient_s1,
        mesh.gradient_s2,
        np.ascontiguousarray(p, dtype=float),
    )


def dissipation(mesh, coefficients, p, speed):
    """Dissipation per unit area ``Phi = U^2 / F0 + F2 |grad p|^2`` at the Gauss points.

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh.
    coefficients : FilmCoefficients
        Film coefficients (with ``F0``).
    p : array_like
        ``(n_nodes,)`` pressure, Pa.
    speed : float
        Surface speed (rad/s polar, m/s Cartesian).

    Returns
    -------
    numpy.ndarray
        ``(n_elements, 4)`` dissipation, W/m^2.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> from ross.bearings.film.reynolds import laminar_coefficients
    >>> mesh = StructuredMesh.rectangle(1.0, 1.0, 2, 2)
    >>> coef = laminar_coefficients(mesh, np.full(4, 1e-4), 0.02)
    >>> phi = dissipation(mesh, coef, np.zeros(4), 10.0)
    >>> round(float(phi[0, 0]), 9)  # mu U^2 / h
    20000.0
    """
    if coefficients.F0 is None:
        raise ValueError("the film coefficients carry no F0")
    grad = _parametric_gradient(mesh, p)
    g = mesh.metric_s2
    U = speed * mesh.surface_factor
    return U**2 / coefficients.F0 + coefficients.flow * (
        grad[:, :, 0] ** 2 + (g * grad[:, :, 1]) ** 2
    )


def film_flow(problem, solution):
    """Flow, shear power, dissipation and boundary flows of a Reynolds solution.

    Parameters
    ----------
    problem : ReynoldsProblem
        The problem that produced ``solution`` (mesh, speed, edges).
    solution : ReynoldsSolution
        Pressure, coefficients and the residual ``A p - f``.

    Returns
    -------
    FilmFlow
        The derived quantities.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> from ross.bearings.film.reynolds import ReynoldsProblem
    >>> mesh = StructuredMesh.rectangle(0.05, 0.05, 9, 9)
    >>> problem = ReynoldsProblem(mesh, speed=10.0)
    >>> sol = problem.solve(100e-6 - 50e-6 * mesh.s2_nodes / 0.05, 0.03)
    >>> flow = film_flow(problem, sol)
    >>> bool(abs(flow.node_flow.sum()) < 1e-12 * np.abs(flow.node_flow).sum())
    True
    """
    mesh = problem.mesh
    coef = solution.coefficients
    if coef.F0 is None:
        raise ValueError("the film coefficients carry no F0")
    grad = _parametric_gradient(mesh, solution.p)
    g = mesh.metric_s2
    U = problem.speed * mesh.surface_factor
    F2 = coef.flow
    b1 = -F2 * grad[:, :, 0]
    b2 = problem.speed * coef.couette - F2 * g**2 * grad[:, :, 1]
    advection = np.ascontiguousarray(np.stack([b1, b2], axis=2))
    flux = np.stack([b1, b2 / g], axis=2)
    phi = U**2 / coef.F0 + F2 * (grad[:, :, 0] ** 2 + (g * grad[:, :, 1]) ** 2)
    shear_power = U * (U / coef.F0 + coef.couette * g * grad[:, :, 1])
    node_flow = -np.asarray(solution.multiplier, dtype=float).copy()
    node_flow[solution.inactive] = 0.0
    return FilmFlow(
        advection=advection,
        flux=flux,
        dissipation=phi,
        shear_power=shear_power,
        node_flow=node_flow,
        boundary=np.array(problem.dirichlet, dtype=bool),
    )


def edge_masks(mesh):
    """Disjoint node masks of the four film edges.

    The corner nodes belong to the ``leading`` and ``trailing`` edges (the
    edges whose Dirichlet value they take); ``inner`` and ``outer`` hold the
    remaining edge nodes.

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh.

    Returns
    -------
    dict
        ``inner``, ``outer``, ``leading``, ``trailing`` boolean masks.

    Examples
    --------
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> m = edge_masks(StructuredMesh.rectangle(1.0, 1.0, 3, 4))
    >>> [int(m[e].sum()) for e in ("inner", "outer", "leading", "trailing")]
    [2, 2, 3, 3]
    """
    lead = np.array(mesh.edges["leading"])
    trail = np.array(mesh.edges["trailing"])
    ends = lead | trail
    return {
        "inner": np.array(mesh.edges["inner"]) & ~ends,
        "outer": np.array(mesh.edges["outer"]) & ~ends,
        "leading": lead,
        "trailing": trail,
    }


def _weighted_temperature(weights, values, total):
    """Flow-weighted temperature, exact for a uniform temperature field."""
    if total <= 0.0:
        return np.nan
    pos = weights > 0.0
    t0 = float(values[pos][0])
    return t0 + float(weights[pos] @ (values[pos] - t0) / total)


def edge_flows(mesh, node_flow, temperature=None):
    """Net flow (and flow-weighted temperatures) through each film edge.

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh.
    node_flow : array_like
        ``(n_nodes,)`` consistent boundary flows, outflow positive, m^3/s.
    temperature : array_like, optional
        ``(n_nodes,)`` temperature, K. When given, the inflow and outflow of
        each edge are returned with their flow-weighted temperatures.

    Returns
    -------
    dict
        Per edge (``inner``, ``outer``, ``leading``, ``trailing``): ``net``
        (outflow positive), ``out`` and ``in`` (both positive), and with a
        temperature ``T_out`` and ``T_in`` (NaN when that flow is zero).

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.rectangle(1.0, 1.0, 2, 2)
    >>> f = edge_flows(mesh, np.array([-1.0, -2.0, 1.0, 2.0]))  # leading nodes first
    >>> f["leading"]["in"], f["trailing"]["out"]
    (3.0, 3.0)
    """
    Q = np.asarray(node_flow, dtype=float)
    out = {}
    for name, mask in edge_masks(mesh).items():
        q = Q[mask]
        q_out = np.where(q > 0.0, q, 0.0)
        q_in = np.where(q < 0.0, -q, 0.0)
        entry = {
            "net": float(q.sum()),
            "out": float(q_out.sum()),
            "in": float(q_in.sum()),
        }
        if temperature is not None:
            t = np.asarray(temperature, dtype=float)[mask]
            entry["T_out"] = _weighted_temperature(q_out, t, entry["out"])
            entry["T_in"] = _weighted_temperature(q_in, t, entry["in"])
        out[name] = entry
    return out


def _assemble(mesh, flow, heat_capacity):
    rc = np.asarray(heat_capacity, dtype=float)
    if rc.ndim == 0:
        rc_g = np.full((mesh.n_elements, 4), float(rc))
    else:
        rc_g = mesh.to_gauss(rc)
    if not np.all(rc_g > 0.0):
        raise ValueError("rho c_p must be positive")
    return _kernels.assemble_advection(
        mesh.conn,
        mesh.shape_at_gauss,
        mesh.gradient_s1,
        mesh.gradient_s2,
        mesh.gauss_area,
        np.ascontiguousarray(flow.advection[:, :, 0]),
        np.ascontiguousarray(flow.advection[:, :, 1]),
        np.ascontiguousarray(rc_g),
        np.ascontiguousarray(flow.dissipation),
        mesh.half_bandwidth,
        mesh.n_nodes,
    )


def _band_solve(mesh, ab, rhs):
    kd = mesh.half_bandwidth
    X = solve_banded(
        (kd, kd), ab, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False
    )
    count_factorization("energy")
    if not np.all(np.isfinite(X)):
        raise FloatingPointError("the energy solve returned non-finite temperatures")
    return X


def adiabatic_responses(mesh, flow, heat_capacity, inflow_sets, weak_sets=()):
    """Responses of the adiabatic energy equation to its inflow temperatures.

    At a frozen flow and ``rho c_p`` the equation is linear in the temperatures
    of the inflow, so with the inflow split into sets ``S_j`` (each at one
    temperature ``T_j``)::

        T = T_0 + sum_j T_j R_j

    where ``T_0`` solves the equation with zero inflow temperature and ``R_j``
    the source-free equation with a unit temperature on ``S_j``. One banded LU
    factorisation serves every response.

    The ``inflow_sets`` are strong conditions (``T = T_j`` on the nodes). The
    ``weak_sets`` enter through the inflow flux: the row of an inflow node
    ``i`` gains ``rho c_p |Q_i| (T_i - T_j)``, the upwind boundary term of the
    weak form. It tends continuously to nothing as ``Q_i -> 0``, so a node that
    changes between inflow and outflow does not change the solution abruptly,
    and with constant ``rho c_p`` the enthalpy balance over those nodes is
    exact (``sum_out rho c_p Q T + sum_in rho c_p Q T_j = int Phi`` when every
    inflow is weak).

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh.
    flow : FilmFlow
        Flow and dissipation of the film state.
    heat_capacity : float or array_like
        ``rho c_p``, J/(m^3 K), scalar or ``(n_nodes,)``.
    inflow_sets : sequence of array_like
        Disjoint boolean node masks with a strong (Dirichlet) temperature.
    weak_sets : sequence of array_like, optional
        Disjoint boolean masks of inflow nodes with a weak (flux)
        temperature. Default none.

    Returns
    -------
    T0 : numpy.ndarray
        ``(n_nodes,)`` response to the dissipation, K.
    R : numpy.ndarray
        ``(n_nodes, n_sets)`` responses to a unit temperature on each set,
        strong sets first.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> from ross.bearings.film.reynolds import ReynoldsProblem
    >>> mesh = StructuredMesh.rectangle(0.05, 0.05, 9, 9)
    >>> problem = ReynoldsProblem(mesh, speed=10.0)
    >>> flow = film_flow(problem, problem.solve(100e-6 - 50e-6 * mesh.s2_nodes / 0.05, 0.03))
    >>> T0, R = adiabatic_responses(mesh, flow, 1.7e6, [flow.inflow])
    >>> bool(np.allclose(R[:, 0], 1.0))  # a uniform inflow temperature is carried unchanged
    True
    """
    strong = [np.asarray(m, dtype=bool) for m in inflow_sets]
    weak = [np.asarray(m, dtype=bool) for m in weak_sets]
    fixed = np.zeros(mesh.n_nodes, dtype=bool)
    seen = np.zeros(mesh.n_nodes, dtype=bool)
    for m in strong + weak:
        if np.any(seen & m):
            raise ValueError("the inflow sets must be disjoint")
        seen |= m
    for m in strong:
        fixed |= m
    if not seen.any():
        raise ValueError("the energy equation needs at least one inflow node")
    ab, f = _assemble(mesh, flow, heat_capacity)
    kd = mesh.half_bandwidth
    rc = np.broadcast_to(np.asarray(heat_capacity, dtype=float), (mesh.n_nodes,))
    penalty = rc * np.abs(np.asarray(flow.node_flow, dtype=float))
    columns = [f]
    for m in weak:
        ab[kd, m] += penalty[m]
    _kernels.band_dirichlet_rows(ab, f, fixed, np.zeros(mesh.n_nodes), kd)
    columns += [m.astype(float) for m in strong]
    columns += [np.where(m & ~fixed, penalty, 0.0) for m in weak]
    X = _band_solve(mesh, ab, np.column_stack(columns))
    # the identity rows hold exactly (the pivoted LU may round them)
    X[fixed, :] = 0.0
    for j, m in enumerate(strong):
        X[m, 1 + j] = 1.0
    return X[:, 0], X[:, 1:]


def solve_adiabatic(mesh, flow, heat_capacity, fixed, values):
    """Solve the adiabatic film energy equation ``rho c_p q . grad T = Phi``.

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh.
    flow : FilmFlow
        Flow and dissipation of the film state.
    heat_capacity : float or array_like
        ``rho c_p``, J/(m^3 K): a scalar or ``(n_nodes,)`` nodal values
        (interpolated to the Gauss points).
    fixed : array_like
        Boolean mask of the nodes with a given temperature (the inflow nodes).
    values : array_like
        ``(n_nodes,)`` temperatures used on ``fixed`` nodes, K.

    Returns
    -------
    numpy.ndarray
        ``(n_nodes,)`` film temperature, K.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> from ross.bearings.film.reynolds import ReynoldsProblem
    >>> mesh = StructuredMesh.rectangle(0.05, 0.05, 9, 9)
    >>> problem = ReynoldsProblem(mesh, speed=10.0)
    >>> sol = problem.solve(100e-6 - 50e-6 * mesh.s2_nodes / 0.05, 0.03)
    >>> flow = film_flow(problem, sol)
    >>> T = solve_adiabatic(mesh, flow, 1.7e6, flow.inflow, np.full(mesh.n_nodes, 313.15))
    >>> bool(T.min() >= 313.15 - 1e-9 and T.max() > 314.0)
    True
    """
    fixed = np.ascontiguousarray(fixed, dtype=np.bool_)
    if not fixed.any():
        raise ValueError("the energy equation needs at least one inflow node")
    ab, f = _assemble(mesh, flow, heat_capacity)
    values = np.ascontiguousarray(values, dtype=float)
    _kernels.band_dirichlet_rows(ab, f, fixed, values, mesh.half_bandwidth)
    T = _band_solve(mesh, ab, f)
    T[fixed] = values[fixed]  # exact (the pivoted LU may round the identity rows)
    return T


# ---------------------------------------------------------------------------
# theta-marched film energy with cross-film resolution

WALL_KINDS = ("temperature", "flux", "convection")
_WALL_CODES = {"temperature": 0, "flux": 1, "convection": 2}


@dataclass(frozen=True)
class WallCondition:
    """Thermal condition of a film wall (pad or moving surface) for :func:`solve_marched`.

    Parameters
    ----------
    kind : str, optional
        ``"temperature"``: the wall temperature is ``value`` (K);
        ``"flux"``: the heat flux into the film is ``value`` (W/m^2);
        ``"convection"``: the heat flux into the film is
        ``coefficient (value - T_wall)``, with ``value`` the outer temperature
        (K) and ``coefficient`` in W/(m^2 K). Default ``"flux"``.
    value : float or array_like, optional
        Scalar or ``(n_nodes,)`` nodal values. Default 0 (adiabatic).
    coefficient : float or array_like, optional
        Heat-transfer coefficient of ``"convection"``, W/(m^2 K), scalar or
        nodal.

    Examples
    --------
    >>> WallCondition.adiabatic().kind
    'flux'
    >>> WallCondition.temperature(334.15).value
    334.15
    """

    kind: str = "flux"
    value: object = 0.0
    coefficient: object = None

    def __post_init__(self):
        if self.kind not in WALL_KINDS:
            raise ValueError(
                f"wall kind must be one of {list(WALL_KINDS)}, got {self.kind!r}"
            )
        v = np.asarray(self.value, dtype=float)
        if not np.all(np.isfinite(v)):
            raise ValueError("wall values must be finite")
        if self.kind in ("temperature", "convection") and not np.all(v > 0.0):
            raise ValueError("wall temperatures must be positive (K)")
        if self.kind == "convection":
            if self.coefficient is None or not np.all(
                np.asarray(self.coefficient, float) > 0.0
            ):
                raise ValueError("a convection wall needs a positive coefficient")

    @classmethod
    def temperature(cls, value):
        """Wall at a given temperature, K (scalar or nodal)."""
        return cls("temperature", value)

    @classmethod
    def flux(cls, value):
        """Given heat flux into the film, W/m^2 (scalar or nodal)."""
        return cls("flux", value)

    @classmethod
    def adiabatic(cls):
        """No heat flux through the wall."""
        return cls("flux", 0.0)

    @classmethod
    def convection(cls, coefficient, temperature):
        """Heat flux ``coefficient (temperature - T_wall)`` into the film."""
        return cls("convection", temperature, coefficient)


def cross_film_points(n_points=21, grading=0.5):
    """Vertex points ``eta = y/h`` across the film, walls included.

    Parameters
    ----------
    n_points : int, optional
        Number of points, at least 3. Default is 21.
    grading : float, optional
        Cosine clustering toward both walls, blend factor in ``[0, 1)``
        (:func:`~ross.bearings.film.mesh.graded_nodes`). Default is 0.5.

    Returns
    -------
    numpy.ndarray
        Increasing points from 0 (pad) to 1 (moving surface).

    Examples
    --------
    >>> cross_film_points(5, 0.0).tolist()
    [0.0, 0.25, 0.5, 0.75, 1.0]
    """
    if int(n_points) < 3:
        raise ValueError(f"at least 3 cross-film points are needed, got {n_points}")
    return graded_nodes(0.0, 1.0, int(n_points), float(grading), "both")


def _cell_widths(eta):
    """Widths of the vertex cells (half cells at the walls); they sum to 1."""
    d = np.diff(eta)
    w = np.zeros(eta.size)
    w[:-1] += 0.5 * d
    w[1:] += 0.5 * d
    return w


@dataclass(frozen=True)
class CrossFilmFlow:
    """Velocity, dissipation and cross-film integrals of a film on vertex columns.

    Parameters
    ----------
    eta : numpy.ndarray
        ``(m,)`` points ``y/h`` (0 on the pad, 1 on the moving surface).
    viscosity : numpy.ndarray
        ``(n_nodes, m)`` effective viscosity ``mu_e``, Pa*s.
    velocity : numpy.ndarray
        ``(n_nodes, m, 2)`` velocity across (``s1``) and along (``s2``) the
        motion, m/s.
    cross_velocity : numpy.ndarray
        ``(n_nodes, m)`` normalised velocity across the ``eta`` lines,
        ``d(eta)/dt = (v - eta (u . grad h)) / h``, 1/s (zero on both walls),
        from continuity by finite differences (information; the march uses its
        own conservative face fluxes).
    dissipation : numpy.ndarray
        ``(n_nodes, m)`` ``mu_e |du/dy|^2``, W/m^3.
    integrals : numpy.ndarray
        ``(n_nodes, 3)`` ``F0``, ``F1``, ``F2`` of the column (piecewise-linear
        fluidity, integrated exactly).
    flux : numpy.ndarray
        ``(n_nodes, 2)`` flow per unit width ``h int_0^1 u deta`` across and
        along the motion, m^2/s.
    cell_flux : numpy.ndarray
        ``(n_nodes, m, 2)`` the same integral over each vertex cell (half
        cells at the walls), m^2/s; it sums to ``flux``.
    thickness : numpy.ndarray
        ``(n_nodes,)`` film thickness, m.
    """

    eta: np.ndarray
    viscosity: np.ndarray
    velocity: np.ndarray
    cross_velocity: np.ndarray
    dissipation: np.ndarray
    integrals: np.ndarray
    flux: np.ndarray
    cell_flux: np.ndarray
    thickness: np.ndarray


@njit(cache=True)
def _column_profiles(
    eta, fl, h, g_across, g_along, U, u_across, u_along, q_across, q_along, phi, F
):
    """Velocity, cell fluxes and dissipation of every node column.

    The fluidity ``fl = 1/mu_e`` is linear between the points, so the
    cumulative integrals ``I0 = int fl``, ``I1 = int eta fl`` and their
    integrals ``K0``, ``K1`` are exact piecewise polynomials; the cell fluxes
    ``h int_cell u deta`` use ``K0``, ``K1`` at the cell faces (the midpoints).
    """
    n, m = fl.shape
    I0 = np.empty(m)
    I1 = np.empty(m)
    K0f = np.empty(m + 1)
    K1f = np.empty(m + 1)
    for p in range(n):
        I0[0] = 0.0
        I1[0] = 0.0
        K0 = 0.0
        K1 = 0.0
        K0f[0] = 0.0
        K1f[0] = 0.0
        I2 = 0.0
        for k in range(m - 1):
            a = eta[k]
            dl = eta[k + 1] - a
            fa = fl[p, k]
            d = fl[p, k + 1] - fa
            # face at the interval midpoint (tau = 1/2)
            t = 0.5
            K0f[k + 1] = K0 + dl * (
                I0[k] * t + dl * (fa * t * t / 2.0 + d * t**3 / 6.0)
            )
            K1f[k + 1] = K1 + dl * (
                I1[k] * t
                + dl
                * (
                    a * fa * t * t / 2.0
                    + (a * d + dl * fa) * t**3 / 6.0
                    + dl * d * t**4 / 12.0
                )
            )
            K0 += dl * (I0[k] + dl * (0.5 * fa + d / 6.0))
            K1 += dl * (
                I1[k] + dl * (0.5 * a * fa + (a * d + dl * fa) / 6.0 + dl * d / 12.0)
            )
            I0[k + 1] = I0[k] + dl * (fa + 0.5 * d)
            I1[k + 1] = I1[k] + dl * (a * fa + 0.5 * (a * d + dl * fa) + dl * d / 3.0)
            I2 += dl * (
                a * a * fa
                + 0.5 * (a * a * d + 2.0 * a * dl * fa)
                + (2.0 * a * dl * d + dl * dl * fa) / 3.0
                + 0.25 * dl * dl * d
            )
        K0f[m] = K0
        K1f[m] = K1
        i0 = I0[m - 1]
        e1 = I1[m - 1] / i0
        hp = h[p]
        F[p, 0] = hp * i0
        F[p, 1] = hp * hp * I1[m - 1]
        F[p, 2] = hp * hp * hp * (I2 - I1[m - 1] * e1)
        ga = g_along[p] * hp * hp
        gc = g_across[p] * hp * hp
        for k in range(m):
            J = I1[k] - e1 * I0[k]
            u_along[p, k] = ga * J + U[p] * I0[k] / i0
            u_across[p, k] = gc * J
            dK0 = K0f[k + 1] - K0f[k]
            dJ = (K1f[k + 1] - K1f[k]) - e1 * dK0
            q_along[p, k] = hp * (ga * dJ + U[p] * dK0 / i0)
            q_across[p, k] = hp * gc * dJ
            t_along = g_along[p] * hp * (eta[k] - e1) + U[p] / (hp * i0)
            t_across = g_across[p] * hp * (eta[k] - e1)
            phi[p, k] = (t_along * t_along + t_across * t_across) * fl[p, k]


def _points(value, n, m, name):
    """Broadcast a scalar, nodal ``(n,)`` or point ``(n, m)`` field to ``(n, m)``."""
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        return np.full((n, m), float(a))
    if a.shape == (n,):
        return np.repeat(a[:, None], m, axis=1)
    if a.shape == (n, m):
        return np.array(a)
    raise ValueError(
        f"{name} must be a scalar, ({n},) or ({n}, {m}), got shape {a.shape}"
    )


def _nodal(value, n, name):
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        return np.full(n, float(a))
    if a.shape == (n,):
        return np.array(a)
    raise ValueError(f"{name} must be a scalar or ({n},), got shape {a.shape}")


def _check_eta(eta):
    eta = np.asarray(eta, dtype=float)
    if (
        eta.ndim != 1
        or eta.size < 3
        or eta[0] != 0.0
        or eta[-1] != 1.0
        or np.any(np.diff(eta) <= 0.0)
    ):
        raise ValueError("eta must increase from 0 to 1 with at least 3 points")
    return eta


def _grid_gradient(mesh, p, radius):
    """Physical gradient of a nodal field by second-order differences on the node grid.

    One-sided (second-order) differences on the edges; ``(n_nodes, 2)``:
    across the motion and along it (``r^-1 d/dtheta`` on a polar mesh).
    """
    idx = mesh.node_index
    P = p[idx]
    out = np.empty((mesh.n_nodes, 2))
    out[idx.ravel(), 0] = np.gradient(
        P, mesh.s1, axis=0, edge_order=2 if mesh.n1 >= 3 else 1
    ).ravel()
    out[idx.ravel(), 1] = np.gradient(
        P, mesh.s2, axis=1, edge_order=2 if mesh.n2 >= 3 else 1
    ).ravel()
    out[:, 1] /= radius
    return out


def cross_film_flow(mesh, h, p, speed, viscosity, eta=None):
    """Velocity profiles, dissipation and cross-film integrals of a film state.

    With the effective viscosity ``mu_e(eta)`` given at the column points
    (fluidity ``1/mu_e`` linear between them), the generalised Reynolds
    velocity is::

        u(eta) = G h^2 (I1(eta) - (I1(1)/I0(1)) I0(eta)) + U I0(eta)/I0(1)

    with ``I0 = int_0^eta deta'/mu_e``, ``I1 = int_0^eta eta' deta'/mu_e``,
    ``G`` the physical pressure gradient (second-order differences of the
    nodal pressure on the node grid, one-sided on the edges) and ``U`` the surface
    speed along the motion (``U = 0`` across it). The shear stress is linear
    across the film, ``tau = G h (eta - I1(1)/I0(1)) + U / F0``, and the
    dissipation is ``tau^2 / mu_e``. The cross-film velocity
    ``W = v - eta (u . grad h)`` follows from continuity,
    ``dW/deta = -div(h int_0^eta u deta')`` (second-order differences on the
    node grid), with ``W(0) = 0`` and the residual ``W(1)`` (the discrete
    Reynolds residual) removed linearly.

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh.
    h : array_like
        ``(n_nodes,)`` film thickness, m.
    p : array_like
        ``(n_nodes,)`` pressure, Pa.
    speed : float
        Surface speed (rad/s polar, m/s Cartesian).
    viscosity : float or array_like
        Effective viscosity, Pa*s: scalar, ``(n_nodes,)`` or
        ``(n_nodes, m)`` at the column points.
    eta : array_like, optional
        Column points (default :func:`cross_film_points`).

    Returns
    -------
    CrossFilmFlow
        Profiles and integrals.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.rectangle(0.01, 0.05, 3, 5)
    >>> flow = cross_film_flow(mesh, np.full(15, 1e-4), np.zeros(15), 10.0, 0.02)
    >>> flow.velocity[0, [0, -1], 1].tolist()  # no slip on both walls
    [0.0, 10.0]
    >>> round(float(flow.dissipation[0, 5]), 6)  # mu U^2 / h^2
    200000000.0
    >>> round(float(flow.flux[0, 1] / 5e-4), 12)  # U h / 2
    1.0
    """
    n = mesh.n_nodes
    eta = _check_eta(cross_film_points() if eta is None else eta)
    m = eta.size
    h = _nodal(h, n, "h")
    if not np.all(h > 0.0):
        raise ValueError("the film thickness must be positive at every node")
    mu = _points(viscosity, n, m, "viscosity")
    if not np.all(mu > 0.0):
        raise ValueError("viscosity must be positive")
    polar = mesh.coordinates == "polar"
    radius = mesh.s1_nodes if polar else np.ones(n)
    grad = _grid_gradient(mesh, np.asarray(p, dtype=float), radius)
    U = float(speed) * radius
    shape = (n, m)
    u1, u2, q1, q2, phi = (np.empty(shape) for _ in range(5))
    F = np.empty((n, 3))
    _column_profiles(
        eta,
        np.ascontiguousarray(1.0 / mu),
        np.ascontiguousarray(h),
        np.ascontiguousarray(grad[:, 0]),
        np.ascontiguousarray(grad[:, 1]),
        np.ascontiguousarray(U),
        u1,
        u2,
        q1,
        q2,
        phi,
        F,
    )
    # cross-film velocity from continuity on the node grid (n1, n2, m)
    idx = mesh.node_index
    order1 = 2 if mesh.n1 >= 3 else 1
    order2 = 2 if mesh.n2 >= 3 else 1
    c1 = np.cumsum(np.concatenate([np.zeros((n, 1)), q1], axis=1), axis=1)
    c2 = np.cumsum(np.concatenate([np.zeros((n, 1)), q2], axis=1), axis=1)
    # cumulative flux at the cell faces -> at the points (average of the faces)
    c1 = 0.5 * (c1[:, :-1] + c1[:, 1:])
    c2 = 0.5 * (c2[:, :-1] + c2[:, 1:])
    c1[:, 0], c2[:, 0] = 0.0, 0.0
    r_grid = radius[idx][:, :, None]
    div = np.gradient(c2[idx], mesh.s2, axis=1, edge_order=order2) / r_grid
    div = (
        div
        + np.gradient((radius[:, None] * c1)[idx], mesh.s1, axis=0, edge_order=order1)
        / r_grid
    )
    W = np.empty(shape)
    W[idx.ravel()] = -div.reshape(-1, m) / h[idx].reshape(-1)[:, None]
    W -= np.outer(W[:, -1], eta)
    W[:, 0] = 0.0
    W[:, -1] = 0.0
    return CrossFilmFlow(
        eta=eta,
        viscosity=mu,
        velocity=np.stack([u1, u2], axis=2),
        cross_velocity=W,
        dissipation=phi,
        integrals=F,
        flux=np.column_stack([q1.sum(axis=1), q2.sum(axis=1)]),
        cell_flux=np.stack([q1, q2], axis=2),
        thickness=h,
    )


@njit(cache=True)
def _band_add(ab, bw, r, c, v):
    ab[2 * bw + r - c, c] += v


@njit(cache=True)
def _forward_face(jj, i, k, Fth, T, t_in, c2, s2h):
    """``(lam, T_prev)`` of the forward face value ``T_jj + lam (T_jj - T_prev)`` of cell ``jj``."""
    if jj == 0:
        if Fth[0, i, k] >= 0.0:
            return (s2h[1] - c2[0]) / (c2[0] - s2h[0]), t_in[i, k]
        return 0.0, 0.0
    return (s2h[jj + 1] - c2[jj]) / (c2[jj] - c2[jj - 1]), T[jj - 1, i, k]


@njit(cache=True)
def _station_lambdas(j, c2, s2h):
    """Return second-order upwind extrapolation weights ``(lam_prev, lam_cur)``."""
    lam_prev = (
        (s2h[j] - c2[j - 1]) / (c2[j - 1] - c2[j - 2])
        if j > 1
        else ((s2h[1] - c2[0]) / (c2[0] - s2h[0]) if j == 1 else 0.0)
    )
    lam_cur = (
        (s2h[j + 1] - c2[j]) / (c2[j] - c2[j - 1])
        if j > 0
        else (s2h[1] - c2[0]) / (c2[0] - s2h[0])
    )
    return lam_prev, lam_cur


@njit(cache=True)
def _assemble_station_rhs(
    j,
    Fth,
    Fr,
    rc,
    source,
    area,
    c2,
    s2h,
    T,
    t_in,
    t_fresh,
    pad_code,
    pad_val,
    pad_coef,
    col_code,
    col_val,
    col_coef,
    b,
):
    """Assemble only the right-hand side of station ``j`` when its LU is cached."""
    n2, n1, m = T.shape
    b[:] = 0.0
    lam_prev, lam_cur = _station_lambdas(j, c2, s2h)
    for k in range(m):
        base = k * n1
        for i in range(n1):
            row = base + i
            rcp = rc[j, i, k]
            F_in = Fth[j, i, k]
            if F_in >= 0.0:
                if j == 0:
                    Tf = t_in[i, k]
                elif j == 1:
                    t0 = T[0, i, k]
                    Tf = (
                        t0 + lam_prev * (t0 - t_in[i, k]) if Fth[0, i, k] >= 0.0 else t0
                    )
                else:
                    Tf = T[j - 1, i, k] + lam_prev * (T[j - 1, i, k] - T[j - 2, i, k])
                b[row] += rcp * F_in * Tf
            F_out = Fth[j + 1, i, k]
            if F_out >= 0.0:
                if j == 0:
                    if F_in >= 0.0:
                        b[row] += rcp * F_out * lam_cur * t_in[i, k]
                else:
                    b[row] += rcp * F_out * lam_cur * T[j - 1, i, k]
            else:
                Tn = T[j + 1, i, k] if j < n2 - 1 else t_fresh
                b[row] -= rcp * F_out * Tn
            b[row] += source[j, i, k]
    for k in range(m):
        F0 = Fr[j, 0, k]
        if F0 > 0.0:
            s = F0 * rc[j, 0, k] * (-1.0)
            b[k * n1] -= s * t_fresh
        Fn = Fr[j, n1, k]
        if Fn < 0.0:
            s = Fn * rc[j, n1 - 1, k]
            b[k * n1 + n1 - 1] -= s * t_fresh
    for i in range(n1):
        A = area[j, i]
        for side in range(2):
            if side == 0:
                row, code, val, coef = i, pad_code, pad_val[j, i], pad_coef[j, i]
            else:
                row, code, val, coef = (
                    (m - 1) * n1 + i,
                    col_code,
                    col_val[j, i],
                    col_coef[j, i],
                )
            if code == 1:
                b[row] += val * A
            elif code == 2:
                b[row] += coef * A * val
            else:
                b[row] = val


@njit(cache=True)
def _compute_wall_heat(
    Fth,
    Fr,
    Fe,
    rc,
    ke,
    source,
    area,
    hh,
    eta,
    c1,
    s1h,
    c2,
    s2h,
    T,
    t_in,
    t_fresh,
    q_pad,
    q_col,
):
    """Compute pad and collar heat fluxes into the film across all stations."""
    n2, n1, m = T.shape
    res_pad = np.empty(n1)
    res_col = np.empty(n1)
    for j in range(n2):
        lam_prev, lam_cur = _station_lambdas(j, c2, s2h)
        for side in range(2):
            k = 0 if side == 0 else m - 1
            res = res_pad if side == 0 else res_col
            for i in range(n1):
                rcp = rc[j, i, k]
                s = -source[j, i, k]
                F_in = Fth[j, i, k]
                if F_in >= 0.0:
                    if j == 0:
                        Tf = t_in[i, k]
                    elif j == 1:
                        t0 = T[0, i, k]
                        Tf = (
                            t0 + lam_prev * (t0 - t_in[i, k])
                            if Fth[0, i, k] >= 0.0
                            else t0
                        )
                    else:
                        Tf = T[j - 1, i, k] + lam_prev * (
                            T[j - 1, i, k] - T[j - 2, i, k]
                        )
                    s -= rcp * F_in * Tf
                else:
                    s += (-rcp * F_in) * T[j, i, k]
                F_out = Fth[j + 1, i, k]
                if F_out >= 0.0:
                    if j == 0:
                        if F_in >= 0.0:
                            s += rcp * F_out * (1.0 + lam_cur) * T[0, i, k]
                            s -= rcp * F_out * lam_cur * t_in[i, k]
                        else:
                            s += rcp * F_out * T[0, i, k]
                    else:
                        s += rcp * F_out * (1.0 + lam_cur) * T[j, i, k]
                        s -= rcp * F_out * lam_cur * T[j - 1, i, k]
                else:
                    Tn = T[j + 1, i, k] if j < n2 - 1 else t_fresh
                    s += rcp * F_out * Tn
                res[i] = s
            for f in range(n1 + 1):
                F = Fr[j, f, k]
                if F == 0.0:
                    continue
                if F > 0.0:
                    up = f - 1
                    if up < 0:
                        Tf = t_fresh
                    elif up >= 1:
                        mu = (s1h[f] - c1[up]) / (c1[up] - c1[up - 1])
                        Tf = (1.0 + mu) * T[j, up, k] - mu * T[j, up - 1, k]
                    else:
                        Tf = T[j, up, k]
                else:
                    up = f
                    if up > n1 - 1:
                        Tf = t_fresh
                    elif up <= n1 - 2:
                        mu = (c1[up] - s1h[f]) / (c1[up + 1] - c1[up])
                        Tf = (1.0 + mu) * T[j, up, k] - mu * T[j, up + 1, k]
                    else:
                        Tf = T[j, up, k]
                if f > 0:
                    res[f - 1] += F * rc[j, f - 1, k] * Tf
                if f < n1:
                    res[f] -= F * rc[j, f, k] * Tf
        for i in range(n1):
            A = area[j, i]
            hij = hh[j, i]
            G0 = 0.5 * (ke[j, i, 0] + ke[j, i, 1]) * A / (hij * (eta[1] - eta[0]))
            res_pad[i] += G0 * (T[j, i, 0] - T[j, i, 1])
            F0 = Fe[j, i, 1]
            if F0 != 0.0:
                if abs(F0) * 0.5 * (rc[j, i, 0] + rc[j, i, 1]) <= 2.0 * G0:
                    w_lo, w_hi = 0.5, 0.5
                elif F0 > 0.0:
                    w_lo, w_hi = 1.0, 0.0
                else:
                    w_lo, w_hi = 0.0, 1.0
                res_pad[i] += F0 * rc[j, i, 0] * (w_lo * T[j, i, 0] + w_hi * T[j, i, 1])
            Gm = (
                0.5
                * (ke[j, i, m - 2] + ke[j, i, m - 1])
                * A
                / (hij * (eta[m - 1] - eta[m - 2]))
            )
            res_col[i] += Gm * (T[j, i, m - 1] - T[j, i, m - 2])
            Fm = Fe[j, i, m - 1]
            if Fm != 0.0:
                if abs(Fm) * 0.5 * (rc[j, i, m - 2] + rc[j, i, m - 1]) <= 2.0 * Gm:
                    w_lo, w_hi = 0.5, 0.5
                elif Fm > 0.0:
                    w_lo, w_hi = 1.0, 0.0
                else:
                    w_lo, w_hi = 0.0, 1.0
                res_col[i] += (-Fm * rc[j, i, m - 1]) * (
                    w_lo * T[j, i, m - 2] + w_hi * T[j, i, m - 1]
                )
            q_pad[j, i] = res_pad[i] / A
            q_col[j, i] = res_col[i] / A


@njit(cache=True)
def _assemble_station(
    j,
    walls,
    Fth,
    Fr,
    Fe,
    rc,
    ke,
    source,
    area,
    hh,
    deta,
    eta,
    c1,
    s1h,
    c2,
    s2h,
    T,
    t_in,
    t_fresh,
    pad_code,
    pad_val,
    pad_coef,
    col_code,
    col_val,
    col_coef,
    bw,
    ab,
    b,
):
    """Finite-volume system of station ``j`` in LAPACK ``gbsv`` band layout.

    Unknown ``(i, k)`` has index ``k n1 + i``. With ``walls=False`` the wall
    conditions are left out (adiabatic, no Dirichlet rows): the residual of a
    wall row is then the heat that enters through that wall.
    """
    n2, n1, m = T.shape
    N = n1 * m
    ab[:, :] = 0.0
    b[:] = 0.0
    # along the motion (marched) and the dissipation
    for k in range(m):
        for i in range(n1):
            row = k * n1 + i
            rcp = rc[j, i, k]
            F = Fth[j, i, k]
            if F >= 0.0:
                if j == 0:
                    Tf = t_in[i, k]
                else:
                    lam, Tp = _forward_face(j - 1, i, k, Fth, T, t_in, c2, s2h)
                    Tf = T[j - 1, i, k] + lam * (T[j - 1, i, k] - Tp)
                b[row] += rcp * F * Tf
            else:
                _band_add(ab, bw, row, row, -rcp * F)
            F = Fth[j + 1, i, k]
            if F >= 0.0:
                lam, Tp = _forward_face(j, i, k, Fth, T, t_in, c2, s2h)
                _band_add(ab, bw, row, row, rcp * F * (1.0 + lam))
                b[row] += rcp * F * lam * Tp
            else:
                Tn = T[j + 1, i, k] if j < n2 - 1 else t_fresh
                b[row] -= rcp * F * Tn
            b[row] += source[j, i, k]
    # across the motion: face f between cells f - 1 and f
    for k in range(m):
        for f in range(n1 + 1):
            F = Fr[j, f, k]
            if F == 0.0:
                continue
            colA = -1
            colB = -1
            cA = 0.0
            cB = 0.0
            const = 0.0
            if F > 0.0:
                up = f - 1
                if up < 0:
                    const = t_fresh
                elif up >= 1:
                    mu = (s1h[f] - c1[up]) / (c1[up] - c1[up - 1])
                    colA = k * n1 + up
                    cA = 1.0 + mu
                    colB = colA - 1
                    cB = -mu
                else:
                    colA = k * n1 + up
                    cA = 1.0
            else:
                up = f
                if up > n1 - 1:
                    const = t_fresh
                elif up <= n1 - 2:
                    mu = (c1[up] - s1h[f]) / (c1[up + 1] - c1[up])
                    colA = k * n1 + up
                    cA = 1.0 + mu
                    colB = colA + 1
                    cB = -mu
                else:
                    colA = k * n1 + up
                    cA = 1.0
            for side in range(2):
                cell = f - 1 + side
                if cell < 0 or cell > n1 - 1:
                    continue
                s = F * rc[j, cell, k] * (1.0 - 2.0 * side)
                row = k * n1 + cell
                if colA >= 0:
                    _band_add(ab, bw, row, colA, s * cA)
                if colB >= 0:
                    _band_add(ab, bw, row, colB, s * cB)
                b[row] -= s * const
    # across the film: face f between cells f - 1 (below) and f (above)
    for i in range(n1):
        A = area[j, i]
        hij = hh[j, i]
        for f in range(1, m):
            lo = (f - 1) * n1 + i
            hi = f * n1 + i
            G = (
                0.5
                * (ke[j, i, f - 1] + ke[j, i, f])
                * A
                / (hij * (eta[f] - eta[f - 1]))
            )
            _band_add(ab, bw, lo, lo, G)
            _band_add(ab, bw, lo, hi, -G)
            _band_add(ab, bw, hi, hi, G)
            _band_add(ab, bw, hi, lo, -G)
            F = Fe[j, i, f]
            if F == 0.0:
                continue
            c_lo = F * rc[j, i, f - 1]
            c_hi = -F * rc[j, i, f]
            if abs(F) * 0.5 * (rc[j, i, f - 1] + rc[j, i, f]) <= 2.0 * G:
                w_lo, w_hi = 0.5, 0.5
            elif F > 0.0:
                w_lo, w_hi = 1.0, 0.0
            else:
                w_lo, w_hi = 0.0, 1.0
            _band_add(ab, bw, lo, lo, c_lo * w_lo)
            _band_add(ab, bw, lo, hi, c_lo * w_hi)
            _band_add(ab, bw, hi, lo, c_hi * w_lo)
            _band_add(ab, bw, hi, hi, c_hi * w_hi)
    if not walls:
        return
    for i in range(n1):
        A = area[j, i]
        for side in range(2):
            if side == 0:
                row, code, val, coef = i, pad_code, pad_val[j, i], pad_coef[j, i]
            else:
                row, code, val, coef = (
                    (m - 1) * n1 + i,
                    col_code,
                    col_val[j, i],
                    col_coef[j, i],
                )
            if code == 1:
                b[row] += val * A
            elif code == 2:
                _band_add(ab, bw, row, row, coef * A)
                b[row] += coef * A * val
            else:
                for c in range(max(0, row - bw), min(N, row + bw + 1)):
                    ab[2 * bw + row - c, c] = 0.0
                ab[2 * bw, row] = 1.0
                b[row] = val


@njit(cache=True)
def _wall_residuals(ab, bw, b, T_station, area_row, q_pad, q_col):
    """Heat into the film through both walls of one station (residuals of the wall rows)."""
    n1, m = T_station.shape
    N = n1 * m
    x = np.empty(N)
    for k in range(m):
        for i in range(n1):
            x[k * n1 + i] = T_station[i, k]
    for side in range(2):
        for i in range(n1):
            row = i if side == 0 else (m - 1) * n1 + i
            s = -b[row]
            for c in range(max(0, row - bw), min(N, row + bw + 1)):
                s += ab[2 * bw + row - c, c] * x[c]
            if side == 0:
                q_pad[i] = s / area_row[i]
            else:
                q_col[i] = s / area_row[i]


@dataclass(frozen=True)
class MarchedFilm:
    """Temperature field of a theta-marched film (:func:`solve_marched`).

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh.
    flow : CrossFilmFlow
        Velocity profiles and dissipation used by the march.
    temperature : numpy.ndarray
        ``(n_nodes, m)`` temperature at the column points, K: the cell values,
        except on the leading-edge inflow (the inlet temperature), the
        trailing-edge outflow (the outflow face value) and walls with a given
        temperature.
    heat_capacity : numpy.ndarray
        ``(n_nodes, m)`` ``rho c_p`` used, J/(m^3 K).
    conductivity : numpy.ndarray
        ``(n_nodes, m)`` effective conductivity ``k_e``, W/(m K).
    heat_flux_pad, heat_flux_collar : numpy.ndarray
        ``(n_nodes,)`` mean heat flux into the film over each node's cell
        through the pad and through the moving surface, W/m^2.
    cell_area : numpy.ndarray
        ``(n_nodes,)`` area of each node's dual cell, m^2 (they sum to the
        film area).
    cell_dissipation : numpy.ndarray
        ``(n_nodes,)`` dissipation in each node's dual cell (all the cells of
        its column), W.
    edge_flow : dict
        Net volume outflow of the march through each edge (``leading``,
        ``trailing``, ``inner``, ``outer``), m^3/s.
    edge_enthalpy : dict
        Net enthalpy outflow ``sum rho c_p F T_face`` through each edge, W.
    reversed_flow : numpy.ndarray
        ``(n_nodes, m)`` points with a negative velocity along the motion.
    inlet_temperature : numpy.ndarray
        ``(n1, m)`` temperature of the leading-edge inflow, K.
    fresh_temperature : float
        Temperature of the inflow through the radial (side) edges and of the
        backflow at the trailing edge, K.
    record : ConvergenceRecord
        ``"march"``: one sweep when no flow along the motion is reversed;
        otherwise the evaluations of the symmetric sweep pair (Anderson
        mixing), residual history the largest change of the lagged
        (downstream) temperatures, K.
    trailing_bulk_temperature : float, optional
        Enthalpy-weighted (``rho c_p``-flow-weighted) temperature of the
        trailing-edge outflow faces, K.
    """

    mesh: object
    flow: CrossFilmFlow
    temperature: np.ndarray
    heat_capacity: np.ndarray
    conductivity: np.ndarray
    heat_flux_pad: np.ndarray
    heat_flux_collar: np.ndarray
    cell_area: np.ndarray
    cell_dissipation: np.ndarray
    edge_flow: dict
    edge_enthalpy: dict
    reversed_flow: np.ndarray
    inlet_temperature: np.ndarray
    fresh_temperature: float
    record: ConvergenceRecord
    trailing_bulk_temperature: float = None

    @property
    def eta(self):
        """Column points ``y/h``."""
        return self.flow.eta

    @property
    def pad_temperature(self):
        """``(n_nodes,)`` temperature of the pad surface, K."""
        return self.temperature[:, 0]

    @property
    def collar_temperature(self):
        """``(n_nodes,)`` temperature of the moving surface, K."""
        return self.temperature[:, -1]

    @property
    def mean_temperature(self):
        """``(n_nodes,)`` cross-film mean temperature ``int T deta`` (trapezoid), K."""
        return self.temperature @ _cell_widths(self.eta)

    @property
    def bulk_temperature(self):
        """``(n_nodes,)`` mixing-cup temperature of the flow along the motion, K.

        ``sum_k q_k T_k / sum_k q_k`` with ``q_k`` the cell fluxes along the
        motion (:attr:`CrossFilmFlow.cell_flux`).
        """
        q = self.flow.cell_flux[:, :, 1]
        return np.sum(q * self.temperature, axis=1) / np.sum(q, axis=1)

    @property
    def T_max(self):
        """Maximum film temperature, K."""
        return float(np.max(self.temperature))

    def dissipation_power(self):
        """Dissipation of the march (the sum of its cell sources), W."""
        return float(np.sum(self.cell_dissipation))

    def wall_heat(self):
        """Heat into the film through the pad and the moving surface, W.

        Returns
        -------
        pad, collar : float
            ``sum q A`` over the cells.
        """
        return float(self.cell_area @ self.heat_flux_pad), float(
            self.cell_area @ self.heat_flux_collar
        )

    def enthalpy_outflow(self, node_flow):
        """Net enthalpy outflow from the consistent node flows of the Reynolds solution, W.

        An independent check of the march (it does not use the march's own
        face fluxes): each boundary node carries its consistent flow ``Q_i``
        (outflow positive, :func:`film_flow`) at the mixing-cup ``rho c_p T`` of
        its column, weighted by the cell fluxes normal to the edge
        (:attr:`CrossFilmFlow.cell_flux`). Inflow carries the inlet temperature
        through the leading edge and the fresh-oil temperature through the
        other edges.

        Parameters
        ----------
        node_flow : array_like
            ``(n_nodes,)`` consistent boundary flows, m^3/s.

        Returns
        -------
        float
            ``sum_i Q_i (rho c_p T)_i``, W.
        """
        Q = np.asarray(node_flow, dtype=float)
        mesh = self.mesh
        T_in = self.inlet_temperature[mesh.i_nodes]
        total = 0.0
        sides = {
            "leading": (1, -1.0),
            "trailing": (1, 1.0),
            "inner": (0, -1.0),
            "outer": (0, 1.0),
        }
        for name, mask in edge_masks(mesh).items():
            axis, sign = sides[name]
            nodes = np.flatnonzero(mask & (Q != 0.0))
            if nodes.size == 0:
                continue
            q = sign * self.flow.cell_flux[nodes, :, axis]
            T = self.temperature[nodes]
            T_inflow = T_in[nodes] if name == "leading" else self.fresh_temperature
            T = np.where(q < 0.0, T_inflow, T)
            e = self.heat_capacity[nodes] * T
            den = q.sum(axis=1)
            safe = np.where(den != 0.0, den, 1.0)
            ratio = np.where(den != 0.0, np.sum(q * e, axis=1) / safe, e.mean(axis=1))
            total += float(Q[nodes] @ ratio)
        return total


def _centroids_to_nodes(values, centroids, nodes, axis):
    """Linear interpolation (extrapolation at the ends) of cell values to the nodes along ``axis``."""
    v = np.moveaxis(values, axis, 0)
    n = nodes.size
    out = np.empty_like(v)
    if n < 2:
        return values.copy()
    hi = np.clip(np.searchsorted(centroids, nodes), 1, n - 1)
    lo = hi - 1
    t = (nodes - centroids[lo]) / (centroids[hi] - centroids[lo])
    shape = (n,) + (1,) * (v.ndim - 1)
    t = t.reshape(shape)
    out[:] = v[lo] + t * (v[hi] - v[lo])
    return np.moveaxis(out, 0, axis)


def _dual_average(nodes, polar=False):
    """Averages of the piecewise-linear interpolant over the dual cells.

    ``B[l, a]`` is the mean of the hat function of node ``a`` over the dual
    cell of node ``l`` (weighted by the coordinate itself when ``polar``, the
    radius in ``r dr``). Exact for linear fields.
    """
    n = nodes.size
    faces, _ = _dual(nodes)
    g = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    B = np.zeros((n, n))
    for e in range(n - 1):
        a, c = nodes[e], nodes[e + 1]
        mid = 0.5 * (a + c)
        for lo, hi, cell in ((a, mid, e), (mid, c, e + 1)):
            x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * g
            w = 0.5 * (hi - lo) * (x if polar else np.ones(2))
            t = (x - a) / (c - a)
            B[cell, e] += w @ (1.0 - t)
            B[cell, e + 1] += w @ t
    return B / B.sum(axis=1, keepdims=True)


def _dual(nodes):
    """Faces (midpoints, ends included) and centroids of the dual cells of a node line."""
    faces = np.concatenate([[nodes[0]], 0.5 * (nodes[:-1] + nodes[1:]), [nodes[-1]]])
    return faces, 0.5 * (faces[:-1] + faces[1:])


class MarchedSystem:
    """Frozen-flow marched energy problem, factorised station by station.

    Everything that does not depend on the boundary temperatures is prepared
    once: the cross-film flow (:func:`cross_film_flow`), the conservative face
    fluxes, the dissipation sources and, on the first solve, the banded LU
    factors of the station systems (they depend on the fluxes, ``rho c_p``,
    ``k_e`` and the kinds and coefficients of the wall conditions, not on any
    temperature). :meth:`solve` then marches for given inlet, fresh-oil and
    wall temperatures (or wall fluxes) with one banded back-substitution per
    station, so several boundary data on the same flow (superposition of
    responses) cost one factorisation per station in total.

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh (the stations are its ``s2`` lines).
    h, p, speed, viscosity, heat_capacity, conductivity :
        As in :func:`solve_marched`.
    pad, collar : WallCondition, optional
        Wall kinds and convection coefficients (their values are only
        defaults of :meth:`solve`). Default adiabatic.
    eddy_viscosity, specific_heat, turbulent_prandtl, eta, atol, max_sweeps :
        As in :func:`solve_marched`.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.rectangle(0.01, 0.5, 3, 11)
    >>> n = mesh.n_nodes
    >>> system = MarchedSystem(mesh, np.full(n, 50e-6), np.zeros(n), 1.0, 0.03, 1.7e6, 0.13,
    ...                        pad=WallCondition.temperature(313.15),
    ...                        collar=WallCondition.temperature(313.15))
    >>> a = system.solve(313.15, collar_value=333.15)
    >>> b = system.solve(313.15, collar_value=334.15)
    >>> bool(np.all(b.temperature[:, -1] - a.temperature[:, -1] == 1.0))
    True
    """

    def __init__(
        self,
        mesh,
        h,
        p,
        speed,
        viscosity,
        heat_capacity,
        conductivity,
        pad=None,
        collar=None,
        eddy_viscosity=None,
        specific_heat=None,
        turbulent_prandtl=TURBULENT_PRANDTL,
        eta=None,
        atol=1e-6,
        max_sweeps=30,
    ):
        if not float(speed) > 0.0:
            raise ValueError(
                "the marched energy equation needs a positive speed (motion toward s2)"
            )
        n = mesh.n_nodes
        n1, n2 = mesh.n1, mesh.n2
        eta = _check_eta(cross_film_points() if eta is None else eta)
        m = eta.size
        mu = _points(viscosity, n, m, "viscosity")
        if eddy_viscosity is not None:
            mu_t = _points(eddy_viscosity, n, m, "eddy_viscosity")
            if np.any(mu_t < 0.0):
                raise ValueError("eddy_viscosity must be non-negative")
            if specific_heat is None:
                raise ValueError(
                    "eddy_viscosity needs specific_heat (k_e = k + c_p mu_t / Pr_t)"
                )
            if not float(turbulent_prandtl) > 0.0:
                raise ValueError("turbulent_prandtl must be positive")
            cp = _points(specific_heat, n, m, "specific_heat")
        else:
            mu_t = np.zeros((n, m))
            cp = np.zeros((n, m))
        h = _nodal(h, n, "h")
        flow = cross_film_flow(mesh, h, p, speed, mu + mu_t, eta)
        rc = _points(heat_capacity, n, m, "heat_capacity")
        kk = _points(conductivity, n, m, "conductivity")
        if not (np.all(rc > 0.0) and np.all(kk > 0.0)):
            raise ValueError("heat_capacity and conductivity must be positive")
        ke = kk + cp * mu_t / float(turbulent_prandtl)
        pad = WallCondition.adiabatic() if pad is None else pad
        collar = WallCondition.adiabatic() if collar is None else collar
        for wall in (pad, collar):
            if not isinstance(wall, WallCondition):
                raise TypeError("pad and collar must be WallCondition instances")

        # ---- geometry of the dual cells (station-major grids (n2, n1, ...)) ----
        idx = mesh.node_index.T
        self._idx = idx

        s1h, c1 = _dual(np.asarray(mesh.s1, dtype=float))
        s2h, c2 = _dual(np.asarray(mesh.s2, dtype=float))
        d1, d2 = np.diff(s1h), np.diff(s2h)
        polar = mesh.coordinates == "polar"
        if polar:
            across = 0.5 * (s1h[1:] ** 2 - s1h[:-1] ** 2)  # int r dr over the dual cell
            r_face = s1h
        else:
            across = d1
            r_face = np.ones(n1 + 1)
        area = np.ascontiguousarray(d2[:, None] * across[None, :])  # (n2, n1)
        deta = _cell_widths(eta)

        # ---- face fluxes (volume, m^3/s) -------------------------------------
        # nodal fields are taken as bilinear: face fluxes and cell sources are the
        # averages of the interpolants over the face or the cell
        q_al = self._grid(flow.cell_flux[:, :, 1])  # (n2, n1, m) per unit width
        q_ac = self._grid(flow.cell_flux[:, :, 0])
        B1 = _dual_average(np.asarray(mesh.s1, dtype=float), polar=False)
        B1w = _dual_average(np.asarray(mesh.s1, dtype=float), polar=polar)
        B2 = _dual_average(np.asarray(mesh.s2, dtype=float), polar=False)
        q_al = np.concatenate(
            [q_al[:1], 0.5 * (q_al[:-1] + q_al[1:]), q_al[-1:]]
        )  # at the s2 faces
        Fth = np.matmul(B1, q_al) * d1[None, :, None]  # face j between cells j - 1, j
        q_ac = np.concatenate(
            [q_ac[:, :1], 0.5 * (q_ac[:, :-1] + q_ac[:, 1:]), q_ac[:, -1:]], axis=1
        )
        Fr = np.tensordot(B2, q_ac, axes=(1, 0)) * (
            r_face[None, :, None] * d2[:, None, None]
        )
        # smallest correction of the across-motion faces that makes every column
        # divergence-free (per station), spread over the cells by their width
        defect = (Fth[1:] - Fth[:-1]).sum(axis=2) + (Fr[:, 1:] - Fr[:, :-1]).sum(
            axis=2
        )  # (n2, n1)
        S = np.concatenate(
            [np.zeros((n2, 1)), np.cumsum(defect, axis=1)], axis=1
        )  # (n2, n1 + 1)
        delta = S.mean(axis=1, keepdims=True) - S
        Fr += delta[:, :, None] * deta[None, None, :]
        # cross-film faces from continuity, cell by cell from the pad up
        net = (Fth[1:] - Fth[:-1]) + (
            Fr[:, 1:] - Fr[:, :-1]
        )  # (n2, n1, m) net in-plane outflow
        Fe = np.zeros((n2, n1, m + 1))
        Fe[:, :, 1:] = -np.cumsum(net, axis=2)
        Fe[:, :, -1] = 0.0

        hphi = self._grid(h[:, None] * flow.dissipation)
        source = np.tensordot(B2, np.matmul(B1w, hphi), axes=(1, 0))
        source *= area[:, :, None] * deta[None, None, :]

        self.mesh = mesh
        self.flow = flow
        self.eta = eta
        self.pad = pad
        self.collar = collar
        self.heat_capacity = rc
        self.conductivity = ke
        self.atol = float(atol)
        self.max_sweeps = int(max_sweeps)
        self._n = (n, n1, n2, m)
        self._s = (s1h, c1, s2h, c2)
        self._area = area
        self._fluxes = (Fth, Fr, Fe)
        self._source = source
        self._rcg = self._grid(rc)
        self._keg = self._grid(ke)
        self._hg = self._grid(h)
        self._deta = deta
        self._pad_code, self._pad_coef = self._wall_kind(pad)
        self._col_code, self._col_coef = self._wall_kind(collar)
        N = n1 * m
        self._bw = max(n1, 2)
        self._N = N
        self._lu = None
        # downstream values read by reversed faces: the only input of a sweep
        lagged = np.zeros((n2, n1, m), dtype=bool)
        lagged[1:] = Fth[1:-1] < 0.0
        self._lagged = lagged

    def _grid(self, a):
        return np.ascontiguousarray(np.asarray(a)[self._idx])

    def _wall_kind(self, wall):
        n = self._n[0] if hasattr(self, "_n") else self.mesh.n_nodes
        coef = _nodal(
            0.0 if wall.coefficient is None else wall.coefficient, n, "wall coefficient"
        )
        return _WALL_CODES[wall.kind], self._grid(coef)

    def _wall_values(self, value, default):
        n = self._n[0]
        v = default.value if value is None else value
        v = _nodal(v, n, "wall value")
        if not np.all(np.isfinite(v)):
            raise ValueError("wall values must be finite")
        return self._grid(v)

    @property
    def reversed_flow(self):
        """Whether any face along the motion carries reversed flow (iterated sweeps)."""
        return bool(self._lagged.any())

    def parabolic_inlet(self, mean_temperature, collar_temperature, floor=None):
        """Leading-edge inflow profile that rises from the pad to the collar.

        Heinrichson (2007, eq. 2.26) feeds the pad with
        ``T(eta) = T_c - dT (1 - eta^2)`` (``eta = 0`` at the pad, 1 at the
        moving surface): the collar temperature ``T_c`` on the collar, a
        colder ``T_c - dT`` on the pad and zero slope at the collar. ``dT``
        is one number per pad, chosen so that the inflow mixing-cup
        temperature over the leading-edge faces (weights ``rho c_p F`` of the
        faces with inflow, as :attr:`MarchedFilm.trailing_bulk_temperature`)
        equals ``mean_temperature``: the inlet enthalpy is that of a uniform
        inflow at ``mean_temperature``. The profile is affine in both
        temperatures, so responses to them superpose.

        With a ``floor`` (the fresh-oil temperature: no oil in the bearing is
        colder), a pad side below it is lifted by blending the profile with
        the uniform inflow, ``T_m + s (T(eta) - T_m)`` with the largest
        ``s <= 1`` that keeps ``T >= floor`` (``s = 0`` when ``T_m`` is below
        the floor); the mixing-cup mean stays ``T_m``, the collar side is then
        below ``T_c``, and the profile is no longer affine.

        Parameters
        ----------
        mean_temperature : float
            Mixing-cup inflow temperature (the carry-over mix), K.
        collar_temperature : float
            Temperature of the moving surface, K.
        floor : float, optional
            Lowest inflow temperature, K. Default None (no limit).

        Returns
        -------
        numpy.ndarray
            ``(n1, m)`` inflow temperatures (input of :meth:`solve`). A
            leading edge without inflow returns the uniform
            ``mean_temperature``.

        Examples
        --------
        >>> import numpy as np
        >>> from ross.bearings.film.mesh import StructuredMesh
        >>> mesh = StructuredMesh.rectangle(0.01, 0.5, 3, 11)
        >>> system = MarchedSystem(mesh, np.full(mesh.n_nodes, 50e-6), np.zeros(mesh.n_nodes),
        ...                        1.0, 0.03, 1.7e6, 0.13)
        >>> t = system.parabolic_inlet(320.0, 330.0)
        >>> F = system._fluxes[0][0]
        >>> round(float(np.sum(F * t) / np.sum(F)), 10), float(t[0, -1])
        (320.0, 330.0)
        >>> t = system.parabolic_inlet(320.0, 330.0, floor=318.0)
        >>> round(float(np.sum(F * t) / np.sum(F)), 10), round(float(t[0, 0]), 10)
        (320.0, 318.0)
        """
        t_m, t_c = float(mean_temperature), float(collar_temperature)
        n1, m = self._n[1], self._n[3]
        weight = self._rcg[0] * np.maximum(self._fluxes[0][0], 0.0)  # (n1, m)
        total = float(weight.sum())
        if not total > 0.0:
            return np.full((n1, m), t_m)
        shape = np.broadcast_to(1.0 - self.eta**2, (n1, m))
        dT = (t_c - t_m) / (float(np.sum(weight * shape)) / total)
        profile = t_c - dT * shape
        if floor is not None:
            low = t_c - dT  # the pad side
            if low < float(floor):
                s = (t_m - float(floor)) / (t_m - low) if t_m > float(floor) else 0.0
                profile = t_m + s * (profile - t_m)
        return profile

    def solve(
        self,
        inlet_temperature,
        fresh_temperature=None,
        pad_value=None,
        collar_value=None,
        initial=None,
    ):
        """March the film for given boundary data.

        Parameters
        ----------
        inlet_temperature : float or array_like
            Leading-edge inflow temperature, K: scalar, ``(n1,)`` or
            ``(n1, m)``.
        fresh_temperature : float, optional
            Side inflow and trailing backflow temperature, K. Default: the
            mean inlet temperature.
        pad_value, collar_value : float or array_like, optional
            Wall values (temperature, flux into the film or outer
            temperature, by the wall kind of the system), scalar or nodal.
            Default: the values of the system's wall conditions.
        initial : array_like, optional
            ``(n_nodes, m)`` starting temperatures of the lagged (reversed
            flow) values. Default: the inlet temperature.

        Returns
        -------
        MarchedFilm
        """
        n, n1, n2, m = self._n
        t_in = np.asarray(inlet_temperature, dtype=float)
        if t_in.ndim == 0:
            t_in = np.full((n1, m), float(t_in))
        elif t_in.shape == (n1,):
            t_in = np.repeat(t_in[:, None], m, axis=1)
        elif t_in.shape != (n1, m):
            raise ValueError(
                f"inlet_temperature must be a scalar, ({n1},) or ({n1}, {m})"
            )
        if not np.all(t_in > 0.0):
            raise ValueError("inlet_temperature must be positive (K)")
        t_in = np.ascontiguousarray(t_in)
        t_fresh = (
            float(np.mean(t_in))
            if fresh_temperature is None
            else float(fresh_temperature)
        )
        if not t_fresh > 0.0:
            raise ValueError("fresh_temperature must be positive (K)")
        pad_val = self._wall_values(pad_value, self.pad)
        col_val = self._wall_values(collar_value, self.collar)
        for code, val in ((self._pad_code, pad_val), (self._col_code, col_val)):
            if code == 0 and not np.all(val > 0.0):
                raise ValueError("wall temperatures must be positive (K)")

        s1h, c1, s2h, c2 = self._s
        Fth, Fr, Fe = self._fluxes
        area = self._area
        if initial is None:
            T = np.ascontiguousarray(np.broadcast_to(t_in, (n2, n1, m)), dtype=float)
        else:
            T = self._grid(_points(initial, n, m, "initial"))
        N = self._N
        bw = self._bw
        ab = None
        b = np.zeros(N)
        rcg, keg, source, hg, eta = (
            self._rcg,
            self._keg,
            self._source,
            self._hg,
            self.eta,
        )
        args = (
            Fth,
            Fr,
            Fe,
            rcg,
            keg,
            source,
            area,
            hg,
            self._deta,
            eta,
            c1,
            s1h,
            c2,
            s2h,
        )
        rhs_args = (Fth, Fr, rcg, source, area, c2, s2h)
        walls = (
            self._pad_code,
            pad_val,
            self._pad_coef,
            self._col_code,
            col_val,
            self._col_coef,
        )
        if self._lu is None:
            self._lu = [None] * n2
        lu_list = self._lu
        dgbtrs = lapack.dgbtrs

        def sweep(stations=range(n2)):
            nonlocal ab
            for j in stations:
                entry = lu_list[j]
                if entry is None:
                    if ab is None:
                        ab = np.zeros((3 * bw + 1, N), order="F")
                    _assemble_station(
                        j, True, *args, T, t_in, t_fresh, *walls, bw, ab, b
                    )
                    lu, piv, info = lapack.dgbtrf(ab, bw, bw)
                    count_factorization("march")
                    if info != 0:
                        raise np.linalg.LinAlgError(
                            f"marched energy: singular station system (dgbtrf info {info})"
                        )
                    entry = (lu, piv)
                    lu_list[j] = entry
                else:
                    _assemble_station_rhs(j, *rhs_args, T, t_in, t_fresh, *walls, b)
                lu, piv = entry
                x, info = dgbtrs(lu, bw, bw, b, piv, overwrite_b=True)
                T[j] = x.reshape(m, n1).T

        lagged = self._lagged
        if not lagged.any():
            sweep()
            ok = bool(np.all(np.isfinite(T)))
            record = ConvergenceRecord(
                "march",
                1,
                [0.0 if ok else float("nan")],
                ok,
                "converged" if ok else "nan",
            )
        else:
            # symmetric sweeps: the forward pass carries the forward flow, the
            # backward pass carries the reversed flow upstream in one pass; the
            # pair is an affine map of the lagged values, accelerated by Anderson
            # mixing (GMRES-like for a linear map)
            backward = range(n2 - 1, -1, -1)

            def g(x):
                T[lagged] = x
                sweep()
                sweep(backward)
                out = T[lagged].copy()
                return out, None, bool(np.all(np.isfinite(T)))

            result = anderson_fixed_point(
                g,
                T[lagged].copy(),
                atol=self.atol,
                depth=10,
                max_iterations=self.max_sweeps,
                relaxation=1.0,
                name="march",
                warn=False,
            )
            record = result.record
        record.warn()

        # ---- wall heat: residual of the wall rows without the wall terms --------
        q_pad = np.empty((n2, n1))
        q_col = np.empty((n2, n1))
        _compute_wall_heat(
            Fth,
            Fr,
            Fe,
            rcg,
            keg,
            source,
            area,
            hg,
            eta,
            c1,
            s1h,
            c2,
            s2h,
            T,
            t_in,
            t_fresh,
            q_pad,
            q_col,
        )

        # ---- edge flows and enthalpies (the march's own face values) -----------
        rcg = self._rcg
        lamN = (s2h[-1] - c2[-1]) / (c2[-1] - c2[-2])
        T_lead = np.where(Fth[0] >= 0.0, t_in, T[0])
        T_trail = np.where(Fth[-1] >= 0.0, T[-1] + lamN * (T[-1] - T[-2]), t_fresh)
        mu_in = (c1[0] - s1h[0]) / (c1[1] - c1[0])
        mu_out = (s1h[-1] - c1[-1]) / (c1[-1] - c1[-2])
        T_inner = np.where(
            Fr[:, 0] > 0.0, t_fresh, T[:, 0] + mu_in * (T[:, 0] - T[:, 1])
        )
        T_outer = np.where(
            Fr[:, -1] < 0.0, t_fresh, T[:, -1] + mu_out * (T[:, -1] - T[:, -2])
        )
        edge_flow = {
            "leading": -float(Fth[0].sum()),
            "trailing": float(Fth[-1].sum()),
            "inner": -float(Fr[:, 0].sum()),
            "outer": float(Fr[:, -1].sum()),
        }
        edge_enthalpy = {
            "leading": -float(np.sum(rcg[0] * Fth[0] * T_lead)),
            "trailing": float(np.sum(rcg[-1] * Fth[-1] * T_trail)),
            "inner": -float(np.sum(rcg[:, 0] * Fr[:, 0] * T_inner)),
            "outer": float(np.sum(rcg[:, -1] * Fr[:, -1] * T_outer)),
        }
        out = rcg[-1] * np.maximum(Fth[-1], 0.0)
        trailing_bulk = (
            float(np.sum(out * T_trail) / np.sum(out)) if np.sum(out) > 0.0 else np.nan
        )

        # ---- nodal field: cell values (at the dual-cell centroids) interpolated
        # linearly to the nodes, the inflow of the leading edge at the inlet
        # temperature, given wall temperatures
        mesh = self.mesh
        idx = self._idx
        T_rep = _centroids_to_nodes(T, c2, np.asarray(mesh.s2, dtype=float), axis=0)
        T_rep = _centroids_to_nodes(T_rep, c1, np.asarray(mesh.s1, dtype=float), axis=1)
        T_rep[0] = np.where(Fth[0] > 0.0, t_in, T_rep[0])
        if self._pad_code == 0:
            T_rep[:, :, 0] = pad_val
        if self._col_code == 0:
            T_rep[:, :, -1] = col_val
        nodal = np.empty((n, m))
        nodal[idx] = T_rep
        qp = np.empty(n)
        qp[idx] = q_pad
        qc = np.empty(n)
        qc[idx] = q_col
        cell_area = np.empty(n)
        cell_area[idx] = area
        cell_dissipation = np.empty(n)
        cell_dissipation[idx] = self._source.sum(axis=2)
        return MarchedFilm(
            mesh=mesh,
            flow=self.flow,
            temperature=nodal,
            heat_capacity=self.heat_capacity,
            conductivity=self.conductivity,
            heat_flux_pad=qp,
            heat_flux_collar=qc,
            cell_area=cell_area,
            cell_dissipation=cell_dissipation,
            edge_flow=edge_flow,
            edge_enthalpy=edge_enthalpy,
            reversed_flow=self.flow.velocity[:, :, 1] < 0.0,
            inlet_temperature=t_in,
            fresh_temperature=t_fresh,
            record=record,
            trailing_bulk_temperature=trailing_bulk,
        )


def solve_marched(
    mesh,
    h,
    p,
    speed,
    viscosity,
    heat_capacity,
    conductivity,
    inlet_temperature,
    fresh_temperature=None,
    pad=None,
    collar=None,
    eddy_viscosity=None,
    specific_heat=None,
    turbulent_prandtl=TURBULENT_PRANDTL,
    eta=None,
    initial=None,
    atol=1e-6,
    max_sweeps=30,
):
    """Film temperature across the film, marched along the motion.

    Finite volumes (module notes) for::

        rho c_p (g u_s2 dT/ds2 + u_s1 dT/ds1 + (W/h) dT/deta)
            = h^-2 d/deta(k_e dT/deta) + Phi_v

    with ``Phi_v = mu_e |du/dy|^2`` and ``k_e = k + c_p mu_t / Pr_t``,
    solved station by station along ``s2`` (one banded LU per station).
    Boundary conditions:

    - leading edge: the inflow carries ``inlet_temperature``; where the flow
      leaves through it (reversed flow near the pad) the cell value leaves;
    - radial (``s1``) edges: inflow carries ``fresh_temperature``, outflow
      the edge cell value;
    - trailing edge: outflow carries the extrapolated cell value, backflow
      ``fresh_temperature``;
    - walls: :class:`WallCondition` (adiabatic by default).

    Reversed flow takes its downstream values from the previous sweep. With
    reversed flow the march is a forward and a backward sweep, repeated (with
    Anderson mixing of the lagged values) until they change by less than
    ``atol``; without it, one forward sweep is exact. For a constant
    ``rho c_p`` the enthalpy is conserved to round-off (at the fixed point):
    ``sum(edge_enthalpy) = dissipation_power() + sum(wall_heat())``.

    This is :class:`MarchedSystem` built and solved once; build the system
    directly to march several boundary data on the same flow.

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh (the stations are its ``s2`` lines).
    h : array_like
        ``(n_nodes,)`` film thickness, m.
    p : array_like
        ``(n_nodes,)`` pressure, Pa.
    speed : float
        Surface speed, positive (rad/s polar, m/s Cartesian).
    viscosity : float or array_like
        Molecular viscosity, Pa*s: scalar, ``(n_nodes,)`` or ``(n_nodes, m)``
        at the column points.
    heat_capacity : float or array_like
        ``rho c_p``, J/(m^3 K), same shapes.
    conductivity : float or array_like
        Molecular conductivity ``k``, W/(m K), same shapes.
    inlet_temperature : float or array_like
        Leading-edge inflow temperature, K: scalar, ``(n1,)`` per radial line
        or ``(n1, m)``.
    fresh_temperature : float, optional
        Temperature of the side inflow and of trailing-edge backflow, K.
        Default: the mean inlet temperature.
    pad, collar : WallCondition, optional
        Conditions on the pad (``eta = 0``) and on the moving surface
        (``eta = 1``). Default adiabatic.
    eddy_viscosity : array_like, optional
        Eddy viscosity ``mu_t = rho eps``, Pa*s (scalar, nodal or
        ``(n_nodes, m)``), added to the molecular viscosity in the velocity
        profiles and as ``c_p mu_t / Pr_t`` to the conductivity. Default None
        (laminar).
    specific_heat : float or array_like, optional
        ``c_p``, J/(kg K); required with ``eddy_viscosity``.
    turbulent_prandtl : float, optional
        Turbulent Prandtl number. Default 0.769.
    eta : array_like, optional
        Column points (default :func:`cross_film_points`).
    initial : array_like, optional
        ``(n_nodes, m)`` starting temperatures (the downstream values of
        reversed flow in the first sweep). Default: the inlet temperature.
    atol : float, optional
        Largest change of the lagged temperatures between sweep pairs, K.
        Default 1e-6.
    max_sweeps : int, optional
        Cap on the sweep pairs with reversed flow. Default 30.

    Returns
    -------
    MarchedFilm
        Temperatures, wall heat fluxes, edge flows and enthalpies, profiles and
        the sweep record.

    Examples
    --------
    Plane Couette flow between walls at 313.15 K and 333.15 K reaches the
    analytic profile ``T = T0 + (T1 - T0) y/h + mu U^2/(2k) (y/h)(1 - y/h)``:

    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.rectangle(0.01, 0.5, 3, 41)
    >>> n = mesh.n_nodes
    >>> film = solve_marched(mesh, np.full(n, 50e-6), np.zeros(n), 1.0, 0.03, 1.7e6, 0.13,
    ...                      313.15, pad=WallCondition.temperature(313.15),
    ...                      collar=WallCondition.temperature(333.15))
    >>> eta = film.eta
    >>> exact = 313.15 + 20.0 * eta + 0.03 / (2 * 0.13) * eta * (1 - eta)
    >>> bool(np.abs(film.temperature[-1] - exact).max() < 1e-6)
    True
    """
    system = MarchedSystem(
        mesh,
        h,
        p,
        speed,
        viscosity,
        heat_capacity,
        conductivity,
        pad=pad,
        collar=collar,
        eddy_viscosity=eddy_viscosity,
        specific_heat=specific_heat,
        turbulent_prandtl=turbulent_prandtl,
        eta=eta,
        atol=atol,
        max_sweeps=max_sweeps,
    )
    return system.solve(inlet_temperature, fresh_temperature, initial=initial)
