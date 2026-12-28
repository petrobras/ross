"""Equilibrium of a tilting pad: damped Newton with a bracketed pitch fallback.

Symmetric mode (aligned collar, identical pads, rigid point pivots): one pad
carries ``W / n_pads``. The unknowns are the film coefficients
``c = (c_0, c_x, c_y)`` of the basis ``{1, x, y}`` about the pivot, and the
equations are

    R(c) = Q(c) - (W_pad, 0, 0),    Q = S^T (p - p_ref)

(load and zero pivot moments; a line pivot holds ``c_y`` and drops the roll
equation; a fixed pad keeps only ``c_0`` and the load). The Jacobian ``dR/dc = -K3`` comes from the
discrete-consistent perturbation of the same factorisation
(:func:`ross.bearings.film.perturb.perturbation`), so Newton converges
quadratically. Steps are halved until the minimum film stays above 0.2 times
its previous value and ``|dc_0| < 0.5 c_0``, then until the scaled residual
decreases (at most ``newton_max_halvings``). When no halving reduces the
residual, the pitch is solved alone by a bracketed 1-D search (zero pitch
moment at fixed ``c_0`` and ``c_y``) and Newton restarts from there; the
fallback is recorded.

General (all-pads) mode, :func:`collar_equilibrium`: every pad is solved. The
collar coordinate is the collar film ``h_c = -s_f z`` (the pivot film of an
aligned collar; with a misaligned collar it is the mean pivot film over equally
spaced pads), the imposed collar tilts ``(alpha, beta)`` enter as fixed
coordinates, and the pad tilts ``eta_k`` are unknowns::

    c_k = (h_c, 0, 0) + G_k[:, alpha, beta] (alpha, beta) + G_k[:, eta] eta_k

    R_c   = sum_k Q_0,k - W           (absent for an imposed collar position)
    R_k   = Q_k[tilts]                (zero pivot moments)

The Jacobian is block-arrowhead (``-K3`` blocks of each pad bordered by the
collar row and column) and each Newton step eliminates the pad blocks one by
one (:func:`bordered_solve`), so a step costs O(n_pads). Fixed pads have no
``eta_k``: the only unknown is the collar film (none for an imposed position,
where the film is evaluated once).

The film of a profiled pad includes its profile
(:meth:`~ross.bearings.thrust.geometry.ThrustPadGeometry.reynolds_film`); the
perturbation basis is still ``{1, x, y}``. A deflected pad (TEHD) adds its
elastic deflection ``delta``, held fixed during the Newton iteration (the
outer TEHD loop updates it).

Flexible pivots (:mod:`ross.bearings.thrust.pivot`): the pad coordinates of
:func:`collar_equilibrium` start with the pivot compression ``z_pk`` (on
``c_0``) and each pad adds the pivot equation::

    R_p,k = Q_0,k - F_p(z_pk)

with the tangent ``-dF_p/dz`` added to the pad block of the Jacobian. In the
symmetric matched-load mode (:func:`pad_equilibrium`) the pivot does not
change the film: the compression follows from the pad load afterwards.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from ross.bearings.film.loops import (
    ConvergenceRecord,
    NewtonResult,
    Tolerances,
    damped_newton,
)
from ross.bearings.film.perturb import perturbation
from ross.bearings.film.reynolds import generalized_forces

__all__ = [
    "EquilibriumResult",
    "pad_equilibrium",
    "slider_initial_guess",
    "fixed_initial_guess",
    "pitch_fallback",
    "BorderedJacobian",
    "bordered_solve",
    "CollarEquilibriumResult",
    "collar_equilibrium",
]

_N_QUAD = 64
_GX, _GW = np.polynomial.legendre.leggauss(_N_QUAD)
_GX = 0.5 * (_GX + 1.0)
_GW = 0.5 * _GW


def _slider_profile(K):
    """Dimensionless load and centre of pressure of an infinite inclined slider.

    ``H(X) = 1 + K (1 - X)`` (``h / h_2``), ``X`` from the leading edge; the
    pressure is ``p = 6 mu U L / h_2^2 P(X)``.
    """
    X = np.linspace(0.0, 1.0, 201)
    H = 1.0 + K * (1.0 - X)
    Hg = 1.0 + K * (1.0 - _GX)
    h_star = (_GW @ Hg**-2) / (_GW @ Hg**-3)
    dP = H**-2 - h_star * H**-3
    P = np.concatenate([[0.0], np.cumsum(0.5 * (dP[1:] + dP[:-1]) * np.diff(X))])
    load = np.trapezoid(P, X)
    centre = np.trapezoid(P * X, X) / load
    return load, centre


def slider_initial_guess(geometry, viscosity, speed, load, side_leakage=True):
    """Initial film coefficients from the infinite inclined-slider solution.

    The convergence ratio ``K = h_1/h_2 - 1`` puts the slider centre of
    pressure at the pivot angle fraction (clamped to ``0.5 <= K <= 20``); the
    film level follows from the isoviscous scaling
    ``h ~ sqrt(mu U L^2 B / W)`` with the side-leakage factor
    ``1 / (1 + (L/B)^2)`` (1 without side leakage).

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry.
    viscosity : float
        Dynamic viscosity, Pa*s.
    speed : float
        Rotor speed, rad/s.
    load : float
        Load of one pad, N.
    side_leakage : bool, optional
        False for natural (closed) radial edges. Default is True.

    Returns
    -------
    numpy.ndarray
        ``(c_0, c_x, c_y)`` with ``c_y = 0``.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.thrust.geometry import ThrustPadGeometry
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=5, n_theta=7)
    >>> c = slider_initial_guess(geo, 0.0254, 157.08, 52265.0 / 6)
    >>> bool(c[0] > 0 and c[1] < 0 and c[2] == 0)
    True
    """
    L = geometry.pad_length
    B = geometry.outer_radius - geometry.inner_radius
    U = speed * geometry.pivot_radius
    xp = geometry.pivot_angle / geometry.pad_arc
    k_lo, k_hi = 0.5, 20.0
    if xp <= _slider_profile(k_lo)[1]:
        K = k_lo
    elif xp >= _slider_profile(k_hi)[1]:
        K = k_hi
    else:
        K = brentq(lambda k: _slider_profile(k)[1] - xp, k_lo, k_hi, xtol=1e-6)
    P, _ = _slider_profile(K)
    side = 1.0 / (1.0 + (L / B) ** 2) if side_leakage else 1.0
    h2 = np.sqrt(6.0 * viscosity * U * L**2 * B * side * P / load)
    return np.array([h2 * (1.0 + K * (1.0 - xp)), -K * h2 / L, 0.0])


def fixed_initial_guess(
    geometry, viscosity, speed, load, side_leakage=True, misalignment=(0.0, 0.0)
):
    """Initial film coefficients of a fixed pad from the inclined-slider solution.

    The profile depth ``d`` (taper, step or crown depth) plays the part of the
    slider's inlet-outlet difference: ``h_2`` follows from
    ``W = 6 mu U L^2 B f P(K) / h_2^2`` with ``K = d / h_2`` (a few fixed-point
    iterations, ``0.05 <= K <= 20``). A flat land relies on the collar tilt:
    ``d = r_o |misalignment|`` and the film is raised by ``d`` so that every
    pad starts open.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Fixed-pad geometry.
    viscosity : float
        Dynamic viscosity, Pa*s.
    speed : float
        Rotor speed, rad/s.
    load : float
        Load of one pad, N.
    side_leakage : bool, optional
        False for natural (closed) radial edges. Default is True.
    misalignment : array_like, optional
        Collar tilts ``(alpha, beta)``, rad. Default (0, 0).

    Returns
    -------
    numpy.ndarray
        ``(c_0, 0, 0)``.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.thrust.geometry import FilmProfile, ThrustPadGeometry
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, pad_type="fixed",
    ...                         profile=FilmProfile.taper_land(60e-6), n_radial=5, n_theta=7)
    >>> c = fixed_initial_guess(geo, 0.0254, 314.16, 2000.0)
    >>> bool(c[0] > 0 and c[1] == 0 and c[2] == 0)
    True
    """
    L = geometry.pad_length
    B = geometry.outer_radius - geometry.inner_radius
    U = speed * geometry.pivot_radius
    side = 1.0 / (1.0 + (L / B) ** 2) if side_leakage else 1.0
    tilt = float(np.hypot(*np.asarray(misalignment, dtype=float).reshape(2)))
    if geometry.profile is not None:
        d = geometry.profile.characteristic_depth(
            geometry.inner_radius, geometry.outer_radius, geometry.pad_arc
        )
        lift = 0.0
    else:
        d = geometry.outer_radius * tilt
        lift = d
    if not d > 0.0:
        raise ValueError(
            "a flat fixed pad under an aligned collar has a parallel film and "
            "carries no hydrodynamic load"
        )
    h2 = np.sqrt(6.0 * viscosity * U * L**2 * B * side * _slider_profile(1.0)[0] / load)
    for _ in range(8):
        K = min(max(d / h2, 0.05), 20.0)
        h_new = np.sqrt(
            6.0 * viscosity * U * L**2 * B * side * _slider_profile(K)[0] / load
        )
        h2 = np.sqrt(h2 * h_new)
    return np.array([h2 + lift, 0.0, 0.0])


@dataclass
class EquilibriumResult:
    """Equilibrium of one pad.

    Parameters
    ----------
    c : numpy.ndarray
        Film coefficients ``(c_0, c_x, c_y)`` of the last accepted iterate.
    forces : numpy.ndarray
        Generalised forces ``Q = S^T (p - p_ref)`` (load, pitch and roll
        moments about the pivot) at ``c``.
    solution : ReynoldsSolution
        Reynolds solution at ``c`` (factor of the converged inactive set).
    perturbation : Perturbation
        ``K3``, ``C3`` at ``c``.
    converged : bool
        Whether Newton met its tolerance.
    reason : str
        Reason of the last Newton record.
    newton_iterations : int
        Newton iterations over all restarts.
    records : list of ConvergenceRecord
        Newton, pitch-fallback and final LCP records, in order.
    """

    c: np.ndarray
    forces: np.ndarray
    solution: object
    perturbation: object
    converged: bool
    reason: str
    newton_iterations: int
    records: list = field(default_factory=list)

    @property
    def fallback_used(self):
        """Whether the bracketed pitch fallback ran."""
        return any(r.name == "pitch_fallback" for r in self.records)


def _scales(geometry, load):
    m = load * geometry.pad_length
    return np.array([load, m, m])


def pitch_fallback(fun_moment, geometry, c, max_evaluations=60, deflection=None):
    """Bracketed 1-D solve of the pitch for zero pitch moment.

    ``c_0`` and ``c_y`` are held. The pitch moment ``Q_x = int p x dA`` is
    negative when the centre of pressure lies ahead of the pivot (too little
    convergence) and positive behind it. Starting from the current pitch (or
    from a slider-like pitch when the film is not converging), the pitch is
    doubled toward stronger convergence while ``Q_x < 0``, or halved toward a
    parallel film while ``Q_x > 0``, until the sign changes (stopping when the
    minimum film falls below ``0.02 c_0``); Brent's method then refines the
    root in that bracket, so the root next to the current pitch is found.

    Parameters
    ----------
    fun_moment : callable
        ``fun_moment(c) -> float``: pitch moment about the pivot.
    geometry : ThrustPadGeometry
        Pad geometry (for the admissible range of the pitch).
    c : array_like
        Current ``(c_0, c_x, c_y)``.
    max_evaluations : int, optional
        Cap on moment evaluations. Default is 60.
    deflection : array_like, optional
        Elastic deflection of the pad (nodal, m) for the admissible range.
        Default None.

    Returns
    -------
    c_new : numpy.ndarray
        Coefficients with the solved pitch (``c`` unchanged on failure).
    record : ConvergenceRecord
        Record named ``"pitch_fallback"``.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.thrust.geometry import ThrustPadGeometry
    >>> geo = ThrustPadGeometry(1.0, 2.0, 0.5, 4, n_radial=3, n_theta=3)
    >>> f = lambda c: -(c[1] + 3e-5)          # root at c_x = -3e-5
    >>> c, rec = pitch_fallback(f, geo, [1e-4, -1e-6, 0.0])
    >>> round(float(c[1]), 12), rec.converged
    (-3e-05, True)
    """
    c = np.array(c, dtype=float)
    record = ConvergenceRecord("pitch_fallback")
    count = [0]

    def moment(cx):
        count[0] += 1
        trial = c.copy()
        trial[1] = cx
        return float(fun_moment(trial))

    def admissible(cx):
        trial = c.copy()
        trial[1] = cx
        return geometry.minimum_film(trial, deflection) >= 0.02 * c0

    c0 = c[0]
    if not c0 > 0.0:
        record.reason = "nonpositive_film"
        return c, record
    cx_a = c[1] if c[1] < 0.0 else -c0 / geometry.pad_length
    try:
        while not admissible(cx_a) and count[0] < max_evaluations:
            cx_a *= 0.5
            count[0] += 1
        m_a = moment(cx_a)
        factor = 2.0 if m_a < 0.0 else 0.5
        bracket = None
        while count[0] < max_evaluations and np.isfinite(m_a):
            cx_b = factor * cx_a
            if not admissible(cx_b):
                break
            m_b = moment(cx_b)
            if not np.isfinite(m_b):
                break
            if np.sign(m_b) != np.sign(m_a):
                bracket = (min(cx_a, cx_b), max(cx_a, cx_b))
                break
            cx_a, m_a = cx_b, m_b
        if bracket is None:
            record.iterations = count[0]
            record.reason = "no_bracket"
            return c, record
        root = brentq(
            moment,
            bracket[0],
            bracket[1],
            xtol=1e-14 * c0 / geometry.pad_length,
            rtol=1e-12,
            maxiter=max_evaluations,
        )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError):
        record.iterations = count[0]
        record.reason = "failed"
        return c, record
    record.iterations = count[0]
    record.residual_history.append(abs(moment(root)))
    record.converged, record.reason = True, "converged"
    c[1] = root
    return c, record


def _lift(c, h_min):
    """Rise of ``c_0`` that turns a minimum film ``h_min <= 0`` into ``c_0 / 2``."""
    return 0.5 * abs(float(c[0])) - float(h_min)


def pad_equilibrium(
    problem,
    geometry,
    viscosity,
    load,
    c_init,
    tolerances=None,
    reference_pressure=0.0,
    max_restarts=3,
    deflection=None,
    cavitated=None,
):
    """Equilibrium of one rigidly pivoted (or fixed) pad under a given load.

    Parameters
    ----------
    problem : ReynoldsProblem
        Reynolds problem of the pad film (mesh, speed, boundary pressures).
    geometry : ThrustPadGeometry
        Pad geometry (basis, load vectors, minimum film).
    viscosity : float or array_like
        Dynamic viscosity, Pa*s, scalar or nodal.
    load : float
        Load carried by the pad, N.
    c_init : array_like
        Initial ``(c_0, c_x, c_y)``.
    tolerances : Tolerances, optional
        Newton tolerance and caps. Default ``Tolerances()``.
    reference_pressure : float, optional
        Housing pressure subtracted in the generalised forces, Pa. Default 0.
    max_restarts : int, optional
        Pitch-fallback restarts after a failed line search. Default is 3.
    deflection : array_like, optional
        ``(n_nodes,)`` elastic deflection of the pad, m, added to the film and
        held fixed (the TEHD loop updates it). Default None (rigid pad).
    cavitated : array_like of bool, optional
        ``(n_nodes,)`` cavitated set that starts the first active-set solve
        (warm start from a neighbouring state; the solution does not depend
        on it). Default None (no node cavitated).

    The unknowns are ``c_0`` and the tilt coefficients of
    ``geometry.tilt_indices`` (``c_x``, ``c_y`` for a point pivot; ``c_x`` for
    a line pivot, whose ``c_y`` stays at its initial value; none for a fixed
    pad, whose ``c_x``, ``c_y`` stay at their initial values); the equations
    are the load and the corresponding pivot moments. The pitch fallback runs
    only for pads that pitch.

    Returns
    -------
    EquilibriumResult
        Coefficients, Reynolds solution, ``K3``/``C3`` and records. A failed
        equilibrium returns ``converged=False`` (and ``reason``); it does not
        raise and does not warn (the caller warns once per point).

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.reynolds import ReynoldsProblem
    >>> from ross.bearings.thrust.geometry import ThrustPadGeometry
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=9, n_theta=11)
    >>> problem = ReynoldsProblem(geo.mesh, 157.08)
    >>> c0 = slider_initial_guess(geo, 0.0254, 157.08, 52265.0 / 6)
    >>> eq = pad_equilibrium(problem, geo, 0.0254, 52265.0 / 6, c0)
    >>> eq.converged, bool(abs(eq.forces[0] / (52265.0 / 6) - 1.0) < 1e-8)
    (True, True)
    """
    tol = Tolerances() if tolerances is None else tolerances
    Phi, S = geometry.basis, geometry.load_vectors
    target = np.array([float(load), 0.0, 0.0])
    state = {
        "cavitated": None if cavitated is None else np.asarray(cavitated, dtype=bool)
    }
    free = np.array((0,) + tuple(geometry.tilt_indices))
    c_full = np.array(c_init, dtype=float)

    def expand(x):
        c = c_full.copy()
        c[free] = x
        return c

    def solve(c):
        h = geometry.reynolds_film(c, deflection)
        sol = problem.solve(h, viscosity, initial_cavitated=state["cavitated"])
        state["cavitated"] = sol.cavitated
        return sol

    def fun(x):
        sol = solve(expand(x))
        pert = perturbation(problem, sol, Phi, S, damping=False)  # C3 at the end only
        Q = generalized_forces(S, sol.p, reference_pressure)
        R = (Q - target)[free]
        J = pert.jacobian[np.ix_(free, free)]
        return R, J, (sol, pert, Q)

    def admissible(x_new, x_old):
        h_new = geometry.minimum_film(expand(x_new), deflection)
        return (
            h_new > 0.0
            and h_new > 0.2 * geometry.minimum_film(expand(x_old), deflection)
            and abs(x_new[0] - x_old[0]) < 0.5 * x_old[0]
        )

    def pitch_moment(c):
        sol = solve(c)
        return generalized_forces(S[:, 1:2], sol.p, reference_pressure)[0]

    h_start = geometry.minimum_film(c_full, deflection)
    if not h_start > 0.0 and deflection is not None and np.isfinite(h_start):
        # the deflection of an outer (TEHD) iterate closes the film of the
        # start: lift the pad (c_0 is free) to a positive film and let Newton
        # find the equilibrium with that deflection
        c_full[0] += _lift(c_full, h_start)
    elif not h_start > 0.0:
        raise ValueError(f"the initial film {c_full} is not positive over the pad")
    c = c_full[free]
    scale = _scales(geometry, float(load))[free]
    records = []
    newton_iterations = 0
    fallback_reason = None
    for attempt in range(max_restarts + 1):
        res = damped_newton(
            fun,
            c,
            scale,
            admissible=admissible,
            rtol=tol.newton_rtol,
            max_iterations=tol.newton_max_iterations - newton_iterations,
            max_halvings=tol.newton_max_halvings,
            name="newton",
            warn=False,
        )
        records.append(res.record)
        newton_iterations += res.record.iterations
        if res.record.reason != "line_search" or attempt == max_restarts:
            break
        if (
            newton_iterations >= tol.newton_max_iterations
            or 1 not in geometry.tilt_indices
        ):
            break
        c_new, fb = pitch_fallback(
            pitch_moment, geometry, expand(res.x), deflection=deflection
        )
        records.append(fb)
        if not fb.converged:
            fallback_reason = fb.reason
            break
        c = c_new[free]
    sol, pert, Q = res.info
    # stiffness and damping of the reported state (same factor, no new factorisation)
    pert = perturbation(problem, sol, Phi, S)
    records.append(sol.record)
    reason = res.record.reason if sol.converged else "lcp_" + sol.record.reason
    if fallback_reason is not None and not res.record.converged:
        # the bracketed pitch solve says why (no_bracket: no equilibrium)
        reason = fallback_reason
    return EquilibriumResult(
        c=expand(res.x),
        forces=Q,
        solution=sol,
        perturbation=pert,
        converged=res.record.converged and sol.converged,
        reason=reason,
        newton_iterations=newton_iterations,
        records=records,
    )


@dataclass
class BorderedJacobian:
    """Block-arrowhead Jacobian of the all-pads equilibrium.

    ``J = [[A, U_1, ..., U_n], [V_1, B_1, 0, ...], ..., [V_n, 0, ..., B_n]]``
    with the collar block ``A`` (``n_c x n_c``, ``n_c`` = 0 or 1 here), the
    borders ``U_k`` (``n_c x n_e``), ``V_k`` (``n_e x n_c``) and the pad blocks
    ``B_k`` (``n_e x n_e``).

    Parameters
    ----------
    A : numpy.ndarray
        Collar block.
    U, V, B : list of numpy.ndarray
        Per-pad border rows, border columns and diagonal blocks.
    """

    A: np.ndarray
    U: list
    V: list
    B: list

    def dense(self):
        """The assembled dense matrix (for tests and diagnostics)."""
        n_c = self.A.shape[0]
        n_e = self.B[0].shape[0]
        n = n_c + n_e * len(self.B)
        J = np.zeros((n, n))
        J[:n_c, :n_c] = self.A
        for k, (u, v, b) in enumerate(zip(self.U, self.V, self.B, strict=True)):
            sl = slice(n_c + k * n_e, n_c + (k + 1) * n_e)
            J[:n_c, sl] = u
            J[sl, :n_c] = v
            J[sl, sl] = b
        return J


def bordered_solve(J, R):
    """Solve ``J x = R`` for a :class:`BorderedJacobian` by pad elimination.

    ``x_e,k = B_k^-1 (R_k - V_k x_c)`` and
    ``(A - sum_k U_k B_k^-1 V_k) x_c = R_c - sum_k U_k B_k^-1 R_k``.

    Parameters
    ----------
    J : BorderedJacobian
        Jacobian blocks.
    R : array_like
        Right-hand side ``[R_c; R_1; ...; R_n]``.

    Returns
    -------
    numpy.ndarray
        Solution ``x``.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> B = [np.eye(2) * 3 + rng.normal(size=(2, 2)) for _ in range(3)]
    >>> J = BorderedJacobian(np.array([[5.0]]), [rng.normal(size=(1, 2)) for _ in B],
    ...                      [rng.normal(size=(2, 1)) for _ in B], B)
    >>> R = rng.normal(size=7)
    >>> bool(np.allclose(bordered_solve(J, R), np.linalg.solve(J.dense(), R)))
    True
    """
    R = np.asarray(R, dtype=float)
    n_c = J.A.shape[0]
    n_e = J.B[0].shape[0] if J.B else 0
    if n_e == 0:  # fixed pads: the collar block alone
        return np.linalg.solve(J.A, R[:n_c]) if n_c else np.zeros(0)
    Re = R[n_c:].reshape(len(J.B), n_e)
    if n_c == 0:
        return np.concatenate(
            [np.linalg.solve(b, r) for b, r in zip(J.B, Re, strict=True)]
        )
    schur = np.array(J.A, dtype=float)
    rhs = np.array(R[:n_c], dtype=float)
    Z = []
    for u, v, b, r in zip(J.U, J.V, J.B, Re, strict=True):
        z = np.linalg.solve(b, np.column_stack([v, r]))
        schur -= u @ z[:, :n_c]
        rhs -= u @ z[:, n_c]
        Z.append(z)
    xc = np.linalg.solve(schur, rhs)
    xe = [z[:, n_c] - z[:, :n_c] @ xc for z in Z]
    return np.concatenate([xc] + xe)


@dataclass
class CollarEquilibriumResult:
    """Equilibrium of all pads under a common collar.

    Parameters
    ----------
    pads : numpy.ndarray
        Indices of the solved pads.
    collar_film : float
        Collar film ``h_c = -s_f z``, m.
    misalignment : numpy.ndarray
        Imposed collar tilts ``(alpha, beta)``, rad.
    eta : numpy.ndarray
        ``(n_solved, n_eta)`` pad tilts.
    c : numpy.ndarray
        ``(n_solved, 3)`` film coefficients of the solved pads.
    forces : numpy.ndarray
        ``(n_solved, 3)`` generalised forces ``Q_k``.
    solutions, perturbations : list
        Reynolds solutions and ``K3``/``C3`` per solved pad at ``c``.
    converged : bool
        Newton (and every final LCP) converged.
    reason : str
        Convergence reason.
    newton_iterations : int
        Newton iterations over all restarts.
    records : list of ConvergenceRecord
        Newton, pitch-fallback and LCP records.
    """

    pads: np.ndarray
    collar_film: float
    misalignment: np.ndarray
    eta: np.ndarray
    c: np.ndarray
    forces: np.ndarray
    solutions: list
    perturbations: list
    converged: bool
    reason: str
    newton_iterations: int
    records: list = field(default_factory=list)

    @property
    def fallback_used(self):
        """Whether the bracketed pitch fallback ran."""
        return any(r.name == "pitch_fallback" for r in self.records)


def collar_equilibrium(
    problem,
    geometry,
    viscosity,
    collar_film,
    eta,
    misalignment=(0.0, 0.0),
    load=None,
    pads=None,
    tolerances=None,
    reference_pressure=0.0,
    max_restarts=3,
    deflection=None,
    pivot=None,
    cavitated=None,
):
    """Equilibrium of all pads under a common, possibly misaligned, collar.

    Parameters
    ----------
    problem : ReynoldsProblem
        Reynolds problem of one pad film (all pads share mesh and boundary).
    geometry : ThrustPadGeometry
        Pad geometry and collar maps ``G_k``.
    viscosity : float, array_like or sequence
        Viscosity, Pa*s: a scalar or nodal array shared by the pads, or a
        sequence with one entry per solved pad.
    collar_film : float
        Initial (``load`` given) or imposed (``load=None``) collar film
        ``h_c``, m.
    eta : array_like
        ``(n_solved, n_eta)`` initial pad coordinates (tilts; with a flexible
        pivot, the pivot compression first).
    misalignment : array_like, optional
        Imposed collar tilts ``(alpha, beta)``, rad. Default (0, 0).
    load : float, optional
        Total axial load, N (``"match_load"``: ``h_c`` is an unknown). None
        imposes ``collar_film`` (``"imposed_position"``).
    pads : array_like of int, optional
        Pads to solve. Default all. A subset is only meaningful for an aligned
        collar, where it stands for the whole set (the load row then uses
        ``n_pads / len(pads)`` times the solved loads).
    tolerances : Tolerances, optional
        Newton tolerance and caps. Default ``Tolerances()``.
    reference_pressure : float, optional
        Housing pressure subtracted in the generalised forces, Pa. Default 0.
    max_restarts : int, optional
        Pitch-fallback restarts after a failed line search. Default is 3.
    deflection : sequence of array_like, optional
        Elastic deflection of each solved pad (``(n_nodes,)``, m), added to
        its film and held fixed. Default None (rigid pads).
    pivot : PivotLaw, optional
        Law of the flexible pivots (required when ``geometry.pivot_flexible``):
        each pad adds the equation ``Q_0,k = F_p(z_pk)`` for its pivot
        compression ``z_pk`` (:mod:`ross.bearings.thrust.pivot`), with the
        tangent ``dF_p/dz`` in the Jacobian. Default None.
    cavitated : sequence of array_like of bool, optional
        Cavitated set of each solved pad that starts its first active-set
        solve (warm start; the solution does not depend on it). Default None.

    Returns
    -------
    CollarEquilibriumResult
        A failed equilibrium has ``converged=False``; it does not raise or
        warn.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.reynolds import ReynoldsProblem
    >>> from ross.bearings.thrust.geometry import ThrustPadGeometry
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=7, n_theta=9)
    >>> problem = ReynoldsProblem(geo.mesh, 157.08)
    >>> c0 = slider_initial_guess(geo, 0.0254, 157.08, 52265.0 / 6)
    >>> eq = collar_equilibrium(problem, geo, 0.0254, c0[0], np.tile(c0[1:], (6, 1)),
    ...                         misalignment=(2e-5, 0.0), load=52265.0)
    >>> eq.converged, bool(abs(eq.forces[:, 0].sum() / 52265.0 - 1.0) < 1e-8)
    (True, True)
    """
    tol = Tolerances() if tolerances is None else tolerances
    Phi, S = geometry.basis, geometry.load_vectors
    pads = (
        np.arange(geometry.n_pads)
        if pads is None
        else np.atleast_1d(np.asarray(pads, dtype=int))
    )
    n_s = pads.size
    m = np.asarray(misalignment, dtype=float).reshape(2)
    if n_s < geometry.n_pads and np.any(m != 0.0):
        raise ValueError(
            "a subset of pads stands for the whole set only for an aligned collar"
        )
    weight = geometry.n_pads / n_s
    T = np.array(geometry.eta_indices, dtype=int)  # basis index of each pad coordinate
    n_e = T.size
    flexible = bool(geometry.pivot_flexible)
    if flexible and pivot is None:
        raise ValueError("a flexible pivot needs its law (pivot)")
    pitch_slot = list(T).index(1) if 1 in T else None
    if deflection is None:
        defl = [None] * n_s
    else:
        defl = list(deflection)
        if len(defl) != n_s:
            raise ValueError("one deflection per solved pad is required")
    G = geometry.collar_maps()[pads]
    base = np.einsum("kij,j->ki", G[:, :, 1:3], m)  # collar-tilt film per pad
    Ge = G[:, :, 3:]
    if isinstance(viscosity, (list, tuple)):
        if len(viscosity) != n_s:
            raise ValueError("one viscosity entry per solved pad is required")
        visc = list(viscosity)
    else:
        visc = [viscosity] * n_s
    match = load is not None
    n_c = 1 if match else 0
    h_fixed = float(collar_film)
    if cavitated is None:
        state = [None] * n_s
    else:
        state = [None if m is None else np.asarray(m, dtype=bool) for m in cavitated]
        if len(state) != n_s:
            raise ValueError("one cavitated set per solved pad is required")

    normalized = False  # set below for a loaded imposed collar
    moment_rows = T != 0  # pad equations that are moments (not the pivot force)

    def unpack(x):
        hc = x[0] if match else h_fixed
        et = np.asarray(x[n_c:], dtype=float).reshape(n_s, n_e)
        c = base + np.einsum("kij,kj->ki", Ge, et)
        c[:, 0] += hc
        return hc, et, c

    def solve_pad(k, ck):
        sol = problem.solve(
            geometry.reynolds_film(ck, defl[k]), visc[k], initial_cavitated=state[k]
        )
        state[k] = sol.cavitated
        return sol

    def fun(x):
        _, et, c = unpack(x)
        sols, perts, Q = [], [], np.empty((n_s, 3))
        A = np.zeros((n_c, n_c))
        U, V, B = [], [], []
        R = np.empty((n_s, n_e))
        for k in range(n_s):
            sol = solve_pad(k, c[k])
            pert = perturbation(
                problem, sol, Phi, S, damping=False
            )  # C3 at the end only
            Q[k] = generalized_forces(S, sol.p, reference_pressure)
            J3 = pert.jacobian
            if match:
                A[0, 0] += weight * J3[0, 0]
                U.append(weight * J3[0, T][None, :])
                V.append(J3[T, 0][:, None])
            else:
                U.append(np.zeros((0, n_e)))
                V.append(np.zeros((n_e, 0)))
            Bk = J3[np.ix_(T, T)]
            R[k] = Q[k, T]
            if normalized:
                # imposed collar: the moment equations as centre-of-pressure
                # offsets M / W (m), so that a pad cannot meet them by
                # unloading (M -> 0 with W -> 0)
                W = float(Q[k, 0])
                if not W > 0.0:
                    raise FloatingPointError("a pad carries no load")
                rows = moment_rows
                r = R[k, rows] / W
                Bk = Bk.copy()
                Bk[rows] = (Bk[rows] - np.outer(r, J3[0, T])) / W
                R[k, rows] = r
            if flexible:
                # pivot equation Q_0 - F_p(z_p) = 0 on the first pad coordinate
                R[k, 0] -= float(pivot.force(et[k, 0]))
                Bk = Bk.copy()
                Bk[0, 0] -= float(pivot.stiffness(et[k, 0]))
            B.append(Bk)
            sols.append(sol)
            perts.append(pert)
        R = R.ravel()
        if match:
            R = np.concatenate([[weight * Q[:, 0].sum() - float(load)], R])
        return R, BorderedJacobian(A, U, V, B), (sols, perts, Q)

    def admissible(x_new, x_old):
        _, et_new, c_new = unpack(x_new)
        _, et_old, c_old = unpack(x_old)
        for k, (cn, co) in enumerate(zip(c_new, c_old, strict=True)):
            h_new = geometry.minimum_film(cn, defl[k])
            if not (
                h_new > 0.0
                and h_new > 0.2 * geometry.minimum_film(co, defl[k])
                and abs(cn[0] - co[0]) < 0.5 * co[0]
            ):
                return False
            if flexible and not pivot.linear and not et_new[k, 0] > 0.2 * et_old[k, 0]:
                # a nonlinear (Hertz) pivot stays in contact
                return False
        return True

    x = np.asarray(eta, dtype=float).reshape(n_s, n_e).ravel()
    if match:
        x = np.concatenate([[float(collar_film)], x])
    _, et_start, c_start = unpack(x)
    if match and any(d is not None for d in defl):
        # a TEHD iterate whose deflection closes the film of the start: lift
        # the collar (its film is free) until every pad film is positive
        h_start = np.array(
            [geometry.minimum_film(ck, defl[k]) for k, ck in enumerate(c_start)]
        )
        if np.all(np.isfinite(h_start)) and not np.all(h_start > 0.0):
            k = int(np.argmin(h_start))
            x[0] += _lift(c_start[k], h_start[k])
            _, et_start, c_start = unpack(x)
    for k, ck in enumerate(c_start):
        if not geometry.minimum_film(ck, defl[k]) > 0.0:
            raise ValueError(
                f"the initial film {ck} is not positive over the pad"
                + ("" if defl[k] is None else " (with the pad deflection)")
            )
        if flexible and not pivot.linear and not et_start[k, 0] > 0.0:
            raise ValueError("a Hertz pivot needs a positive initial compression")
    loaded_guard = False
    if match:
        pad_load = float(load) / geometry.n_pads
    else:
        # moment scale from the load the imposed film carries at the start
        Q0 = [
            generalized_forces(
                S[:, :1], solve_pad(k, c_start[k]).p, reference_pressure
            )[0]
            for k in range(n_s)
        ]
        pad_load = max(abs(float(np.mean(Q0))), np.finfo(float).tiny)
        # A fully cavitated pad (zero pressure, a diverging film) meets the
        # pad moment equations trivially: a Newton step of an imposed collar
        # can land on it and stop there with a zero residual. That is not a
        # lubricated equilibrium, so trial steps that unload a pad are
        # rejected (halved) when every pad carried load at the start.
        loaded_guard = n_e > 0 and min(float(q) for q in Q0) > 0.0
        normalized = loaded_guard
    pad_scale = np.full(n_e, pad_load * geometry.pad_length)
    if normalized:
        pad_scale[moment_rows] = geometry.pad_length  # offsets M / W
    if flexible:
        pad_scale[0] = pad_load  # the pivot force equation
    scale = np.tile(pad_scale, n_s)
    if match:
        scale = np.concatenate([[float(load)], scale])

    records = []
    newton_iterations = 0
    if x.size == 0:
        # fixed pads at an imposed position: nothing to solve
        R0, J0, info0 = fun(x)
        res = NewtonResult(
            x, R0, J0, info0, ConvergenceRecord("newton", 0, [0.0], True, "converged")
        )
        records.append(res.record)

    def loaded_fun(x):
        out = fun(x)
        if np.any(out[2][2][:, 0] <= 0.0):
            raise FloatingPointError("a pad carries no load")
        return out

    fallback_reason = None
    for attempt in range(max_restarts + 1 if x.size else 0):
        res = damped_newton(
            loaded_fun if loaded_guard else fun,
            x,
            scale,
            admissible=admissible,
            rtol=tol.newton_rtol,
            max_iterations=tol.newton_max_iterations - newton_iterations,
            max_halvings=tol.newton_max_halvings,
            name="newton",
            warn=False,
            linear_solve=bordered_solve,
        )
        records.append(res.record)
        newton_iterations += res.record.iterations
        if res.record.reason != "line_search" or attempt == max_restarts:
            break
        if newton_iterations >= tol.newton_max_iterations or pitch_slot is None:
            break
        # bracketed pitch solve per pad (c_0 and c_y held), then restart
        hc, et, c = unpack(res.x)
        et = et.copy()
        failed = False
        for k in range(n_s):

            def pitch_moment(ck, k=k):
                return generalized_forces(
                    S[:, 1:2], solve_pad(k, ck).p, reference_pressure
                )[0]

            c_new, fb = pitch_fallback(pitch_moment, geometry, c[k], deflection=defl[k])
            fb.name = "pitch_fallback"
            records.append(fb)
            if not fb.converged:
                failed = True
                fallback_reason = fb.reason
                break
            et[k, pitch_slot] += c_new[1] - c[k, 1]
        if failed:
            break
        x = et.ravel()
        if match:
            x = np.concatenate([[hc], x])
    sols, perts, Q = res.info
    # stiffness and damping of the reported state (same factors, no new factorisation)
    perts = [perturbation(problem, sol, Phi, S) for sol in sols]
    hc, et, c = unpack(res.x)
    lcp_ok = all(sol.converged for sol in sols)
    for sol in sols:
        records.append(sol.record)
    bad = next((sol for sol in sols if not sol.converged), None)
    converged = bool(res.record.converged and lcp_ok)
    reason = res.record.reason if lcp_ok else "lcp_" + bad.record.reason
    if fallback_reason is not None and not res.record.converged:
        # the bracketed pitch solve says why (e.g. no_bracket: no sign change
        # of the pitch moment, no equilibrium at this pivot)
        reason = fallback_reason
    if converged and n_e > 0 and np.any(Q[:, 0] <= 0.0):
        # a fully cavitated pad: not a lubricated equilibrium (see above)
        converged, reason = False, "unloaded_pad"
    return CollarEquilibriumResult(
        pads=pads,
        collar_film=float(hc),
        misalignment=m,
        eta=et,
        c=c,
        forces=Q,
        solutions=sols,
        perturbations=perts,
        converged=converged,
        reason=reason,
        newton_iterations=newton_iterations,
        records=records,
    )
