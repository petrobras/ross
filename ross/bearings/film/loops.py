"""Iteration control of the film core: records, warnings, tolerances, Newton, Anderson.

Every iterative loop of the film core and of the bearings built on it returns
a :class:`ConvergenceRecord`; a loop that stops without converging emits a
:class:`ConvergenceWarning` and never runs past its iteration cap. A NaN
residual stops the loop with ``reason="nan"``.

The thermal (outer) loop is a fixed point ``x = g(x)`` accelerated by
Anderson mixing of depth ``m`` (:func:`anderson_fixed_point`; Walker and Ni
2011), with relaxed Picard iteration as the fallback.
"""

import contextlib
import warnings
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "ConvergenceRecord",
    "ConvergenceWarning",
    "Tolerances",
    "NewtonResult",
    "damped_newton",
    "FixedPointResult",
    "anderson_fixed_point",
    "blas_single_thread",
    "FACTORIZATION_KINDS",
    "count_factorization",
    "factorization_counts",
    "FactorizationCounter",
]


class ConvergenceWarning(RuntimeWarning):
    """An iterative film solve stopped without meeting its tolerance."""


@dataclass
class ConvergenceRecord:
    """Outcome of one iterative loop.

    Parameters
    ----------
    name : str
        Loop name, for example ``"lcp"`` or ``"newton"``.
    iterations : int
        Iterations performed.
    residual_history : list of float
        Scaled residual (or other monitored quantity) per iteration.
    converged : bool
        Whether the tolerance was met.
    reason : str
        ``"converged"``, ``"max_iterations"``, ``"nan"``, ``"line_search"``
        or a loop-specific reason.

    Examples
    --------
    >>> rec = ConvergenceRecord("lcp", 2, [3.0, 0.0], True, "converged")
    >>> rec.final_residual
    0.0
    """

    name: str
    iterations: int = 0
    residual_history: list = field(default_factory=list)
    converged: bool = False
    reason: str = ""

    @property
    def final_residual(self):
        """Last entry of ``residual_history`` (NaN when empty)."""
        return self.residual_history[-1] if self.residual_history else float("nan")

    def warn(self, stacklevel=3):
        """Emit a :class:`ConvergenceWarning` when the loop did not converge.

        Parameters
        ----------
        stacklevel : int, optional
            Passed to ``warnings.warn``. Default is 3.
        """
        if not self.converged:
            warnings.warn(
                f"{self.name} stopped after {self.iterations} iterations without "
                f"converging (reason: {self.reason}, final residual "
                f"{self.final_residual:.3g})",
                ConvergenceWarning,
                stacklevel=stacklevel,
            )


@dataclass(frozen=True)
class Tolerances:
    """Tolerances and iteration caps of the film loops.

    Parameters
    ----------
    newton_rtol : float, optional
        Scaled residual of the equilibrium Newton. Default is 1e-8.
    newton_max_iterations : int, optional
        Newton iteration cap. Default is 50.
    newton_max_halvings : int, optional
        Step halvings allowed for the residual to decrease. Default is 8.
    lcp_max_iterations : int, optional
        Active-set iteration cap of the cavitation LCP. Default is 50.
    thermal_atol : float, optional
        Temperature change of the thermal fixed point, K. Default is 0.01.
    deformation_rtol : float, optional
        Relative change of the deformation field. Default is 1e-6.
    thermal_max_iterations : int, optional
        Outer (thermal) iteration cap. Default is 50.
    anderson_depth : int, optional
        Depth ``m`` of the Anderson acceleration of the thermal loop. Default
        is 3; 0 gives plain fixed-point (Picard) iteration.
    picard_relaxation : float, optional
        Relaxation of the Picard fallback (used after Anderson increases the
        residual twice). Default is 0.7.
    turbulence_atol : float, optional
        Change of the cross-film turbulence factors (dimensionless, order
        one) of the turbulence fixed point. Default is 1e-6.
    turbulence_max_iterations : int, optional
        Turbulence fixed-point iteration cap (per call). Default is 50.
    anderson_step_limit : float or None, optional
        Safeguard of the thermal Anderson step: the mixed iterate moves at
        most this many (scaled) residuals away from the plain fixed-point
        image ``g(x)`` (``step_limit`` of :func:`anderson_fixed_point`). Default
        is 0.5; None disables it.

    Examples
    --------
    >>> Tolerances(newton_rtol=1e-10).newton_max_iterations
    50
    """

    newton_rtol: float = 1e-8
    newton_max_iterations: int = 50
    newton_max_halvings: int = 8
    lcp_max_iterations: int = 50
    thermal_atol: float = 0.01
    deformation_rtol: float = 1e-6
    thermal_max_iterations: int = 50
    anderson_depth: int = 3
    picard_relaxation: float = 0.7
    turbulence_atol: float = 1e-6
    turbulence_max_iterations: int = 50
    anderson_step_limit: float = 0.5

    def __post_init__(self):
        for name in (
            "newton_rtol",
            "thermal_atol",
            "deformation_rtol",
            "turbulence_atol",
        ):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive")
        if int(self.anderson_depth) < 0:
            raise ValueError("anderson_depth must be non-negative")
        if not 0.0 < self.picard_relaxation <= 1.0:
            raise ValueError("picard_relaxation must be in (0, 1]")
        if self.anderson_step_limit is not None and not self.anderson_step_limit > 0.0:
            raise ValueError("anderson_step_limit must be positive or None")
        for name in (
            "newton_max_iterations",
            "newton_max_halvings",
            "lcp_max_iterations",
            "thermal_max_iterations",
            "turbulence_max_iterations",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be at least 1")


@dataclass
class NewtonResult:
    """Result of :func:`damped_newton`.

    Parameters
    ----------
    x : numpy.ndarray
        Last accepted iterate.
    residual : numpy.ndarray
        Residual at ``x``.
    jacobian : numpy.ndarray
        Jacobian at ``x``.
    info : object
        Third value returned by the residual function at ``x`` (for example
        the Reynolds solution, reusable for coefficients).
    record : ConvergenceRecord
        Iteration record.
    """

    x: np.ndarray
    residual: np.ndarray
    jacobian: np.ndarray
    info: object
    record: ConvergenceRecord


def damped_newton(
    fun,
    x0,
    scale,
    admissible=None,
    rtol=1e-8,
    max_iterations=50,
    max_halvings=8,
    name="newton",
    warn=True,
    linear_solve=None,
):
    """Damped Newton iteration with an admissibility guard and residual descent.

    Each step ``dx = -J^-1 R`` is halved until ``admissible(x + l dx, x)`` holds
    (for example a positive minimum film), then until the scaled residual
    norm decreases. Converged when ``max(|R| / scale) < rtol``.

    Parameters
    ----------
    fun : callable
        ``fun(x) -> (R, J, info)``: residual, Jacobian ``dR/dx`` and any
        object kept with the iterate. It may raise ``ValueError`` or
        ``FloatingPointError`` for an inadmissible ``x`` (treated as a failed
        trial step).
    x0 : array_like
        Initial iterate.
    scale : array_like
        Residual scales (same size as ``R``).
    admissible : callable, optional
        ``admissible(x_new, x_old) -> bool``. Default accepts every step.
    rtol : float, optional
        Tolerance on the scaled residual. Default is 1e-8.
    max_iterations : int, optional
        Iteration cap. Default is 50.
    max_halvings : int, optional
        Halvings allowed for the residual to decrease. Default is 8.
    name : str, optional
        Record name. Default is ``"newton"``.
    warn : bool, optional
        Emit a :class:`ConvergenceWarning` on failure. Default is True.
    linear_solve : callable, optional
        ``linear_solve(J, R) -> J^-1 R`` for a structured Jacobian (for
        example a block-bordered one, eliminated block by block). It may raise
        ``numpy.linalg.LinAlgError``. Default ``numpy.linalg.solve`` on a dense
        ``J``.

    Returns
    -------
    NewtonResult
        Last accepted iterate, its residual, Jacobian, ``info`` and the record.
        ``record.reason`` is ``"line_search"`` when no halving reduced the
        residual (the caller may fall back to another method).

    Examples
    --------
    >>> import numpy as np
    >>> f = lambda x: (np.array([x[0] ** 2 - 4.0]), np.array([[2.0 * x[0]]]), None)
    >>> res = damped_newton(f, [1.0], [4.0], rtol=1e-12)
    >>> round(float(res.x[0]), 12), res.record.converged
    (2.0, True)
    """
    x = np.array(x0, dtype=float)
    scale = np.asarray(scale, dtype=float)
    record = ConvergenceRecord(name)
    R, J, info = fun(x)
    R = np.asarray(R, dtype=float)
    norm = float(np.max(np.abs(R) / scale))
    record.residual_history.append(norm)
    for it in range(max_iterations + 1):
        record.iterations = it
        if not np.isfinite(norm):
            record.reason = "nan"
            break
        if norm < rtol:
            record.converged, record.reason = True, "converged"
            break
        if it == max_iterations:
            record.reason = "max_iterations"
            break
        try:
            dx = -(
                np.linalg.solve(J, R) if linear_solve is None else linear_solve(J, R)
            )
        except np.linalg.LinAlgError:
            record.reason = "singular_jacobian"
            break
        if not np.all(np.isfinite(dx)):
            record.reason = "nan"
            break
        lam = 1.0
        # admissibility: at most 60 halvings (2^-60 ~ 1e-18)
        for _ in range(60):
            if admissible is None or admissible(x + lam * dx, x):
                break
            lam *= 0.5
        else:
            record.reason = "line_search"
            break
        accepted = False
        for _ in range(max_halvings + 1):
            xt = x + lam * dx
            try:
                Rt, Jt, it_info = fun(xt)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                lam *= 0.5
                continue
            Rt = np.asarray(Rt, dtype=float)
            nt = float(np.max(np.abs(Rt) / scale))
            if np.isfinite(nt) and nt < norm:
                accepted = True
                break
            lam *= 0.5
        if not accepted:
            record.reason = "line_search"
            break
        x, R, J, info, norm = xt, Rt, Jt, it_info, nt
        record.residual_history.append(norm)
    result = NewtonResult(x, R, J, info, record)
    if warn:
        record.warn(stacklevel=3)
    return result


@dataclass
class FixedPointResult:
    """Result of :func:`anderson_fixed_point`.

    Parameters
    ----------
    x : numpy.ndarray
        Last iterate at which ``g`` was evaluated.
    gx : numpy.ndarray
        ``g(x)``.
    info : object
        Second value returned by ``g`` at ``x``.
    record : ConvergenceRecord
        Iteration record; ``residual_history`` holds ``max |g(x) - x| / scale``
        per evaluation and ``iterations`` the number of evaluations of ``g``.
    picard : bool
        Whether the relaxed Picard fallback was used.
    restarts : int
        Failed evaluations replaced by a relaxed step from the last good one
        (``restart_on_failure``).
    history : tuple of numpy.ndarray or None
        ``(dF, dG)``: the secant columns (differences of successive residuals
        and images, ``(n, j)`` each, ``j <= depth``) of the last Anderson step,
        for the ``prior`` of a neighbouring fixed point; None when Anderson
        mixing was not used.
    """

    x: np.ndarray
    gx: np.ndarray
    info: object
    record: ConvergenceRecord
    picard: bool = False
    restarts: int = 0
    history: object = None


def anderson_fixed_point(
    g,
    x0,
    atol,
    scale=None,
    depth=3,
    max_iterations=50,
    relaxation=0.7,
    name="fixed_point",
    warn=True,
    restart_on_failure=0,
    ramp=None,
    ramp_mask=None,
    prior=None,
    step_limit=None,
):
    """Fixed point ``x = g(x)`` with Anderson acceleration and a Picard fallback.

    Anderson mixing of depth ``m`` (type II; Walker and Ni 2011): with the
    residuals ``f_k = g(x_k) - x_k`` and the differences
    ``dF = [f_{k-m+1} - f_{k-m}, ...]``, ``dG`` likewise for ``g``, the next
    iterate is ``x_{k+1} = g(x_k) - dG gamma`` with ``gamma`` the least-squares
    solution of ``dF gamma = f_k``. When the residual grows twice, the loop
    switches to relaxed Picard ``x_{k+1} = x_k + w f_k`` for the remaining
    iterations. Converged when ``max |f_k| / scale < atol``.

    Parameters
    ----------
    g : callable
        ``g(x) -> (gx, info, ok)``: the map, any object kept with the
        evaluation, and False when the evaluation failed (the loop stops with
        ``reason="map_failed"``).
    x0 : array_like
        Initial iterate.
    atol : float
        Tolerance on ``max |g(x) - x| / scale``.
    scale : array_like, optional
        Scales of the entries. Default 1.
    depth : int, optional
        Anderson depth ``m``; 0 is plain fixed-point iteration
        ``x_{k+1} = g(x_k)``. Default is 3.
    max_iterations : int, optional
        Cap on the evaluations of ``g``. Default is 50.
    relaxation : float, optional
        Picard relaxation ``w`` of the fallback. Default is 0.7.
    name : str, optional
        Record name. Default is ``"fixed_point"``.
    warn : bool, optional
        Emit a :class:`ConvergenceWarning` on failure. Default is True.
    restart_on_failure : int, optional
        When an evaluation fails (``ok`` False) after a good one, up to this
        many times the loop discards the failed iterate, clears the Anderson
        history and continues from the relaxed step
        ``x = x_good + w (g(x_good) - x_good)`` of the last good evaluation
        (an accelerated iterate may leave the domain where ``g`` is defined).
        The failed evaluation counts as an iteration. Default 0 (stop at the
        first failure).
    ramp : sequence of float, optional
        Under-relaxation of the first iterations: after evaluation ``j <
        len(ramp)`` the entries of ``ramp_mask`` move by ``ramp[j] f`` and
        the others by ``f`` (no Anderson mixing and no residual-increase count
        during the ramp; the evaluations join the Anderson history). Default
        None.
    ramp_mask : array_like of bool, optional
        Entries that the ramp relaxes. Default: all.
    prior : tuple of numpy.ndarray, optional
        Secant columns ``(dF, dG)`` of a neighbouring fixed point (the
        ``history`` of its result, for example the previous speed of a sweep),
        same size of ``x``. They fill the Anderson least-squares problem until
        the loop has ``depth`` columns of its own, so the first step is
        already an Anderson step; they are dropped at the first residual
        increase. Default None.
    step_limit : float, optional
        Safeguard: the Anderson correction ``dG gamma`` is scaled down so that
        ``max |x_new - g(x)| / scale`` does not exceed ``step_limit`` times the
        current scaled residual (the extrapolation of a strongly nonlinear map
        from a far start can otherwise jump to another solution branch).
        Default None (no limit).

    Returns
    -------
    FixedPointResult
        Last evaluated iterate, its image and ``info``, and the record.

    Examples
    --------
    >>> import numpy as np
    >>> g = lambda x: (np.cos(x), None, True)
    >>> res = anderson_fixed_point(g, [1.0], atol=1e-12)
    >>> round(float(res.x[0]), 10), res.record.converged, res.record.iterations < 10
    (0.7390851332, True, True)
    """
    x = np.array(x0, dtype=float)
    scale = (
        np.ones_like(x)
        if scale is None
        else np.broadcast_to(np.asarray(scale, float), x.shape)
    )
    record = ConvergenceRecord(name)
    depth = int(depth)
    F_hist, G_hist = [], []
    picard = False
    increases = 0
    previous = np.inf
    gx = info = None
    good = None
    restarts = 0
    ramp = () if ramp is None else tuple(float(w) for w in ramp)
    mask = (
        np.ones(x.shape, dtype=bool)
        if ramp_mask is None
        else np.asarray(ramp_mask, dtype=bool)
    )
    history = None
    prior_dF = prior_dG = None
    if prior is not None and depth > 0:
        prior_dF, prior_dG = (np.asarray(a, dtype=float) for a in prior)
        if (
            prior_dF.ndim != 2
            or prior_dF.shape[0] != x.size
            or prior_dG.shape != prior_dF.shape
        ):
            prior_dF = prior_dG = None
        elif prior_dF.shape[1] == 0:
            prior_dF = prior_dG = None
    for it in range(1, int(max_iterations) + 1):
        gx, info, ok = g(x)
        record.iterations = it
        if not ok:
            if (
                good is not None
                and restarts < int(restart_on_failure)
                and it < int(max_iterations)
            ):
                restarts += 1
                F_hist.clear()
                G_hist.clear()
                x = good[0] + relaxation * (good[1] - good[0])
                continue
            record.reason = "map_failed"
            break
        gx = np.asarray(gx, dtype=float)
        good = (x.copy(), gx.copy())
        f = gx - x
        norm = float(np.max(np.abs(f) / scale)) if f.size else 0.0
        record.residual_history.append(norm)
        if not np.isfinite(norm):
            record.reason = "nan"
            break
        if norm < atol:
            record.converged, record.reason = True, "converged"
            break
        if it == int(max_iterations):
            record.reason = "max_iterations"
            break
        if it <= len(ramp) and ramp[it - 1] < 1.0:
            F_hist.append(f)
            G_hist.append(gx)
            if len(F_hist) > depth + 1:
                F_hist.pop(0)
                G_hist.pop(0)
            x = np.where(mask, x + ramp[it - 1] * f, gx)
            previous = norm
            continue
        if depth == 0:
            x = gx.copy()
            continue
        if not picard and norm > previous:
            increases += 1
            prior_dF = prior_dG = None  # stale secants: drop them
            if increases >= 2:
                picard = True
        previous = norm
        if picard:
            x = x + relaxation * f
            continue
        F_hist.append(f)
        G_hist.append(gx)
        if len(F_hist) > depth + 1:
            F_hist.pop(0)
            G_hist.pop(0)
        dF = np.diff(np.array(F_hist), axis=0).T
        dG = np.diff(np.array(G_hist), axis=0).T
        if prior_dF is not None and dF.shape[1] < depth:
            n_old = min(depth - dF.shape[1], prior_dF.shape[1])
            dF = np.hstack([prior_dF[:, -n_old:], dF])
            dG = np.hstack([prior_dG[:, -n_old:], dG])
        if dF.shape[1] == 0:
            x = gx.copy()
            continue
        history = (dF, dG)
        gamma = np.linalg.lstsq(dF / scale[:, None], f / scale, rcond=None)[0]
        correction = dG @ gamma
        if step_limit is not None:
            # the mixed iterate stays within step_limit residuals of g(x)
            size = float(np.max(np.abs(correction) / scale))
            if size > step_limit * norm:
                correction *= step_limit * norm / size
        x = gx - correction
    result = FixedPointResult(x, gx, info, record, picard, restarts, history)
    if warn:
        record.warn(stacklevel=3)
    return result


#: Process-wide factorisation counts by kind (see :func:`count_factorization`).
_FACTORIZATIONS = {}

#: Factorisation kinds counted by the film core and the thrust bearing:
#: ``"reynolds"`` (banded Cholesky of the Reynolds matrix, one per active-set
#: iteration), ``"energy"`` (banded LU of the film-averaged energy equation),
#: ``"march"`` (banded LU of one station of the marched film energy),
#: ``"dense"`` (dense LU of the TEHD perturbation), ``"conduction"`` (pad
#: conduction) and ``"plate"`` (plate compliance build).
FACTORIZATION_KINDS = ("reynolds", "energy", "march", "dense", "conduction", "plate")


def count_factorization(kind, n=1):
    """Add ``n`` factorisations of ``kind`` to the process-wide counter.

    Parameters
    ----------
    kind : str
        One of :data:`FACTORIZATION_KINDS`.
    n : int, optional
        Number of factorisations. Default is 1.
    """
    _FACTORIZATIONS[kind] = _FACTORIZATIONS.get(kind, 0) + int(n)


def factorization_counts():
    """Snapshot of the process-wide factorisation counts.

    Returns
    -------
    dict
        Kind to count (every kind of :data:`FACTORIZATION_KINDS`, zero when
        none was made).

    Examples
    --------
    >>> before = factorization_counts()
    >>> count_factorization("reynolds", 2)
    >>> factorization_counts()["reynolds"] - before["reynolds"]
    2
    """
    counts = dict.fromkeys(FACTORIZATION_KINDS, 0)
    counts.update(_FACTORIZATIONS)
    return counts


class FactorizationCounter:
    """Context manager that counts the factorisations made inside it.

    The counts are deterministic (they depend on the iterations, not on the
    timing) and process local, so a worker process counts its own solves.

    Attributes
    ----------
    counts : dict
        Kind to number of factorisations made inside the context (set on
        exit; live while inside).

    Examples
    --------
    >>> with FactorizationCounter() as counter:
    ...     count_factorization("energy")
    >>> counter.counts["energy"], counter.total
    (1, 1)
    """

    def __enter__(self):
        self._start = factorization_counts()
        self.counts = dict.fromkeys(FACTORIZATION_KINDS, 0)
        return self

    def __exit__(self, *exc):
        self.counts = self.current()
        return False

    def current(self):
        """Counts since the context was entered."""
        now = factorization_counts()
        return {k: now[k] - self._start.get(k, 0) for k in now}

    @property
    def total(self):
        """Sum of the counts over the kinds."""
        return int(sum(self.counts.values()))

    def record(self):
        """The counts as a :class:`ConvergenceRecord` named ``"factorizations"``.

        ``iterations`` is the total, ``reason`` lists the non-zero kinds
        (for example ``"reynolds=21 energy=6"``), ``converged`` is True.

        Returns
        -------
        ConvergenceRecord
        """
        reason = " ".join(f"{k}={v}" for k, v in self.counts.items() if v) or "none"
        return ConvergenceRecord("factorizations", self.total, [], True, reason)


#: Cached ``threadpoolctl.ThreadpoolController`` (built at the first call of
#: :func:`blas_single_thread`; scanning the loaded libraries costs about 3 ms).
_CONTROLLER = None


def _single_thread_limits(threadpoolctl):
    """``threadpool_limits(limits=1)`` on the cached controller (no library rescan)."""
    global _CONTROLLER
    if _CONTROLLER is None:
        _CONTROLLER = threadpoolctl.ThreadpoolController()
    controller = _CONTROLLER

    class _CachedLimits(threadpoolctl.threadpool_limits):
        def __init__(self):
            # the limiter of threadpool_limits, on the cached controller
            super(threadpoolctl.threadpool_limits, self).__init__(
                controller, limits=1, user_api=None
            )

    try:
        return _CachedLimits()
    except (TypeError, AttributeError):  # another threadpoolctl API: rescan
        return threadpoolctl.threadpool_limits(limits=1)


def blas_single_thread():
    """Context manager that limits BLAS/OpenMP pools to one thread.

    Uses ``threadpoolctl.threadpool_limits(1)`` when ``threadpoolctl`` is
    importable and does nothing otherwise (it is not a ROSS dependency). The
    library scan of ``threadpoolctl`` (about 3 ms) is made once per process and
    cached, so entering costs a few microseconds; the BLAS and OpenMP
    libraries loaded after the first call (none of the film core's) are not
    limited. As with ``threadpool_limits``, the limit applies from the call and
    is restored on exit.

    Returns
    -------
    contextlib.AbstractContextManager
        The limiting context, or a null context.

    Examples
    --------
    >>> with blas_single_thread():
    ...     pass
    """
    try:
        import threadpoolctl
    except ImportError:
        return contextlib.nullcontext()
    return _single_thread_limits(threadpoolctl)
