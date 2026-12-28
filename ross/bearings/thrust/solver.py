"""Operating-point solver of a fluid-film thrust bearing.

``ThrustSolver(geometry, operating, model).solve()`` returns an
:class:`OperatingPointSolution`: the pad equilibrium, the per-pad film
matrices ``K3``, ``C3`` on the basis ``{1, x, y}`` and the condensation of the
pad tilts at any whirl frequency. The solver works without a
:class:`~ross.BearingElement`; :class:`~ross.bearings.thrust.bearing.FluidFilmThrustBearing`
drives it over a speed list.

Scope: isoviscous (viscosity at the supply temperature), adiabatic
(film energy, viscosity from the local temperature, hot-oil carry-over,
direct or flooded feed; :mod:`ross.bearings.thrust.thermal`), adiabatic with
the film resolved across its thickness, or full thermal
(film energy across the film, pad conduction, collar temperature), laminar or
turbulent (Reichardt eddy viscosity on per-node cross-film columns,
:mod:`ross.bearings.film.columns`);
tilting pads on rigid or flexible (linear or Hertz) point or line pivots
(:mod:`ross.bearings.thrust.pivot`), or fixed pads; rigid pads or pads that
bend under the film pressure and the pad temperature (TEHD, the plate model of
:mod:`ross.bearings.thrust.plate`); pad inertia about the pivot contact point;
flat pads or pads with a machined profile (taper-land, step, crown, user).
Every point reports the power loss and the edge flows. Two equilibrium modes:

- symmetric (aligned collar, identical pads, the same inlet condition on every
  pad): one pad is solved and stands for every pad (each pad keeps its own
  collar map ``G_k``);
- all pads (misaligned collar, or ``symmetric=False``): every pad is solved by
  the bordered Newton of
  :func:`~ross.bearings.thrust.equilibrium.collar_equilibrium`.

The coefficients are ``3 x 3`` on the collar coordinates ``(z, alpha, beta)``
with the pad tilts condensed. The collar load is matched
(``"match_load"``) or the collar position is imposed (``"imposed_position"``,
collar film ``h_c = -s_f z``, the pivot film of an aligned collar).

Turbulence (``turbulence=True``): the cross-film factors of every node
(:class:`~ross.bearings.film.columns.TurbulentFilm`) are frozen in each
equilibrium (the Newton Jacobian and ``K3``, ``C3`` are taken at frozen eddy
viscosity) and updated by an Anderson fixed point around the equilibrium
(:meth:`ThrustSolver._film_equilibrium`): one evaluation is a warm-started
equilibrium at the current factors followed by the columns of the new film
state. A film that stays laminar converges at the first evaluation with the
laminar coefficients, so it is the ``turbulence=False`` solution exactly. In
the thermal model this loop runs inside each thermal map evaluation.

Deformation (``deform_type``): the elastic deflection ``delta`` of every solved
pad is part of the operating point's fixed point
(:class:`~ross.bearings.thrust.plate.DeflectionCoupling`): each evaluation
solves the equilibrium with ``delta`` frozen in the film and returns the
deflection of the new pressure (and pad temperature), ramped 0.25, 0.5, 1 over
the first evaluations. Isoviscous: its own Anderson loop
(:meth:`ThrustSolver._deformation_point`); thermal models: appended to the
thermal vector. With ``tehd_coefficients`` the film matrices ``K3``, ``C3``
of the reported point include the deflection of the perturbed film
(:func:`ross.bearings.film.perturb.perturbation` with ``compliance``).

Sweeps (:func:`solve_sweep`): each point is warm-started from the last
converged one (scaled film coefficients, temperatures, Anderson secant
history of the thermal loop, turbulence factors, deflections and the
cavitated set); with ``n_jobs > 1`` contiguous chunks of points are solved by
``spawn`` worker processes. Every solve runs with single-threaded BLAS
(:func:`~ross.bearings.film.loops.blas_single_thread`) and records its
factorisations by kind (``OperatingPointSolution.factorizations`` and the
record ``"factorizations"``).

Flexible pivots and pad inertia: the pad coordinates ``eta_k`` start with the
pivot compression (:attr:`ThrustPadGeometry.eta_indices`); the pivot law is
solved in the equilibrium and its tangent ``k_p`` enters the condensation;
the pad mass matrix about the contact point (``ThrustModel.pad_inertia``)
gives ``M_eta``.
"""

import os
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import brentq

from ross.bearings.film.columns import TurbulentFilm, blend_factor, turbulent_film
from ross.bearings.film.condense import (
    condense,
    condense_limit,
    frozen,
    frozen_partial,
)
from ross.bearings.film.loops import (
    ConvergenceRecord,
    FactorizationCounter,
    Tolerances,
    anderson_fixed_point,
    blas_single_thread,
)
from ross.bearings.film.lubricant import Lubricant
from ross.bearings.film.perturb import perturbation
from ross.bearings.film.reynolds import ReynoldsProblem
from ross.bearings.thrust.equilibrium import (
    collar_equilibrium,
    fixed_initial_guess,
    pad_equilibrium,
    slider_initial_guess,
)
from ross.bearings.thrust.pivot import PivotLaw
from ross.bearings.thrust.plate import (
    DEFLECTION_RAMP,
    DeflectionCoupling,
    PlateOptions,
    pad_plate,
)
from ross.bearings.thrust.thermal import (
    THERMAL_TYPES,
    ThermalOptions,
    adiabatic_point,
    adiabatic_resolved_point,
    full_point,
    isothermal_state,
)

__all__ = [
    "OperatingConditions",
    "ThrustModel",
    "ThrustSolver",
    "OperatingPointSolution",
    "TurbulenceState",
    "solve_sweep",
]


@dataclass(frozen=True)
class OperatingConditions:
    """One operating point.

    Parameters
    ----------
    speed : float
        Rotor speed, rad/s, positive.
    axial_load : float or None
        Total axial load carried by the bearing, N, positive. Required for
        ``"match_load"``; ignored (may be None) for ``"imposed_position"``.
    oil_supply_temperature : float
        Supply temperature, K (sets the viscosity of the isoviscous model).
    housing_pressure, inner_pressure, groove_pressure : float, optional
        Gauge pressures (Pa) on the outer and trailing edges, the inner edge
        and the leading edge. Default 0.
    cavitation_pressure : float, optional
        Gauge cavitation pressure, Pa, not above the boundary pressures.
        Default 0.
    collar_misalignment_angle : tuple of float, optional
        Static imposed collar tilts ``(alpha, beta)``, rad. Default (0, 0).
    equilibrium_type : str, optional
        ``"match_load"`` (default): the collar position carries
        ``axial_load``; ``"imposed_position"``: the collar film is
        ``film_thickness`` and the load is an output.
    film_thickness : float, optional
        Imposed collar film ``h_c = -s_f z`` (pivot film of an aligned collar),
        m, for ``"imposed_position"``.
    """

    speed: float
    axial_load: object
    oil_supply_temperature: float
    housing_pressure: float = 0.0
    inner_pressure: float = 0.0
    groove_pressure: float = 0.0
    cavitation_pressure: float = 0.0
    collar_misalignment_angle: tuple = (0.0, 0.0)
    equilibrium_type: str = "match_load"
    film_thickness: object = None

    def __post_init__(self):
        if not self.speed > 0.0:
            raise ValueError(f"speed must be positive, got {self.speed} rad/s")
        if self.equilibrium_type not in ("match_load", "imposed_position"):
            raise ValueError(
                "equilibrium_type must be one of ['match_load', 'imposed_position'], "
                f"got {self.equilibrium_type!r}"
            )
        if self.equilibrium_type == "match_load":
            if self.axial_load is None or not self.axial_load > 0.0:
                raise ValueError(
                    f"axial_load must be positive, got {self.axial_load} N"
                )
        elif self.film_thickness is None or not self.film_thickness > 0.0:
            raise ValueError(
                'equilibrium_type="imposed_position" requires a positive film_thickness, '
                f"got {self.film_thickness}"
            )
        mis = tuple(
            float(v)
            for v in np.asarray(self.collar_misalignment_angle, float).reshape(-1)
        )
        if len(mis) != 2 or not all(np.isfinite(mis)):
            raise ValueError(
                "collar_misalignment_angle must be two finite angles (alpha, beta)"
            )
        object.__setattr__(self, "collar_misalignment_angle", mis)
        if not self.oil_supply_temperature > 200.0:
            raise ValueError(
                f"oil_supply_temperature must be above 200 K, got {self.oil_supply_temperature} K"
            )
        lowest = min(self.housing_pressure, self.inner_pressure, self.groove_pressure)
        if self.cavitation_pressure > lowest:
            raise ValueError(
                f"cavitation_pressure ({self.cavitation_pressure} Pa) must not exceed "
                f"the boundary pressures (minimum {lowest} Pa)"
            )

    @property
    def aligned(self):
        """Whether the collar is aligned (no imposed tilt)."""
        return self.collar_misalignment_angle == (0.0, 0.0)

    def boundary(self):
        """Dirichlet gauge pressures per film edge (``ReynoldsProblem`` format)."""
        return {
            "inner": self.inner_pressure,
            "outer": self.housing_pressure,
            "leading": self.groove_pressure,
            "trailing": self.housing_pressure,
        }


@dataclass(frozen=True)
class ThrustModel:
    """Model options of the thrust solver.

    Parameters
    ----------
    lubricant : Lubricant
        Lubricant (viscosity law; density, specific heat for the thermal
        models).
    thermal_type : str, optional
        None (isoviscous, default), ``"adiabatic"`` (film-averaged energy),
        ``"adiabatic_resolved"`` (film energy resolved across the film,
        adiabatic walls) or ``"full"`` (film energy resolved across the film,
        pad conduction and convection, collar temperature; needs
        ``thermal.pad_thickness``).
    turbulence : bool, optional
        Reichardt eddy viscosity with a per-node laminar-turbulent blend.
        Default is False (laminar).
    re_laminar, re_turbulent : float, optional
        Local Reynolds numbers ``rho omega r h / mu`` of the blend: laminar at
        or below ``re_laminar``, fully turbulent from ``re_turbulent``.
        Defaults 500 and 1000.
    plate : PlateOptions, optional
        Pad thickness, material and support of the plate model of
        ``deform_type`` (:mod:`ross.bearings.thrust.plate`). Default None.
    deform_type : str, optional
        None (rigid pads, default), ``"mechanical"`` (pad bending under the
        film pressure) or ``"mechanical_thermal"`` (also the thermal bending
        of the pad temperature; needs ``thermal_type="full"``); both need
        ``plate``.
    pivot : PivotLaw, optional
        Law of flexible pivots (:mod:`ross.bearings.thrust.pivot`); the
        geometry must have ``pivot_flexible=True``. Default None (rigid
        pivots).
    pad_inertia : array_like, optional
        ``(n_eta, n_eta)`` pad mass matrix ``M_eta`` on the pad coordinates
        (:func:`ross.bearings.thrust.pivot.pad_inertia`). Default None (no pad
        inertia).
    tehd_coefficients : bool, optional
        Include the pad deflection in the perturbed film of ``K3``, ``C3``
        (needs ``deform_type``). Default is False.
    tolerances : Tolerances, optional
        Loop tolerances. Default ``Tolerances()``.
    boundary : dict, optional
        Verification override of the edge conditions (``ReynoldsProblem``
        format: gauge pressure per edge or None for a natural edge). Default
        None uses the operating pressures.
    symmetric : bool, optional
        None (default): symmetric mode when the collar is aligned and every pad
        has the same inlet condition (identical pads, rigid pivots and no links
        are the only configuration so far); True forces it (an error for a
        misaligned collar or pad-dependent inlet temperatures); False solves
        every pad.
    thermal : ThermalOptions, optional
        Feed, carry-over and collar options of the thermal models. Default
        ``ThermalOptions()``.
    """

    lubricant: Lubricant
    thermal_type: object = None
    turbulence: bool = False
    deform_type: object = None
    tolerances: Tolerances = field(default_factory=Tolerances)
    boundary: dict = None
    symmetric: object = None
    thermal: ThermalOptions = field(default_factory=ThermalOptions)
    re_laminar: float = 500.0
    re_turbulent: float = 1000.0
    plate: PlateOptions = None
    pivot: PivotLaw = None
    pad_inertia: object = None
    tehd_coefficients: bool = False

    def __post_init__(self):
        if self.symmetric not in (None, True, False):
            raise ValueError(
                f"symmetric must be None, True or False, got {self.symmetric!r}"
            )
        if self.thermal_type not in THERMAL_TYPES:
            raise ValueError(
                f"thermal_type must be one of {list(THERMAL_TYPES)}, "
                f"got {self.thermal_type!r}"
            )
        if self.thermal_type == "full" and self.thermal.pad_thickness is None:
            raise ValueError(
                'thermal_type="full" needs the pad thickness (pad_thickness)'
            )
        if self.symmetric is True and not self.thermal.uniform_inlet:
            raise ValueError(
                "symmetric=True needs the same inlet temperature on every pad"
            )
        if self.turbulence not in (True, False):
            raise ValueError(
                f"turbulence must be True or False, got {self.turbulence!r}"
            )
        if not 0.0 <= self.re_laminar < self.re_turbulent:
            raise ValueError(
                "re_laminar must be non-negative and smaller than re_turbulent"
            )
        if self.deform_type not in (None, "mechanical", "mechanical_thermal"):
            raise ValueError(
                "deform_type must be one of [None, 'mechanical', 'mechanical_thermal'], "
                f"got {self.deform_type!r}"
            )
        if self.deform_type == "mechanical_thermal" and self.thermal_type != "full":
            raise ValueError(
                'deform_type="mechanical_thermal" requires thermal_type="full"'
            )
        if self.plate is not None and not isinstance(self.plate, PlateOptions):
            raise TypeError("plate must be a ross.bearings.thrust.plate.PlateOptions")
        if self.deform_type is not None and self.plate is None:
            raise ValueError(
                f"deform_type={self.deform_type!r} needs the plate options (plate)"
            )
        if self.pivot is not None and not isinstance(self.pivot, PivotLaw):
            raise TypeError("pivot must be a ross.bearings.thrust.pivot.PivotLaw")
        if self.tehd_coefficients not in (True, False):
            raise ValueError(
                f"tehd_coefficients must be True or False, got {self.tehd_coefficients!r}"
            )
        if self.tehd_coefficients and self.deform_type is None:
            raise ValueError("tehd_coefficients=True needs a deform_type")
        if self.pad_inertia is not None:
            M = np.array(self.pad_inertia, dtype=float)
            if M.ndim != 2 or M.shape[0] != M.shape[1] or not np.allclose(M, M.T):
                raise ValueError("pad_inertia must be a symmetric square matrix")
            M.flags.writeable = False
            object.__setattr__(self, "pad_inertia", M)


@dataclass
class OperatingPointSolution:
    """Solution of one operating point.

    Per-pad arrays hold the solved pads (``pads``): pad 0 alone in symmetric
    mode, where it stands for every pad, all pads otherwise.

    Parameters
    ----------
    operating : OperatingConditions
        The operating point.
    viscosity : float
        Film viscosity, Pa*s (thermal models: the area-weighted mean over the
        solved pads).
    n_pads : int
        Number of pads.
    symmetric : bool
        Whether one pad stands for all (aligned collar, identical pads).
    pads : numpy.ndarray
        Indices of the solved pads.
    collar_film : float
        Collar film ``h_c = -s_f z`` (pivot film of an aligned collar), m.
    pad_c : numpy.ndarray
        ``(n_solved, 3)`` film coefficients ``(c_0, c_x, c_y)``.
    pad_forces : numpy.ndarray
        ``(n_solved, 3)`` generalised forces (load, pitch and roll moments
        about the pivot).
    pad_K3, pad_C3 : numpy.ndarray
        ``(n_solved, 3, 3)`` film stiffness and damping on ``{1, x, y}``.
    M_eta : numpy.ndarray
        ``(n_solved, n_eta, n_eta)`` pad inertia on the pad coordinates (zero
        without a pad thickness).
    collar_maps : numpy.ndarray
        ``(n_pads, 3, 3 + n_eta)`` maps ``G_k`` from ``[z, alpha, beta, eta_k]``
        to ``dc_k``.
    pressure, film_thickness : numpy.ndarray
        ``(n_solved, n_radial, n_theta)`` fields, Pa (gauge) and m.
    radius, theta : numpy.ndarray
        Grid coordinates, m and rad from the leading edge.
    pad_h_min, pad_p_max : numpy.ndarray
        ``(n_solved,)`` minimum film (m) and maximum pressure (Pa) per pad.
        The minimum film is exact for flat pads and the minimum over the
        nodes (corners included) for profiled pads.
    pad_h_min_location : numpy.ndarray
        ``(n_solved, 2)`` radius (m) and angle from the leading edge (rad) of
        the minimum film per pad.
    cavitated_fraction : float
        Largest fraction of film nodes at the cavitation pressure over the
        pads.
    converged : bool
        Equilibrium (and final LCP) converged.
    reason : str
        Convergence reason.
    newton_iterations : int
        Newton iterations.
    records : list of ConvergenceRecord
        Loop records.
    wall_time : float
        Solve time, s.
    density : float
        Lubricant density, kg/m^3 (for the Reynolds numbers of the results).
    thermal : ThermalState, optional
        Temperatures, flows and power loss
        (:class:`~ross.bearings.thrust.thermal.ThermalState`).
    viscosity_field : numpy.ndarray, optional
        ``(n_solved, n_radial, n_theta)`` film viscosity, Pa*s.
    inlet_viscosity : float, optional
        Viscosity at the mean pad inlet temperature, Pa*s.
    turbulence : TurbulenceState, optional
        Cross-film turbulence factors per solved pad and the record of their
        fixed point (None for a laminar model).
    k_p : numpy.ndarray, optional
        ``(n_solved,)`` tangent pivot stiffness, N/m (``inf``: rigid pivot).
    pivot_deflection : numpy.ndarray, optional
        ``(n_solved,)`` pivot compression ``z_p``, m (zero for a rigid
        pivot).
    deflection : numpy.ndarray, optional
        ``(n_solved, n_nodes)`` elastic pad deflection in node order, m (None
        for rigid pads).
    factorizations : dict, optional
        Factorisations made by the solve, by kind
        (:data:`ross.bearings.film.loops.FACTORIZATION_KINDS`; ``"reynolds"``
        counts the banded Cholesky factorisations of the Reynolds matrix,
        ``"energy"`` those of the film-averaged energy equation). Also in
        ``records`` as the record ``"factorizations"``. Deterministic.
    cavitated : numpy.ndarray, optional
        ``(n_solved, n_nodes)`` cavitated nodes (node order) of the reported
        state; it starts the active set of the next point of a sweep.
    """

    operating: OperatingConditions
    viscosity: float
    n_pads: int
    symmetric: bool
    pads: np.ndarray
    collar_film: float
    pad_c: np.ndarray
    pad_forces: np.ndarray
    pad_K3: np.ndarray
    pad_C3: np.ndarray
    M_eta: np.ndarray
    collar_maps: np.ndarray
    pressure: np.ndarray
    film_thickness: np.ndarray
    radius: np.ndarray
    theta: np.ndarray
    pad_h_min: np.ndarray
    pad_p_max: np.ndarray
    pad_h_min_location: np.ndarray
    cavitated_fraction: float
    converged: bool
    reason: str
    newton_iterations: int
    records: list
    wall_time: float = 0.0
    density: float = float("nan")
    thermal: object = None
    viscosity_field: object = None
    inlet_viscosity: float = float("nan")
    turbulence: object = None
    k_p: object = None
    pivot_deflection: object = None
    deflection: object = None
    factorizations: dict = field(default_factory=dict)
    cavitated: object = None
    load_film_slope: float = float("nan")

    def __post_init__(self):
        n_s = len(self.pads)
        if self.k_p is None:
            self.k_p = np.full(n_s, np.inf)
        if self.pivot_deflection is None:
            self.pivot_deflection = np.zeros(n_s)

    @property
    def speed(self):
        """Rotor speed, rad/s."""
        return self.operating.speed

    @property
    def misalignment(self):
        """Imposed collar tilts ``(alpha, beta)``, rad."""
        return np.array(self.operating.collar_misalignment_angle)

    @property
    def c(self):
        """Film coefficients ``(c_0, c_x, c_y)`` of pad 0."""
        return self.pad_c[0]

    @property
    def forces(self):
        """Generalised forces of pad 0."""
        return self.pad_forces[0]

    @property
    def K3(self):
        """``K3`` of pad 0."""
        return self.pad_K3[0]

    @property
    def C3(self):
        """``C3`` of pad 0."""
        return self.pad_C3[0]

    @property
    def h_pivot(self):
        """Mean film thickness at the pivots, m."""
        return float(np.mean(self.pad_c[:, 0]))

    @property
    def pitch(self):
        """Pitch slope ``c_x`` of pad 0 (rad); negative for a converging film."""
        return float(self.pad_c[0, 1])

    @property
    def roll(self):
        """Roll slope ``c_y`` of pad 0 (rad); ``-a_s`` of the legacy notation."""
        return float(self.pad_c[0, 2])

    @property
    def h_min(self):
        """Minimum film over all pads, m."""
        return float(np.min(self.pad_h_min))

    @property
    def p_max(self):
        """Maximum pressure over all pads, Pa."""
        return float(np.max(self.pad_p_max))

    def _slot(self, k):
        if self.symmetric:
            return 0
        idx = np.flatnonzero(self.pads == k)
        if idx.size == 0:
            raise IndexError(f"pad {k} was not solved")
        return int(idx[0])

    def pad_solution(self, k):
        """Film coefficients, forces, ``K3`` and ``C3`` of pad ``k``.

        Parameters
        ----------
        k : int
            Pad index (any pad; in symmetric mode every pad is pad 0).

        Returns
        -------
        c, forces, K3, C3 : numpy.ndarray
        """
        i = self._slot(k)
        return self.pad_c[i], self.pad_forces[i], self.pad_K3[i], self.pad_C3[i]

    @property
    def pad_loads(self):
        """Axial load of every pad, ``(n_pads,)``, N."""
        return np.array([self.pad_forces[self._slot(k), 0] for k in range(self.n_pads)])

    @property
    def collar_forces(self):
        """Film forces on the collar coordinates ``sum_k G_k^T Q_k``, ``(3,)``.

        ``(-s_f W, M_alpha, M_beta)``: the axial component is minus the load
        direction times the carried load; the moments are those the film
        applies to the collar (N m), zero for an aligned collar.
        """
        F = np.zeros(self.collar_maps.shape[2])
        for k in range(self.n_pads):
            F += self.collar_maps[k].T @ self.pad_forces[self._slot(k)]
        return F[:3]

    def pad_matrices(self, k=0):
        """Matrices of pad ``k`` on ``[z, alpha, beta, eta_k]``.

        Parameters
        ----------
        k : int, optional
            Pad index. Default is 0.

        Returns
        -------
        K5, C5, M5 : numpy.ndarray
            ``G_k^T K3_k G_k`` (plus the tangent pivot stiffness ``k_p`` on
            ``z_pk`` for a flexible pivot), ``G_k^T C3_k G_k`` and
            ``blockdiag(0_uu, M_eta,k)``.
        """
        G = self.collar_maps[k]
        i = self._slot(k)
        n = G.shape[1]
        M5 = np.zeros((n, n))
        M5[3:, 3:] = self.M_eta[i]
        K5 = G.T @ self.pad_K3[i] @ G
        if np.isfinite(self.k_p[i]):
            K5[3, 3] += self.k_p[i]
        return K5, G.T @ self.pad_C3[i] @ G, M5

    def _all_matrices(self):
        mats = [self.pad_matrices(k) for k in range(self.n_pads)]
        return [m[0] for m in mats], [m[1] for m in mats], [m[2] for m in mats]

    def coefficients(self, frequency=None, frozen_tilt=False):
        """Collar stiffness and damping with the pad tilts condensed.

        Parameters
        ----------
        frequency : float or array_like, optional
            Whirl frequencies, rad/s, ``>= 0``. Default is the rotor speed
            (synchronous).
        frozen_tilt : bool, optional
            If True, return the frozen-tilt values ``sum_k K5_uu,k``,
            ``sum_k C5_uu,k`` (frequency independent; the legacy ThrustPad
            model). With a flexible pivot only the tilts are frozen and the
            pivot compression stays condensed (the support in series with
            the film; frequency dependent). Default is False.

        Returns
        -------
        K, C : numpy.ndarray
            ``(3, 3)`` matrices on the collar ``(z, alpha, beta)`` for a
            scalar frequency, ``(n_f, 3, 3)`` for an array.
        """
        K5, C5, M5 = self._all_matrices()
        w = self.speed if frequency is None else frequency
        if frozen_tilt and np.any(np.isfinite(self.k_p)):
            # a flexible pivot stays condensed in series with the film (only
            # the tilts are frozen)
            keep = [
                4 if np.isfinite(self.k_p[self._slot(k)]) else 3
                for k in range(self.n_pads)
            ]
            return frozen_partial(K5, C5, M5, 3, keep, w)
        if frozen_tilt:
            Kf, Cf = frozen(K5, C5, 3)
            if np.ndim(w) == 0:
                return Kf, Cf
            n = np.size(w)
            return np.repeat(Kf[None], n, axis=0), np.repeat(Cf[None], n, axis=0)
        return condense(K5, C5, M5, 3, w)

    def coefficient_limits(self):
        """Condensed ``w -> infinity`` limits ``(K_inf, C_inf)``, ``(3, 3)`` each."""
        K5, C5, M5 = self._all_matrices()
        return condense_limit(K5, C5, M5, 3)


class ThrustSolver:
    """Equilibrium and coefficients of one thrust-bearing operating point.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry and mesh.
    operating : OperatingConditions
        Speed, load (or imposed collar film), misalignment, supply temperature
        and boundary pressures.
    model : ThrustModel
        Lubricant and model options.

    Attributes
    ----------
    symmetric : bool
        Whether one pad stands for all (see ``ThrustModel.symmetric``).

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.lubricant import Lubricant
    >>> from ross.bearings.thrust.geometry import ThrustPadGeometry
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=9, n_theta=11)
    >>> oil = Lubricant(0.039, 313.15, 0.0054, 373.15, 855.0)
    >>> op = OperatingConditions(speed=157.08, axial_load=52265.0, oil_supply_temperature=333.15)
    >>> sol = ThrustSolver(geo, op, ThrustModel(oil)).solve()
    >>> sol.converged, bool(10e-6 < sol.h_min < sol.h_pivot)
    (True, True)
    >>> K, C = sol.coefficients()
    >>> K.shape
    (3, 3)
    """

    def __init__(self, geometry, operating, model):
        self.geometry = geometry
        self.operating = operating
        self.model = model
        boundary = (
            operating.boundary() if model.boundary is None else dict(model.boundary)
        )
        self.problem = ReynoldsProblem(
            geometry.mesh,
            operating.speed,
            boundary=boundary,
            cavitation_pressure=operating.cavitation_pressure,
            max_iterations=model.tolerances.lcp_max_iterations,
        )
        self.viscosity = float(
            model.lubricant.viscosity(operating.oil_supply_temperature)
        )
        self.density = float(
            model.lubricant.density_at(operating.oil_supply_temperature)
        )
        self.match_load = operating.equilibrium_type == "match_load"
        self.pad_load = (
            operating.axial_load / geometry.n_pads if self.match_load else None
        )
        if model.symmetric is None:
            self.symmetric = operating.aligned and model.thermal.uniform_inlet
        elif model.symmetric and not operating.aligned:
            raise ValueError(
                "symmetric=True needs an aligned collar; a misaligned collar loads "
                "the pads unequally (use symmetric=None or False)"
            )
        else:
            self.symmetric = bool(model.symmetric)
        if bool(geometry.pivot_flexible) != (model.pivot is not None):
            raise ValueError(
                "a flexible pivot needs both ThrustPadGeometry(pivot_flexible=True) and "
                "ThrustModel(pivot=...)"
            )
        if model.pivot is not None and not model.pivot.linear and not self.match_load:
            raise ValueError(
                'a Hertz pivot needs a positive load (equilibrium_type="match_load")'
            )
        if (
            model.pad_inertia is not None
            and model.pad_inertia.shape != (geometry.n_eta,) * 2
        ):
            raise ValueError(
                f"pad_inertia must be ({geometry.n_eta}, {geometry.n_eta}) on the pad "
                f"coordinates, got {model.pad_inertia.shape}"
            )
        if (
            geometry.pad_type == "fixed"
            and not geometry.profiled
            and operating.aligned
            and self.match_load
        ):
            raise ValueError(
                "fixed flat pads under an aligned collar have a parallel film and carry "
                "no hydrodynamic load; give a profile, a collar misalignment or "
                'equilibrium_type="imposed_position"'
            )

    def _closed(self):
        b = self.problem.boundary
        return b["inner"] is None and b["outer"] is None

    def initial_guess(self, previous=None):
        """Initial film coefficients of an aligned pad.

        Parameters
        ----------
        previous : OperatingPointSolution, optional
            Solution at another speed or load. Its pad-0 coefficients are scaled
            by ``sqrt((mu omega / W) / (mu omega / W)_prev)`` (match_load) or by
            the ratio of the collar films (imposed_position); without it the
            inclined-slider estimate is used.

        Returns
        -------
        numpy.ndarray
            ``(c_0, c_x, c_y)``.
        """
        if previous is not None and np.all(np.isfinite(previous.pad_c)):
            return np.asarray(previous.c, dtype=float) * self._scale_from(previous)
        if self.geometry.pad_type == "fixed":
            if not self.match_load:
                return np.array([self.operating.film_thickness, 0.0, 0.0])
            return fixed_initial_guess(
                self.geometry,
                self.viscosity,
                self.operating.speed,
                self.pad_load,
                side_leakage=not self._closed(),
                misalignment=self.operating.collar_misalignment_angle,
            )
        if self.match_load:
            return slider_initial_guess(
                self.geometry,
                self.viscosity,
                self.operating.speed,
                self.pad_load,
                side_leakage=not self._closed(),
            )
        # the slider shape (c_x / c_0) does not depend on the load
        c = slider_initial_guess(
            self.geometry,
            self.viscosity,
            self.operating.speed,
            1.0,
            side_leakage=not self._closed(),
        )
        # scaled to the pivot film: the collar position plus, for a flexible
        # pivot, the estimated compression
        return c * ((self.operating.film_thickness + self._pivot_start()) / c[0])

    def _scale_from(self, previous, viscosity=None):
        mu = self.viscosity if viscosity is None else float(viscosity)
        if self.match_load and previous.operating.equilibrium_type == "match_load":
            ratio = (mu * self.operating.speed / self.operating.axial_load) / (
                previous.viscosity
                * previous.operating.speed
                / previous.operating.axial_load
            )
            return float(np.sqrt(ratio))
        if not self.match_load:
            return self.operating.film_thickness / previous.collar_film
        return 1.0

    def _base(self, misalignment):
        G = self.geometry.collar_maps()
        return np.einsum("kij,j->ki", G[:, :, 1:3], np.asarray(misalignment, float))

    def _etas_from(self, pad_c, misalignment, pivot_deflection=None):
        """Pad coordinates that give the pad slopes ``pad_c[:, T]`` under a collar tilt.

        With a flexible pivot the compression (``pivot_deflection``, default
        :meth:`_pivot_start`) comes first.
        """
        T = np.array(self.geometry.tilt_indices, dtype=int)
        base = self._base(misalignment)
        etas = np.asarray(pad_c, float)[:, T] - base[:, T]
        if self.geometry.pivot_flexible:
            z = self._pivot_start() if pivot_deflection is None else pivot_deflection
            z = np.broadcast_to(np.asarray(z, dtype=float), (etas.shape[0],))
            etas = np.column_stack([z, etas])
        return etas

    def _imposed_etas(self, pad_c, misalignment, pivot_deflection):
        """Start pad coordinates of an imposed collar position (tilting pads).

        Every pad keeps the shape of ``pad_c`` (``c / c_0``) scaled to its own
        pivot film ``h_c + z + base`` (a misaligned collar moves the pivot
        films apart; slopes scaled to ``h_c`` close the thin pads). With a
        flexible pivot each pad starts at the compression
        ``pivot_deflection`` (scalar or per pad), raised where the pivot film
        would be below half of ``h_c + z``, so that the start film is
        positive on every pad. A rigid pivot film that is not positive (the
        collar is on the pivot) is left as it is (an input error, raised by
        the equilibrium).
        """
        geo = self.geometry
        hc = float(self.operating.film_thickness)
        base = self._base(misalignment)
        n = geo.n_pads
        pad_c = np.asarray(pad_c, float)
        if geo.pivot_flexible:
            z = np.broadcast_to(np.asarray(pivot_deflection, float), (n,)).copy()
            ref = np.maximum(hc + z, 1e-12)
            z += np.maximum(0.0, 0.5 * ref - (hc + z + base[:, 0]))
        else:
            z = np.zeros(n)
        film = hc + z + base[:, 0]
        if not np.all(film > 0.0):
            return self._etas_from(pad_c, misalignment, z)
        c0 = pad_c[:, 0]
        ok = (c0 > 0.0) & np.all(np.isfinite(pad_c), axis=1)
        shape = np.empty_like(pad_c)
        shape[ok] = pad_c[ok] / c0[ok, None]
        if not np.all(ok):
            # the slider shape (its c_x / c_0 does not depend on the load)
            c = slider_initial_guess(
                geo,
                self.viscosity,
                self.operating.speed,
                1.0,
                side_leakage=not self._closed(),
            )
            shape[~ok] = c / c[0]
        # slopes of the pad film (collar tilt included), scaled to its level
        target = shape * film[:, None]
        return self._etas_from(target, misalignment, z)

    def _pivot_start(self):
        """Initial pivot compression: the pivot law at the mean pad load.

        For an imposed collar position the pad load is not known: the
        compression is the one the inclined-slider estimate of the pad load
        at the pivot film ``h_c + z`` gives, ``z = F_p^-1(W(h_c + z))`` with
        ``W(h) ~ 1/h^2`` (a zero start builds the pad films as if the collar
        position were the pivot film).
        """
        if not self.geometry.pivot_flexible:
            return 0.0
        pivot = self.model.pivot
        if self.match_load:
            return float(pivot.deflection(self.pad_load))
        if "_imposed_pivot_start" in self.__dict__:
            return self._imposed_pivot_start
        geo = self.geometry
        # pivot film of the slider at 1 N per pad: W(h) = (c1 / h)^2 N
        c1 = float(
            slider_initial_guess(
                geo,
                self.viscosity,
                self.operating.speed,
                1.0,
                side_leakage=not self._closed(),
            )[0]
        )
        hc = float(self.operating.film_thickness)
        lo = max(0.0, -hc) + 1e-12

        def f(z):
            h = hc + z
            return z - float(pivot.deflection(min((c1 / h) ** 2, 1e300)))

        hi = max(lo, abs(hc)) + 1e-6
        for _ in range(200):
            if f(hi) > 0.0:
                break
            hi *= 2.0
        z0 = float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-10)) if f(lo) < 0.0 else lo
        self._imposed_pivot_start = z0
        return z0

    def _equilibrium(
        self, viscosity, c_init, previous=None, initial=None, warm=None, deflection=None
    ):
        """Mechanical equilibrium at a frozen viscosity.

        Parameters
        ----------
        viscosity : float, array_like or list
            Viscosity, Pa*s: a scalar, or a list with one scalar or nodal array
            per solved pad.
        c_init : array_like
            Initial ``(c_0, c_x, c_y)`` of an aligned pad.
        previous : OperatingPointSolution, optional
            Warm start of the all-pads mode from another operating point.
        initial : array_like, optional
            Explicit initial coefficients (disables ``previous``).
        warm : _Equilibrium, optional
            Equilibrium of the same operating point at another viscosity (the
            thermal loop); its coefficients start Newton.
        deflection : list of numpy.ndarray, optional
            Elastic deflection per solved pad (nodal, m), held fixed. Default
            None (rigid pads).

        Returns
        -------
        _Equilibrium
            Pads, coefficients, forces, solutions, perturbations and records.
        """
        geo = self.geometry
        op = self.operating
        tol = self.model.tolerances
        p_ref = op.housing_pressure
        load = op.axial_load if self.match_load else None
        T = np.array(geo.tilt_indices, dtype=int)
        pivot = self.model.pivot
        flexible = bool(geo.pivot_flexible)
        n_s = 1 if self.symmetric else geo.n_pads
        if deflection is not None:
            deflection = [np.asarray(d, dtype=float) for d in deflection]
            if len(deflection) != n_s:
                raise ValueError("one deflection per solved pad is required")
        if isinstance(viscosity, (list, tuple)):
            visc = list(viscosity)
            if len(visc) != n_s:
                raise ValueError("one viscosity entry per solved pad is required")
        else:
            visc = [viscosity] * n_s
        cavitated = self._cavitated_start(
            warm, None if initial is not None else previous, n_s
        )

        if self.symmetric:
            if self.match_load:
                c_start = np.asarray(
                    warm.pad_c[0] if warm is not None else c_init, float
                )
                eq = pad_equilibrium(
                    self.problem,
                    geo,
                    visc[0],
                    self.pad_load,
                    c_start,
                    tolerances=tol,
                    reference_pressure=p_ref,
                    deflection=None if deflection is None else deflection[0],
                    cavitated=None if cavitated is None else cavitated[0],
                )
                eta = eq.c[T]
                z_p = 0.0
                if flexible:
                    # the pivot carries the pad load; the film does not change
                    z_p = float(pivot.deflection(max(float(eq.forces[0]), 0.0)))
                    eta = np.concatenate([[z_p], eta])
                return _Equilibrium(
                    pads=np.array([0]),
                    pad_c=eq.c[None],
                    pad_forces=eq.forces[None],
                    solutions=[eq.solution],
                    perturbations=[eq.perturbation],
                    collar_film=float(eq.c[0]) - z_p,
                    eta=eta[None],
                    converged=eq.converged,
                    reason=eq.reason,
                    newton_iterations=eq.newton_iterations,
                    records=eq.records,
                    deflection=deflection,
                    pivot_deflection=np.array([z_p]),
                )
            if warm is not None:
                eta0 = warm.eta
            else:
                eta0 = self._etas_from(
                    np.tile(np.asarray(c_init, float), (geo.n_pads, 1)), (0.0, 0.0)
                )[:1]
            eq = collar_equilibrium(
                self.problem,
                geo,
                visc,
                op.film_thickness,
                eta0,
                pads=[0],
                tolerances=tol,
                reference_pressure=p_ref,
                deflection=deflection,
                pivot=pivot,
                cavitated=cavitated,
            )
            return _Equilibrium.from_collar(eq, flexible, deflection)

        mis = np.array(op.collar_misalignment_angle)
        if warm is not None:
            hc0, etas = warm.collar_film, warm.eta
        elif (
            initial is None
            and previous is not None
            and not previous.symmetric
            and np.all(np.isfinite(previous.pad_c))
        ):
            scale = self._scale_from(
                previous,
                viscosity=previous.viscosity
                if (
                    getattr(previous, "thermal", None) is not None
                    and previous.thermal.thermal_type is not None
                )
                else None,
            )
            if flexible and not self.match_load:
                # imposed collar position: it is the imposed film (not the
                # scaled pivot film, which includes the compression); the pads
                # start from the previous slopes and compressions, lifted
                # where the new collar position closes a film
                hc0 = float(op.film_thickness)
                etas = self._imposed_etas(
                    np.asarray(previous.pad_c, float),
                    mis,
                    np.asarray(previous.pivot_deflection, float),
                )
            elif flexible:
                # the collar film is the pivot film less the pivot compression
                c_s = previous.pad_c * scale
                hc0 = (
                    float(np.mean(c_s[:, 0] - self._base(mis)[:, 0]))
                    - self._pivot_start()
                )
                etas = self._etas_from(c_s, mis)
            else:
                hc0 = previous.collar_film * scale
                etas = self._etas_from(previous.pad_c * scale, mis)
        else:
            hc0 = op.film_thickness if not self.match_load else float(c_init[0])
            if self.match_load and geo.pad_type == "fixed":
                hc0 = self._open_collar(hc0, mis)
            if self.match_load and flexible:
                hc0 -= self._pivot_start()
            if not self.match_load and geo.pad_type == "tilting":
                etas = self._imposed_etas(
                    np.tile(c_init, (geo.n_pads, 1)), mis, self._pivot_start()
                )
            else:
                etas = self._etas_from(np.tile(c_init, (geo.n_pads, 1)), mis)
        eq = collar_equilibrium(
            self.problem,
            geo,
            visc,
            hc0,
            etas,
            misalignment=mis,
            load=load,
            tolerances=tol,
            reference_pressure=p_ref,
            deflection=deflection,
            pivot=pivot,
            cavitated=cavitated,
        )
        if not eq.converged and np.any(mis != 0.0) and warm is None:
            eq = self._continuation(
                c_init, mis, load, tol, p_ref, eq, visc, deflection=deflection
            )
        return _Equilibrium.from_collar(eq, flexible, deflection)

    def _cavitated_start(self, warm, previous, n_s):
        """Cavitated sets of the solved pads from a neighbouring state (None: cold)."""
        N = self.geometry.mesh.n_nodes
        if warm is not None and len(warm.solutions) == n_s:
            return [np.array(sol.cavitated, dtype=bool) for sol in warm.solutions]
        masks = None if previous is None else getattr(previous, "cavitated", None)
        if masks is not None and np.shape(masks) == (n_s, N):
            return [np.array(m, dtype=bool) for m in masks]
        return None

    def _film_equilibrium(
        self,
        viscosity,
        c_init,
        previous=None,
        initial=None,
        warm=None,
        density=None,
        columns=None,
        deflection=None,
    ):
        """Equilibrium with the turbulence factors resolved (laminar: :meth:`_equilibrium`).

        Anderson fixed point on the cross-film factors of the solved pads:
        one evaluation is the equilibrium at frozen factors (warm-started from
        the previous evaluation) and the columns of its film state. The
        reported equilibrium is the one at the last evaluated factors.

        Parameters
        ----------
        viscosity : float, array_like or list
            Molecular viscosity, Pa*s (see :meth:`_equilibrium`).
        c_init : array_like
            Initial ``(c_0, c_x, c_y)`` of an aligned pad.
        previous : OperatingPointSolution, optional
            Warm start from another operating point (its factors start the
            loop when it was solved in the same mode).
        initial : array_like, optional
            Explicit initial coefficients.
        warm : _Equilibrium, optional
            Equilibrium of the same operating point at other properties; its
            coefficients start Newton and its factors start the loop.
        density : float, array_like or list, optional
            Density, kg/m^3 (scalar, nodal, or one entry per solved pad).
            Default is the density at the supply temperature.
        columns : list of ColumnFilm, optional
            Cross-film viscosity of each solved pad (full thermal model). The
            laminar film is then the column film (``h - F1/F0 != h/2``); with
            turbulence the turbulent nodes take the turbulent factors computed
            with ``viscosity`` (the columns' equivalent viscosity) and the
            laminar nodes keep the column values (:meth:`ColumnFilm.merged`).
        deflection : list of numpy.ndarray, optional
            Elastic deflection per solved pad, held fixed (see
            :meth:`_equilibrium`).

        Returns
        -------
        _Equilibrium
            With ``turbulence`` set (a :class:`TurbulenceState`) when the
            model is turbulent.
        """
        if not self.model.turbulence:
            film = viscosity if columns is None else list(columns)
            return self._equilibrium(
                film,
                c_init,
                previous=previous,
                initial=initial,
                warm=warm,
                deflection=deflection,
            )
        geo = self.geometry
        mesh = geo.mesh
        model = self.model
        tol = model.tolerances
        N = mesh.n_nodes
        n_s = 1 if self.symmetric else geo.n_pads

        def per_pad(value, name):
            if isinstance(value, (list, tuple)):
                if len(value) != n_s:
                    raise ValueError(f"one {name} entry per solved pad is required")
                return list(value)
            return [value] * n_s

        visc = per_pad(viscosity, "viscosity")
        dens = per_pad(self.density if density is None else density, "density")
        start = None
        for source in (warm, previous):
            turb = getattr(source, "turbulence", None)
            if turb is not None and len(turb.films) == n_s:
                start = turb.films
                break
        if start is None:
            films0 = [TurbulentFilm.laminar(visc[k], N) for k in range(n_s)]
        else:
            films0 = [replace(start[k], viscosity=visc[k]) for k in range(n_s)]
        x0 = np.concatenate([f.state for f in films0])
        memory = {
            "eq": None,
            "newton": 0,
            "good": None,
            "columns": [],
            "reynolds": [f.reynolds for f in films0],
        }

        def blend(k):
            # laminar-turbulent blend of the latest evaluated state (the
            # Reynolds numbers that produced the factors), for the merge of a
            # variable-viscosity column with the turbulent factors
            re = memory["reynolds"][k]
            if re is None:
                return None
            return blend_factor(re, model.re_laminar, model.re_turbulent)

        def g(x):
            films = [
                films0[k].with_state(x[3 * N * k : 3 * N * (k + 1)]) for k in range(n_s)
            ]
            reynolds_films = (
                films
                if columns is None
                else [columns[k].merged(films[k], blend(k)) for k in range(n_s)]
            )
            if memory["eq"] is None:
                eq = self._equilibrium(
                    reynolds_films,
                    c_init,
                    previous=previous,
                    initial=initial,
                    warm=warm,
                    deflection=deflection,
                )
            else:
                eq = self._equilibrium(
                    reynolds_films, c_init, warm=memory["eq"], deflection=deflection
                )
            memory["newton"] += eq.newton_iterations
            if not eq.converged:
                return x, (eq, films, None), False
            memory["eq"] = eq
            new = [
                turbulent_film(
                    mesh,
                    eq.film(geo, k),
                    sol.p,
                    visc[k],
                    dens[k],
                    self.operating.speed,
                    model.re_laminar,
                    model.re_turbulent,
                    initial=films[k],
                )
                for k, sol in enumerate(eq.solutions)
            ]
            memory["good"] = (eq, films, new)
            memory["reynolds"] = [f.reynolds for f in new]
            return np.concatenate([f.state for f in new]), (eq, films, new), True

        result = anderson_fixed_point(
            g,
            x0,
            atol=tol.turbulence_atol,
            depth=tol.anderson_depth,
            max_iterations=tol.turbulence_max_iterations,
            relaxation=tol.picard_relaxation,
            name="turbulence",
            warn=False,
        )
        record = result.record
        eq, films, new = result.info
        if new is None and memory["good"] is not None:
            # a later evaluation failed: report the last good one, flagged
            eq, films, new = memory["good"]
            eq.converged = False
            eq.reason = "turbulence_" + record.reason
        elif not record.converged and eq.converged:
            eq.converged = False
            eq.reason = "turbulence_" + record.reason
        columns_ok = new is not None and all(f.converged for f in new)
        if new is not None and not columns_ok and eq.converged:
            eq.converged = False
            eq.reason = "turbulence_columns"
        eq.newton_iterations = memory["newton"]
        eq.records = list(eq.records) + [record]
        if new is not None:
            # the films are the factors of the reported equilibrium; their
            # local Reynolds numbers are those of the state that produced them
            films = [
                replace(f, reynolds=nf.reynolds)
                for f, nf in zip(films, new, strict=True)
            ]
        eq.turbulence = TurbulenceState(
            films=films,
            record=record,
            columns_converged=bool(columns_ok),
            column_iterations=max((f.iterations for f in new), default=0) if new else 0,
        )
        return eq

    def solve(self, previous=None, initial=None):
        """Solve the operating point.

        Parameters
        ----------
        previous : OperatingPointSolution, optional
            Warm start (scaled, see :meth:`initial_guess`; the thermal model
            also starts from its temperatures).
        initial : array_like, optional
            Explicit initial ``(c_0, c_x, c_y)`` of an aligned pad; overrides
            ``previous``.

        Returns
        -------
        OperatingPointSolution
            Equilibrium, film matrices and thermal state. A failed point has
            ``converged=False``; the caller decides how to warn.
        """
        import time

        t0 = time.perf_counter()
        with blas_single_thread(), FactorizationCounter() as counter:
            if self.model.thermal_type is None:
                if initial is not None:
                    c_init = np.asarray(initial, float)
                else:
                    c_init = self.initial_guess(previous)
                if self.model.deform_type is None:
                    eq = self._film_equilibrium(
                        self.viscosity, c_init, previous=previous, initial=initial
                    )
                else:
                    eq = self._deformation_point(
                        c_init, previous=previous, initial=initial
                    )
                thermal = isothermal_state(self, eq)
            elif self.model.thermal_type == "adiabatic":
                eq, thermal = adiabatic_point(self, previous=previous, initial=initial)
            elif self.model.thermal_type == "adiabatic_resolved":
                eq, thermal = adiabatic_resolved_point(
                    self, previous=previous, initial=initial
                )
            else:
                eq, thermal = full_point(self, previous=previous, initial=initial)
            sol = self._solution(eq, thermal, 0.0)
        sol.wall_time = time.perf_counter() - t0
        sol.factorizations = dict(counter.counts)
        sol.records.append(counter.record())
        return sol

    def deflection_coupling(self, c_init):
        """The deflection part of the operating point's fixed point (None for rigid pads).

        Parameters
        ----------
        c_init : array_like
            Initial film coefficients; ``c_0`` is the reference film of the
            deflection tolerance.

        Returns
        -------
        DeflectionCoupling or None
        """
        model = self.model
        if model.deform_type is None:
            return None
        tol = model.tolerances
        atol = tol.thermal_atol
        return DeflectionCoupling(
            self.geometry,
            model.plate,
            1 if self.symmetric else self.geometry.n_pads,
            film_scale=abs(float(np.asarray(c_init, float)[0])),
            atol=atol,
            rtol=tol.deformation_rtol,
            thermal=model.deform_type == "mechanical_thermal",
            reference_pressure=self.operating.housing_pressure,
        )

    def deflection_start(self, previous):
        """Initial deflections: those of ``previous`` (same mode) or zero.

        Parameters
        ----------
        previous : OperatingPointSolution or None
            Solution at another speed or load.

        Returns
        -------
        list of numpy.ndarray
        """
        n_s = 1 if self.symmetric else self.geometry.n_pads
        N = self.geometry.mesh.n_nodes
        d = None if previous is None else getattr(previous, "deflection", None)
        if d is not None and np.shape(d) == (n_s, N) and np.all(np.isfinite(d)):
            return [np.array(v, dtype=float) for v in d]
        return [np.zeros(N) for _ in range(n_s)]

    def deflection_ramp(self, previous):
        """Under-relaxation of the deflection entries of the operating point's fixed point.

        :data:`~ross.bearings.thrust.plate.DEFLECTION_RAMP` (0.25, 0.5, 1) for
        a loop that starts from zero deflection; None when ``previous``
        provides the start (:meth:`deflection_start`): the first image is
        then a small correction, and the ramp would only cost iterations.

        Parameters
        ----------
        previous : OperatingPointSolution or None
            Solution at another speed or load.

        Returns
        -------
        tuple of float or None
        """
        start = self.deflection_start(previous)
        if any(np.any(d != 0.0) for d in start):
            return None
        return DEFLECTION_RAMP

    def _deformation_point(self, c_init, previous=None, initial=None):
        """Isoviscous equilibrium with the pad deflection resolved.

        Anderson fixed point on the deflection of the solved pads
        (:class:`~ross.bearings.thrust.plate.DeflectionCoupling`): one
        evaluation is the equilibrium at a frozen deflection (warm-started from
        the previous evaluation, with a cold retry) and the deflection of its
        pressure, ramped over the first evaluations. The reported equilibrium
        is the one at the last evaluated deflection; the record
        ``"deformation"`` is appended to its records.
        """
        coupling = self.deflection_coupling(c_init)
        tol = self.model.tolerances
        x0 = coupling.pack(self.deflection_start(previous))
        memory = {"eq": None, "newton": 0, "good": None}

        def g(x):
            defl = coupling.unpack(x)
            if memory["eq"] is None:
                eq = self._film_equilibrium(
                    self.viscosity,
                    c_init,
                    previous=previous,
                    initial=initial,
                    deflection=defl,
                )
            else:
                eq = self._film_equilibrium(
                    self.viscosity, c_init, warm=memory["eq"], deflection=defl
                )
                if not eq.converged:
                    memory["newton"] += eq.newton_iterations
                    eq = self._film_equilibrium(self.viscosity, c_init, deflection=defl)
            memory["newton"] += eq.newton_iterations
            if not eq.converged:
                return x, eq, False
            memory["eq"] = eq
            memory["good"] = eq
            new = coupling.deflections([sol.p for sol in eq.solutions])
            return coupling.image(x, new), eq, True

        result = anderson_fixed_point(
            g,
            x0,
            atol=tol.thermal_atol,
            scale=coupling.scale(),
            depth=tol.anderson_depth,
            max_iterations=tol.thermal_max_iterations,
            relaxation=tol.picard_relaxation,
            name="deformation",
            warn=False,
            ramp=self.deflection_ramp(previous),
        )
        record = result.record
        eq = result.info
        if (eq is None or not eq.converged) and memory["good"] is not None:
            eq = memory["good"]
            eq.converged = False
            eq.reason = "deformation_" + record.reason
        elif not record.converged and eq.converged:
            eq.converged = False
            eq.reason = "deformation_" + record.reason
        eq.newton_iterations = memory["newton"]
        eq.records = list(eq.records) + [record]
        return eq

    def _solution(self, eq, thermal, wall_time):
        geo = self.geometry
        mesh = geo.mesh
        model = self.model
        n_e = geo.n_eta
        sols = eq.solutions
        pad_c = eq.pad_c
        n_s = len(sols)
        p_grid = np.array([mesh.to_grid(sol.p) for sol in sols])
        films = [eq.film(geo, k) for k in range(n_s)]
        h_grid = np.array([mesh.to_grid(h) for h in films])
        defl = eq.deflection
        perts = list(eq.perturbations)
        if model.tehd_coefficients and defl is not None:
            # the deflection follows the pressure in the perturbed film
            Cp = pad_plate(geo, model.plate).compliance_pressure
            perts = [
                perturbation(
                    self.problem, sol, geo.basis, geo.load_vectors, compliance=Cp
                )
                for sol in sols
            ]
        if model.pad_inertia is None:
            M_eta = np.zeros((n_s, n_e, n_e))
        else:
            M_eta = np.repeat(model.pad_inertia[None], n_s, axis=0)
        if geo.pivot_flexible:
            z_p = np.asarray(eq.pivot_deflection, dtype=float)
            k_p = np.array([float(model.pivot.stiffness(z)) for z in z_p])
        else:
            z_p = np.zeros(n_s)
            k_p = np.full(n_s, np.inf)
        weights = mesh.mass_matvec(np.ones(mesh.n_nodes))
        mu_nodal = [
            np.broadcast_to(np.asarray(v, dtype=float), (mesh.n_nodes,))
            for v in thermal.viscosity
        ]
        viscosity = float(np.mean([weights @ m for m in mu_nodal]) / mesh.area)
        if self.model.thermal_type is None:
            viscosity = self.viscosity
            inlet_viscosity = self.viscosity
        else:
            inlet_viscosity = float(
                self.model.lubricant.viscosity(
                    float(np.mean(thermal.inlet_temperature))
                )
            )
        return OperatingPointSolution(
            operating=self.operating,
            viscosity=viscosity,
            n_pads=geo.n_pads,
            symmetric=self.symmetric,
            pads=np.asarray(eq.pads, dtype=int),
            collar_film=float(eq.collar_film),
            pad_c=np.array(pad_c, dtype=float),
            pad_forces=np.array(eq.pad_forces, dtype=float),
            pad_K3=np.array([pt.stiffness for pt in perts]),
            pad_C3=np.array([pt.damping for pt in perts]),
            M_eta=M_eta,
            collar_maps=np.array(geo.collar_maps()),
            pressure=p_grid,
            film_thickness=h_grid,
            radius=np.array(mesh.s1),
            theta=np.array(mesh.s2),
            pad_h_min=np.array(
                [
                    geo.minimum_film(c, None if defl is None else defl[k])
                    for k, c in enumerate(pad_c)
                ]
            ),
            pad_h_min_location=np.array(
                [
                    geo.minimum_film_location(c, None if defl is None else defl[k])
                    for k, c in enumerate(pad_c)
                ]
            ),
            pad_p_max=np.array([float(np.max(sol.p)) for sol in sols]),
            cavitated_fraction=max(
                float(np.count_nonzero(sol.cavitated)) / mesh.n_nodes for sol in sols
            ),
            converged=bool(eq.converged),
            reason=eq.reason,
            newton_iterations=eq.newton_iterations,
            records=list(eq.records)
            + ([thermal.record] if thermal.record is not None else []),
            wall_time=wall_time,
            density=float(self.model.lubricant.density),
            thermal=thermal,
            viscosity_field=np.array([mesh.to_grid(m) for m in mu_nodal]),
            inlet_viscosity=inlet_viscosity,
            turbulence=eq.turbulence,
            k_p=k_p,
            pivot_deflection=z_p,
            deflection=None if defl is None else np.array(defl, dtype=float),
            cavitated=np.array([sol.cavitated for sol in sols], dtype=bool),
        )

    def _open_collar(self, hc, mis):
        """Raise a collar film until every fixed pad starts with a positive film."""
        base = self._base(mis)
        for _ in range(60):
            h_min = min(
                self.geometry.minimum_film(base[k] + np.array([hc, 0.0, 0.0]))
                for k in range(self.geometry.n_pads)
            )
            if h_min > 0.2 * hc:
                break
            hc *= 1.5
        return hc

    def _continuation(
        self, c_init, mis, load, tol, p_ref, failed, viscosity, steps=4, deflection=None
    ):
        """Ramp the misalignment in ``steps`` stages from the aligned start."""
        geo = self.geometry
        hc = self.operating.film_thickness if not self.match_load else float(c_init[0])
        if self.match_load and geo.pivot_flexible:
            hc -= self._pivot_start()
        pad_c = np.tile(c_init, (geo.n_pads, 1))
        z_p = None
        records = list(failed.records)
        iterations = failed.newton_iterations
        eq = failed
        for j in range(1, steps + 1):
            m_j = mis * j / steps
            if self.match_load and geo.pad_type == "fixed":
                hc = self._open_collar(hc, m_j)
            eq = collar_equilibrium(
                self.problem,
                geo,
                viscosity,
                hc,
                self._etas_from(pad_c, m_j, z_p),
                misalignment=m_j,
                load=load,
                tolerances=tol,
                reference_pressure=p_ref,
                deflection=deflection,
                pivot=self.model.pivot,
            )
            records += eq.records
            iterations += eq.newton_iterations
            if not eq.converged:
                break
            hc, pad_c = eq.collar_film, eq.c
            if geo.pivot_flexible:
                z_p = eq.eta[:, 0]
        eq.records = records
        eq.newton_iterations = iterations
        return eq


@dataclass
class TurbulenceState:
    """Turbulence state of an operating point.

    Parameters
    ----------
    films : list of TurbulentFilm
        Cross-film factors of the solved pads at the reported equilibrium.
    record : ConvergenceRecord
        Record of the turbulence fixed point (last call).
    columns_converged : bool
        Whether every node column converged.
    column_iterations : int
        Largest column iteration count of the last evaluation.
    """

    films: list
    record: object
    columns_converged: bool = True
    column_iterations: int = 0

    @property
    def turbulent_fraction(self):
        """Largest fraction of turbulent film nodes over the solved pads."""
        return max(f.turbulent_fraction for f in self.films)


@dataclass
class _Equilibrium:
    """Mechanical equilibrium of the solved pads (internal)."""

    pads: np.ndarray
    pad_c: np.ndarray
    pad_forces: np.ndarray
    solutions: list
    perturbations: list
    collar_film: float
    eta: np.ndarray
    converged: bool
    reason: str
    newton_iterations: int
    records: list
    turbulence: object = None
    deflection: object = None
    pivot_deflection: object = None

    def __post_init__(self):
        if self.pivot_deflection is None:
            self.pivot_deflection = np.zeros(len(self.pads))

    def film(self, geometry, k):
        """Nodal film thickness of solved pad ``k`` (profile and deflection included)."""
        d = None if self.deflection is None else self.deflection[k]
        return geometry.film_thickness(self.pad_c[k], d)

    @classmethod
    def from_collar(cls, eq, flexible=False, deflection=None):
        eta = np.asarray(eq.eta, dtype=float)
        return cls(
            pads=np.asarray(eq.pads, dtype=int),
            pad_c=np.asarray(eq.c, dtype=float),
            pad_forces=np.asarray(eq.forces, dtype=float),
            solutions=list(eq.solutions),
            perturbations=list(eq.perturbations),
            collar_film=float(eq.collar_film),
            eta=eta,
            converged=bool(eq.converged),
            reason=eq.reason,
            newton_iterations=eq.newton_iterations,
            records=list(eq.records),
            deflection=deflection,
            pivot_deflection=eta[:, 0].copy() if flexible else np.zeros(len(eq.pads)),
        )


def _n_workers(n_jobs, n_points):
    """Worker processes for ``n_points`` points (``-1``: one per CPU)."""
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)):
        raise TypeError(f"n_jobs must be an integer, got {n_jobs!r}")
    n_jobs = int(n_jobs)
    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    elif n_jobs < 1:
        raise ValueError(f"n_jobs must be a positive integer or -1, got {n_jobs}")
    return max(1, min(n_jobs, int(n_points)))


#: Pivot positions (fractions of the pad arc) that start the pivot
#: continuation of :func:`pivot_continuation`, tried in order.
CONTINUATION_PIVOTS = (0.6, 0.65, 0.7)
#: First and smallest pivot step of the continuation, fractions of the arc.
CONTINUATION_STEP = (0.02, 0.0025)


def _continuable(geometry, model):
    """Whether a failed cold point may be reached by pivot continuation."""
    return geometry.pad_type == "tilting" and (
        model.thermal_type is not None or model.deform_type is not None
    )


def pivot_continuation(geometry, operating, model):
    """Solve a tilting-pad point by continuation in the pivot position.

    The cold start of the thermal and deformation models is an isoviscous,
    rigid pad: a flat pad pivoted at or near the centre of its arc has no such
    equilibrium, although its thermal (and TEHD) equilibrium exists, kept by
    the viscosity falling along the arc and the pad crown. The point is first
    solved with the pivot further downstream (``CONTINUATION_PIVOTS``), then
    the pivot is moved back to its position in steps, each warm-started from
    the last converged solution (step halved on a failure, down to
    ``CONTINUATION_STEP[1]``). The final step is the requested geometry.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        The requested geometry (tilting pads).
    operating : OperatingConditions
        The operating point.
    model : ThrustModel
        Lubricant and model options.

    Returns
    -------
    solution : OperatingPointSolution or None
        The converged solution at the requested geometry, with the record
        appended, or None when the continuation does not reach it.
    record : ConvergenceRecord
        ``"pivot_continuation"``: iterations are the converged pivot steps,
        the history the pivot fractions reached; reason ``"converged"``,
        ``"no_start"`` (no start pivot converged) or ``"lost_equilibrium"``
        (the steps stalled before the requested pivot: most likely the
        solution branch ends there, a fold).
    """
    import time

    t0 = time.perf_counter()
    beta = geometry.pad_arc
    target = geometry.pivot_angle / beta
    previous = None
    for start in CONTINUATION_PIVOTS:
        if start > target + CONTINUATION_STEP[1]:
            sol = ThrustSolver(
                geometry.with_pivot_angle(start * beta), operating, model
            ).solve()
            if sol.converged:
                previous, current = sol, start
                break
    if previous is None:
        return None, ConvergenceRecord("pivot_continuation", 0, [], False, "no_start")
    path = [current]
    step = CONTINUATION_STEP[0]
    while True:
        nxt = max(target, current - step)
        last = nxt - target <= 1e-12
        geo = geometry if last else geometry.with_pivot_angle(nxt * beta)
        sol = ThrustSolver(geo, operating, model).solve(previous=previous)
        if sol.converged:
            path.append(nxt)
            if last:
                record = ConvergenceRecord(
                    "pivot_continuation", len(path) - 1, path, True, "converged"
                )
                sol.records.append(record)
                sol.wall_time = time.perf_counter() - t0
                return sol, record
            previous, current = sol, nxt
            step = min(1.5 * step, 2.0 * CONTINUATION_STEP[0])
        else:
            step *= 0.5
            if step < CONTINUATION_STEP[1]:
                return None, ConvergenceRecord(
                    "pivot_continuation", len(path) - 1, path, False, "lost_equilibrium"
                )


def _solve_chunk(geometry, model, operating_points, previous=None, initial=None):
    """Solve operating points in order, each warm-started from the last converged one.

    A warm-started point that does not converge is solved again from the cold
    initial guess, and the cold solution is kept when it converges. A failed
    point is never the warm start of the next one (TP-6). ``initial`` (an
    explicit ``(c_0, c_x, c_y)``) starts the first point when there is no
    warm start; a point that fails from it is retried from the cold guess.
    A tilting-pad point of the thermal or deformation models that fails cold
    as well is solved by :func:`pivot_continuation` when that converges.
    """
    solutions = []
    with blas_single_thread():
        for op in operating_points:
            solver = ThrustSolver(geometry, op, model)
            start = initial if previous is None else None
            sol = solver.solve(previous=previous, initial=start)
            if not sol.converged and (previous is not None or start is not None):
                cold = solver.solve()
                if cold.converged:
                    sol = cold
            if not sol.converged and _continuable(geometry, model):
                continued, record = pivot_continuation(geometry, op, model)
                if continued is not None:
                    sol = continued
                else:
                    # the loops of the cold failure stay in the records
                    sol.records.append(record)
                    if record.reason == "lost_equilibrium":
                        sol.reason = "lost_equilibrium"
            solutions.append(sol)
            if sol.converged:
                previous = sol
    return solutions


#: Converged later points tried, nearest first, as the warm start of a failed
#: point by :func:`_retry_backward`.
BACKWARD_RETRIES = 2


def _retry_backward(geometry, model, operating_points, solutions):
    """Solve failed points again, warm-started from converged later points.

    The forward sweep warm-starts a point only from an earlier converged one,
    so a failed first point (or a run of failed points) is solved cold only;
    the cold start and the pivot continuation may not reach an equilibrium
    that exists and that a neighbouring converged solution reaches. Each
    failed point, from the last to the first, is solved again warm-started
    from the nearest converged later points (at most ``BACKWARD_RETRIES``),
    and a converged retry replaces it (and can start the point before it). A
    failed point is still never a warm start (TP-6). The record
    ``"backward_retry"`` (history: the indices of the points tried) is
    appended to the point, converged or not.
    """
    with blas_single_thread():
        for i in range(len(solutions) - 2, -1, -1):
            if solutions[i].converged:
                continue
            sources = [
                j for j in range(i + 1, len(solutions)) if solutions[j].converged
            ][:BACKWARD_RETRIES]
            if not sources:
                continue
            solver = ThrustSolver(geometry, operating_points[i], model)
            for j in sources:
                sol = solver.solve(previous=solutions[j])
                if sol.converged:
                    sol.records.append(
                        ConvergenceRecord(
                            "backward_retry", 1, [float(j)], True, "converged"
                        )
                    )
                    solutions[i] = sol
                    break
            else:
                solutions[i].records.append(
                    ConvergenceRecord(
                        "backward_retry",
                        len(sources),
                        [float(j) for j in sources],
                        False,
                        sol.reason,
                    )
                )
    return solutions


#: Relative step of the collar film in the load-film slope of a thermal
#: imposed-position point (:func:`_check_imposed_branches`).
BRANCH_CHECK_STEP = 0.01
#: Collar films (factors of the imposed one, tried in order) that start the
#: film continuation of a thermal imposed-position point on a rising-load
#: branch.
BRANCH_CONTINUATION_FACTORS = (1.05, 0.95, 1.1, 0.9)
#: Largest film step of that continuation, relative to the imposed film.
BRANCH_CONTINUATION_STEP = 0.01


def _load_film_slope(geometry, model, op, sol):
    """Load-film slope of a converged imposed-position point (NaN if the step fails).

    The largest pad slope ``n_pads max_k dW_k/dh_c`` (``dW/dh_c`` for an
    aligned collar): with a misaligned collar a single pad can sit on a
    rising-load branch while the total load still falls with the film.
    """
    dh = BRANCH_CHECK_STEP * abs(float(op.film_thickness))
    shifted = replace(op, film_thickness=float(op.film_thickness) + dh)
    other = ThrustSolver(geometry, shifted, model).solve(previous=sol)
    if not other.converged:
        return float("nan")
    pad = (np.asarray(other.pad_loads) - np.asarray(sol.pad_loads)) / dh
    return float(geometry.n_pads * np.max(pad))


def _branch_continuation(geometry, model, op):
    """The falling-load equilibrium of an imposed film, by continuation in the film.

    Solved cold at ``h_c f`` (``f`` in ``BRANCH_CONTINUATION_FACTORS``, with
    the pivot continuation of :func:`_solve_chunk`); from
    the first such point with a negative load-film slope the film is walked
    to ``h_c`` in steps of at most ``BRANCH_CONTINUATION_STEP h_c``,
    each warm-started from the last. Returns the solution at ``h_c`` with its
    (negative) slope and a ``"branch_continuation"`` record (history: the
    films of the path, m), or None.
    """
    h = float(op.film_thickness)
    for f in BRANCH_CONTINUATION_FACTORS:
        start = replace(op, film_thickness=h * f)
        # cold, with the pivot continuation of a failed cold start
        sol = _solve_chunk(geometry, model, [start])[0]
        if not sol.converged or not _load_film_slope(geometry, model, start, sol) < 0:
            continue
        n = int(np.ceil(abs(f - 1.0) / BRANCH_CONTINUATION_STEP - 1e-9))
        path = [h * f]
        for j in range(n - 1, -1, -1):
            op_j = (
                op if j == 0 else replace(op, film_thickness=h * (1 + (f - 1) * j / n))
            )
            sol = ThrustSolver(geometry, op_j, model).solve(previous=sol)
            path.append(float(op_j.film_thickness))
            if not sol.converged:
                break
        else:
            slope = _load_film_slope(geometry, model, op, sol)
            if slope < 0.0:
                sol.load_film_slope = slope
                sol.records.append(
                    ConvergenceRecord(
                        "branch_continuation", len(path) - 1, path, True, "converged"
                    )
                )
                return sol
    return None


def _check_imposed_branches(geometry, model, operating_points, solutions):
    """Load-film slope ``dW/dh_c`` of the converged thermal imposed-position points.

    A thermal (adiabatic or full) imposed-position problem can have more than
    one converged equilibrium at the same collar film (for example, a 6-pad
    bearing at 5000 rpm, full THD, carries 150 kN on one branch and 56 kN on
    the other at 38.4 um), and the cold start can reach the
    one on which the load rises with the film (``dW/dh_c > 0``): a given
    load cannot hold the collar there (negative quasi-static axial stiffness,
    thermal effects included) and a ``match_load`` solve at the matched load
    does not reach it. Each converged point is solved once more at
    ``h_c (1 + BRANCH_CHECK_STEP)``, warm-started from itself, and the slope
    is stored as ``load_film_slope`` (NaN when that step does not converge).
    A point with a positive slope is replaced by the falling-load
    equilibrium of the same film when :func:`_branch_continuation` reaches
    it (record ``"branch_continuation"``); otherwise it is kept and
    :meth:`ThrustBearingResults.plausibility` flags it. Isoviscous points are
    skipped (one equilibrium per film, the slope is ``-kzz`` of the film).
    """
    if model.thermal_type is None:
        return solutions
    with blas_single_thread():
        for i, (op, sol) in enumerate(zip(operating_points, solutions, strict=True)):
            if op.equilibrium_type != "imposed_position" or not sol.converged:
                continue
            sol.load_film_slope = _load_film_slope(geometry, model, op, sol)
            if sol.load_film_slope > 0.0:
                other = _branch_continuation(geometry, model, op)
                if other is not None:
                    other.wall_time += sol.wall_time
                    solutions[i] = other
    return solutions


def solve_sweep(
    geometry, model, operating_points, previous=None, n_jobs=1, initial=None
):
    """Solve a sweep of operating points (for example speeds, ascending).

    Each point is warm-started from the last converged solution (a point that
    fails is then solved again warm-started from the converged points after
    it, see :func:`_retry_backward`): its film
    coefficients scaled by ``sqrt((mu omega / W) / (mu omega / W)_prev)``
    (:meth:`ThrustSolver.initial_guess`; the thermal models also start from its
    temperature fields, inlet and bath temperatures, the turbulence factors,
    the deflections and the cavitated set), so a sweep costs much less than
    its points solved cold. The mesh, its band pattern and the plate and
    conduction factorisations are built once per geometry and shared by all
    points.

    With ``n_jobs > 1`` the points are split into ``n_jobs`` contiguous chunks
    solved by worker processes (``spawn`` start method, BLAS limited to one
    thread in each worker), warm-started within each chunk; the first point
    of every chunk after the first starts cold, so the results agree with the
    serial sweep to the loop tolerances (not bit for bit). Starting the
    workers costs about the import time of ``ross`` (2 s), so processes pay
    off only for sweeps that take several seconds serially (full THD, TEHD,
    many speeds). A script that uses ``n_jobs > 1`` must guard its entry point
    with ``if __name__ == "__main__":`` (``spawn`` imports the main module in
    every worker). The inputs must be picklable and importable by the workers:
    a film profile or lubricant function given as a lambda, or defined in a
    notebook, is not; the sweep then runs serially with a ``UserWarning``.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry and mesh.
    model : ThrustModel
        Lubricant and model options.
    operating_points : sequence of OperatingConditions
        The points, in sweep order.
    previous : OperatingPointSolution, optional
        Warm start of the first point. Default None (cold).
    n_jobs : int, optional
        Worker processes; ``-1`` uses one per CPU. Default is 1 (serial, no
        process is started).
    initial : array_like, optional
        Explicit initial ``(c_0, c_x, c_y)`` of an aligned pad for the first
        point when ``previous`` is None (see :meth:`ThrustSolver.solve`); a
        point that does not converge from it is solved again from the cold
        guess. Default None.

    Returns
    -------
    list of OperatingPointSolution
        One solution per point, in order.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.film.lubricant import Lubricant
    >>> from ross.bearings.thrust.geometry import ThrustPadGeometry
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=9, n_theta=11)
    >>> model = ThrustModel(Lubricant(0.039, 313.15, 0.0054, 373.15, 855.0))
    >>> ops = [OperatingConditions(w, 52265.0, 333.15) for w in (100.0, 150.0, 200.0)]
    >>> sols = solve_sweep(geo, model, ops)
    >>> [s.converged for s in sols], sols[2].factorizations["reynolds"] < sols[0].factorizations["reynolds"]
    ([True, True, True], True)
    """
    ops = list(operating_points)
    if not ops:
        return []
    workers = _n_workers(n_jobs, len(ops))
    if workers == 1:
        solutions = _solve_chunk(geometry, model, ops, previous, initial)
        return _check_imposed_branches(
            geometry, model, ops, _retry_backward(geometry, model, ops, solutions)
        )
    import multiprocessing
    import pickle
    import warnings
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool

    def serial(why):
        warnings.warn(
            f"n_jobs={n_jobs}: {why}; the sweep runs serially. Worker processes "
            "need picklable, importable inputs: film profiles and lubricant "
            "functions defined at module level, not lambdas or functions "
            "defined in a notebook or in __main__ without an import guard.",
            UserWarning,
            stacklevel=3,
        )
        solutions = _solve_chunk(geometry, model, ops, previous, initial)
        return _check_imposed_branches(
            geometry, model, ops, _retry_backward(geometry, model, ops, solutions)
        )

    try:
        pickle.dumps((geometry, model, ops, previous, initial))
    except (pickle.PicklingError, TypeError, AttributeError) as error:
        return serial(f"the inputs cannot be sent to worker processes ({error})")

    chunks = np.array_split(np.arange(len(ops)), workers)
    context = multiprocessing.get_context("spawn")
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            futures = [
                pool.submit(
                    _solve_chunk,
                    geometry,
                    model,
                    [ops[i] for i in idx],
                    previous if j == 0 else None,
                    initial if j == 0 else None,
                )
                for j, idx in enumerate(chunks)
            ]
            solutions = []
            for future in futures:
                solutions.extend(future.result())
    except (
        BrokenProcessPool,
        AttributeError,
        ImportError,
        pickle.PicklingError,
    ) as error:
        # e.g. a function of a notebook's __main__ the workers cannot import
        # (a genuine solver error is raised again by the serial sweep)
        return serial(f"the worker processes failed ({type(error).__name__}: {error})")
    return _check_imposed_branches(
        geometry, model, ops, _retry_backward(geometry, model, ops, solutions)
    )
