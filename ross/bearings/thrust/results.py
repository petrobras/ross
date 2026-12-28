"""Results of a fluid-film thrust bearing over a speed list.

:class:`ThrustBearingResults` holds, per solved speed, the pad equilibrium
(film coefficients, forces, minimum film, peak pressure), the film matrices
``K3``, ``C3`` per solved pad with the pad inertia ``M_eta`` and the pivot
stiffness ``k_p``, the condensed ``3 x 3`` collar coefficient tables, the
fields on the ``(r, theta)`` film grid and the convergence records of every
loop. Everything is held as arrays built from the ``__init__`` arguments, so
a saved and reloaded result re-condenses the coefficients at any whirl
frequency without a new equilibrium.

Conventions:

- speeds and whirl frequencies in rad/s, lengths in m, pressures in Pa
  (gauge), temperatures in K;
- ``freq_index`` of the plotting methods is the index into :attr:`speed`
  (the keyword of :meth:`BearingResults.plot_results`); ``pad_index`` selects a
  pad (any pad; in symmetric mode every pad is the solved pad 0);
- pad angles ``theta`` are measured from each pad's leading edge, positive in
  the direction of rotation; pad ``k`` starts at the global angle ``psi_k``.
"""

import inspect
import warnings

import numpy as np
import pandas as pd
from plotly import graph_objects as go
from plotly.subplots import make_subplots
from prettytable import PrettyTable

from ross.bearings.bearing_results import BearingResults, polar_to_cartesian
from ross.bearings.film.condense import (
    condense,
    condense_limit,
    frozen,
    frozen_partial,
)
from ross.bearings.film.loops import ConvergenceWarning
from ross.bearings.thrust.geometry import COLLAR_DOFS
from ross.results import Results
from ross.units import Q_, check_units

#: Relative tolerance within which a requested speed is taken as a solved one.
SPEED_RTOL = 1e-6

#: Plausibility bounds of a converged point (see
#: :meth:`ThrustBearingResults.plausibility`): largest film, pad, bath or
#: outlet temperature, K; smallest film, m; largest mean film over the radial
#: pad width (thin-film assumption); largest film pressure, Pa.
PLAUSIBLE_MAX_TEMPERATURE = 500.0
PLAUSIBLE_MIN_FILM = 1e-6
PLAUSIBLE_MAX_FILM_RATIO = 0.05
PLAUSIBLE_MAX_PRESSURE = 50e6


# constructor arguments of the 3.0 ThrustPadResults (see from_legacy_fields)
# that the new constructor does not take
_LEGACY_RESULTS_KEYWORDS = frozenset(
    {
        "pressure_fields",
        "temperature_fields",
        "max_thicknesses",
        "min_thicknesses",
        "pivot_film_thicknesses",
        "equilibrium_position_mode",
        "kzz",
        "czz",
        "d_radius",
        "d_theta",
        "optimization_history",
    }
)


class PlausibilityWarning(UserWarning):
    """A converged thrust-bearing point lies outside the plausible range."""


__all__ = [
    "ThrustBearingResults",
    "COEFFICIENT_NAMES",
    "PlausibilityWarning",
    "coefficient_index",
]

_DOF_INDEX = {"z": 0, "a": 1, "b": 2}

#: Names of the collar coefficients (``a`` = alpha, ``b`` = beta).
COEFFICIENT_NAMES = tuple(
    f"{kind}{i}{j}" for kind in "kc" for i in "zab" for j in "zab"
)

_COEFFICIENT_UNITS = {
    "k": {"zz": "N/m", "za": "N/rad", "zb": "N/rad", "az": "N", "bz": "N"},
    "c": {"zz": "N*s/m", "za": "N*s/rad", "zb": "N*s/rad", "az": "N*s", "bz": "N*s"},
}
_ROTATION_UNITS = {"k": "N*m/rad", "c": "N*m*s/rad"}

# operating-table quantities and their units (used by show_results)
_OPERATING_UNITS = {
    "speed": "rad/s",
    "axial_load": "N",
    "equilibrium_type": "-",
    "collar_film": "m",
    "collar_z": "m",
    "misalignment_alpha": "rad",
    "misalignment_beta": "rad",
    "collar_moment_alpha": "N*m",
    "collar_moment_beta": "N*m",
    "pad_load_min": "N",
    "pad_load_max": "N",
    "symmetric": "-",
    "h_pivot": "m",
    "pivot_deflection": "m",
    "h_min": "m",
    "pitch": "rad",
    "roll": "rad",
    "pitch_max": "rad",
    "roll_max": "rad",
    "p_max": "Pa",
    "T_max_film": "K",
    "T_max_pad": "K",
    "collar_temperature": "K",
    "bath_temperature": "K",
    "inlet_temperature": "K",
    "outlet_temperature": "K",
    "power_loss": "W",
    "supply_flow": "m^3/s",
    "carry_over_flow": "m^3/s",
    "Re_max": "-",
    "Re_mean": "-",
    "cavitated_fraction": "-",
    "load_film_slope": "N/m",
    "converged": "-",
    "reason": "-",
    "iterations": "-",
    "thermal_iterations": "-",
    "final_residual": "-",
    "wall_time": "s",
}

# per-speed quantities every result carries in ``operating`` (raw inputs of
# the operating table); ``T_max_pad`` is NaN unless thermal_type="full"
_OPERATING_KEYS = (
    "equilibrium_type",
    "collar_film",
    "misalignment_alpha",
    "misalignment_beta",
    "viscosity",
    "density",
    "oil_supply_temperature",
    "T_max_film",
    "T_max_pad",
    "collar_temperature",
    "bath_temperature",
    "inlet_temperature",
    "outlet_temperature",
    "power_loss",
    "supply_flow",
    "carry_over_flow",
    "Re_max",
    "Re_mean",
    "cavitated_fraction",
    "load_film_slope",
    "converged",
    "reason",
    "newton_iterations",
    "thermal_iterations",
    "final_residual",
    "wall_time",
)


# per-speed, per-solved-pad thermal and flow quantities (``pad_thermal``)
_PAD_THERMAL_KEYS = (
    "flow_inner",
    "flow_outer",
    "flow_leading",
    "flow_trailing",
    "power",
    "inlet_temperature",
    "outlet_temperature",
    "trailing_temperature",
    "T_max",
    "T_max_pad",
    "heat_to_pad",
    "heat_to_collar",
)

# coordinate axes of ``fields`` and the fields that also run over the pad depth
_FIELD_AXES = ("radius", "theta", "pad_depth")
_DEPTH_FIELDS = ("pad_temperature_depth",)


# collar DOF symbols of the 3 x 3 tables, in the BearingElement names
_COLLAR_SYMBOLS = ("z", "a", "b")
# a tilt term is emitted when it exceeds this fraction of sqrt(|A_ii A_jj|)
TILT_ZERO_TOLERANCE = 1e-12


def collar_coefficient_tables(stiffness_table, damping_table, tilt=True):
    """BearingElement coefficient tables from the 3 x 3 collar tables.

    Entry ``(i, j)`` of the collar matrices on ``(z, alpha, beta)`` becomes
    the coefficient ``k`` (or ``c``) + ``s_i`` + ``s_j`` with ``s = z, a, b``
    (``a`` = alpha, ``b`` = beta), e.g. ``K[0, 1]`` is ``kza`` (force on z
    per collar rotation alpha), the position :class:`~ross.BearingElement`
    puts it in. ``kzz`` and ``czz`` are always returned. With ``tilt`` the
    other eight terms of each matrix are returned unless they are zero to
    ``TILT_ZERO_TOLERANCE`` relative to ``sqrt(|A_ii| |A_jj|)`` (maxima over
    the table), e.g. ``kab`` of point pivots or ``kza`` of an aligned collar.

    Parameters
    ----------
    stiffness_table, damping_table : numpy.ndarray
        Collar tables, shape ``(..., 3, 3)`` (``(n_speed, 3, 3)`` or
        ``(n_speed, n_frequency, 3, 3)``).
    tilt : bool, optional
        Return the tilt terms. Default is True.

    Returns
    -------
    dict
        Coefficient name to table (shape ``(...)``).

    Examples
    --------
    >>> K = np.zeros((1, 3, 3)); K[0] = np.diag([2e9, 5e5, 5e5])
    >>> C = np.zeros((1, 3, 3)); C[0] = np.diag([1e6, 2e2, 2e2])
    >>> sorted(collar_coefficient_tables(K, C))
    ['caa', 'cbb', 'czz', 'kaa', 'kbb', 'kzz']
    >>> sorted(collar_coefficient_tables(K, C, tilt=False))
    ['czz', 'kzz']
    """
    coefficients = {}
    for prefix, table in (("k", stiffness_table), ("c", damping_table)):
        table = np.asarray(table, dtype=float)
        coefficients[f"{prefix}zz"] = table[..., 0, 0]
        if not tilt:
            continue
        diagonal = np.max(
            np.abs(np.diagonal(table, axis1=-2, axis2=-1)).reshape(-1, 3), axis=0
        )
        for i, si in enumerate(_COLLAR_SYMBOLS):
            for j, sj in enumerate(_COLLAR_SYMBOLS):
                if i == j == 0:
                    continue
                values = table[..., i, j]
                scale = np.sqrt(diagonal[i] * diagonal[j])
                if np.max(np.abs(values)) > TILT_ZERO_TOLERANCE * scale:
                    coefficients[f"{prefix}{si}{sj}"] = values
    return coefficients


def coefficient_index(name):
    """Kind and ``(row, column)`` of a collar coefficient name.

    Parameters
    ----------
    name : str
        ``k`` or ``c`` followed by two of ``z``, ``a`` (alpha), ``b`` (beta),
        for example ``"kzz"``, ``"kza"``, ``"cbb"``.

    Returns
    -------
    kind : str
        ``"k"`` or ``"c"``.
    i, j : int
        Indices on the collar coordinates ``(z, alpha, beta)``.

    Examples
    --------
    >>> coefficient_index("kza")
    ('k', 0, 1)
    """
    if (
        not isinstance(name, str)
        or len(name) != 3
        or name[0] not in "kc"
        or name[1] not in _DOF_INDEX
        or name[2] not in _DOF_INDEX
    ):
        raise ValueError(
            f"unknown coefficient {name!r}; use one of {list(COEFFICIENT_NAMES)}"
        )
    return name[0], _DOF_INDEX[name[1]], _DOF_INDEX[name[2]]


def _coefficient_unit(name):
    kind, _, _ = coefficient_index(name)
    return _COEFFICIENT_UNITS[kind].get(name[1:], _ROTATION_UNITS[kind])


def _unwrap(value):
    """Undo the array wrapping of ``Results.load`` (dicts, lists of dicts)."""
    if isinstance(value, np.ndarray) and value.dtype == object:
        if value.ndim == 0:
            return value.item()
        return value.tolist()
    return value


def _plain(value):
    """Python scalars, lists and dicts for TOML/JSON (numpy bools included)."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class ThrustBearingResults(BearingResults, Results):
    """Results of a fluid-film thrust bearing over a speed list.

    Build it with :meth:`from_solutions` (what
    :class:`~ross.bearings.thrust.bearing.FluidFilmThrustBearing` does) or
    reload it with :meth:`load`. The ``__init__`` arguments are the stored
    state; everything else (tables, coefficients at any whirl frequency,
    plots) is derived from them.

    Arrays indexed by ``(speed, solved pad)`` hold the solved pads
    :attr:`pads`: pad 0 alone in symmetric mode (where it stands for every
    pad), every pad otherwise.

    Parameters
    ----------
    speed : array_like
        Solved speeds, rad/s, ascending.
    n_pads : int
        Number of pads.
    pad_angles : array_like
        ``(n_pads,)`` global angles ``psi_k`` of the pad leading edges, rad.
    pad_inner_radius, pad_outer_radius : float
        Pad radii, m.
    pad_arc : float
        Pad angle, rad.
    pivot_radius, pivot_angle : float
        Pivot radius (m) and angle from the leading edge (rad); for fixed pads
        the reference point of the film coefficients and moments.
    operating : dict
        Per-speed quantities, one value per speed for each of
        ``equilibrium_type``, ``collar_film``, ``misalignment_alpha``,
        ``misalignment_beta``, ``viscosity``, ``density``,
        ``oil_supply_temperature``, ``T_max_film``, ``T_max_pad``,
        ``collar_temperature``, ``bath_temperature``, ``inlet_temperature``,
        ``outlet_temperature``, ``power_loss``, ``supply_flow``,
        ``carry_over_flow``, ``Re_max``, ``Re_mean``, ``cavitated_fraction``,
        ``converged``, ``reason``, ``newton_iterations``,
        ``thermal_iterations``, ``final_residual``, ``wall_time``. Missing
        keys are NaN (or the off value).
    pad_c : array_like
        ``(n_speed, n_solved, 3)`` film coefficients ``(c_0, c_x, c_y)``: pivot
        (reference-point) film, pitch and roll slopes.
    pad_forces : array_like
        ``(n_speed, n_solved, 3)`` generalised film forces (load, pitch and
        roll moments about the pivot), N and N*m.
    pad_h_min : array_like
        ``(n_speed, n_solved)`` minimum film, m.
    pad_p_max : array_like
        ``(n_speed, n_solved)`` maximum gauge pressure, Pa.
    pads : array_like, optional
        Indices of the solved pads. Default ``[0]``.
    symmetric : bool, optional
        Whether one pad stands for all. Default is True.
    pad_h_min_location : array_like, optional
        ``(n_speed, n_solved, 2)`` radius (m) and angle from the leading edge
        (rad) of the minimum film. Default NaN.
    K3, C3 : array_like, optional
        ``(n_speed, n_solved, 3, 3)`` film stiffness and damping on the basis
        ``{1, x, y}``. Without them the coefficients cannot be re-condensed
        (legacy results).
    M_eta : array_like, optional
        ``(n_speed, n_solved, n_eta, n_eta)`` pad inertia on the pad
        coordinates. Default zero (no pad mass).
    k_p : array_like, optional
        ``(n_speed, n_solved)`` tangent pivot stiffness, N/m; ``inf`` for a
        rigid pivot. Default ``inf``.
    pivot_deflection : array_like, optional
        ``(n_speed, n_solved)`` compression of the pivot under the pad load,
        m (zero for a rigid pivot). Default zero.
    collar_maps : array_like, optional
        ``(n_pads, 3, 3 + n_eta)`` maps ``G_k`` from ``[z, alpha, beta, eta_k]``
        to the film coefficients of pad ``k``. Required with ``K3``.
    stiffness_table, damping_table : array_like, optional
        Condensed collar coefficients on ``(z, alpha, beta)``:
        ``(n_speed, 3, 3)`` at the synchronous whirl or
        ``(n_speed, n_freq, 3, 3)`` on ``frequency``. Default: condensed from
        ``K3``, ``C3``, ``M_eta``.
    frequency : array_like, optional
        Whirl-frequency axis of the tables, rad/s. None (default) for the
        synchronous table.
    fields : dict, optional
        Film fields on the ``(r, theta)`` grid: ``radius`` ``(n_r,)``,
        ``theta`` ``(n_t,)`` and ``(n_speed, n_solved, n_r, n_t)`` arrays
        ``pressure`` (Pa), ``film_thickness`` (m), ``film_temperature`` (mean
        over the film, K), ``film_temperature_max`` (K) and, when the model
        computes them, ``pad_temperature`` (pad surface, K) and
        ``deformation`` (m). Default None (no plots).
    convergence : list of dict, optional
        One entry per loop record: ``speed_index``, ``name``, ``iterations``,
        ``residual_history``, ``converged``, ``reason``. Default empty.
    pad_thermal : dict, optional
        Per-speed, per-solved-pad ``(n_speed, n_solved)`` arrays:
        ``flow_inner``, ``flow_outer``, ``flow_leading``, ``flow_trailing``
        (net flow through each edge, m^3/s, outflow positive; the corners count
        to the leading and trailing edges), ``power`` (W),
        ``inlet_temperature`` (leading-edge inflow), ``outlet_temperature``
        (bulk of all outflow), ``trailing_temperature`` (bulk trailing-edge
        outflow) and ``T_max`` (K). Missing keys are NaN.
    pad_type : str, optional
        ``"tilting"`` (default) or ``"fixed"``.
    pivot_type : str, optional
        ``"point"`` (default) or ``"line"``.
    load_direction : int, optional
        ``+1`` (default) or ``-1``.
    thermal_type : str, optional
        Thermal model of the solve: None (isoviscous, default),
        ``"adiabatic"``, ``"adiabatic_resolved"`` or ``"full"``.
    initial_time, final_time : float, optional
        Epoch timestamps around the solve.

    Attributes
    ----------
    solutions : list of OperatingPointSolution or None
        The solver objects of a live result (None after :meth:`load`).
    coefficient_dofs : tuple of str
        ``("z", "alpha", "beta")``.

    Examples
    --------
    >>> from ross.bearings.thrust import thrust_bearing_example
    >>> results = thrust_bearing_example().results
    >>> list(results.operating_table.columns[:3])
    ['speed', 'axial_load', 'equilibrium_type']
    >>> K, C = results.coefficients(results.speed[0])
    >>> bool(K[0, 0] == results.stiffness_table[0, 0, 0])
    True
    """

    coefficient_dofs = COLLAR_DOFS
    #: Whether the bearing element emits the tilt coefficients (set by
    #: :class:`~ross.bearings.thrust.bearing.FluidFilmThrustBearing`; a loaded
    #: results object assumes True). Selects the columns of
    #: :meth:`show_coefficients_comparison`.
    tilt_coefficients = True

    def __new__(cls, *args, **kwargs):
        legacy = sorted(_LEGACY_RESULTS_KEYWORDS & set(kwargs))
        if legacy:
            raise TypeError(
                f"{cls.__name__}() got the 3.0 ThrustPadResults argument(s) "
                f"{legacy}; build these results with "
                f"{cls.__name__}.from_legacy_fields(...)"
            )
        return super().__new__(cls)

    def __init__(
        self,
        speed,
        n_pads,
        pad_angles,
        pad_inner_radius,
        pad_outer_radius,
        pad_arc,
        pivot_radius,
        pivot_angle,
        operating,
        pad_c,
        pad_forces,
        pad_h_min,
        pad_p_max,
        pads=None,
        symmetric=True,
        pad_h_min_location=None,
        K3=None,
        C3=None,
        M_eta=None,
        k_p=None,
        pivot_deflection=None,
        collar_maps=None,
        stiffness_table=None,
        damping_table=None,
        frequency=None,
        fields=None,
        convergence=None,
        pad_thermal=None,
        pad_type="tilting",
        pivot_type="point",
        load_direction=1,
        thermal_type=None,
        initial_time=None,
        final_time=None,
    ):
        self.speed = np.atleast_1d(np.asarray(speed, dtype=float))
        n_s = self.speed.size
        self.n_pads = int(n_pads)
        self.pad_angles = np.asarray(pad_angles, dtype=float).reshape(self.n_pads)
        self.pad_inner_radius = float(pad_inner_radius)
        self.pad_outer_radius = float(pad_outer_radius)
        self.pad_arc = float(pad_arc)
        self.pivot_radius = float(pivot_radius)
        self.pivot_angle = float(pivot_angle)
        self.pads = np.array([0] if pads is None else pads, dtype=int).reshape(-1)
        n_p = self.pads.size
        self.symmetric = bool(symmetric)
        if self.symmetric and n_p != 1:
            raise ValueError("symmetric results hold exactly one solved pad")
        self.pad_c = np.asarray(pad_c, dtype=float).reshape(n_s, n_p, 3)
        self.pad_forces = np.asarray(pad_forces, dtype=float).reshape(n_s, n_p, 3)
        self.pad_h_min = np.asarray(pad_h_min, dtype=float).reshape(n_s, n_p)
        self.pad_p_max = np.asarray(pad_p_max, dtype=float).reshape(n_s, n_p)
        self.pad_h_min_location = (
            np.full((n_s, n_p, 2), np.nan)
            if pad_h_min_location is None
            else np.asarray(pad_h_min_location, dtype=float).reshape(n_s, n_p, 2)
        )
        self.collar_maps = (
            None
            if collar_maps is None
            else np.asarray(collar_maps, dtype=float).reshape(self.n_pads, 3, -1)
        )
        if K3 is None:
            self.K3 = self.C3 = None
        else:
            if self.collar_maps is None:
                raise ValueError("K3 and C3 need the collar maps")
            self.K3 = np.asarray(K3, dtype=float).reshape(n_s, n_p, 3, 3)
            self.C3 = np.asarray(C3, dtype=float).reshape(n_s, n_p, 3, 3)
        n_e = None if self.collar_maps is None else self.collar_maps.shape[2] - 3
        if M_eta is None:
            self.M_eta = None if n_e is None else np.zeros((n_s, n_p, n_e, n_e))
        else:
            self.M_eta = np.asarray(M_eta, dtype=float).reshape(n_s, n_p, n_e, n_e)
        self.k_p = (
            np.full((n_s, n_p), np.inf)
            if k_p is None
            else np.asarray(k_p, dtype=float).reshape(n_s, n_p)
        )
        self.pivot_deflection = (
            np.zeros((n_s, n_p))
            if pivot_deflection is None
            else np.asarray(pivot_deflection, dtype=float).reshape(n_s, n_p)
        )
        self.frequency = (
            None
            if frequency is None
            else np.atleast_1d(np.asarray(frequency, dtype=float))
        )
        self.pad_type = str(pad_type)
        self.pivot_type = str(pivot_type)
        self.load_direction = int(load_direction)
        self.thermal_type = None if thermal_type is None else str(thermal_type)
        self.initial_time = initial_time
        self.final_time = final_time

        operating = dict(_unwrap(operating) or {})
        self.operating = {}
        for key in _OPERATING_KEYS:
            if key in operating:
                values = np.asarray(operating[key])
                if values.shape != (n_s,):
                    values = values.reshape(n_s)
            elif key in ("converged",):
                values = np.ones(n_s, dtype=bool)
            elif key in ("equilibrium_type",):
                values = np.array(["match_load"] * n_s)
            elif key in ("reason",):
                values = np.array([""] * n_s)
            elif key in ("newton_iterations", "thermal_iterations"):
                values = np.zeros(n_s, dtype=int)
            else:
                values = np.full(n_s, np.nan)
            self.operating[key] = values
        self.operating["converged"] = self.operating["converged"].astype(bool)
        for key in ("newton_iterations", "thermal_iterations"):
            self.operating[key] = self.operating[key].astype(int)
        for key in ("equilibrium_type", "reason"):
            self.operating[key] = self.operating[key].astype(str)

        pad_thermal = dict(_unwrap(pad_thermal) or {})
        self.pad_thermal = {}
        for key in _PAD_THERMAL_KEYS:
            if key in pad_thermal and pad_thermal[key] is not None:
                values = np.asarray(pad_thermal[key], dtype=float).reshape(n_s, n_p)
            else:
                values = np.full((n_s, n_p), np.nan)
            self.pad_thermal[key] = values

        fields = _unwrap(fields)
        if fields is None:
            self.fields = None
        else:
            self.fields = {}
            for name, value in dict(fields).items():
                arr = np.asarray(value, dtype=float)
                if name not in _FIELD_AXES:
                    n_r = np.size(fields["radius"])
                    n_t = np.size(fields["theta"])
                    if name in _DEPTH_FIELDS:
                        arr = arr.reshape(
                            n_s, n_p, np.size(fields["pad_depth"]), n_r, n_t
                        )
                    else:
                        arr = arr.reshape(n_s, n_p, n_r, n_t)
                self.fields[name] = arr

        self.convergence = []
        for rec in _unwrap(convergence) or []:
            rec = dict(rec)
            self.convergence.append(
                {
                    "speed_index": int(rec.get("speed_index", 0)),
                    "name": str(rec.get("name", "")),
                    "iterations": int(rec.get("iterations", 0)),
                    "residual_history": [
                        float(v)
                        for v in np.asarray(rec.get("residual_history", []), float)
                    ],
                    "converged": bool(rec.get("converged", False)),
                    "reason": str(rec.get("reason", "")),
                }
            )

        if stiffness_table is None or damping_table is None:
            if self.K3 is None:
                raise ValueError("give the coefficient tables or K3 and C3")
            tables = [self._condense(i, self.frequency) for i in range(n_s)]
            self.stiffness_table = np.array([K for K, _ in tables])
            self.damping_table = np.array([C for _, C in tables])
        else:
            shape = (
                (n_s, 3, 3)
                if self.frequency is None
                else (n_s, self.frequency.size, 3, 3)
            )
            self.stiffness_table = np.asarray(stiffness_table, dtype=float).reshape(
                shape
            )
            self.damping_table = np.asarray(damping_table, dtype=float).reshape(shape)

        self.solutions = None

    @classmethod
    def from_solutions(
        cls,
        solutions,
        geometry,
        frequency=None,
        thermal_type=None,
        initial_time=None,
        final_time=None,
    ):
        """Results from the solver objects of a speed sweep.

        Parameters
        ----------
        solutions : list of OperatingPointSolution
            One solution per speed, speeds ascending, all solved in the same
            mode (symmetric or all pads).
        geometry : ThrustPadGeometry
            The geometry the solutions were computed on.
        frequency : array_like, optional
            Whirl-frequency axis of the coefficient tables, rad/s. Default None
            (synchronous).
        thermal_type : str, optional
            Thermal model of the solve. Default None (isoviscous).
        initial_time, final_time : float, optional
            Epoch timestamps around the solve.

        Returns
        -------
        ThrustBearingResults
            With :attr:`solutions` set.
        """
        sols = list(solutions)
        if not sols:
            raise ValueError("no solutions")
        pads = np.asarray(sols[0].pads, dtype=int)
        symmetric = bool(sols[0].symmetric)
        for s in sols[1:]:
            if bool(s.symmetric) != symmetric or not np.array_equal(s.pads, pads):
                raise ValueError("all solutions must be solved in the same mode")
        r_grid = np.asarray(sols[0].radius, dtype=float)

        operating = {key: [] for key in _OPERATING_KEYS}
        pad_thermal = {key: [] for key in _PAD_THERMAL_KEYS}
        r_m = 0.5 * (geometry.inner_radius + geometry.outer_radius)
        for s in sols:
            op = s.operating
            t_supply = float(op.oil_supply_temperature)
            rho = float(getattr(s, "density", np.nan))
            mu = float(s.viscosity)
            h = np.asarray(s.film_thickness, dtype=float)
            mu_field = getattr(s, "viscosity_field", None)
            mu_field = mu if mu_field is None else np.asarray(mu_field, dtype=float)
            re_max = float(np.max(rho * s.speed * r_grid[None, :, None] * h / mu_field))
            mu_inlet = float(getattr(s, "inlet_viscosity", mu))
            if not np.isfinite(mu_inlet):
                mu_inlet = mu
            re_mean = rho * s.speed * r_m * s.h_pivot / mu_inlet
            newton = [rec for rec in s.records if rec.name == "newton"]
            final = newton[-1].final_residual if newton else np.nan
            th = getattr(s, "thermal", None)
            if th is None:
                thermal_values = {
                    "T_max_film": t_supply if thermal_type is None else np.nan,
                    "collar_temperature": t_supply if thermal_type is None else np.nan,
                    "bath_temperature": t_supply if thermal_type is None else np.nan,
                    "inlet_temperature": t_supply if thermal_type is None else np.nan,
                    "outlet_temperature": t_supply if thermal_type is None else np.nan,
                    "power_loss": np.nan,
                    "supply_flow": np.nan,
                    "carry_over_flow": np.nan,
                    "thermal_iterations": 0,
                }
                per_pad = {
                    key: np.full(len(s.pads), np.nan) for key in _PAD_THERMAL_KEYS
                }
            else:
                thermal_values = {
                    "T_max_film": th.T_max,
                    "collar_temperature": th.collar_temperature,
                    "bath_temperature": th.bath_temperature,
                    "inlet_temperature": float(np.mean(th.inlet_temperature)),
                    "outlet_temperature": th.outlet_temperature,
                    "power_loss": th.power_loss,
                    "supply_flow": th.supply_flow,
                    "carry_over_flow": th.carry_over_flow,
                    "thermal_iterations": th.iterations,
                }
                flows = np.array([p.edge_net_flows for p in th.pads])
                per_pad = {
                    "flow_inner": flows[:, 0],
                    "flow_outer": flows[:, 1],
                    "flow_leading": flows[:, 2],
                    "flow_trailing": flows[:, 3],
                    "power": [p.power for p in th.pads],
                    "inlet_temperature": th.inlet_temperature,
                    "outlet_temperature": [p.outlet_temperature for p in th.pads],
                    "trailing_temperature": [p.trailing_temperature for p in th.pads],
                    "T_max": [p.T_max for p in th.pads],
                    "T_max_pad": [p.T_max_pad for p in th.pads],
                    "heat_to_pad": [p.heat_to_pad for p in th.pads],
                    "heat_to_collar": [p.heat_to_collar for p in th.pads],
                }
            values = {
                "equilibrium_type": op.equilibrium_type,
                "collar_film": s.collar_film,
                "misalignment_alpha": op.collar_misalignment_angle[0],
                "misalignment_beta": op.collar_misalignment_angle[1],
                "viscosity": mu,
                "density": rho,
                "oil_supply_temperature": t_supply,
                "T_max_pad": np.nan if th is None else th.T_max_pad,
                "Re_max": re_max,
                "Re_mean": re_mean,
                "cavitated_fraction": s.cavitated_fraction,
                "load_film_slope": float(getattr(s, "load_film_slope", np.nan)),
                "converged": bool(s.converged),
                "reason": s.reason,
                "newton_iterations": int(s.newton_iterations),
                "final_residual": final,
                "wall_time": s.wall_time,
                **thermal_values,
            }
            for key in _OPERATING_KEYS:
                operating[key].append(values[key])
            for key in _PAD_THERMAL_KEYS:
                pad_thermal[key].append(np.asarray(per_pad[key], dtype=float))

        fields = {
            "radius": r_grid,
            "theta": np.asarray(sols[0].theta, dtype=float),
            "pressure": np.array([s.pressure for s in sols]),
            "film_thickness": np.array([s.film_thickness for s in sols]),
        }
        if all(getattr(s, "deflection", None) is not None for s in sols):
            # elastic pad deflection (TEHD), positive away from the collar
            fields["deformation"] = np.array(
                [[geometry.mesh.to_grid(d) for d in s.deflection] for s in sols]
            )
        if all(getattr(s, "thermal", None) is not None for s in sols):
            mesh = geometry.mesh
            t_field = np.array(
                [[mesh.to_grid(p.temperature) for p in s.thermal.pads] for s in sols]
            )
            fields["film_temperature"] = t_field
            if all(p.temperature_max is not None for s in sols for p in s.thermal.pads):
                # marched film: largest temperature across the film
                fields["film_temperature_max"] = np.array(
                    [
                        [mesh.to_grid(p.temperature_max) for p in s.thermal.pads]
                        for s in sols
                    ]
                )
            else:
                # the film-averaged (adiabatic) model has one temperature across the film
                fields["film_temperature_max"] = t_field.copy()
            if all(p.pad_temperature is not None for s in sols for p in s.thermal.pads):
                # full model: pad surface (babbitt) and through-thickness pad
                # temperatures
                fields["pad_temperature"] = np.array(
                    [
                        [mesh.to_grid(p.pad_temperature[0]) for p in s.thermal.pads]
                        for s in sols
                    ]
                )
                fields["pad_temperature_depth"] = np.array(
                    [
                        [
                            [mesh.to_grid(t) for t in p.pad_temperature]
                            for p in s.thermal.pads
                        ]
                        for s in sols
                    ]
                )
                fields["pad_depth"] = np.asarray(
                    sols[0].thermal.pads[0].pad_depth, dtype=float
                )
            fields["viscosity"] = np.array([s.viscosity_field for s in sols])
        elif thermal_type is None:
            t_field = np.array(
                [
                    np.full(
                        np.shape(s.pressure), float(s.operating.oil_supply_temperature)
                    )
                    for s in sols
                ]
            )
            fields["film_temperature"] = t_field
            fields["film_temperature_max"] = t_field.copy()

        convergence = []
        for i, s in enumerate(sols):
            for rec in s.records:
                convergence.append(
                    {
                        "speed_index": i,
                        "name": rec.name,
                        "iterations": int(rec.iterations),
                        "residual_history": [float(v) for v in rec.residual_history],
                        "converged": bool(rec.converged),
                        "reason": rec.reason,
                    }
                )

        obj = cls(
            speed=[s.speed for s in sols],
            n_pads=geometry.n_pads,
            pad_angles=geometry.pad_angles,
            pad_inner_radius=geometry.inner_radius,
            pad_outer_radius=geometry.outer_radius,
            pad_arc=geometry.pad_arc,
            pivot_radius=geometry.pivot_radius,
            pivot_angle=geometry.pivot_angle,
            operating=operating,
            pad_c=np.array([s.pad_c for s in sols]),
            pad_forces=np.array([s.pad_forces for s in sols]),
            pad_h_min=np.array([s.pad_h_min for s in sols]),
            pad_p_max=np.array([s.pad_p_max for s in sols]),
            pads=pads,
            symmetric=symmetric,
            pad_h_min_location=np.array([s.pad_h_min_location for s in sols]),
            K3=np.array([s.pad_K3 for s in sols]),
            C3=np.array([s.pad_C3 for s in sols]),
            M_eta=np.array([s.M_eta for s in sols]),
            k_p=np.array([np.asarray(s.k_p, dtype=float) for s in sols]),
            pivot_deflection=np.array(
                [np.asarray(s.pivot_deflection, dtype=float) for s in sols]
            ),
            collar_maps=np.array(geometry.collar_maps()),
            frequency=frequency,
            fields=fields,
            convergence=convergence,
            pad_thermal={key: np.array(v) for key, v in pad_thermal.items()},
            pad_type=geometry.pad_type,
            pivot_type=geometry.pivot_type,
            load_direction=geometry.load_direction,
            thermal_type=thermal_type,
            initial_time=initial_time,
            final_time=final_time,
        )
        obj.solutions = sols
        return obj

    @classmethod
    def from_legacy_fields(
        cls,
        frequency,
        pressure_fields,
        temperature_fields,
        max_thicknesses,
        min_thicknesses,
        pivot_film_thicknesses,
        equilibrium_position_mode,
        axial_load,
        kzz,
        czz,
        n_radial,
        n_theta,
        pad_outer_radius,
        pad_inner_radius,
        d_radius,
        d_theta,
        pad_arc,
        optimization_history,
        initial_time=None,
        final_time=None,
        n_pads=1,
    ):
        """Results from the constructor arguments of the legacy ``ThrustPadResults``.

        The legacy fields are finite-volume cell values with one ghost row and
        column on each side, the radial index running from the outer to the
        inner radius, temperatures in degC. They are placed on the node grid
        ``r = (r_i, cell centres, r_o)`` (ascending) and ``theta = (0, cell
        centres, pad_arc)`` from the leading edge, with temperatures in K.
        Pitch, roll and the film matrices are not part of the legacy data
        (NaN; :meth:`coefficients` is unavailable); the tables hold ``kzz``,
        ``czz`` and NaN elsewhere.

        Parameters
        ----------
        frequency : array_like
            Solved speeds, rad/s (the legacy name).
        pressure_fields : list of numpy.ndarray
            ``(n_radial + 2, n_theta + 2)`` pressures, Pa, one per speed.
        temperature_fields : list of numpy.ndarray
            ``(n_radial + 2, n_theta + 2)`` film temperatures, degC, one per speed.
        max_thicknesses : list of float
            Maximum film per speed, m (not stored).
        min_thicknesses : list of float
            Minimum film per speed, m.
        pivot_film_thicknesses : list of float
            Pivot film per speed, m.
        equilibrium_position_mode : str
            ``"calculate"`` (load matched) or ``"imposed"``.
        axial_load : float or array_like
            Axial load, N (an array is summed: the legacy imposed mode stored
            per-strip loads).
        kzz, czz : array_like
            Axial stiffness (N/m) and damping (N*s/m) per speed.
        n_radial, n_theta : int
            Legacy cell counts.
        pad_outer_radius, pad_inner_radius : float
            Pad radii, m.
        d_radius, d_theta : float
            Legacy dimensionless cell sizes (not used: the cell centres follow
            from the radii, the arc and the cell counts).
        pad_arc : float
            Pad angle, rad.
        optimization_history : dict
            Legacy optimiser history (not stored).
        initial_time, final_time : float, optional
            Epoch timestamps.
        n_pads : int, optional
            Number of pads. Default is 1.

        Returns
        -------
        ThrustBearingResults

        Examples
        --------
        >>> import numpy as np
        >>> p = np.ones((5, 7))
        >>> res = ThrustBearingResults.from_legacy_fields(
        ...     [10.0], [p], [p], [1e-3], [5e-5], [8e-5], "calculate", 1e6,
        ...     [1e11], [1e9], 3, 5, 1.725, 1.15, 0.2, 0.2, 0.45, {})
        >>> res.pressure_fields[0].shape
        (1, 5, 7)
        """
        speed = np.atleast_1d(np.asarray(frequency, dtype=float))
        n_s = speed.size
        ri, ro, beta = float(pad_inner_radius), float(pad_outer_radius), float(pad_arc)
        n_r, n_t = int(n_radial), int(n_theta)
        dr = (ro - ri) / n_r
        radius = np.concatenate([[ri], ri + (np.arange(n_r) + 0.5) * dr, [ro]])
        dt = beta / n_t
        theta = np.concatenate([[0.0], (np.arange(n_t) + 0.5) * dt, [beta]])
        pressure = np.array([np.asarray(p, float)[::-1][None] for p in pressure_fields])
        temperature = np.array(
            [np.asarray(t, float)[::-1][None] + 273.15 for t in temperature_fields]
        )
        load = float(np.sum(axial_load))
        n_p = int(n_pads)
        pad_c = np.full((n_s, 1, 3), np.nan)
        pad_c[:, 0, 0] = np.asarray(pivot_film_thicknesses, dtype=float)
        pad_forces = np.full((n_s, 1, 3), np.nan)
        pad_forces[:, 0, 0] = load / n_p
        K = np.full((n_s, 3, 3), np.nan)
        C = np.full((n_s, 3, 3), np.nan)
        K[:, 0, 0] = np.atleast_1d(np.asarray(kzz, dtype=float))
        C[:, 0, 0] = np.atleast_1d(np.asarray(czz, dtype=float))
        mode = {"calculate": "match_load", "imposed": "imposed_position"}.get(
            equilibrium_position_mode, str(equilibrium_position_mode)
        )
        operating = {
            "equilibrium_type": [mode] * n_s,
            "collar_film": pad_c[:, 0, 0],
            "T_max_film": temperature.reshape(n_s, -1).max(axis=1),
            "converged": [True] * n_s,
            "reason": ["legacy"] * n_s,
        }
        return cls(
            speed=speed,
            n_pads=n_p,
            pad_angles=2.0 * np.pi * np.arange(n_p) / n_p,
            pad_inner_radius=ri,
            pad_outer_radius=ro,
            pad_arc=beta,
            pivot_radius=0.5 * (ri + ro),
            pivot_angle=0.5 * beta,
            operating=operating,
            pad_c=pad_c,
            pad_forces=pad_forces,
            pad_h_min=np.asarray(min_thicknesses, dtype=float),
            pad_p_max=pressure.reshape(n_s, -1).max(axis=1),
            stiffness_table=K,
            damping_table=C,
            fields={
                "radius": radius,
                "theta": theta,
                "pressure": pressure,
                "film_temperature": temperature,
                "film_temperature_max": temperature.copy(),
            },
            thermal_type="adiabatic",
            initial_time=initial_time,
            final_time=final_time,
        )

    def save(self, file, fields=False):
        """Save the results to a ``.toml`` or ``.json`` file.

        The ``__init__`` arguments are written (``Results`` pattern), so
        :meth:`load` restores the tables, the film matrices and the
        convergence records, and the coefficients can be re-condensed.

        Parameters
        ----------
        file : str or pathlib.Path
            File to write; the format follows the extension. An existing file
            is updated.
        fields : bool, optional
            Also write the film fields (needed by the field plots after a
            load). Default is False.
        """
        from ross.utils import dump_data_numpy, load_data

        names = list(inspect.signature(self.__init__).parameters)
        args = {name: getattr(self, name) for name in names}
        if not fields:
            args["fields"] = None
        try:
            data = load_data(file)
        except FileNotFoundError:
            data = {}
        data[type(self).__name__] = _plain(args)
        dump_data_numpy(data, file)

    def __len__(self):
        return self.speed.size

    def _slot(self, k):
        if self.symmetric:
            return 0
        idx = np.flatnonzero(self.pads == int(k))
        if idx.size == 0:
            raise IndexError(f"pad {k} was not solved")
        return int(idx[0])

    def _check_pad(self, pad_index):
        if not 0 <= int(pad_index) < self.n_pads:
            raise IndexError(
                f"pad_index must be in [0, {self.n_pads}), got {pad_index}"
            )
        return int(pad_index)

    @property
    def h_pivot(self):
        """Mean pivot film coefficient ``c_0`` over the pads per speed, m.

        ``c_0`` is the film of the plane part ``c_0 + c_x x + c_y y`` at the
        pivot (reference point): the machined profile (taper, step, crown)
        and the pad deflection are not included, so for a profiled pad it is
        the land film, not the film at the reference point (that is in the
        film field).
        """
        return self.pad_c[:, :, 0].mean(axis=1)

    @property
    def pitch(self):
        """Pitch slope ``c_x`` of pad 0 per speed (negative: converging film)."""
        return self.pad_c[:, self._slot(0), 1].copy()

    @property
    def roll(self):
        """Roll slope ``c_y`` of pad 0 per speed."""
        return self.pad_c[:, self._slot(0), 2].copy()

    @property
    def h_min(self):
        """Minimum film over the pads per speed, m."""
        return self.pad_h_min.min(axis=1)

    @property
    def p_max(self):
        """Maximum pressure over the pads per speed, Pa."""
        return self.pad_p_max.max(axis=1)

    @property
    def converged(self):
        """Convergence flag per speed."""
        return self.operating["converged"].copy()

    @property
    def iterations(self):
        """Newton iterations per speed."""
        return self.operating["newton_iterations"].copy()

    @property
    def pad_loads(self):
        """Axial load of every pad per speed, ``(n_speed, n_pads)``, N."""
        slots = [self._slot(k) for k in range(self.n_pads)]
        return self.pad_forces[:, slots, 0]

    @property
    def collar_forces(self):
        """Film forces on the collar ``sum_k G_k^T Q_k`` per speed, ``(n_speed, 3)``.

        ``(-s_f W, M_alpha, M_beta)``; NaN without the collar maps.
        """
        n_s = self.speed.size
        if self.collar_maps is None:
            F = np.full((n_s, 3), np.nan)
            F[:, 0] = -self.load_direction * self.pad_loads.sum(axis=1)
            return F
        F = np.zeros((n_s, self.collar_maps.shape[2]))
        for k in range(self.n_pads):
            F += np.einsum(
                "ji,sj->si", self.collar_maps[k], self.pad_forces[:, self._slot(k)]
            )
        return F[:, :3]

    @property
    def pressure_fields(self):
        """Pressure per speed, ``(n_solved, n_r, n_t)`` arrays, Pa (None without fields)."""
        return None if self.fields is None else list(self.fields["pressure"])

    @property
    def temperature_fields(self):
        """Mean film temperature per speed, ``(n_solved, n_r, n_t)`` arrays, K."""
        if self.fields is None or "film_temperature" not in self.fields:
            return None
        return list(self.fields["film_temperature"])

    @property
    def operating_table(self):
        """One row per speed: load, collar, film, slopes, pressure, temperatures, convergence.

        ``h_pivot`` is the mean pivot film coefficient ``c_0`` over the pads
        (for fixed pads at the reference point), the film of the plane part
        of the film without the machined profile (taper, step, crown) and the
        pad deflection: for a profiled pad it is the land film, not the film
        at the reference point. ``pivot_deflection`` is the mean pivot
        compression over the pads (zero for rigid pivots); with a flexible
        pivot the pad film is the collar film plus that compression (see
        ``collar_film``). ``pitch`` and ``roll`` are those of pad 0,
        ``pitch_max`` and ``roll_max`` the largest in magnitude over the pads
        (signed). ``collar_film`` ``h_c`` is the collar position measured
        from the undeformed pivots: the pivot film of an aligned collar with
        rigid pivots, the pivot film less the pivot compression with flexible
        ones (it can be negative when the compression exceeds the film).
        ``collar_z`` is the collar coordinate with ``z = 0`` at zero
        ``collar_film`` (``z = -s_f h_c``). The temperatures of the isoviscous model
        are the supply temperature. ``power_loss`` is the collar shear power of
        all pads, ``supply_flow`` the fresh oil entering the films (the
        leading-edge inflow not covered by the hot-oil carry-over plus the
        inflow through the other edges), ``carry_over_flow`` the hot oil
        carried from pad to pad; ``inlet_temperature`` is the mean pad inlet
        (leading-edge) temperature and ``outlet_temperature`` the bulk
        temperature of all outflow. ``T_max_pad`` (largest pad surface, babbitt,
        temperature) is NaN unless ``thermal_type="full"``, where
        ``T_max_film`` is the largest temperature across the film and
        ``collar_temperature`` the moving-wall temperature. ``Re_max`` is the largest ``rho omega r h / mu``
        over the film nodes (local viscosity); ``Re_mean`` is
        ``rho omega r_m h_pivot / mu`` at the inlet viscosity.
        ``load_film_slope`` is ``dW/dh_c`` (N/m) of a converged thermal
        imposed-position point, from one more solve at a 1 % thicker collar
        film (NaN otherwise): a thermal imposed-position problem can have
        several equilibria at the same film, and a positive slope marks a
        branch that a load cannot hold (see :meth:`plausibility`).

        Returns
        -------
        pandas.DataFrame
        """
        op = self.operating
        loads = self.pad_loads
        forces = self.collar_forces

        def signed_max(col):
            vals = self.pad_c[:, :, col]
            idx = np.nanargmax(np.abs(np.nan_to_num(vals, nan=0.0)), axis=1)
            return vals[np.arange(vals.shape[0]), idx]

        return pd.DataFrame(
            {
                "speed": self.speed,
                "axial_load": loads.sum(axis=1),
                "equilibrium_type": op["equilibrium_type"],
                "collar_film": op["collar_film"],
                "collar_z": -self.load_direction * op["collar_film"],
                "misalignment_alpha": op["misalignment_alpha"],
                "misalignment_beta": op["misalignment_beta"],
                "collar_moment_alpha": forces[:, 1],
                "collar_moment_beta": forces[:, 2],
                "pad_load_min": loads.min(axis=1),
                "pad_load_max": loads.max(axis=1),
                "symmetric": np.full(self.speed.size, self.symmetric),
                "h_pivot": self.h_pivot,
                "pivot_deflection": self.pivot_deflection.mean(axis=1),
                "h_min": self.h_min,
                "pitch": self.pitch,
                "roll": self.roll,
                "pitch_max": signed_max(1),
                "roll_max": signed_max(2),
                "p_max": self.p_max,
                "T_max_film": op["T_max_film"],
                "T_max_pad": op["T_max_pad"],
                "collar_temperature": op["collar_temperature"],
                "bath_temperature": op["bath_temperature"],
                "inlet_temperature": op["inlet_temperature"],
                "outlet_temperature": op["outlet_temperature"],
                "power_loss": op["power_loss"],
                "supply_flow": op["supply_flow"],
                "carry_over_flow": op["carry_over_flow"],
                "Re_max": op["Re_max"],
                "Re_mean": op["Re_mean"],
                "cavitated_fraction": op["cavitated_fraction"],
                "load_film_slope": op["load_film_slope"],
                "converged": op["converged"],
                "reason": op["reason"],
                "iterations": op["newton_iterations"],
                "thermal_iterations": op["thermal_iterations"],
                "final_residual": op["final_residual"],
                "wall_time": op["wall_time"],
            }
        )

    @property
    def pad_table(self):
        """One row per speed and pad.

        Columns: ``speed``, ``pad``, ``solved`` (False for the copies of pad 0
        in symmetric mode), ``load``, ``load_share`` (load over the mean pad
        load), ``h_pivot``, ``pivot_deflection`` (compression of the pivot,
        m, zero for a rigid pivot), ``pivot_stiffness`` (tangent pivot
        stiffness ``k_p``, N/m, ``inf`` for a rigid pivot), ``pitch``,
        ``roll``, ``h_min``, ``h_min_radius``,
        ``h_min_angle`` (from the leading edge), ``p_max``, ``T_max``,
        ``inlet_temperature``, ``outlet_temperature``, ``flow_inner``,
        ``flow_outer``, ``flow_leading``, ``flow_trailing`` (net flow through
        each edge, m^3/s, outflow positive; the corner nodes count to the
        leading and trailing edges), ``power`` (collar shear power, W),
        ``T_max_pad`` (largest pad surface temperature), ``heat_to_pad`` and
        ``heat_to_collar`` (heat conducted from the film into the pad and the
        collar, W); the last three come from the full thermal model (NaN, or
        0 for the heats, otherwise). The temperatures of the isoviscous model
        are the supply temperature.

        Returns
        -------
        pandas.DataFrame
        """
        rows = []
        loads = self.pad_loads
        for i, w in enumerate(self.speed):
            mean_load = loads[i].mean()
            for k in range(self.n_pads):
                j = self._slot(k)
                c = self.pad_c[i, j]
                rows.append(
                    {
                        "speed": w,
                        "pad": k,
                        "solved": bool(self.pads[j] == k),
                        "load": loads[i, k],
                        "load_share": loads[i, k] / mean_load if mean_load else np.nan,
                        "h_pivot": c[0],
                        "pivot_deflection": self.pivot_deflection[i, j],
                        "pivot_stiffness": self.k_p[i, j],
                        "pitch": c[1],
                        "roll": c[2],
                        "h_min": self.pad_h_min[i, j],
                        "h_min_radius": self.pad_h_min_location[i, j, 0],
                        "h_min_angle": self.pad_h_min_location[i, j, 1],
                        "p_max": self.pad_p_max[i, j],
                        "T_max": self._pad_value("T_max", "T_max_film", i, j),
                        "T_max_pad": self.pad_thermal["T_max_pad"][i, j],
                        "inlet_temperature": self._pad_value(
                            "inlet_temperature", "inlet_temperature", i, j
                        ),
                        "outlet_temperature": self._pad_value(
                            "outlet_temperature", "outlet_temperature", i, j
                        ),
                        "flow_inner": self.pad_thermal["flow_inner"][i, j],
                        "flow_outer": self.pad_thermal["flow_outer"][i, j],
                        "flow_leading": self.pad_thermal["flow_leading"][i, j],
                        "flow_trailing": self.pad_thermal["flow_trailing"][i, j],
                        "power": self.pad_thermal["power"][i, j],
                        "heat_to_pad": self.pad_thermal["heat_to_pad"][i, j],
                        "heat_to_collar": self.pad_thermal["heat_to_collar"][i, j],
                    }
                )
        return pd.DataFrame(rows)

    def _pad_value(self, pad_key, operating_key, i, j):
        value = self.pad_thermal[pad_key][i, j]
        return self.operating[operating_key][i] if np.isnan(value) else value

    def records(self, freq_index=None):
        """Convergence records, optionally of one speed.

        Parameters
        ----------
        freq_index : int, optional
            Speed index. Default None returns every record.

        Returns
        -------
        list of dict
        """
        if freq_index is None:
            return list(self.convergence)
        return [r for r in self.convergence if r["speed_index"] == int(freq_index)]

    def solution(self, speed):
        """The solver object at a solved speed (live results only).

        Parameters
        ----------
        speed : float
            Rotor speed, rad/s; one of the solved speeds.

        Returns
        -------
        OperatingPointSolution
        """
        if self.solutions is None:
            raise ValueError("the solver objects are not kept after a load")
        return self.solutions[self._speed_index(speed)]

    def _speed_index(self, speed):
        idx = np.flatnonzero(np.isclose(self.speed, float(speed), rtol=1e-12, atol=0.0))
        if idx.size == 0:
            raise ValueError(
                f"speed {speed} rad/s was not solved (solved: {self.speed.tolist()})"
            )
        return int(idx[0])

    def plausibility(self):
        """Quantities of each speed outside the plausible range.

        A converged point solves its equations, but far outside the design
        range (a load many times the design load, a near-zero oil flow) the
        answer can be physically meaningless. Checked against the module
        bounds: a temperature (film, pad, bath, outlet) above
        ``PLAUSIBLE_MAX_TEMPERATURE`` (500 K), a minimum film below
        ``PLAUSIBLE_MIN_FILM`` (1 um), a mean pivot film above
        ``PLAUSIBLE_MAX_FILM_RATIO`` (0.05) of the radial pad width (the
        thin-film assumption), a pressure above ``PLAUSIBLE_MAX_PRESSURE``
        (50 MPa), a total axial load or an axial stiffness ``kzz`` that
        is not positive (an unloaded, cavitated film is not a lubricated
        operating point), and an imposed-position thermal equilibrium whose
        load rises with the collar film (``load_film_slope > 0``: another
        equilibrium may carry a different load at the same film, e.g. the
        one a ``match_load`` solve reaches).

        Returns
        -------
        list of list of str
            One list per speed with a message per quantity out of range
            (empty when the point is plausible).
        """
        op = self.operating
        width = self.pad_outer_radius - self.pad_inner_radius
        loads = np.asarray(self.pad_loads, dtype=float).sum(axis=1)
        out = []
        for i in range(self.speed.size):
            msgs = []
            temps = {
                name: float(op[name][i])
                for name in (
                    "T_max_film",
                    "T_max_pad",
                    "bath_temperature",
                    "outlet_temperature",
                )
                if name in op
            }
            hot = {k: v for k, v in temps.items() if v > PLAUSIBLE_MAX_TEMPERATURE}
            if hot:
                name, value = max(hot.items(), key=lambda kv: kv[1])
                msgs.append(
                    f"{name} = {value:.6g} K above {PLAUSIBLE_MAX_TEMPERATURE:g} K"
                )
            h_min = float(self.h_min[i])
            if h_min < PLAUSIBLE_MIN_FILM:
                msgs.append(f"h_min = {h_min:.3g} m below {PLAUSIBLE_MIN_FILM:g} m")
            ratio = float(self.h_pivot[i]) / width
            if ratio > PLAUSIBLE_MAX_FILM_RATIO:
                msgs.append(
                    f"pivot film / pad width = {ratio:.3g} above "
                    f"{PLAUSIBLE_MAX_FILM_RATIO:g} (thin-film assumption)"
                )
            p_max = float(self.p_max[i])
            if p_max > PLAUSIBLE_MAX_PRESSURE:
                msgs.append(
                    f"p_max = {p_max:.3g} Pa above {PLAUSIBLE_MAX_PRESSURE:g} Pa"
                )
            load = float(loads[i])
            if not load > 0.0 and np.isfinite(load):
                msgs.append(f"axial_load = {load:.3g} N is not positive")
            slope = float(op["load_film_slope"][i])
            if slope > 0.0:
                msgs.append(
                    f"load_film_slope = {slope:.3g} N/m is positive: the load "
                    "rises with the imposed collar film (a thermal equilibrium "
                    "that a load cannot hold; another equilibrium, e.g. the one "
                    "of match_load, may carry a different load at this film)"
                )
            if self.stiffness_table is not None:
                kzz = np.asarray(self.stiffness_table[i], dtype=float)[..., 0, 0]
                finite = kzz[np.isfinite(kzz)]
                if finite.size and np.any(finite <= 0.0):
                    msgs.append(
                        f"kzz = {float(np.min(finite)):.3g} N/m is not positive"
                    )
            out.append(msgs)
        return out

    def warn_failures(self, stacklevel=3):
        """Warn about failed and implausible speeds.

        Emits one :class:`ConvergenceWarning` per speed that did not converge
        and one :class:`PlausibilityWarning` per converged speed with a
        quantity out of the plausible range (see :meth:`plausibility`; the
        ``converged`` flag is not changed).

        Parameters
        ----------
        stacklevel : int, optional
            Passed to ``warnings.warn``. Default is 3.
        """
        checks = self.plausibility()
        for i, w in enumerate(self.speed):
            if self.operating["converged"][i]:
                if checks[i]:
                    warnings.warn(
                        f"thrust equilibrium at {w:.6g} rad/s converged outside "
                        "the plausible range: " + "; ".join(checks[i]),
                        PlausibilityWarning,
                        stacklevel=stacklevel,
                    )
                continue
            reason = self.operating["reason"][i]
            hint = ""
            if reason == "no_bracket":
                hint = (
                    "; the pitch moment has no sign change: for a flat pad the pivot "
                    "may be too far upstream to support an equilibrium"
                )
            sols = self.solutions or []
            continuation = [
                r
                for r in (sols[i].records if i < len(sols) else [])
                if getattr(r, "name", "") == "pivot_continuation"
            ]
            records = sols[i].records if i < len(sols) else []
            retried = [r for r in records if getattr(r, "name", "") == "backward_retry"]
            if continuation and continuation[-1].reason == "lost_equilibrium":
                path = continuation[-1].residual_history
                hint += (
                    f"; a continuation in the pivot position from {path[0]:.3g} of the "
                    f"arc reached {path[-1]:.3g} and stalled: the equilibrium was not "
                    "reached from the cold start"
                )
                if retried:
                    hint += (
                        " nor by a warm start from the converged speeds above it "
                        f"({retried[-1].reason}); the equilibrium may be lost "
                        "between there and the requested pivot"
                    )
                else:
                    hint += (
                        " (no converged speed above it to start from; solve a sweep "
                        "that reaches it from a converged speed)"
                    )
            elif continuation and continuation[-1].reason == "no_start":
                hint += "; the pivot continuation found no converged start"
            elif retried:
                hint += (
                    "; a warm start from the converged speeds above it failed too "
                    f"({retried[-1].reason})"
                )
            warnings.warn(
                f"thrust equilibrium at {w:.6g} rad/s did not converge "
                f"(reason: {reason}, {self.operating['newton_iterations'][i]} Newton "
                f"iterations){hint}",
                ConvergenceWarning,
                stacklevel=stacklevel,
            )

    def _require_matrices(self):
        if self.K3 is None:
            raise ValueError(
                "these results hold no film matrices (legacy results); the "
                "coefficients cannot be re-condensed"
            )

    def _pad_matrices(self, K3, C3, M_eta, k_p=None):
        """``K5``, ``C5``, ``M5`` of every pad from per-solved-pad matrices.

        A finite tangent pivot stiffness ``k_p`` (flexible pivot) is added on
        the pivot coordinate, the first pad coordinate.
        """
        K5, C5, M5 = [], [], []
        for k in range(self.n_pads):
            G = self.collar_maps[k]
            j = self._slot(k)
            n = G.shape[1]
            M = np.zeros((n, n))
            M[3:, 3:] = M_eta[j]
            K = G.T @ K3[j] @ G
            if k_p is not None and np.isfinite(k_p[j]):
                K[3, 3] += k_p[j]
            K5.append(K)
            C5.append(G.T @ C3[j] @ G)
            M5.append(M)
        return K5, C5, M5

    def _condense(self, i, frequency, frozen_tilt=False):
        return self._condense_matrices(
            self.K3[i],
            self.C3[i],
            self.M_eta[i],
            self.speed[i],
            frequency,
            frozen_tilt,
            self.k_p[i],
        )

    def _condense_matrices(
        self, K3, C3, M_eta, speed, frequency, frozen_tilt, k_p=None
    ):
        K5, C5, M5 = self._pad_matrices(K3, C3, M_eta, k_p)
        w = speed if frequency is None else frequency
        if frozen_tilt:
            flexible = k_p is not None and np.any(np.isfinite(k_p))
            if not flexible:
                Kf, Cf = frozen(K5, C5, 3)
                if np.ndim(w) == 0:
                    return Kf, Cf
                n = np.size(w)
                return np.repeat(Kf[None], n, axis=0), np.repeat(Cf[None], n, axis=0)
            # a flexible pivot is a spring in series with the film; freezing
            # the tilts keeps the pivot compression (the first pad coordinate)
            # condensed, so the support
            # is not dropped (the values depend on the frequency through it)
            keep = [
                4 if np.isfinite(k_p[self._slot(k)]) else 3 for k in range(self.n_pads)
            ]
        else:
            keep = None
        try:
            if keep is not None:
                return frozen_partial(K5, C5, M5, 3, keep, w)
            return condense(K5, C5, M5, 3, w)
        except np.linalg.LinAlgError:
            # a pad with a singular tilt block (a lifted pad of a failed
            # equilibrium has zero film matrices): the condensed coefficients
            # do not exist; flag them as NaN instead of raising
            warnings.warn(
                f"the pad tilts cannot be condensed at {float(speed):.6g} rad/s "
                "(singular pad tilt block, for example a lifted pad); the "
                "coefficients are NaN",
                ConvergenceWarning,
                stacklevel=3,
            )
            shape = (3, 3) if np.ndim(w) == 0 else (np.size(w), 3, 3)
            return np.full(shape, np.nan), np.full(shape, np.nan)

    def _interpolated(self, speed):
        """Film matrices at ``speed`` and the interpolation info.

        The interpolation nodes are the converged speeds only (as for the
        element tables): a failed speed is not a coefficient. A speed at or
        between failed ones is interpolated between the converged neighbours
        (``info["failed_speed"]`` names a failed speed that was asked for).
        When no speed converged, the last iterates are the only data and are
        used as the nodes, flagged ``info["converged"] = False``.
        """
        s = float(speed)
        ok = np.asarray(self.operating["converged"], dtype=bool)
        all_failed = not ok.any()
        if all_failed:
            ok = np.ones_like(ok)
        nodes = np.flatnonzero(ok)
        speeds = self.speed[nodes]
        # a speed within SPEED_RTOL of a solved one is that speed (rounded
        # rad/s values from rpm conversions or user input; the BearingElement
        # tables interpolate with the same tolerance)
        dist_all = np.abs(self.speed - s)
        near_all = np.flatnonzero(dist_all <= SPEED_RTOL * np.abs(self.speed))
        failed_speed = None
        if near_all.size:
            i_all = int(near_all[np.argmin(dist_all[near_all])])
            if not ok[i_all]:
                failed_speed = float(self.speed[i_all])
        if all_failed or failed_speed is not None:
            what = (
                "no speed converged; the coefficients are last iterates"
                if all_failed
                else (
                    f"{failed_speed:.6g} rad/s did not converge; the coefficients "
                    "there are interpolated between the converged speeds (the "
                    "last iterate stays in stiffness_table, damping_table)"
                )
            )
            warnings.warn(
                f"thrust bearing coefficients: {what}",
                ConvergenceWarning,
                stacklevel=4,
            )
        base = {"converged": not all_failed, "failed_speed": failed_speed}
        dist = np.abs(speeds - s)
        idx = np.flatnonzero(dist <= SPEED_RTOL * np.abs(speeds))
        if idx.size:
            i = int(nodes[idx[np.argmin(dist[idx])]])
            info = {
                "interpolated": False,
                "speeds": (float(self.speed[i]),),
                "weight": 0.0,
                **base,
            }
            return self.K3[i], self.C3[i], self.M_eta[i], self.k_p[i], info
        if not (speeds.size > 1 and speeds[0] < s < speeds[-1]):
            span = f"[{speeds[0]}, {speeds[-1]}]" if speeds.size else "[]"
            failed = (
                f" ({failed_speed:.6g} rad/s was solved but did not converge)"
                if failed_speed is not None
                else ""
            )
            raise ValueError(
                f"speed {s} rad/s was not solved and is outside the solved range "
                f"{span} (converged speeds){failed}; no extrapolation"
            )
        jj = int(np.searchsorted(speeds, s)) - 1
        j, j1 = int(nodes[jj]), int(nodes[jj + 1])
        t = (s - self.speed[j]) / (self.speed[j1] - self.speed[j])
        mix = lambda A: (1.0 - t) * A[j] + t * A[j1]  # noqa: E731
        info = {
            "interpolated": True,
            "speeds": (float(self.speed[j]), float(self.speed[j1])),
            "weight": float(t),
            **base,
        }
        # tangent pivot stiffness: linear between the speeds, inf for rigid pivots
        finite = np.isfinite(self.k_p[j]) & np.isfinite(self.k_p[j1])
        k_p = np.where(
            finite, mix(np.where(np.isfinite(self.k_p), self.k_p, 0.0)), np.inf
        )
        return mix(self.K3), mix(self.C3), mix(self.M_eta), k_p, info

    @check_units
    def coefficients(self, speed, frequency=None, frozen_tilt=False, return_info=False):
        """Condensed collar stiffness and damping at any speed and whirl frequency.

        At a converged speed the stored film matrices are condensed (the
        result equals the stored tables exactly). Between two converged
        speeds ``K3``, ``C3`` and ``M_eta`` are interpolated linearly in
        speed before the condensation and the returned info is flagged
        ``interpolated``; outside the converged range a ``ValueError`` is
        raised. A speed that did not converge is not an interpolation node
        (as in the element tables): at or across it the converged neighbours
        are interpolated, with a ``ConvergenceWarning`` when the failed speed
        itself is asked for (its last iterate stays in
        :attr:`stiffness_table`, :attr:`damping_table`). When no speed
        converged, the last iterates are used, with a warning and
        ``info["converged"] = False``.

        Between solved speeds this is not the value a rotor analysis uses:
        the bearing element (:class:`~ross.BearingElement` tables)
        interpolates the condensed synchronous coefficients with PCHIP. Both
        are interpolations of the same solved points and agree exactly at
        them; in between they differ by about the interpolation error, e.g.
        1-3 % (kzz, czz, kaa) half way between speeds 600 rpm apart for an
        8-pad bearing. Solve the speeds of interest to remove the difference.

        Parameters
        ----------
        speed : float, pint.Quantity
            Rotor speed, rad/s. A speed within a relative ``SPEED_RTOL``
            (1e-6) of a solved speed is taken as that speed.
        frequency : float, array_like, pint.Quantity, optional
            Whirl frequencies, rad/s, ``>= 0``. Default is ``speed``
            (synchronous).
        frozen_tilt : bool, optional
            If True, return the frozen-tilt values ``sum_k K5_uu,k``,
            ``sum_k C5_uu,k`` (the legacy ThrustPad model; frequency
            independent). With a flexible pivot only the tilts are frozen:
            the pivot compression stays condensed (the support spring in
            series with the film), so the values then depend on the
            frequency. Default is False.
        return_info : bool, optional
            Also return a dict with ``interpolated`` (bool), ``speeds`` (the
            converged speeds used), ``weight`` (interpolation weight of the
            upper speed), ``converged`` (False only when no speed converged)
            and ``failed_speed`` (the failed solved speed asked for, or
            None). Default is False.

        Returns
        -------
        K, C : numpy.ndarray
            ``(3, 3)`` on the collar ``(z, alpha, beta)`` for a scalar
            frequency, ``(n_f, 3, 3)`` for an array. Units: N/m, N/rad,
            N m/rad (``K``); N s/m, N s/rad, N m s/rad (``C``).
        info : dict
            Only with ``return_info=True``.
        """
        self._require_matrices()
        K3, C3, M_eta, k_p, info = self._interpolated(speed)
        K, C = self._condense_matrices(
            K3, C3, M_eta, float(speed), frequency, frozen_tilt, k_p
        )
        if return_info:
            return K, C, info
        return K, C

    def coefficient_limits(self, speed):
        """Condensed ``w -> infinity`` limits at a speed (closed form).

        Parameters
        ----------
        speed : float
            Rotor speed, rad/s (solved, or interpolated as in
            :meth:`coefficients`).

        Returns
        -------
        K_inf, C_inf : numpy.ndarray
            ``(3, 3)`` each.
        """
        self._require_matrices()
        K3, C3, M_eta, k_p, _ = self._interpolated(speed)
        K5, C5, M5 = self._pad_matrices(K3, C3, M_eta, k_p)
        return condense_limit(K5, C5, M5, 3)

    def _field(self, name, freq_index):
        if self.fields is None:
            raise ValueError(
                "these results hold no fields (saved without fields=True); "
                "re-run the bearing or save with fields=True"
            )
        if name not in self.fields:
            if name == "pad_temperature":
                raise NotImplementedError(
                    "the pad surface temperature is computed by the full thermal "
                    'model only (thermal_type="full")'
                )
            if name == "deformation":
                raise NotImplementedError(
                    "no deformation field: the bearing was solved with deform_type=None "
                    "(rigid pads)"
                )
            raise ValueError(f"no field {name!r}; available: {sorted(self.fields)}")
        return self.fields[name][int(freq_index)]

    def _pads_to_plot(self, pad_index):
        if pad_index is None:
            return list(range(self.n_pads))
        return [self._check_pad(pad_index)]

    def _contour(
        self, name, freq_index, pad_index, fig, title, unit, scale=1.0, **kwargs
    ):
        if fig is None:
            fig = go.Figure()
        k = self._check_pad(pad_index)
        values = self._field(name, freq_index)[self._slot(k)] * scale
        r = self.fields["radius"]
        theta_deg = np.rad2deg(self.fields["theta"])
        fig.add_trace(
            go.Contour(
                x=theta_deg,
                y=r,
                z=values,
                colorscale="Viridis",
                colorbar=dict(title=f"{title} [{unit}]"),
                name=f"Pad {k + 1}",
                hovertemplate="Angle: %{x:.2f} deg<br>Radius: %{y:.4f} m<br>"
                + f"{title}: %{{z:.4g}} {unit}<extra></extra>",
            )
        )
        fig.update_layout(
            title=f"{title}, pad {k + 1}, {self.speed[int(freq_index)]:.4g} rad/s",
            xaxis_title="Angle from the leading edge [deg]",
            yaxis_title="Radius [m]",
            **kwargs,
        )
        return fig

    def _surfaces(self, name, freq_index, pad_index, fig, title, unit, **kwargs):
        if fig is None:
            fig = go.Figure()
        field = self._field(name, freq_index)
        pads = self._pads_to_plot(pad_index)
        vmin = min(float(np.min(field[self._slot(k)])) for k in pads)
        vmax = max(float(np.max(field[self._slot(k)])) for k in pads)
        r, theta = self.fields["radius"], self.fields["theta"]
        for n, k in enumerate(pads):
            X, Y = polar_to_cartesian(r, theta, self.pad_angles[k])
            fig.add_trace(
                go.Surface(
                    x=X,
                    y=Y,
                    z=field[self._slot(k)],
                    colorscale="Viridis",
                    cmin=vmin,
                    cmax=vmax,
                    showscale=n == 0,
                    colorbar=dict(title=f"{title} [{unit}]"),
                    name=f"Pad {k + 1}",
                    hovertemplate=f"<b>Pad {k + 1}</b><br>X: %{{x:.4f}} m<br>"
                    + "Y: %{y:.4f} m<br>"
                    + f"{title}: %{{z:.4g}} {unit}<extra></extra>",
                )
            )
        fig.update_layout(
            title=f"{title}, {self.speed[int(freq_index)]:.4g} rad/s",
            scene=dict(
                xaxis_title="X [m]",
                yaxis_title="Y [m]",
                zaxis_title=f"{title} [{unit}]",
                aspectmode="manual",
                aspectratio=dict(x=1, y=1, z=0.5),
            ),
            showlegend=False,
            **kwargs,
        )
        return fig

    def plot_pressure_2d(self, freq_index=0, pad_index=0, fig=None, **kwargs):
        """Contour of the film pressure of one pad on the ``(theta, r)`` grid.

        Parameters
        ----------
        freq_index : int, optional
            Speed index. Default is 0.
        pad_index : int, optional
            Pad. Default is 0.
        fig : plotly.graph_objects.Figure, optional
            Figure to add the trace to.
        **kwargs : dict, optional
            Layout options passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The contour ``z`` is the stored field (Pa), ``x`` the angle from the
            leading edge (deg), ``y`` the radius (m).
        """
        return self._contour(
            "pressure", freq_index, pad_index, fig, "Pressure", "Pa", **kwargs
        )

    def plot_pressure_3d(self, freq_index=0, pad_index=None, fig=None, **kwargs):
        """Pressure surfaces of the pads at their positions in the collar plane.

        Parameters
        ----------
        freq_index : int, optional
            Speed index. Default is 0.
        pad_index : int, optional
            One pad. Default None plots every pad.
        fig : plotly.graph_objects.Figure, optional
            Figure to add the traces to.
        **kwargs : dict, optional
            Layout options passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            One surface per pad; ``x``, ``y`` from :func:`polar_to_cartesian`,
            ``z`` the stored pressure (Pa).
        """
        return self._surfaces(
            "pressure", freq_index, pad_index, fig, "Pressure", "Pa", **kwargs
        )

    def plot_film_thickness_2d(self, freq_index=0, pad_index=0, fig=None, **kwargs):
        """Contour of the film thickness of one pad, with the minimum marked.

        Parameters
        ----------
        freq_index : int, optional
            Speed index. Default is 0.
        pad_index : int, optional
            Pad. Default is 0.
        fig : plotly.graph_objects.Figure, optional
            Figure to add the traces to.
        **kwargs : dict, optional
            Layout options passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            Contour of the stored film (m, profile included) and a marker
            ``"h_min"`` at the location of the minimum film.
        """
        fig = self._contour(
            "film_thickness",
            freq_index,
            pad_index,
            fig,
            "Film thickness",
            "m",
            **kwargs,
        )
        j = self._slot(self._check_pad(pad_index))
        r_min, t_min = self.pad_h_min_location[int(freq_index), j]
        if np.isfinite(r_min):
            fig.add_trace(
                go.Scatter(
                    x=[np.rad2deg(t_min)],
                    y=[r_min],
                    mode="markers",
                    marker=dict(symbol="x", size=10, color="red"),
                    name="h_min",
                    hovertemplate=(
                        f"h_min = {self.pad_h_min[int(freq_index), j]:.4g} m<extra></extra>"
                    ),
                )
            )
        return fig

    def plot_temperature_2d(
        self, freq_index=0, pad_index=0, surface="film", fig=None, **kwargs
    ):
        """Contour of the film or pad-surface temperature of one pad.

        Parameters
        ----------
        freq_index : int, optional
            Speed index. Default is 0.
        pad_index : int, optional
            Pad. Default is 0.
        surface : str, optional
            ``"film"`` (default): mean film temperature (the supply temperature
            for the isoviscous model); ``"pad"``: pad surface (babbitt)
            temperature, full thermal model only.
        fig : plotly.graph_objects.Figure, optional
            Figure to add the trace to.
        **kwargs : dict, optional
            Layout options passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
        """
        if surface not in ("film", "pad"):
            raise ValueError(f"surface must be 'film' or 'pad', got {surface!r}")
        name = "film_temperature" if surface == "film" else "pad_temperature"
        title = "Film temperature" if surface == "film" else "Pad temperature"
        return self._contour(name, freq_index, pad_index, fig, title, "K", **kwargs)

    def plot_film_temperature_3d(
        self, freq_index=0, pad_index=None, fig=None, **kwargs
    ):
        """Mean film temperature surfaces of the pads in the collar plane.

        Parameters
        ----------
        freq_index : int, optional
            Speed index. Default is 0.
        pad_index : int, optional
            One pad. Default None plots every pad.
        fig : plotly.graph_objects.Figure, optional
            Figure to add the traces to.
        **kwargs : dict, optional
            Layout options passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
        """
        return self._surfaces(
            "film_temperature",
            freq_index,
            pad_index,
            fig,
            "Film temperature",
            "K",
            **kwargs,
        )

    def plot_pad_temperature_3d(self, freq_index=0, pad_index=None, fig=None, **kwargs):
        """Pad surface (babbitt) temperature surfaces in the collar plane.

        Available with the full thermal model only.

        Parameters
        ----------
        freq_index : int, optional
            Speed index. Default is 0.
        pad_index : int, optional
            One pad. Default None plots every pad.
        fig : plotly.graph_objects.Figure, optional
            Figure to add the traces to.
        **kwargs : dict, optional
            Layout options passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure

        Raises
        ------
        NotImplementedError
            Unless ``thermal_type="full"`` produced a pad temperature field.
        """
        if (
            self.thermal_type != "full"
            or self.fields is None
            or "pad_temperature" not in self.fields
        ):
            return super().plot_pad_temperature_3d(
                freq_index=freq_index, fig=fig, **kwargs
            )
        return self._surfaces(
            "pad_temperature",
            freq_index,
            pad_index,
            fig,
            "Pad temperature",
            "K",
            **kwargs,
        )

    def plot_deformation_2d(self, freq_index=0, pad_index=0, fig=None, **kwargs):
        """Contour of the pad deformation (elastic bending) of one pad.

        Parameters
        ----------
        freq_index : int, optional
            Speed index. Default is 0.
        pad_index : int, optional
            Pad. Default is 0.
        fig : plotly.graph_objects.Figure, optional
            Figure to add the trace to.
        **kwargs : dict, optional
            Layout options passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure

        Raises
        ------
        NotImplementedError
            Without a deformation field (``deform_type=None``).
        """
        return self._contour(
            "deformation", freq_index, pad_index, fig, "Deformation", "m", **kwargs
        )

    def plot_bearing_2d(self, freq_index=0, quantity="pressure", fig=None, **kwargs):
        """All pads in the collar plane, film nodes coloured by a field.

        The rotor x axis points right and y up; the collar spins from x toward
        y (pads run from their leading to their trailing edge
        counter-clockwise).

        Parameters
        ----------
        freq_index : int, optional
            Speed index. Default is 0.
        quantity : str, optional
            Field name: ``"pressure"`` (default), ``"film_thickness"``,
            ``"film_temperature"``, or another stored field.
        fig : plotly.graph_objects.Figure, optional
            Figure to add the traces to.
        **kwargs : dict, optional
            Layout options passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            One marker trace per pad named ``"Pad k"`` (marker colour = the
            stored field, flattened row by row) and one outline per pad.
        """
        if fig is None:
            fig = go.Figure()
        field = self._field(quantity, freq_index)
        units = {"pressure": "Pa", "film_thickness": "m", "deformation": "m"}
        unit = units.get(quantity, "K")
        r, theta = self.fields["radius"], self.fields["theta"]
        vmin = float(np.min(field))
        vmax = float(np.max(field))
        for k in range(self.n_pads):
            X, Y = polar_to_cartesian(r, theta, self.pad_angles[k])
            fig.add_trace(
                go.Scatter(
                    x=X.ravel(),
                    y=Y.ravel(),
                    mode="markers",
                    marker=dict(
                        color=field[self._slot(k)].ravel(),
                        colorscale="Viridis",
                        cmin=vmin,
                        cmax=vmax,
                        size=5,
                        showscale=k == 0,
                        colorbar=dict(title=f"{quantity} [{unit}]"),
                    ),
                    name=f"Pad {k + 1}",
                    hovertemplate=f"<b>Pad {k + 1}</b><br>X: %{{x:.4f}} m<br>"
                    + "Y: %{y:.4f} m<br>"
                    + f"{quantity}: %{{marker.color:.4g}} {unit}<extra></extra>",
                )
            )
            edge = np.column_stack(
                [
                    np.concatenate([X[0], X[-1, ::-1], X[:1, 0]]),
                    np.concatenate([Y[0], Y[-1, ::-1], Y[:1, 0]]),
                ]
            )
            fig.add_trace(
                go.Scatter(
                    x=edge[:, 0],
                    y=edge[:, 1],
                    mode="lines",
                    line=dict(color="gray", width=1),
                    name=f"Pad {k + 1} outline",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        fig.update_layout(
            title=f"{quantity}, {self.speed[int(freq_index)]:.4g} rad/s (spin from x toward y)",
            xaxis_title="X [m]",
            yaxis_title="Y [m]",
            yaxis=dict(scaleanchor="x", scaleratio=1),
            showlegend=False,
            **kwargs,
        )
        return fig

    def plot_coefficients(
        self,
        freq_index=0,
        coefficients=("kzz", "czz"),
        frequency=None,
        frequency_units="rad/s",
        fig=None,
        **kwargs,
    ):
        """Collar coefficients versus whirl frequency at one speed.

        Each coefficient is drawn as the condensed value over the frequency
        axis (solid), the frozen-tilt value (dashed; constant for rigid
        pivots, with the pivot spring in series for flexible ones) and the
        ``w -> infinity`` limit of the condensation (closed form, a marker at
        the end of the axis). Stiffness and damping go to separate rows.

        Parameters
        ----------
        freq_index : int, optional
            Speed index. Default is 0.
        coefficients : sequence of str, optional
            Names such as ``"kzz"``, ``"kaa"``, ``"cza"`` (``a`` = alpha,
            ``b`` = beta). Default ``("kzz", "czz")``.
        frequency : array_like, optional
            Whirl frequencies, rad/s. Default: 81 log-spaced points from 0.01
            to 100 times the speed.
        frequency_units : str, optional
            Units of the frequency axis. Default is ``"rad/s"``.
        fig : plotly.graph_objects.Figure, optional
            Figure (with two rows when both stiffness and damping are plotted).
        **kwargs : dict, optional
            Layout options passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            Traces named ``"<name>"``, ``"<name> frozen tilt"`` and
            ``"<name> w -> inf"``.
        """
        self._require_matrices()
        i = int(freq_index)
        w0 = self.speed[i]
        if frequency is None:
            frequency = w0 * np.logspace(-2, 2, 81)
        frequency = np.atleast_1d(np.asarray(frequency, dtype=float))
        names = [coefficients] if isinstance(coefficients, str) else list(coefficients)
        parsed = [coefficient_index(n) for n in names]
        kinds = sorted({p[0] for p in parsed}, key="kc".index)
        subplots = fig is None
        if subplots:
            fig = make_subplots(rows=len(kinds), cols=1, shared_xaxes=True)
        K, C = self._condense(i, frequency)
        Kf, Cf = self._condense(i, frequency, frozen_tilt=True)
        # the limits of this speed's own matrices (a failed speed is not
        # interpolated here: the plot shows its last iterate, flagged)
        K5, C5, M5 = self._pad_matrices(
            self.K3[i], self.C3[i], self.M_eta[i], self.k_p[i]
        )
        K_inf, C_inf = condense_limit(K5, C5, M5, 3)
        x = Q_(frequency, "rad/s").to(frequency_units).m
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        for n, (name, (kind, a, b)) in enumerate(zip(names, parsed, strict=True)):
            row = kinds.index(kind) + 1
            cond, froz, lim = (K, Kf, K_inf) if kind == "k" else (C, Cf, C_inf)
            unit = _coefficient_unit(name)
            color = colors[n % len(colors)]
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=cond[:, a, b],
                    mode="lines",
                    line=dict(color=color),
                    name=name,
                    hovertemplate=f"{name}: %{{y:.4g}} {unit}<extra></extra>",
                ),
                **(dict(row=row, col=1) if subplots else {}),
            )
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=froz[:, a, b],
                    mode="lines",
                    line=dict(color=color, dash="dash"),
                    name=f"{name} frozen tilt",
                    hovertemplate=f"{name} frozen tilt: %{{y:.4g}} {unit}<extra></extra>",
                ),
                **(dict(row=row, col=1) if subplots else {}),
            )
            fig.add_trace(
                go.Scatter(
                    x=[x[-1]],
                    y=[lim[a, b]],
                    mode="markers",
                    marker=dict(color=color, symbol="triangle-right", size=10),
                    name=f"{name} w -> inf",
                    hovertemplate=f"{name} (w -> inf): %{{y:.4g}} {unit}<extra></extra>",
                ),
                **(dict(row=row, col=1) if subplots else {}),
            )
            if subplots:
                fig.update_yaxes(
                    title_text="Stiffness" if kind == "k" else "Damping", row=row, col=1
                )
        fig.update_xaxes(type="log")
        if subplots:
            fig.update_xaxes(
                title_text=f"Whirl frequency [{frequency_units}]", row=len(kinds), col=1
            )
        title = f"Collar coefficients at {w0:.4g} rad/s (pad tilts condensed)"
        if not bool(self.converged[i]):
            # a failed point holds its last iterate, not bearing coefficients
            title += f" - NOT CONVERGED ({self.operating['reason'][i]}): last iterate"
        fig.update_layout(title=title, **kwargs)
        return fig

    def plot_operating(self, quantity="h_min", speed_units="rad/s", fig=None, **kwargs):
        """An operating-table quantity versus speed.

        Speeds that did not converge are left out of the line and drawn as
        red crosses in a second trace (``"<quantity> (not converged, last
        iterate)"``): their values are the last iterate of the failed solve,
        not results.

        Parameters
        ----------
        quantity : str, optional
            Column of :attr:`operating_table`. Default is ``"h_min"``.
        speed_units : str, optional
            Units of the speed axis. Default is ``"rad/s"``.
        fig : plotly.graph_objects.Figure, optional
            Figure to add the trace to.
        **kwargs : dict, optional
            Layout options passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
        """
        table = self.operating_table
        if quantity not in table.columns or quantity in (
            "speed",
            "equilibrium_type",
            "reason",
        ):
            raise ValueError(
                f"quantity must be a numeric column of operating_table, got {quantity!r}"
            )
        if fig is None:
            fig = go.Figure()
        unit = _OPERATING_UNITS.get(quantity, "-")
        x = Q_(self.speed, "rad/s").to(speed_units).m
        y = table[quantity].to_numpy(dtype=float)
        ok = np.asarray(self.converged, dtype=bool)
        # failed points hold the last iterate (for example the isoviscous
        # cold start at another load): they are left out of the line (a gap)
        # and drawn as separate crosses
        fig.add_trace(
            go.Scatter(
                x=x,
                y=np.where(ok, y, np.nan),
                mode="lines+markers",
                name=quantity,
            )
        )
        if not ok.all():
            reasons = [str(r) for r in np.asarray(self.operating["reason"])[~ok]]
            fig.add_trace(
                go.Scatter(
                    x=x[~ok],
                    y=y[~ok],
                    mode="markers",
                    marker=dict(symbol="x", size=10, color="#d62728"),
                    name=f"{quantity} (not converged, last iterate)",
                    text=reasons,
                    hovertemplate="%{x}: %{y:.4g} (not converged: %{text})"
                    "<extra></extra>",
                )
            )
        fig.update_layout(
            xaxis_title=f"Speed [{speed_units}]",
            yaxis_title=f"{quantity} [{unit}]",
            **kwargs,
        )
        return fig

    def plot_results(self, show_plots=False, freq_index=0):
        """Standard field plots plus the film thickness, the bearing view and the coefficients.

        Parameters
        ----------
        show_plots : bool, optional
            Show each figure. Default is False.
        freq_index : int, optional
            Speed index. Default is 0.

        Returns
        -------
        figures : dict
            ``"pressure_2d"``, ``"pressure_3d"``, ``"temperature_2d"``,
            ``"film_temperature_3d"``, ``"film_thickness_2d"``, ``"bearing_2d"``
            and, when the film matrices are stored, ``"coefficients"``.
        """
        figures = super().plot_results(show_plots=False, freq_index=freq_index)
        if "film_thickness" in (self.fields or {}):
            figures["film_thickness_2d"] = self.plot_film_thickness_2d(
                freq_index=freq_index
            )
        figures["bearing_2d"] = self.plot_bearing_2d(freq_index=freq_index)
        if self.K3 is not None:
            figures["coefficients"] = self.plot_coefficients(freq_index=freq_index)
        if show_plots:
            for fig in figures.values():
                try:
                    fig.show()
                except Exception as e:  # pragma: no cover - display only
                    print(f"Warning: Could not display plot automatically. Error: {e}")
        return figures

    @staticmethod
    def _format(value):
        if isinstance(value, (bool, np.bool_, str)):
            return str(value)
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        value = float(value)
        if not np.isfinite(value):
            return "-"
        return f"{value:.5g}"

    @staticmethod
    def _print_table(table, title):
        width = len(table.get_string().split("\n")[0])
        print("\n" + "=" * width)
        print(title.center(width))
        print("=" * width)
        print(table)
        print("=" * width)

    def show_results(self):
        """Print the operating table (one column per speed).

        Returns
        -------
        None
        """
        df = self.operating_table
        table = PrettyTable()
        table.field_names = ["Quantity", "Unit"] + [
            f"{w * 30.0 / np.pi:.1f} RPM" for w in self.speed
        ]
        for col in df.columns:
            if col == "speed":
                continue
            table.add_row(
                [col, _OPERATING_UNITS.get(col, "-")]
                + [self._format(v) for v in df[col]]
            )
        table.align["Quantity"] = "l"
        self._print_table(table, "THRUST BEARING RESULTS")

    def show_coefficients_comparison(self):
        """Print the synchronous collar coefficients per speed.

        The columns are the coefficients the bearing element passes to the
        rotor (see :func:`collar_coefficient_tables` and
        :attr:`tilt_coefficients`): ``kzz``, ``czz`` and, with tilt
        coefficients, every tilt term that is not zero to
        ``TILT_ZERO_TOLERANCE`` over the converged speeds. A speed that did
        not converge is not in the element tables: its row is marked
        ``(not converged, last iterate)``.

        Returns
        -------
        None
        """
        ok = np.asarray(self.operating["converged"], dtype=bool)
        rows = ok if ok.any() else np.ones_like(ok)
        emitted = collar_coefficient_tables(
            np.asarray(self.stiffness_table)[rows],
            np.asarray(self.damping_table)[rows],
            tilt=self.tilt_coefficients,
        )
        pairs = [n[1:] for n in COEFFICIENT_NAMES[:9]]
        names = [
            f"{kind}{pair}"
            for pair in sorted(pairs, key=lambda p: (p[0] != p[1], pairs.index(p)))
            for kind in "kc"
            if f"{kind}{pair}" in emitted
        ]
        table = PrettyTable()
        table.field_names = ["Speed [RPM]"] + [
            f"{n} [{_coefficient_unit(n)}]" for n in names
        ]
        for i, w in enumerate(self.speed):
            if self.K3 is not None:
                K, C = self._condense(i, None)
            else:
                K, C = self.stiffness_table[i], self.damping_table[i]
            label = f"{w * 30.0 / np.pi:.1f}"
            if not ok[i]:
                label += " (not converged, last iterate)"
            row = [label]
            for n in names:
                kind, a, b = coefficient_index(n)
                row.append(f"{(K if kind == 'k' else C)[a, b]:.4e}")
            table.add_row(row)
        self._print_table(table, "DYNAMIC COEFFICIENTS COMPARISON TABLE")

    def show_convergence(self):
        """Print the convergence records of every loop and speed.

        Returns
        -------
        None
        """
        table = PrettyTable()
        table.field_names = [
            "Speed [rad/s]",
            "Loop",
            "Iterations",
            "Converged",
            "Reason",
            "Final residual",
        ]
        for rec in self.convergence:
            hist = rec["residual_history"]
            table.add_row(
                [
                    f"{self.speed[rec['speed_index']]:.6g}",
                    rec["name"],
                    rec["iterations"],
                    rec["converged"],
                    rec["reason"],
                    f"{hist[-1]:.3g}" if hist else "-",
                ]
            )
        self._print_table(table, "CONVERGENCE RECORDS")
