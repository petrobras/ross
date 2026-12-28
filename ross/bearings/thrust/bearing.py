"""Fluid-film thrust bearing element.

:class:`FluidFilmThrustBearing` solves the pad equilibrium at every speed
(:class:`~ross.bearings.thrust.solver.ThrustSolver`), condenses the pad tilts
at the whirl frequency and hands the collar coefficients to
:class:`~ross.BearingElement` as 1-D speed tables (``frequency=None``,
synchronous whirl) or 2-D (speed, frequency) tables: ``kzz``, ``czz`` always,
and with ``tilt_coefficients=True`` (default) the tilt and axial-tilt terms
``kaa, kab, kba, kbb, kza, kzb, kaz, kbz`` (and ``c`` likewise) of the
``3 x 3`` collar matrices on ``(z, alpha, beta)``, so the element has 5 DOFs
in the rotor. Lateral (x, y) coefficients are neglected (``kxx = cxx = 0``).

:class:`FixedPadThrust` is the fixed-geometry variant (taper-land, flat-land,
step or user profile). :class:`ThrustPad` is the tilting-pad configuration
with the argument order of the legacy ``ThrustPad`` class (which it replaces).

Default model: adiabatic film energy with hot-oil carry-over, turbulent
(Reichardt) where the local Reynolds number exceeds ``re_laminar``, rigid
pads. Available models: isoviscous, adiabatic (film-averaged energy with hot-oil
carry-over, direct or flooded feed) or full thermal (film energy across the
film, pad conduction and convection, collar temperature), laminar or turbulent
(Reichardt eddy viscosity with a per-node laminar-turbulent blend); tilting
pads on rigid or flexible (linear or Hertz) point or line pivots with the pad
inertia about the pivot contact point, or fixed pads; flat pads or a machined
profile (:class:`FilmProfile`) on either pad type; rigid pads or pads that bend
under the film pressure and their temperature field (TEHD, ``deform_type``),
optionally with the bending in the dynamic coefficients
(``tehd_coefficients``); aligned collar in symmetric mode, misaligned collar
(or ``symmetric=False``) with every pad solved; matched load or imposed collar
position. The speeds are solved as a warm-started sweep, optionally split over
worker processes (``n_jobs``, :func:`~ross.bearings.thrust.solver.solve_sweep`).
"""

import dataclasses
import time
import warnings

import numpy as np

from ross.bearing_seal_element import BearingElement
from ross.bearings.film.loops import (
    ConvergenceWarning,
    Tolerances,
    blas_single_thread,
)
from ross.bearings.film.lubricant import VISCOSITY_MODELS, Lubricant, lubricant_data
from ross.bearings.thrust.geometry import FilmProfile, ThrustPadGeometry
from ross.bearings.thrust.pivot import pad_inertia, pivot_law
from ross.bearings.thrust.plate import (
    PlateOptions,
    check_patch_radius,
    default_patch_radius,
)
from ross.bearings.thrust.results import (  # noqa: F401 (re-exported)
    TILT_ZERO_TOLERANCE,
    ThrustBearingResults,
    collar_coefficient_tables,
)
from ross.bearings.thrust.solver import (
    OperatingConditions,
    ThrustModel,
    ThrustSolver,
    solve_sweep,
)
from ross.bearings.thrust.thermal import THERMAL_TYPES, ThermalOptions
from ross.units import Q_, check_units

__all__ = [
    "FluidFilmThrustBearing",
    "collar_coefficient_tables",
    "FixedPadThrust",
    "ThrustPad",
    "thrust_bearing_example",
    "fixed_thrust_bearing_example",
    "thrust_pad_example",
]

_CHOICES = {
    "pad_type": ("tilting", "fixed"),
    "pivot_type": ("point", "line"),
    "equilibrium_type": ("match_load", "imposed_position"),
    "thermal_type": THERMAL_TYPES,
    "deform_type": (None, "mechanical", "mechanical_thermal"),
    "viscosity_model": VISCOSITY_MODELS,
    "feed_type": ("direct", "flooded"),
}


def _is_count(value, low):
    """True if ``value`` is an integer (or integral float) ``>= low``."""
    if isinstance(value, bool):
        return False
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return np.isfinite(v) and v.is_integer() and v >= low


def _check_choice(name, value):
    legal = _CHOICES[name]
    if value not in legal:
        raise ValueError(f"{name} must be one of {list(legal)}, got {value!r}")


def _resolve_lubricant_model(lubricant, viscosity_model):
    """Resolve the Lubricant instance and viscosity law name.

    A :class:`Lubricant` or a dictionary holding a ``viscosity_model`` key
    keeps its own viscosity law (a conflicting ``viscosity_model`` argument is
    ignored with a ``UserWarning``). Otherwise ``viscosity_model`` applies,
    with ``None`` defaulting to ``"walther"``.
    """
    if viscosity_model is not None:
        _check_choice("viscosity_model", viscosity_model)
    own = None
    if isinstance(lubricant, Lubricant):
        own = lubricant.viscosity_model
    elif isinstance(lubricant, dict) and "viscosity_model" in lubricant:
        own = lubricant["viscosity_model"]
        _check_choice("viscosity_model", own)
    if own is not None:
        if viscosity_model is not None and viscosity_model != own:
            warnings.warn(
                f"the lubricant carries its own viscosity law: {own!r} is used "
                f"and viscosity_model={viscosity_model!r} is ignored",
                UserWarning,
                stacklevel=3,
            )
        model = own
    else:
        model = "walther" if viscosity_model is None else viscosity_model
    return Lubricant.create(lubricant, model), model


class FluidFilmThrustBearing(BearingElement):
    """Fluid-film thrust (axial) bearing with tilting or fixed pads.

    The pads are solved by the finite-element Reynolds core of
    :mod:`ross.bearings.film` (discrete Swift-Stieber cavitation, Newton
    equilibrium with the exact Jacobian). The axial stiffness and damping are
    those of the collar with the pad tilts condensed at the whirl frequency;
    the frozen-tilt values of the legacy ``ThrustPad`` model are available
    through :meth:`coefficients` with ``frozen_tilt=True``.

    Pressures are gauge (relative to atmosphere); temperatures are in K. Every
    numeric argument accepts a ``pint.Quantity``.

    Parameters
    ----------
    n : int
        Node of the collar.
    speed : array_like, pint.Quantity
        Rotor speeds, rad/s, positive. An unsorted list is sorted (with a
        warning).
    axial_load : float or array_like, pint.Quantity
        Axial load, N: a scalar or one value per speed. Ignored (may be
        None) for ``equilibrium_type="imposed_position"``.
    pad_inner_radius, pad_outer_radius : float, pint.Quantity
        Pad radii, m.
    pad_arc : float, pint.Quantity
        Pad angle, rad.
    n_pads : int
        Number of pads.
    lubricant : str, dict or Lubricant
        Name in ``ross.bearings.lubricants.lubricants_dict``, a dictionary in
        that format, or a :class:`ross.bearings.film.Lubricant`.
    oil_supply_temperature : float, pint.Quantity
        Oil supply temperature, K. The isoviscous model uses the viscosity at
        this temperature; the thermal models feed fresh oil at it
        (``feed_type="direct"``) or use it as the bath inflow temperature.
    frequency : array_like, pint.Quantity, optional
        Whirl-frequency axis, rad/s. None (default) gives a synchronous 1-D
        speed table; an array gives a 2-D (speed, frequency) table.
    load_direction : int, optional
        ``+1`` (default) carries the load in ``+z``, ``-1`` in ``-z``.
    first_pad_angle : float, pint.Quantity, optional
        Global angle of the leading edge of pad 0, rad. Default is 0.
    pad_type : str, optional
        ``"tilting"`` (default) or ``"fixed"`` (no pad tilts; see also
        :class:`FixedPadThrust`).
    pivot_radius : float, pint.Quantity, optional
        Pivot radius, m (for fixed pads, the reference point of the film
        coefficients and moments). Default is the mid radius.
    pivot_angle : float, pint.Quantity, optional
        Pivot angle from the leading edge, rad. Default is ``0.6 * pad_arc``
        for tilting pads and ``0.5 * pad_arc`` (reference point) for fixed
        pads.
    pivot_type : str, optional
        ``"point"`` (default): the pad pitches and rolls; ``"line"``: a radial
        line pivot at ``pivot_angle``, the pad pitches only. Tilting pads only.
    pivot_stiffness : float, str, optional
        None (rigid, default); a stiffness in N/m (linear pivot spring); or
        ``"hertz"``: a sphere of radius ``pivot_sphere_radius`` on a flat seat
        or in a conformal seat of radius ``pivot_seat_radius``
        (:mod:`ross.bearings.thrust.pivot`; point pivots with a matched load).
        A flexible pivot gives each pad an axial coordinate: the nonlinear law
        is solved in the equilibrium (per pad, at its own load) and its tangent
        enters the condensation. Tilting pads only.
    pivot_sphere_radius, pivot_seat_radius : float, pint.Quantity, optional
        Hertz pivot radii ``R1`` and ``R2 > R1`` (conformal seat), m.
        ``pivot_seat_radius=None`` is a flat seat.
    pivot_E : float, pint.Quantity, optional
        Pivot (sphere) Young's modulus, Pa. Default None: ``pad_E``.
    pivot_poisson : float, optional
        Pivot Poisson ratio. Default None: ``pad_poisson``.
    pivot_patch_radius : float, pint.Quantity, optional
        Support patch radius of the plate model (``deform_type``), m: the
        radius of the contact disk of a point pivot or the half-width of the
        support strip of a line pivot. Default None: the Hertz contact radius
        at the mean pad load of the first speed for ``pivot_stiffness="hertz"``,
        otherwise ``0.1 * (pad_outer_radius - pad_inner_radius)``
        (:func:`ross.bearings.thrust.plate.default_patch_radius`). It must fit
        inside the pad. A patch smaller than a film element is resolved only
        by the nodes it covers: the film, forces and coefficients converge
        with the mesh, but the reported pad pitch and roll then include a
        mesh-dependent support-plane slope (a few micrometres at the pad
        corners); compare tilts between meshes only for patches spanning
        several elements.
    pad_thickness : float, pint.Quantity, optional
        Pad thickness, m. Required by ``thermal_type="full"`` (pad
        conduction) and by ``deform_type`` (pad bending). When given, the
        tilting pads carry their inertia about the pivot contact point (on the
        pad back face) in the condensation
        (:func:`ross.bearings.thrust.pivot.pad_mass_matrix`).
    pad_density : float, pint.Quantity, optional
        Pad density, kg/m^3, non-negative (0 removes the pad inertia).
        Default is 7850.
    pad_E : float, pint.Quantity, optional
        Pad Young's modulus, Pa (pad bending). Default is 206.8e9.
    pad_poisson : float, optional
        Pad Poisson ratio, in ``(-1, 0.5)`` (pad bending). Default is 0.3.
    pad_conductivity : float, pint.Quantity, optional
        Pad thermal conductivity, W/(m K), used by ``thermal_type="full"``.
        Default is 50.
    pad_expansion : float, pint.Quantity, optional
        Pad thermal expansion coefficient, 1/K (thermal bending,
        ``deform_type="mechanical_thermal"``). Default is 1.17e-5.
    profile : FilmProfile, callable or array_like, optional
        Machined film profile of every pad, added to the rigid film: a
        :class:`~ross.bearings.thrust.geometry.FilmProfile` (taper-land, step,
        crown, user), a callable ``h_prof(r, theta)`` (m) or an
        ``(n_radial, n_theta)`` nodal array. Allowed on tilting and fixed pads.
        Default None (flat pads); ``"flat"`` is the same.
    collar_misalignment_angle : tuple of float, pint.Quantity, optional
        Static imposed collar tilts ``(alpha, beta)``, rad, about the rotor x
        and y axes (right-handed, ``alpha = -dy/dz``, ``beta = dx/dz``). The
        collar face moves axially by ``z + alpha Y - beta X``. Default (0, 0).
    equilibrium_type : str, optional
        ``"match_load"`` (default): the collar position carries
        ``axial_load``; ``"imposed_position"``: the collar position is
        ``film_thickness`` and the load is an output.
    film_thickness : float or array_like, pint.Quantity, optional
        Imposed collar film for ``"imposed_position"``, m, scalar or one per
        speed: the collar position measured from the undeformed pivots. With
        rigid pivots it is the film at the pivots of an aligned collar (with
        a misalignment, the mean pivot film over the pads); with a flexible
        pivot the pad film is this value plus the pivot compression under the
        pad load (``pivot_deflection`` in the results tables). It must be
        positive: a match_load solution whose ``collar_film`` is not positive
        (a compression larger than the film) cannot be imposed. With a
        thermal model the imposed position can have more than one converged
        equilibrium (for example 150 kN and 56 kN at the same film); the
        cold start does not necessarily reach the one a ``match_load`` solve
        at the matched load reaches. The results carry the load-film slope
        ``load_film_slope`` of each such point and flag a positive one (a
        branch on which the load rises with the film) as implausible.
    thermal_type : str, optional
        None (isoviscous at the supply temperature); ``"adiabatic"``
        (default): film-averaged energy equation on every pad, no heat
        exchange with the pad or the collar, viscosity from the local
        temperature; ``"adiabatic_resolved"``: the same walls, with the film
        temperature resolved across the film and the viscosity varying across
        it, slower but closer to a resolved film (it matters most where the
        temperature spread across the film is large). ROMAC THRUST's adiabatic
        mode (``JCS=0``) resolves the film too, so compare it with
        ``"adiabatic_resolved"``, not ``"adiabatic"``. ``"full"``: film
        temperature resolved across the film
        (marched along the motion), viscosity varying across the film, heat
        conduction in the pad (``pad_thickness``, ``pad_conductivity``) with
        convection to the bath from its free faces (``pad_convection``), and
        the collar temperature of ``collar_temperature`` (see
        :mod:`ross.bearings.thrust.thermal`). The thermal models need the
        lubricant specific heat (and, for ``"adiabatic_resolved"`` and
        ``"full"``, its conductivity).
    deform_type : str, optional
        None (rigid pads, default); ``"mechanical"``: pad bending under the
        film pressure; ``"mechanical_thermal"``: also the thermal bending of
        the pad temperature field and the thermal growth of the pad thickness
        (needs ``thermal_type="full"``). The pad is a Mindlin plate on the
        pivot patch (:mod:`ross.bearings.thrust.plate`, needs
        ``pad_thickness``); its deflection adds to the film and is iterated
        with the equilibrium (and the temperatures). Fixed pads sit on a stiff
        Winkler foundation over the whole back face, so they hardly bend
        (``"mechanical"`` is nearly rigid); their thermal growth, less its
        mean, does change the film.
    turbulence : bool, optional
        If True, the generalised Reynolds equation with the Reichardt eddy
        viscosity on per-node cross-film columns
        (:mod:`ross.bearings.film.columns`); nodes at or below
        ``re_laminar`` stay laminar, so a laminar film gives the same result
        as ``False``. Default is True (False: laminar film everywhere).
        With ``thermal_type="full"`` the turbulent nodes of the Reynolds
        solve use the eddy-viscosity factors at the column-equivalent
        molecular viscosity, while the film energy march uses the local
        ``mu(T) + mu_t`` across the film; the heat the march puts into the oil
        and walls is then 1 % to 3 % below ``power_loss`` (the collar shear
        power) at high Reynolds numbers (laminar: 0.1 %).
    re_laminar, re_turbulent : float, optional
        Local Reynolds numbers ``rho omega r h / mu`` of the per-node linear
        laminar-turbulent blend. Defaults 500, 1000.
    viscosity_model : str or None, optional
        ``"walther"`` or ``"exponential"``. Default None uses the law of a
        :class:`~ross.bearings.film.Lubricant` or of a dictionary with a
        ``viscosity_model`` key, and ``"walther"`` otherwise. A value that
        differs from the lubricant's own law is ignored with a warning.
    hot_oil_lambda : float, optional
        Hot-oil carry-over fraction, in ``[0, 1]``: the part of the upstream
        pad's trailing-edge flow that enters the next pad (Ettles 1969).
        Default is 0.8.
    inlet_temperature : float or array_like, pint.Quantity, optional
        Leading-edge inlet temperature, K, scalar or one per pad; overrides the
        carry-over mixing (the other inflow stays at the fresh-oil
        temperature). Pad-dependent values solve every pad. No effect on the
        isoviscous model. Default None.
    inlet_profile : str, optional
        Cross-film profile of the leading-edge inflow (``thermal_type="full"``
        only): ``"uniform"`` (default) at the inlet temperature, or
        ``"parabolic"``, Heinrichson's (2007, eq. 2.26) profile
        ``T_c - dT (1 - eta^2)`` rising from the pad (``eta = 0``) to the
        collar temperature ``T_c``, with ``dT`` set so that the mixing-cup
        inflow temperature is the inlet temperature (same inlet enthalpy:
        hot oil dragged along the collar, colder oil against the pad); the pad
        side is kept at or above the fresh-oil temperature. The colder,
        more viscous oil at the pad side of the leading edge lowers the pad
        pitch: a rigid pad with a hot free collar can lose its tilting
        equilibrium (reported as not converged).
    film_points : int, optional
        Cross-film points of the marched film energy (``thermal_type="full"``
        or ``"adiabatic_resolved"``). Default is 21. The maximum film temperature is the quantity
        most sensitive to it: on case G at 14000 rpm (turbulent) it rises by
        about 3 K from 21 to 161 points while the minimum film, power loss
        and coefficients change little; raise it when ``T_max_film`` matters.
    feed_type : str, optional
        ``"direct"`` (default): fresh oil at ``oil_supply_temperature``;
        ``"flooded"``: fresh oil at the bath temperature
        ``T_supply + P / (rho c_p oil_flow_v)`` (P the power loss).
    oil_flow_v : float, pint.Quantity, optional
        Total supply flow, m^3/s; required for ``"flooded"``.
    collar_temperature : str or float, optional
        ``"averaged_film_temperature"`` (default; the area-weighted mean film
        temperature over the pads), ``"no_heat_flux"`` (zero net heat flux
        into the collar; ``thermal_type="full"`` only) or a temperature in K.
        An output of the two adiabatic models; the moving-wall temperature of
        the full model.
    pad_convection : float, pint.Quantity, optional
        Convection coefficient of every free pad face, W/(m^2 K)
        (``thermal_type="full"``). Default None: Ettles-Anderson back face
        ``25.5 (omega r)^0.7 mu^-0.2 L^-0.4``, leading and trailing faces twice
        that, laminar boundary layer on the inner and outer faces, with the oil
        properties at the bath temperature (Heinrichson 2007 eqs. 2.17-2.18).
    housing_pressure : float, pint.Quantity, optional
        Gauge pressure on the outer and trailing edges and behind the pads and
        the collar, Pa. Default is 0.
    inner_pressure : float, pint.Quantity, optional
        Gauge pressure on the inner edge, Pa. Default is 0.
    groove_pressure : float, pint.Quantity, optional
        Gauge pressure on the leading edge, Pa. Default is 0.
    cavitation_pressure : float, pint.Quantity, optional
        Gauge cavitation pressure, Pa. Default is 0.
    n_radial, n_theta : int, optional
        Film mesh nodes per pad. Defaults 17 and 21.
    mesh_grading : float, optional
        Mesh grading factor in ``[0, 1)``. Default is 0.5.
    symmetric : bool, optional
        None (default): one pad stands for all when the collar is aligned;
        True forces it (an error with a misalignment); False solves every
        pad.
    tilt_coefficients : bool, optional
        Emit the tilt and axial-tilt coefficients (``kaa``, ..., ``kza``,
        ..., ``caa``, ...) to the rotor, which gives the element the DOFs
        ``x, y, z, alpha, beta`` (see :func:`collar_coefficient_tables`).
        Default is True. False emits ``kzz``, ``czz`` only (3 DOFs).
    tehd_coefficients : bool, optional
        Include the pad bending in the perturbed film of the dynamic
        coefficients (``dh = phi_j + C_p dp``, quasi-static, to first order in
        the whirl frequency; :func:`ross.bearings.film.perturb.perturbation`).
        Needs ``deform_type``. Default is False (the deflection is frozen in
        the perturbation).
    tolerances : ross.bearings.film.Tolerances, optional
        Loop tolerances. Default ``Tolerances()``.
    n_jobs : int, optional
        Worker processes over the speeds; ``-1`` uses one per CPU. Default is
        1 (serial). With ``n_jobs > 1`` the speeds are split into contiguous
        chunks, each solved warm-started by a ``spawn`` worker process
        (:func:`ross.bearings.thrust.solver.solve_sweep`); the results agree
        with the serial solve to the loop tolerances. Starting the workers
        costs about the import time of ``ross``, so it pays off only for long
        sweeps (full THD or TEHD over many speeds); a script that uses it must
        guard its entry point with ``if __name__ == "__main__":``. The inputs
        must be picklable: a film profile given as a lambda or a notebook
        function makes the sweep run serially, with a ``UserWarning``.
    **kwargs : dict, optional
        Passed to :class:`~ross.BearingElement` (``tag``, ``scale_factor``,
        ``color``, ``n_link``). Given ``kzz``, the solve is skipped and the
        table is used as is.

    Attributes
    ----------
    results : ThrustBearingResults
        Operating and pad tables, fields, film matrices, the ``3 x 3`` collar
        coefficient tables and the convergence records per speed (also
        ``_results``; the ``plot_*`` and ``show_*`` methods are reachable on
        the element). A speed that does not converge emits a
        :class:`~ross.bearings.film.loops.ConvergenceWarning` and has
        ``converged=False`` in the operating table. A tilting-pad point of
        the thermal or deformation models that fails from its cold start
        (an isoviscous rigid pad, which has no equilibrium for a flat pad
        pivoted near the centre of its arc) is solved by continuation in the
        pivot position (:func:`~ross.bearings.thrust.solver.pivot_continuation`);
        when that stalls, the reason is ``"lost_equilibrium"``. A converged
        point outside the plausible range emits a
        :class:`~ross.bearings.thrust.results.PlausibilityWarning`.

    Examples
    --------
    >>> from ross.bearings.thrust import thrust_bearing_example
    >>> bearing = thrust_bearing_example()
    >>> bool(bearing.results.converged.all())
    True
    >>> round(float(bearing.results.h_pivot[0]) * 1e6, 1)
    42.8
    """

    @check_units
    def __init__(
        self,
        n,
        speed,
        axial_load,
        pad_inner_radius,
        pad_outer_radius,
        pad_arc,
        n_pads,
        lubricant,
        oil_supply_temperature,
        *,
        frequency=None,
        load_direction=1,
        first_pad_angle=0.0,
        pad_type="tilting",
        pivot_radius=None,
        pivot_angle=None,
        pivot_type="point",
        pivot_stiffness=None,
        pivot_sphere_radius=None,
        pivot_seat_radius=None,
        pivot_E=None,
        pivot_poisson=None,
        pivot_patch_radius=None,
        pad_thickness=None,
        pad_density=7850.0,
        pad_E=206.8e9,
        pad_poisson=0.3,
        pad_conductivity=50.0,
        pad_expansion=1.17e-5,
        profile=None,
        collar_misalignment_angle=(0.0, 0.0),
        equilibrium_type="match_load",
        film_thickness=None,
        thermal_type="adiabatic",
        deform_type=None,
        turbulence=True,
        re_laminar=500.0,
        re_turbulent=1000.0,
        viscosity_model=None,
        hot_oil_lambda=0.8,
        inlet_temperature=None,
        inlet_profile="uniform",
        film_points=21,
        feed_type="direct",
        oil_flow_v=None,
        collar_temperature="averaged_film_temperature",
        pad_convection=None,
        housing_pressure=0.0,
        inner_pressure=0.0,
        groove_pressure=0.0,
        cavitation_pressure=0.0,
        n_radial=17,
        n_theta=21,
        mesh_grading=0.5,
        symmetric=None,
        tilt_coefficients=True,
        tehd_coefficients=False,
        tolerances=None,
        n_jobs=1,
        **kwargs,
    ):
        speed = np.atleast_1d(np.asarray(speed, dtype=float))
        imposed = equilibrium_type == "imposed_position"
        load = (
            None
            if axial_load is None
            else np.atleast_1d(np.asarray(axial_load, dtype=float))
        )
        if frequency is not None:
            frequency = np.atleast_1d(np.asarray(frequency, dtype=float))

        if "kzz" in kwargs:
            # coefficient table given (reload): no solve
            super().__init__(
                n,
                kxx=kwargs.pop("kxx", 0),
                cxx=kwargs.pop("cxx", 0),
                speed=speed,
                frequency=frequency,
                **kwargs,
            )
            self.results = self._results = None
            return

        for name, value in (
            ("pad_type", pad_type),
            ("pivot_type", pivot_type),
            ("equilibrium_type", equilibrium_type),
            ("thermal_type", thermal_type),
            ("deform_type", deform_type),
            ("feed_type", feed_type),
        ):
            _check_choice(name, value)
        if viscosity_model is not None:
            _check_choice("viscosity_model", viscosity_model)
        # counts are checked before any int(): a truncated 6.7 would pass the
        # geometry's own integer check
        for name, value, low in (
            ("n_pads", n_pads, 1),
            ("n_radial", n_radial, 2),
            ("n_theta", n_theta, 2),
            ("film_points", film_points, 3),
        ):
            if not _is_count(value, low):
                raise ValueError(
                    f"{name} must be an integer >= {low}, got {value!r}"
                    if name != "n_pads"
                    else f"n_pads must be a positive integer, got {value!r}"
                )
        if speed.ndim != 1 or speed.size == 0 or not np.all(np.isfinite(speed)):
            raise ValueError("speed must be a non-empty 1-D array of finite values")
        if np.any(speed <= 0.0):
            raise ValueError(f"speeds must be positive (rad/s), got {speed.tolist()}")
        if load is None and not imposed:
            raise ValueError('axial_load is required for equilibrium_type="match_load"')
        film = None
        if imposed:
            if film_thickness is None:
                raise ValueError(
                    'equilibrium_type="imposed_position" requires film_thickness'
                )
            film = np.atleast_1d(np.asarray(film_thickness, dtype=float))
            if film.size not in (1, speed.size) or not np.all(
                np.isfinite(film) & (film > 0.0)
            ):
                raise ValueError(
                    "film_thickness must be positive and finite, a scalar or one "
                    "value per speed"
                )
        if load is not None:
            if load.size not in (1, speed.size):
                raise ValueError(
                    f"axial_load must be a scalar or one value per speed ({speed.size}), "
                    f"got {load.size} values"
                )
            if not np.all(np.isfinite(load) & (load > 0.0)):
                raise ValueError(
                    f"axial_load must be positive and finite, got {load.tolist()}"
                )
        order = np.argsort(speed, kind="stable")
        if np.any(order != np.arange(speed.size)):
            warnings.warn(
                "speeds are not in ascending order; they are solved and tabulated "
                "sorted (loads follow their speeds)",
                UserWarning,
                stacklevel=2,
            )
            speed = speed[order]
            if load is not None and load.size > 1:
                load = load[order]
            if film is not None and film.size > 1:
                film = film[order]
        if np.any(np.diff(speed) == 0.0):
            raise ValueError("speeds must be distinct")
        if load is not None and load.size == 1:
            load = np.full(speed.size, load[0])
        if film is not None and film.size == 1:
            film = np.full(speed.size, film[0])
        if frequency is not None:
            if np.any(frequency < 0.0) or np.any(np.diff(frequency) <= 0.0):
                raise ValueError(
                    "frequency must be non-negative and strictly increasing (rad/s)"
                )
        if load_direction not in (1, -1):
            raise ValueError(f"load_direction must be +1 or -1, got {load_direction}")
        if not float(oil_supply_temperature) > 200.0:
            raise ValueError(
                f"oil_supply_temperature must be above 200 K, got {oil_supply_temperature} K"
            )
        if inlet_temperature is not None:
            t_in = np.atleast_1d(np.asarray(inlet_temperature, dtype=float))
            if t_in.size not in (1, int(n_pads)):
                raise ValueError(
                    "inlet_temperature must be a scalar or one value per pad"
                )
            if not np.all(t_in > 200.0):
                raise ValueError("inlet_temperature must be above 200 K")
        if feed_type == "flooded" and oil_flow_v is None:
            raise ValueError('feed_type="flooded" requires oil_flow_v')
        if deform_type == "mechanical_thermal" and thermal_type != "full":
            raise ValueError(
                'deform_type="mechanical_thermal" requires thermal_type="full"'
            )
        if collar_temperature == "no_heat_flux" and thermal_type != "full":
            raise ValueError(
                'collar_temperature="no_heat_flux" requires thermal_type="full"'
            )
        if not isinstance(collar_temperature, str):
            if not float(collar_temperature) > 200.0:
                raise ValueError("collar_temperature must be above 200 K")
        elif collar_temperature not in ("averaged_film_temperature", "no_heat_flux"):
            raise ValueError(
                "collar_temperature must be 'averaged_film_temperature', "
                f"'no_heat_flux' or a temperature in K, got {collar_temperature!r}"
            )
        if pad_type == "fixed":
            if pivot_type != "point":
                raise ValueError(
                    f"pivot_type={pivot_type!r} applies to tilting pads; fixed pads have no pivot"
                )
            if pivot_stiffness is not None:
                raise ValueError(
                    "pivot_stiffness applies to tilting pads; fixed pads have no pivot"
                )
        film_profile = FilmProfile.create(profile)
        if pivot_seat_radius is not None and pivot_sphere_radius is not None:
            if not pivot_seat_radius > pivot_sphere_radius:
                raise ValueError("pivot_seat_radius must exceed pivot_sphere_radius")
        if isinstance(pivot_stiffness, str) and pivot_stiffness != "hertz":
            raise ValueError(
                f"pivot_stiffness must be None, a stiffness in N/m or 'hertz', got {pivot_stiffness!r}"
            )
        if not isinstance(pivot_stiffness, str) and pivot_stiffness is not None:
            if not float(pivot_stiffness) > 0.0:
                raise ValueError("pivot_stiffness must be positive")
        if pivot_stiffness == "hertz":
            # B10: a Hertz pivot needs a radius and a load (zero gives a zero tangent)
            if pivot_sphere_radius is None or not float(pivot_sphere_radius) > 0.0:
                raise ValueError(
                    'pivot_stiffness="hertz" requires a positive pivot_sphere_radius'
                )
            if pivot_type != "point":
                raise ValueError(
                    'pivot_stiffness="hertz" is a sphere on a seat (point contact); '
                    "use a linear pivot_stiffness for a line pivot"
                )
            if imposed:
                raise ValueError(
                    'pivot_stiffness="hertz" requires a positive load '
                    '(equilibrium_type="match_load")'
                )
        if pivot_E is not None and not float(pivot_E) > 0.0:
            raise ValueError("pivot_E must be positive")
        if pivot_poisson is not None and not -1.0 < float(pivot_poisson) <= 0.5:
            raise ValueError("pivot_poisson must be in (-1, 0.5]")
        if not float(pad_density) >= 0.0:
            raise ValueError("pad_density must be non-negative")
        if not 0.0 <= re_laminar < re_turbulent:
            raise ValueError(
                "re_laminar must be non-negative and smaller than re_turbulent"
            )
        if turbulence not in (True, False):
            raise ValueError(f"turbulence must be True or False, got {turbulence!r}")
        if not 0.0 <= float(hot_oil_lambda) <= 1.0:
            raise ValueError(f"hot_oil_lambda must be in [0, 1], got {hot_oil_lambda}")
        if oil_flow_v is not None and not float(oil_flow_v) > 0.0:
            raise ValueError("oil_flow_v must be positive")
        if thermal_type == "full" and pad_thickness is None:
            raise ValueError('thermal_type="full" requires pad_thickness')
        if inlet_profile != "uniform" and thermal_type != "full":
            raise ValueError(
                f'inlet_profile={inlet_profile!r} needs thermal_type="full" (the only '
                "model with a collar wall temperature)"
            )
        if pad_thickness is not None and not float(pad_thickness) > 0.0:
            raise ValueError("pad_thickness must be positive")
        if tehd_coefficients not in (True, False):
            raise ValueError(
                f"tehd_coefficients must be True or False, got {tehd_coefficients!r}"
            )
        if tehd_coefficients and deform_type is None:
            raise ValueError("tehd_coefficients=True requires a deform_type")
        plate_options = None
        if deform_type is not None:
            if pad_thickness is None:
                raise ValueError(f"deform_type={deform_type!r} requires pad_thickness")
            plate_options = PlateOptions(
                thickness=float(pad_thickness),
                elastic_modulus=float(pad_E),
                poisson=float(pad_poisson),
                expansion=float(pad_expansion),
                patch_radius=None
                if pivot_patch_radius is None
                else float(pivot_patch_radius),
            )
        elif pivot_patch_radius is not None and not float(pivot_patch_radius) > 0.0:
            raise ValueError("pivot_patch_radius must be positive")
        if not float(pad_conductivity) > 0.0:
            raise ValueError("pad_conductivity must be positive")
        if pad_convection is not None and not float(pad_convection) > 0.0:
            raise ValueError("pad_convection must be positive")
        misalignment = np.asarray(collar_misalignment_angle, dtype=float).reshape(-1)
        if misalignment.size != 2 or not np.all(np.isfinite(misalignment)):
            raise ValueError("collar_misalignment_angle must be (alpha, beta)")
        if symmetric not in (None, True, False):
            raise ValueError(
                f"symmetric must be None, True or False, got {symmetric!r}"
            )
        if symmetric is True and np.any(misalignment != 0.0):
            raise ValueError(
                "symmetric=True needs an aligned collar; a misaligned collar loads "
                "the pads unequally (use symmetric=None or False)"
            )
        thermal_options = ThermalOptions(
            hot_oil_lambda=float(hot_oil_lambda),
            inlet_temperature=inlet_temperature,
            inlet_profile=inlet_profile,
            film_points=int(film_points),
            feed_type=feed_type,
            oil_flow_v=None if oil_flow_v is None else float(oil_flow_v),
            collar_temperature=collar_temperature,
            pad_thickness=None if pad_thickness is None else float(pad_thickness),
            pad_conductivity=float(pad_conductivity),
            pad_convection=None if pad_convection is None else float(pad_convection),
        )
        if symmetric is True and not thermal_options.uniform_inlet:
            raise ValueError(
                "symmetric=True needs the same inlet temperature on every pad "
                "(use symmetric=None or False)"
            )
        if tolerances is None:
            tolerances = Tolerances()
        elif not isinstance(tolerances, Tolerances):
            raise TypeError("tolerances must be a ross.bearings.film.Tolerances")

        if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)):
            raise TypeError(f"n_jobs must be an integer, got {n_jobs!r}")
        if not (int(n_jobs) >= 1 or int(n_jobs) == -1):
            raise ValueError(f"n_jobs must be a positive integer or -1, got {n_jobs}")

        self.axial_load = load
        self.pad_inner_radius = float(pad_inner_radius)
        self.pad_outer_radius = float(pad_outer_radius)
        self.pad_arc = float(pad_arc)
        self.n_pads = int(n_pads)
        self.lubricant = lubricant
        self.oil_supply_temperature = float(oil_supply_temperature)
        self.load_direction = int(load_direction)
        self.first_pad_angle = float(first_pad_angle)
        self.pad_type = pad_type
        self.pivot_type = pivot_type
        self.pivot_stiffness = (
            pivot_stiffness
            if pivot_stiffness is None or isinstance(pivot_stiffness, str)
            else float(pivot_stiffness)
        )
        self.pivot_sphere_radius = pivot_sphere_radius
        self.pivot_seat_radius = pivot_seat_radius
        self.pivot_E = pivot_E
        self.pivot_poisson = pivot_poisson
        self.pivot = pivot_law(
            self.pivot_stiffness,
            sphere_radius=pivot_sphere_radius,
            seat_radius=pivot_seat_radius,
            elastic_modulus=pivot_E,
            poisson=pivot_poisson,
            pad_modulus=float(pad_E),
            pad_poisson=float(pad_poisson),
        )
        self.pivot_patch_radius = (
            None if pivot_patch_radius is None else float(pivot_patch_radius)
        )
        self.pad_thickness = None if pad_thickness is None else float(pad_thickness)
        self.pad_density = float(pad_density)
        self.pad_E = float(pad_E)
        self.pad_poisson = float(pad_poisson)
        self.pad_conductivity = float(pad_conductivity)
        self.pad_expansion = float(pad_expansion)
        self.profile = film_profile
        self.collar_misalignment_angle = tuple(float(v) for v in misalignment)
        self.equilibrium_type = equilibrium_type
        self.film_thickness = film if imposed else film_thickness
        self.thermal_type = thermal_type
        self.deform_type = deform_type
        self.plate_options = plate_options
        self.turbulence = bool(turbulence)
        self.re_laminar, self.re_turbulent = float(re_laminar), float(re_turbulent)
        self.hot_oil_lambda = float(hot_oil_lambda)
        self.inlet_temperature = inlet_temperature
        self.inlet_profile = inlet_profile
        self.film_points = int(film_points)
        self.feed_type = feed_type
        self.oil_flow_v = None if oil_flow_v is None else float(oil_flow_v)
        self.collar_temperature = collar_temperature
        self.pad_convection = None if pad_convection is None else float(pad_convection)
        self.housing_pressure = float(housing_pressure)
        self.inner_pressure = float(inner_pressure)
        self.groove_pressure = float(groove_pressure)
        self.cavitation_pressure = float(cavitation_pressure)
        self.n_radial, self.n_theta = int(n_radial), int(n_theta)
        self.mesh_grading = float(mesh_grading)
        self.symmetric = (
            bool(np.all(misalignment == 0.0)) and thermal_options.uniform_inlet
            if symmetric is None
            else bool(symmetric)
        )
        self.thermal_options = thermal_options
        self.tilt_coefficients = bool(tilt_coefficients)
        self.tehd_coefficients = bool(tehd_coefficients)
        self.tolerances = tolerances
        self.n_jobs = int(n_jobs)

        self.geometry = ThrustPadGeometry(
            self.pad_inner_radius,
            self.pad_outer_radius,
            self.pad_arc,
            self.n_pads,
            pivot_radius=pivot_radius,
            pivot_angle=pivot_angle,
            first_pad_angle=self.first_pad_angle,
            load_direction=self.load_direction,
            pivot_type=self.pivot_type,
            pad_type=self.pad_type,
            profile=film_profile,
            pivot_flexible=self.pivot is not None,
            n_radial=self.n_radial,
            n_theta=self.n_theta,
            mesh_grading=self.mesh_grading,
        )
        self.pivot_radius = self.geometry.pivot_radius
        self.pivot_angle = self.geometry.pivot_angle
        if plate_options is not None:
            if plate_options.patch_radius is None and pivot_stiffness == "hertz":
                # Hertz contact radius at the mean pad load of the first speed
                plate_options = dataclasses.replace(
                    plate_options,
                    patch_radius=float(
                        self.pivot.contact_radius(load[0] / self.n_pads)
                    ),
                )
            # the support patch must fit inside the pad (before any solve)
            check_patch_radius(
                self.geometry,
                default_patch_radius(self.geometry)
                if plate_options.patch_radius is None
                else plate_options.patch_radius,
            )
        self.plate_options = plate_options
        self.pad_inertia = (
            None
            if pad_thickness is None or self.pad_type == "fixed"
            else pad_inertia(self.geometry, float(pad_thickness), float(pad_density))
        )
        self.lubricant_model, self.viscosity_model = _resolve_lubricant_model(
            lubricant, viscosity_model
        )
        if thermal_type is not None and self.lubricant_model.specific_heat is None:
            raise ValueError(
                f"thermal_type={thermal_type!r} needs the lubricant specific heat "
                "('liquid_specific_heat' in the lubricant dictionary)"
            )
        if (
            thermal_type in ("adiabatic_resolved", "full")
            and self.lubricant_model.thermal_conductivity is None
        ):
            raise ValueError(
                f"thermal_type={thermal_type!r} needs the lubricant thermal conductivity "
                "('liquid_thermal_conductivity' in the lubricant dictionary)"
            )
        self.model = ThrustModel(
            self.lubricant_model,
            thermal_type=thermal_type,
            turbulence=self.turbulence,
            re_laminar=self.re_laminar,
            re_turbulent=self.re_turbulent,
            tolerances=tolerances,
            symmetric=self.symmetric,
            thermal=thermal_options,
            deform_type=deform_type,
            plate=plate_options,
            pivot=self.pivot,
            pad_inertia=self.pad_inertia,
            tehd_coefficients=self.tehd_coefficients,
        )
        loads = [None] * speed.size if load is None else load
        films = [None] * speed.size if film is None else film
        # validates the pressures before the solve
        self._operating(speed[0], loads[0], films[0])

        initial_time = time.time()
        with blas_single_thread():
            solutions = self._solve_speeds(speed, loads, films, n_jobs=self.n_jobs)
        self.results = self._results = ThrustBearingResults.from_solutions(
            solutions,
            self.geometry,
            frequency,
            thermal_type=self.thermal_type,
            initial_time=initial_time,
            final_time=time.time(),
        )
        self.results.tilt_coefficients = self.tilt_coefficients
        self.results.warn_failures(stacklevel=3)

        # the 3 x 3 collar tables on (z, alpha, beta): kzz, czz always, the
        # tilt blocks when asked for (terms zero to 1e-12 are not emitted).
        # Only converged speeds are tabulated: a failed solve is not a
        # coefficient (its last iterate can be a cold start at another load,
        # with the wrong sign), and the interpolation would spread it onto the
        # converged neighbours. The failed points stay in ``results``.
        table_speed, rows = self._table_rows(speed)
        coefficients = collar_coefficient_tables(
            self.results.stiffness_table[rows],
            self.results.damping_table[rows],
            tilt=self.tilt_coefficients,
        )
        # above the last solved speed the tables are held at their last value:
        # kzz, czz and the tilt terms fall roughly as speed**-0.5, so a linear
        # end extrapolation crosses zero soon after the last solved speed
        # (negative stiffness and damping, spurious instability). The rule is
        # a BearingElement option, so a saved and reloaded element keeps it.
        super().__init__(
            n,
            kxx=0,
            cxx=0,
            speed=table_speed,
            frequency=frequency,
            speed_extrapolation="hold_above",
            **coefficients,
            **kwargs,
        )

    def _table_rows(self, speed):
        """Speed axis and row mask of the element tables (converged speeds).

        When no speed converged the element keeps every row (the last
        iterates, so that the failed solve can be inspected through the
        element) and warns that its coefficients are not usable.
        """
        ok = np.asarray(self.results.converged, dtype=bool)
        if ok.all():
            return speed, ok
        if not ok.any():
            warnings.warn(
                "no speed converged: the element tables hold the last iterates "
                "of the failed solves, which are not bearing coefficients (do "
                "not use this element in a rotor analysis)",
                ConvergenceWarning,
                stacklevel=4,
            )
            return speed, np.ones_like(ok)
        warnings.warn(
            f"speeds {np.round(speed[~ok], 6).tolist()} rad/s did not converge "
            "and are left out of the element coefficient tables (the tables "
            "interpolate between the converged speeds; the failed points stay in "
            "results)",
            ConvergenceWarning,
            stacklevel=4,
        )
        return speed[ok], ok

    def __getattr__(self, name):
        # plots and printed summaries of the results, reachable on the element
        results = self.__dict__.get("_results")
        if results is not None and (
            name.startswith("plot_") or name.startswith("show_")
        ):
            return getattr(results, name)
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    def _operating(self, speed, load, film=None):
        return OperatingConditions(
            speed=float(speed),
            axial_load=None if load is None else float(load),
            oil_supply_temperature=self.oil_supply_temperature,
            housing_pressure=self.housing_pressure,
            inner_pressure=self.inner_pressure,
            groove_pressure=self.groove_pressure,
            cavitation_pressure=self.cavitation_pressure,
            collar_misalignment_angle=self.collar_misalignment_angle,
            equilibrium_type=self.equilibrium_type,
            film_thickness=None if film is None else float(film),
        )

    # explicit initial (c_0, c_x, c_y) of the first cold point; None entries
    # are taken from the solver's own guess (set by ThrustPad's legacy
    # initial-position arguments)
    _initial_guess = None

    def _cold_start(self, op):
        guess = self._initial_guess
        if guess is None:
            return None
        if any(v is None for v in guess):
            default = ThrustSolver(self.geometry, op, self.model).initial_guess()
            guess = [default[i] if v is None else v for i, v in enumerate(guess)]
        guess = np.asarray(guess, dtype=float)
        film = guess.copy()
        if op.film_thickness is not None:
            film[0] = op.film_thickness  # an imposed collar film is not guessed
        if not (np.all(np.isfinite(guess)) and self.geometry.minimum_film(film) > 0.0):
            warnings.warn(
                f"the initial pad position (c_0, c_x, c_y) = {tuple(guess.tolist())} "
                "gives a film that is not positive over the pad; it is ignored",
                UserWarning,
                stacklevel=4,
            )
            return None
        return guess

    def _solve_speeds(self, speeds, loads, films, previous=None, n_jobs=1):
        """Solve each speed, warm-started from the last converged solution."""
        ops = [
            self._operating(w, W, h)
            for w, W, h in zip(speeds, loads, films, strict=True)
        ]
        initial = self._cold_start(ops[0]) if previous is None else None
        return solve_sweep(
            self.geometry,
            self.model,
            ops,
            previous=previous,
            n_jobs=n_jobs,
            initial=initial,
        )

    @check_units
    def run_operating_point(
        self, speed, axial_load=None, frequency=None, film_thickness=None
    ):
        """Solve one operating point without changing the element tables.

        Parameters
        ----------
        speed : float, pint.Quantity
            Rotor speed, rad/s.
        axial_load : float, pint.Quantity, optional
            Axial load, N (``"match_load"``). Default is the load of the
            nearest solved speed.
        frequency : array_like, pint.Quantity, optional
            Whirl-frequency axis stored with the result. Default None.
        film_thickness : float, pint.Quantity, optional
            Imposed collar film, m (``"imposed_position"``). Default is the
            film of the nearest solved speed.

        Returns
        -------
        ThrustBearingResults
            Results with one speed.
        """
        if self.results is None:
            raise ValueError(
                "this element was built from a coefficient table; no solver"
            )
        speed = float(speed)
        if not (np.isfinite(speed) and speed > 0.0):
            raise ValueError(f"speed must be positive and finite, got {speed}")
        near = int(np.argmin(np.abs(self.results.speed - speed)))
        load = film = None
        if self.equilibrium_type == "match_load":
            load = float(self.axial_load[near] if axial_load is None else axial_load)
            if not (np.isfinite(load) and load > 0.0):
                raise ValueError(f"axial_load must be positive and finite, got {load}")
        else:
            film = float(
                self.film_thickness[near] if film_thickness is None else film_thickness
            )
            if not (np.isfinite(film) and film > 0.0):
                raise ValueError(
                    f"film_thickness must be positive and finite, got {film}"
                )
        previous = (
            self.results.solutions[near] if self.results.converged[near] else None
        )
        initial_time = time.time()
        with blas_single_thread():
            sols = self._solve_speeds([speed], [load], [film], previous=previous)
        if frequency is not None:
            frequency = np.atleast_1d(np.asarray(frequency, dtype=float))
        res = ThrustBearingResults.from_solutions(
            sols,
            self.geometry,
            frequency,
            thermal_type=self.thermal_type,
            initial_time=initial_time,
            final_time=time.time(),
        )
        res.tilt_coefficients = self.tilt_coefficients
        res.warn_failures(stacklevel=3)
        return res

    @check_units
    def coefficients(self, speed, frequency=None, frozen_tilt=False):
        """Condensed collar stiffness and damping at a speed.

        At a converged speed the result equals the element tables; between
        two converged speeds the film matrices are interpolated linearly in
        speed (see :meth:`ThrustBearingResults.coefficients`, which also
        reports whether it interpolated). A speed that did not converge is
        left out, as in the element tables: there the converged neighbours
        are interpolated, with a ``ConvergenceWarning``. The element itself, which a rotor analysis
        evaluates (``K(speed)``, ``C(speed)``), interpolates its condensed
        coefficient tables with PCHIP instead, so between solved speeds the
        two differ by about the interpolation error (1-3 % half way between
        speeds 600 rpm apart in a representative case); they agree at the
        solved speeds.

        Parameters
        ----------
        speed : float, pint.Quantity
            Rotor speed, rad/s, within the solved range (a speed within a
            relative 1e-6 of a solved speed is that speed).
        frequency : float, array_like, pint.Quantity, optional
            Whirl frequencies, rad/s. Default is ``speed`` (synchronous).
        frozen_tilt : bool, optional
            If True, return the frozen-tilt values of the legacy model
            (``sum_k K5_uu,k``, ``sum_k C5_uu,k``); with a flexible pivot
            the pivot compression stays condensed (the support in series
            with the film). Default False.

        Returns
        -------
        K, C : numpy.ndarray
            ``(3, 3)`` matrices on the collar ``(z, alpha, beta)``
            (``(n_f, 3, 3)`` for an array of frequencies). Units: N/m, N/rad,
            N m/rad (``K``); N s/m, N s/rad, N m s/rad (``C``).
        """
        if self.results is None:
            raise ValueError(
                "this element was built from a coefficient table; no solution"
            )
        return self.results.coefficients(speed, frequency, frozen_tilt)

    def save(self, file):
        """Save the element as a plain coefficient-table BearingElement.

        The file holds the element tables, which have the converged speeds
        only (a reloaded element gives the same coefficients as this one,
        including the hold above the last solved speed). A ``ValueError`` is
        raised when no speed converged.

        Parameters
        ----------
        file : str or pathlib.Path
            File to write (created or updated).
        """
        res = self.results
        if res is not None and not bool(np.any(res.converged)):
            raise ValueError(
                "no speed converged; the coefficient table of a failed solve is "
                "not saved"
            )
        self.save_coefficient_table(file)


class FixedPadThrust(FluidFilmThrustBearing):
    """Fixed-geometry (taper-land, flat-land or step) fluid-film thrust bearing.

    A :class:`FluidFilmThrustBearing` with ``pad_type="fixed"``: the pads do
    not tilt and the film shape is the machined profile plus the collar
    position (and misalignment). The collar coefficients have no pad tilts to
    condense, so they do not depend on the whirl frequency (``kzz``, ``czz``
    of the incompressible film); the frozen-tilt values equal them.

    Parameters
    ----------
    n, speed, axial_load, pad_inner_radius, pad_outer_radius, pad_arc, n_pads, lubricant, oil_supply_temperature
        As in :class:`FluidFilmThrustBearing`.
    profile : str, FilmProfile, callable or array_like, optional
        ``"taper_land"`` (default, needs ``taper_depth``), ``"flat"`` (or
        ``"flat_land"``: parallel lands, which carry load only under a collar
        misalignment or at an imposed position), ``"step"`` (needs
        ``step_depth``), or any profile accepted by
        :class:`FluidFilmThrustBearing` (a ``FilmProfile``, a callable or a
        nodal array).
    taper_depth : float, pint.Quantity, optional
        Taper depth at the leading edge, m (``"taper_land"``).
    land_fraction : float, optional
        Fraction of the pad arc occupied by the land (``"taper_land"``), in
        ``[0, 1)``. Default is 0.2.
    step_depth : float, pint.Quantity, optional
        Step height, m (``"step"``).
    step_fraction : float, optional
        Fraction of the arc on the deep side of the step (``"step"``).
        Default is the optimum Rayleigh step (0.7213).
    radial_taper : bool, optional
        Planar taper whose depth grows with the radius (see
        :meth:`FilmProfile.taper_land`). Default is False (depth uniform
        along the radius).
    **kwargs : dict, optional
        Keyword arguments of :class:`FluidFilmThrustBearing` except the pivot
        arguments (``pivot_radius`` and ``pivot_angle`` only move the
        reference point of the film coefficients and moments).

    Examples
    --------
    >>> from ross.bearings.thrust import fixed_thrust_bearing_example
    >>> bearing = fixed_thrust_bearing_example()
    >>> bool(bearing.results.converged.all())
    True
    >>> round(float(bearing.results.h_min[0]) * 1e6, 1)
    50.7
    """

    @check_units
    def __init__(
        self,
        n,
        speed,
        axial_load,
        pad_inner_radius,
        pad_outer_radius,
        pad_arc,
        n_pads,
        lubricant,
        oil_supply_temperature,
        *,
        profile="taper_land",
        taper_depth=None,
        land_fraction=0.2,
        step_depth=None,
        step_fraction=None,
        radial_taper=False,
        **kwargs,
    ):
        if kwargs.get("pad_type", "fixed") != "fixed":
            raise ValueError(
                "FixedPadThrust has fixed pads; use FluidFilmThrustBearing for tilting pads"
            )
        kwargs.pop("pad_type", None)
        for name in (
            "pivot_type",
            "pivot_stiffness",
            "pivot_sphere_radius",
            "pivot_seat_radius",
            "pivot_E",
            "pivot_poisson",
        ):
            if name in kwargs:
                raise TypeError(
                    f"FixedPadThrust has no pivot; {name!r} is not an argument"
                )
        self.taper_depth = taper_depth
        self.land_fraction = land_fraction
        self.step_depth = step_depth
        self.step_fraction = step_fraction
        self.radial_taper = bool(radial_taper)
        if "kzz" in kwargs:
            film_profile = None  # coefficient table given (reload): no solve
        else:
            film_profile = self._build_profile(
                profile,
                taper_depth,
                land_fraction,
                step_depth,
                step_fraction,
                radial_taper,
            )
        super().__init__(
            n,
            speed,
            axial_load,
            pad_inner_radius,
            pad_outer_radius,
            pad_arc,
            n_pads,
            lubricant,
            oil_supply_temperature,
            pad_type="fixed",
            profile=film_profile,
            **kwargs,
        )

    @staticmethod
    def _build_profile(
        profile, taper_depth, land_fraction, step_depth, step_fraction, radial_taper
    ):
        if isinstance(profile, str):
            if profile == "taper_land":
                if step_depth is not None or step_fraction is not None:
                    raise ValueError(
                        'step_depth and step_fraction apply to profile="step"'
                    )
                if taper_depth is None:
                    raise ValueError('profile="taper_land" requires taper_depth')
                return FilmProfile.taper_land(taper_depth, land_fraction, radial_taper)
            if profile == "step":
                if taper_depth is not None or radial_taper:
                    raise ValueError(
                        'taper_depth and radial_taper apply to profile="taper_land"'
                    )
                if step_depth is None:
                    raise ValueError('profile="step" requires step_depth')
                return FilmProfile.step(step_depth, step_fraction)
            if profile in ("flat", "flat_land"):
                if (
                    any(v is not None for v in (taper_depth, step_depth, step_fraction))
                    or radial_taper
                ):
                    raise ValueError(
                        f"profile={profile!r} takes no taper or step parameters"
                    )
                return None
            raise ValueError(
                "profile must be 'taper_land', 'flat', 'flat_land', 'step', a FilmProfile, "
                f"a callable or a nodal array, got {profile!r}"
            )
        if (
            any(v is not None for v in (taper_depth, step_depth, step_fraction))
            or radial_taper
        ):
            raise ValueError(
                "taper_depth, step_depth, step_fraction and radial_taper apply to the "
                "string profiles; a FilmProfile carries its own parameters"
            )
        return profile


# legacy ThrustPad arguments retired with the legacy solver (DeprecationWarning
# for one minor release, then removed): name -> what replaces it
_RETIRED_THRUST_PAD_ARGUMENTS = {
    "equilibrium_position_mode": (
        'equilibrium_type ("calculate" -> "match_load", "imposed" -> "imposed_position")'
    ),
    "radial_inclination_angle": "nothing (it was an initial guess of the pad pitch)",
    "circumferential_inclination_angle": "nothing (it was an initial guess of the pad roll)",
    "initial_film_thickness": (
        'nothing in "calculate" mode (initial guess); film_thickness with '
        'equilibrium_type="imposed_position"'
    ),
    "tolerance_force_moment": "tolerances (ross.bearings.film.Tolerances)",
    "residual_force_moment": "nothing (the equilibrium is solved by Newton's method)",
    "model_type": "thermal_type",
}
_EQUILIBRIUM_POSITION_MODES = {"calculate": "match_load", "imposed": "imposed_position"}


def _pad0(results, name):
    """Field ``name`` of pad 0 per speed (legacy ThrustPad layout), or None."""
    fields = results.fields or {}
    if name not in fields:
        return None
    return [np.asarray(f)[results._slot(0)] for f in fields[name]]


def _last(values):
    return None if values is None else values[-1]


def _lubricant_properties(bearing):
    """3.0 ``lubricant_properties``: the property dictionary (None for a Lubricant)."""
    lub = bearing.lubricant
    return lubricant_data(lub, ()) if isinstance(lub, (str, dict)) else None


# 3.0 ThrustPad outputs: name -> (value from the bearing and its results,
# replacement named in the DeprecationWarning)
_LEGACY_ATTRIBUTES = {
    "pivot_film_thickness": (
        lambda b, r: float(r.h_pivot[-1]),
        "results.h_pivot[-1] (m)",
    ),
    "pivot_film_thicknesses": (
        lambda b, r: list(r.h_pivot),
        "results.h_pivot (m, one value per speed)",
    ),
    "min_thickness": (lambda b, r: float(r.h_min[-1]), "results.h_min[-1] (m)"),
    "min_thicknesses": (lambda b, r: list(r.h_min), "results.h_min (m)"),
    "max_thickness": (
        lambda b, r: float(np.max(_pad0(r, "film_thickness")[-1])),
        'results.fields["film_thickness"] (m)',
    ),
    "max_thicknesses": (
        lambda b, r: [float(np.max(h)) for h in _pad0(r, "film_thickness")],
        'results.fields["film_thickness"] (m)',
    ),
    "pressure_field_dimensional": (
        lambda b, r: _last(_pad0(r, "pressure")),
        'results.fields["pressure"] (Pa; speed, solved pad, radius, theta)',
    ),
    "pressure_fields": (
        lambda b, r: _pad0(r, "pressure"),
        'results.fields["pressure"] (Pa; speed, solved pad, radius, theta)',
    ),
    "temperature_field": (
        lambda b, r: _last(_pad0(r, "film_temperature")),
        'results.fields["film_temperature"] (now in K, not degC)',
    ),
    "temperature_fields": (
        lambda b, r: _pad0(r, "film_temperature"),
        'results.fields["film_temperature"] (now in K, not degC)',
    ),
    "viscosity_field": (
        lambda b, r: _last(_pad0(r, "viscosity")),
        'results.fields["viscosity"] (Pa*s)',
    ),
    "speed_range": (lambda b, r: r.speed.copy(), "results.speed (rad/s)"),
    "initial_time": (lambda b, r: r.initial_time, "results.initial_time"),
    "final_time": (lambda b, r: r.final_time, "results.final_time"),
    "reference_temperature": (
        lambda b, r: b.oil_supply_temperature,
        "oil_supply_temperature (now in K, not degC)",
    ),
    "lubricant_properties": (
        lambda b, r: _lubricant_properties(b),
        "lubricant_model (a ross.bearings.film.Lubricant)",
    ),
}

# 3.0 ThrustPad internals with no counterpart in the new model
_REMOVED_ATTRIBUTES = {
    "run_thermo_hydro_dynamic": "the bearing is solved at construction",
    "solve_fields": "run_operating_point(speed) solves one more point",
    "optimization_history": (
        "see results.show_convergence() and results.solutions[i].records"
    ),
    "film_thickness_center_array": 'see results.fields["film_thickness"]',
    "rp": "see pivot_radius",
    "theta_pad": "see pivot_angle / pad_arc",
    "radius_array": 'see results.fields["radius"]',
    "theta_array": 'see results.fields["theta"]',
}


class ThrustPad(FluidFilmThrustBearing):
    """Tilting-pad thrust bearing.

    A :class:`FluidFilmThrustBearing` with tilting pads (``pad_type="tilting"``)
    that keeps the name and the positional argument order of the legacy
    ``ThrustPad`` class: ``n, pad_inner_radius, pad_outer_radius,
    pad_pivot_radius, pad_arc, pivot_angle, oil_supply_temperature, lubricant,
    n_pads, n_theta, n_radial, speed``; every other argument is keyword-only.

    Each pad is solved with the finite-element Reynolds core of
    :mod:`ross.bearings.film` (discrete Swift-Stieber cavitation, Newton
    equilibrium of the pad pitch and roll and of the collar position for the
    axial load). By default the film energy is adiabatic with hot-oil
    carry-over between pads (:cite:`ettles1969`), the film turbulent where the
    local Reynolds number exceeds ``re_laminar`` and the pads rigid; the pad
    tilts are condensed at the whirl frequency (:cite:`lund1964`), and the
    element passes ``kzz``, ``czz`` and the collar tilt coefficients
    (``kaa``, ``kbb``, ``caa``, ``cbb``, ...) to the rotor. See
    :class:`FluidFilmThrustBearing` for the models (full THD, TEHD, flexible
    pivots), :cite:`heinrichson2007` and :cite:`heinrichson2007influence` for
    the formulation and validation case, and :cite:`barbosa2023` for the film
    map of the legacy model.

    The legacy solver knobs are retired: ``equilibrium_position_mode``,
    ``radial_inclination_angle``, ``circumferential_inclination_angle``,
    ``initial_film_thickness``, ``tolerance_force_moment``,
    ``residual_force_moment`` and ``model_type`` are accepted as keywords
    with a ``DeprecationWarning`` for one minor release:
    ``equilibrium_position_mode="calculate"`` is
    ``equilibrium_type="match_load"``; ``"imposed"`` is
    ``equilibrium_type="imposed_position"`` with
    ``film_thickness=initial_film_thickness``; otherwise the inclination
    angles and the film thickness only start the first Newton solve (pitch
    ``c_x = radial_inclination_angle``, roll
    ``c_y = -circumferential_inclination_angle``); the other three are
    ignored.

    Parameters
    ----------
    n : int
        Node of the collar.
    pad_inner_radius, pad_outer_radius : float, pint.Quantity
        Pad radii, m.
    pad_pivot_radius : float, pint.Quantity
        Pivot radius, m.
    pad_arc : float, pint.Quantity
        Pad angle, rad.
    pivot_angle : float, pint.Quantity
        Pivot angle from the pad leading edge, rad.
    oil_supply_temperature : float, pint.Quantity
        Oil supply temperature, K.
    lubricant : str, dict or Lubricant
        Name in ``ross.bearings.lubricants.lubricants_dict`` (``"ISOVG32"``,
        ``"ISOVG46"``, ``"ISOVG68"``), a dictionary in that format, or a
        :class:`ross.bearings.film.Lubricant`.
    n_pads : int
        Number of pads.
    n_theta, n_radial : int
        Mesh elements per pad along the arc and the radius (the film mesh has
        ``n_theta + 1`` by ``n_radial + 1`` nodes, graded toward the pad
        edges). 20 and 16 give the default mesh of
        :class:`FluidFilmThrustBearing` (whose ``n_theta``, ``n_radial``
        count nodes). The attributes keep the element counts.
    speed : array_like, pint.Quantity
        Rotor speeds, rad/s.
    axial_load : float or array_like, pint.Quantity
        Axial load, N: a scalar or one value per speed. Required unless
        ``equilibrium_type="imposed_position"``.
    frequency : array_like, pint.Quantity, optional
        Whirl-frequency axis, rad/s. None (default) gives a synchronous 1-D
        speed table; an array gives a 2-D (speed, frequency) table.
    equilibrium_position_mode, radial_inclination_angle, circumferential_inclination_angle, initial_film_thickness, tolerance_force_moment, residual_force_moment, model_type : optional
        Deprecated (see above). Default None (not given).
    **kwargs : dict, optional
        Keyword arguments of :class:`FluidFilmThrustBearing` (model flags,
        pivot and pad properties, ...) and of :class:`~ross.BearingElement`
        (``tag``, ``scale_factor``, ``color``, ``n_link``).

    References
    ----------
    .. bibliography::
        :filter: docname in docnames

    Examples
    --------
    >>> from ross.bearings.thrust import ThrustPad
    >>> from ross.units import Q_
    >>> bearing = ThrustPad(
    ...     1,
    ...     Q_(1150, "mm"), Q_(1725, "mm"), Q_(1442.5, "mm"),
    ...     Q_(26, "deg"), Q_(15, "deg"),
    ...     Q_(40, "degC"), "ISOVG68",
    ...     12, 20, 16,
    ...     Q_([90], "RPM"),
    ...     axial_load=13.32e6,
    ... )
    >>> bool(bearing.results.converged.all())
    True
    >>> round(float(bearing.results.h_min[0]) * 1e6, 1)  # minimum film, um
    48.1
    """

    @check_units
    def __init__(
        self,
        n,
        pad_inner_radius,
        pad_outer_radius,
        pad_pivot_radius,
        pad_arc,
        pivot_angle,
        oil_supply_temperature,
        lubricant,
        n_pads,
        n_theta,
        n_radial,
        speed,
        *,
        axial_load=None,
        frequency=None,
        equilibrium_position_mode=None,
        radial_inclination_angle=None,
        circumferential_inclination_angle=None,
        initial_film_thickness=None,
        tolerance_force_moment=None,
        residual_force_moment=None,
        model_type=None,
        **kwargs,
    ):
        if "pivot_radius" in kwargs:
            raise TypeError("ThrustPad takes the pivot radius as pad_pivot_radius")
        if kwargs.pop("pad_type", "tilting") != "tilting":
            raise ValueError(
                "ThrustPad has tilting pads; use FixedPadThrust for fixed-geometry pads"
            )
        mesh = {}
        for name, value in (("n_theta", n_theta), ("n_radial", n_radial)):
            if isinstance(value, bool) or int(value) != value or int(value) < 2:
                raise ValueError(
                    f"{name} (mesh elements) must be an integer >= 2, got {value!r}"
                )
            mesh[name] = int(value) + 1

        retired = {
            "equilibrium_position_mode": equilibrium_position_mode,
            "radial_inclination_angle": radial_inclination_angle,
            "circumferential_inclination_angle": circumferential_inclination_angle,
            "initial_film_thickness": initial_film_thickness,
            "tolerance_force_moment": tolerance_force_moment,
            "residual_force_moment": residual_force_moment,
            "model_type": model_type,
        }
        for name, value in retired.items():
            if value is not None:
                warnings.warn(
                    f"ThrustPad argument {name!r} is deprecated and will be removed in a "
                    f"future release; use {_RETIRED_THRUST_PAD_ARGUMENTS[name]}",
                    DeprecationWarning,
                    stacklevel=3,
                )
        if model_type is not None and model_type != "thermo_hydro_dynamic":
            raise ValueError(
                f"model_type must be 'thermo_hydro_dynamic', got {model_type!r}"
            )
        if equilibrium_position_mode is not None:
            if equilibrium_position_mode not in _EQUILIBRIUM_POSITION_MODES:
                raise ValueError(
                    "equilibrium_position_mode must be one of "
                    f"{list(_EQUILIBRIUM_POSITION_MODES)}, got {equilibrium_position_mode!r}"
                )
            if "equilibrium_type" in kwargs:
                raise TypeError(
                    "give equilibrium_type or equilibrium_position_mode, not both"
                )
            kwargs["equilibrium_type"] = _EQUILIBRIUM_POSITION_MODES[
                equilibrium_position_mode
            ]
        imposed = kwargs.get("equilibrium_type", "match_load") == "imposed_position"
        if imposed and equilibrium_position_mode is not None:
            if "film_thickness" in kwargs:
                raise TypeError(
                    "give film_thickness or initial_film_thickness, not both"
                )
            if initial_film_thickness is None:
                raise ValueError(
                    'equilibrium_position_mode="imposed" requires initial_film_thickness '
                    "(the imposed film at the pivot)"
                )
            kwargs["film_thickness"] = initial_film_thickness
        # the legacy initial position starts the first Newton solve only
        # (c_x = a_r, c_y = -a_s); the film of an imposed position is fixed
        if any(
            v is not None
            for v in (radial_inclination_angle, circumferential_inclination_angle)
        ) or (initial_film_thickness is not None and not imposed):
            self._initial_guess = (
                None if imposed else initial_film_thickness,
                radial_inclination_angle,
                None
                if circumferential_inclination_angle is None
                else -float(circumferential_inclination_angle),
            )
        if (
            tolerance_force_moment is not None
            and not float(tolerance_force_moment) > 0.0
        ):
            raise ValueError("tolerance_force_moment must be positive")

        self.pad_pivot_radius = float(pad_pivot_radius)
        super().__init__(
            n,
            speed,
            axial_load,
            pad_inner_radius,
            pad_outer_radius,
            pad_arc,
            n_pads,
            lubricant,
            oil_supply_temperature,
            frequency=frequency,
            pad_type="tilting",
            pivot_radius=pad_pivot_radius,
            pivot_angle=pivot_angle,
            **mesh,
            **kwargs,
        )
        # the stored counts keep the meaning of the constructor arguments
        # (mesh elements, as in the legacy ThrustPad); the node counts are
        # ``self.geometry.n_theta``, ``self.geometry.n_radial``
        self.n_theta, self.n_radial = mesh["n_theta"] - 1, mesh["n_radial"] - 1

    def __getattr__(self, name):
        # the 3.0 outputs, with a DeprecationWarning naming the replacement
        legacy = _LEGACY_ATTRIBUTES.get(name)
        results = self.__dict__.get("_results")
        if legacy is not None and results is not None:
            value, replacement = legacy
            warnings.warn(
                f"ThrustPad.{name} is deprecated and will be removed in a future "
                f"release; use {replacement}",
                DeprecationWarning,
                stacklevel=2,
            )
            return value(self, results)
        if name in _REMOVED_ATTRIBUTES:
            raise AttributeError(
                f"ThrustPad.{name} was removed with the legacy solver "
                f"({_REMOVED_ATTRIBUTES[name]})"
            )
        return super().__getattr__(name)

    def coefficients(self, speed=None, frequency=None, frozen_tilt=False):
        """Condensed collar stiffness and damping at a speed.

        As :meth:`FluidFilmThrustBearing.coefficients`. The legacy call
        without ``speed`` is deprecated: it returns ``kzz``, ``czz`` (floats,
        N/m and N s/m) at the last solved speed, with a ``DeprecationWarning``.
        """
        if speed is None and frequency is None and not frozen_tilt:
            warnings.warn(
                "ThrustPad.coefficients() without a speed is deprecated and will "
                "be removed in a future release; use coefficients(speed) (3 x 3 "
                "collar matrices) or the kzz, czz tables",
                DeprecationWarning,
                stacklevel=2,
            )
            K, C = super().coefficients(self.results.speed[-1])
            return float(K[0, 0]), float(C[0, 0])
        return super().coefficients(speed, frequency, frozen_tilt)


def thrust_bearing_example():
    """Tilting-pad thrust bearing with the case G geometry, isoviscous.

    Glavatskikh (2001) bearing as in Heinrichson (2007), Tables 3.1-3.2:
    6 pads of 50 deg, radii 57.15 / 114.3 mm, pivot at 60 % of the arc on the
    mid radius, 52,265 N at 1500 rpm, oil supplied at 40 degC (mu 39.0 mPa s at
    40 degC, 5.4 mPa s at 100 degC, rho 855 kg/m^3, Walther law). The example runs
    it isoviscous at the supply temperature (``thermal_type=None``,
    ``turbulence=False``).

    Returns
    -------
    FluidFilmThrustBearing
        The bearing at node 0.

    Examples
    --------
    >>> bearing = thrust_bearing_example()
    >>> bearing.n_pads
    6
    """
    oil = {
        "liquid_viscosity1": 0.039,
        "temperature1": 313.15,
        "liquid_viscosity2": 0.0054,
        "temperature2": 373.15,
        "liquid_density": 855.0,
        "liquid_specific_heat": 2090.0,
        "liquid_thermal_conductivity": 0.13,
    }
    return FluidFilmThrustBearing(
        n=0,
        speed=Q_([1500.0], "RPM"),
        axial_load=52265.0,
        pad_inner_radius=Q_(57.15, "mm"),
        pad_outer_radius=Q_(114.3, "mm"),
        pad_arc=Q_(50.0, "deg"),
        n_pads=6,
        lubricant=oil,
        oil_supply_temperature=Q_(40.0, "degC"),
        pivot_angle=Q_(30.0, "deg"),
        thermal_type=None,
        turbulence=False,
    )


def fixed_thrust_bearing_example():
    """Taper-land thrust bearing on the case G pad geometry, isoviscous.

    6 fixed pads of 50 deg, radii 57.15 / 114.3 mm, taper depth 50 um at the
    leading edge over 80 % of the arc, then a land; 50 kN at 3000 rpm; the case G
    oil at its 40 degC supply temperature (mu 39.0 mPa s).

    Returns
    -------
    FixedPadThrust
        The bearing at node 0.

    Examples
    --------
    >>> bearing = fixed_thrust_bearing_example()
    >>> bearing.pad_type, bearing.n_pads
    ('fixed', 6)
    """
    oil = {
        "liquid_viscosity1": 0.039,
        "temperature1": 313.15,
        "liquid_viscosity2": 0.0054,
        "temperature2": 373.15,
        "liquid_density": 855.0,
        "liquid_specific_heat": 2090.0,
        "liquid_thermal_conductivity": 0.13,
    }
    return FixedPadThrust(
        n=0,
        speed=Q_([3000.0], "RPM"),
        axial_load=50e3,
        pad_inner_radius=Q_(57.15, "mm"),
        pad_outer_radius=Q_(114.3, "mm"),
        pad_arc=Q_(50.0, "deg"),
        n_pads=6,
        lubricant=oil,
        oil_supply_temperature=Q_(40.0, "degC"),
        profile="taper_land",
        taper_depth=Q_(50.0, "um"),
        land_fraction=0.2,
        thermal_type=None,
        turbulence=False,
    )


def thrust_pad_example():
    """Tilting-pad thrust bearing example (12 pads, 90 rpm, 13.32 MN).

    A large vertical-machine thrust bearing: 12 tilting pads of 26 deg, radii
    1150 / 1725 mm, point pivots at 15 deg from the leading edge on the
    1442.5 mm radius, ISO VG68 supplied at 40 degC, 13.32 MN at 90 rpm, the
    default film mesh (21 x 17 nodes per pad) and the default model
    (adiabatic, hot-oil carry-over 0.8, turbulence where it applies, rigid
    pads).

    Returns
    -------
    ThrustPad
        The bearing at node 1.

    Examples
    --------
    >>> from ross.bearings.thrust import thrust_pad_example
    >>> bearing = thrust_pad_example()
    >>> bearing.n_pads, bearing.thermal_type
    (12, 'adiabatic')
    """
    return ThrustPad(
        n=1,
        pad_inner_radius=Q_(1150, "mm"),
        pad_outer_radius=Q_(1725, "mm"),
        pad_pivot_radius=Q_(1442.5, "mm"),
        pad_arc=Q_(26, "deg"),
        pivot_angle=Q_(15, "deg"),
        oil_supply_temperature=Q_(40, "degC"),
        lubricant="ISOVG68",
        n_pads=12,
        n_theta=20,
        n_radial=16,
        speed=Q_([90], "RPM"),
        axial_load=13.32e6,
    )
