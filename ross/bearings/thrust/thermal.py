"""Thermal models of the thrust bearing: feed, mixing, adiabatic and full THD.

``thermal_type=None`` (isoviscous): the film is at the supply temperature;
the power loss and the edge flows are still computed from the film
(:func:`isothermal_state`).

``thermal_type="adiabatic"`` (:func:`adiabatic_point`): the film-averaged
energy equation ``rho c_p q . grad T = Phi`` on each pad
(:func:`ross.bearings.film.energy.solve_adiabatic`), with no heat exchange
with the pad or the collar. The thermal state is the vector

    x = (T_1, ..., T_n, T_in,1, ..., T_in,n, T_bath)

of the nodal film temperatures and the leading-edge inlet temperature of the
solved pads, and the bath temperature. One map evaluation ``g(x)``:

1. viscosity of every node from its temperature;
2. equilibrium (warm-started Newton at frozen viscosity; when the warm start
   fails, one retry from the cold initial guess), which fixes the flows and
   the power loss ``P``; with turbulence, the equilibrium includes the fixed
   point of the cross-film turbulence factors at this viscosity and density
   (:meth:`~ross.bearings.thrust.solver.ThrustSolver._film_equilibrium`), and
   the flows, shear power and dissipation use the turbulent ``F0``, ``F2`` and
   ``h - F1/F0``;
3. fresh-oil temperature: the supply temperature (``feed_type="direct"``) or
   the bath temperature ``T_bath = T_supply + P / (rho c_p Q_supply)``
   (``feed_type="flooded"``, Heinrichson 2007 eq. 2.19, ``rho c_p`` at the
   supply temperature, ``Q_supply = oil_flow_v``);
4. energy solve per pad: ``T = T_in,k`` on the inflow nodes of the leading
   edge, fresh oil at ``T_fresh`` through the other inflow nodes (radial
   edges; a weak, flux-weighted condition, see
   :func:`ross.bearings.film.energy.adiabatic_responses`), natural outflow,
   ``rho c_p`` from the current temperature;
5. pad inlet temperatures from the hot-oil carry-over mixing (Ettles 1969,
   :mod:`ross.bearings.film.mixing`, the rule of the journal engine): the fraction
   ``hot_oil_lambda`` of the upstream pad's trailing-edge flow at its bulk
   outlet temperature, mixed with fresh oil; in symmetric mode the upstream pad
   is the pad itself. ``inlet_temperature`` overrides the mixing (leading edge
   only).

At a frozen flow and ``rho c_p`` the energy equation is linear in its inflow
temperatures (:func:`ross.bearings.film.energy.adiabatic_responses`), so steps
4 and 5 are solved together exactly: the trailing-edge bulk temperature of each
pad is ``a + b T_in + c T_fresh`` and the mixing is a small cyclic linear
system in the inlet temperatures. The inlet and bath temperatures of ``g(x)``
are therefore consistent with its fields and its power loss, and the outer
iteration only has to resolve the viscosity-temperature coupling.

The fixed point is accelerated by Anderson(3) with a relaxed Picard fallback
(:func:`ross.bearings.film.loops.anderson_fixed_point`), at most
``thermal_max_iterations`` evaluations, tolerance ``thermal_atol`` (K) on every
entry of ``x``. The Anderson step is safeguarded: the mixed iterate stays within
``anderson_step_limit`` (0.5) residuals of ``g(x)``, because the first steps
from the supply temperature are large (tens of K) and an unlimited
extrapolation of the strongly nonlinear viscosity law can land on another
fixed point. In a sweep, a point warm-started from the previous speed also
starts with that point's Anderson secant columns
(``state.extras["anderson_history"]``). The reported state is the last evaluation: the equilibrium and
the viscosity of ``x`` and the temperature fields ``g(x)``, which take exactly
the reported inlet and fresh-oil temperatures on the inflow nodes. If an
evaluation fails (the equilibrium does not converge even from the cold start),
the loop stops and the last good evaluation is reported, flagged as not
converged (reason ``"thermal_map_failed"``).

``thermal_type="full"`` (:func:`full_point`): the film temperature is
resolved across the film and marched along the motion
(:class:`ross.bearings.film.energy.MarchedSystem`), the viscosity varies across
the film (:class:`ross.bearings.film.columns.ColumnFilm` in the Reynolds
equation), the pad conducts heat (:class:`~ross.bearings.thrust.conduction.PadConduction`,
the film mesh extruded through ``pad_thickness``) and loses it to the bath by
convection from its free faces (:func:`pad_convection_coefficients`:
Ettles-Anderson back face, twice that on the leading and trailing faces, a
laminar boundary layer on the radial faces, Heinrichson 2007 eqs. 2.17-2.18,
oil properties at the bath temperature), and the moving surface is at the
collar temperature. The film-pad interface (temperature and heat flux
continuous) is iterated at frozen flow with a Robin condition on the pad side
(coefficient ``FILM_ROBIN_FACTOR`` times the film conductance across the film):
a split with the Dirichlet condition on the film side diverges, because the
film conducts several times better than the pad (k/h against about
``1/(t/k_pad + 1/H)``); see :func:`full_point`. The leading-edge inflow is
uniform across the film at the inlet temperature, or, with
``inlet_profile="parabolic"``, Heinrichson's (2007, eq. 2.26) profile from a
colder pad side to the collar temperature with the same mixing-cup mean
(:meth:`ross.bearings.film.energy.MarchedSystem.parabolic_inlet`).

``thermal_type="adiabatic_resolved"`` (:func:`adiabatic_resolved_point`): the
film of the full model, marched and with the viscosity varying across the film,
but with both walls adiabatic and no pad or collar solve: the adiabatic model
without its film average. Carry-over and feed are those of the other models; the
leading-edge inflow is uniform across the film.

Collar temperature: ``"averaged_film_temperature"`` is the area-weighted mean
(cross-film-mean) film temperature over the pads (the grooves excluded); a
number is used as given; ``"no_heat_flux"`` (full model only) makes the net
heat flux from the films into the collar zero. In the two adiabatic models the
collar temperature is an output only; in the full model it is the temperature
of the moving wall.

Pad deflection (TEHD, ``deform_type``): the deflection of every solved pad
is appended to the fixed-point vector of either model
(:class:`~ross.bearings.thrust.plate.DeflectionCoupling`, entries scaled so
that the loop tolerance means ``deformation_rtol`` of the initial pivot film);
each evaluation solves the equilibrium with the deflection of ``x`` frozen in
the film (and, in the full model, in the marched energy) and returns the
deflection of its pressure (``"mechanical"``) and of its pad temperature field
(``"mechanical_thermal"``); the deflection entries are under-relaxed by the
ramp 0.25, 0.5 over the first two iterations when they start
from zero; a point warm-started from the deflections of a neighbouring point
(a sweep) needs no ramp.

Flows are the consistent boundary flows of the Reynolds solution
(:func:`ross.bearings.film.energy.film_flow`), outflow positive. Corner nodes
count to the leading and trailing edges. The required supply flow is the fresh
oil that enters the films (leading-edge inflow not covered by the carry-over,
plus the inflow through the other edges); the carry-over flow is
``sum_k min(lambda Q_trailing,k-1, Q_leading,k)``.
"""

import weakref
from dataclasses import dataclass, field

import numpy as np

from ross.bearings.film.columns import ColumnFilm, eddy_viscosity_profile
from ross.bearings.film.energy import (
    MarchedSystem,
    WallCondition,
    adiabatic_responses,
    cross_film_points,
    edge_flows,
    edge_masks,
    film_flow,
)
from ross.bearings.film.loops import anderson_fixed_point
from ross.bearings.film.mixing import carryover_flows, carryover_weights, upstream_pads
from ross.bearings.thrust.conduction import PadConduction

__all__ = [
    "THERMAL_TYPES",
    "FEED_TYPES",
    "ThermalOptions",
    "PadThermal",
    "ThermalState",
    "pad_thermal",
    "mixed_inlet_temperatures",
    "isothermal_state",
    "adiabatic_point",
    "adiabatic_resolved_point",
    "back_face_coefficient",
    "radial_face_coefficient",
    "pad_convection_coefficients",
    "pad_conduction",
    "full_point",
]

#: Thermal models of the thrust bearing.
THERMAL_TYPES = (None, "adiabatic", "adiabatic_resolved", "full")
#: Fresh-oil feed models.
FEED_TYPES = ("direct", "flooded")
#: Cross-film profiles of the leading-edge inflow (full model).
INLET_PROFILES = ("uniform", "parabolic")
_EDGES = ("inner", "outer", "leading", "trailing")


@dataclass(frozen=True)
class ThermalOptions:
    """Feed, mixing and collar options of the thermal models.

    Parameters
    ----------
    hot_oil_lambda : float, optional
        Carried-over fraction of the trailing-edge flow, in ``[0, 1]``.
        Default is 0.8 (Ettles 1969).
    inlet_temperature : float or array_like, optional
        Leading-edge inlet temperature, K, a scalar or one value per pad; it
        overrides the carry-over mixing. Default None (mixing).
    feed_type : str, optional
        ``"direct"`` (default): fresh oil at the supply temperature;
        ``"flooded"``: fresh oil at the bath temperature.
    oil_flow_v : float, optional
        Total supply flow, m^3/s (required for ``"flooded"``).
    collar_temperature : str or float, optional
        ``"averaged_film_temperature"`` (default), ``"no_heat_flux"`` (full
        model only) or a temperature, K.
    pad_thickness : float, optional
        Pad thickness, m (required by the full model).
    pad_conductivity : float, optional
        Pad thermal conductivity, W/(m K). Default is 50.
    pad_convection : float, optional
        Convection coefficient of every free pad face, W/(m^2 K). Default
        None: the Ettles-Anderson and boundary-layer correlations
        (:func:`pad_convection_coefficients`).
    pad_layers : int, optional
        Element layers through the pad thickness (full model). Default is 8.
    film_points : int, optional
        Cross-film points of the marched film energy (full and
        ``"adiabatic_resolved"`` models). Default is 21.
    inlet_profile : str, optional
        Cross-film profile of the leading-edge inflow of the full model:
        ``"uniform"`` (default) at the inlet temperature, or ``"parabolic"``
        (Heinrichson 2007 eq. 2.26), ``T_c - dT (1 - eta^2)`` from the pad
        (``eta = 0``) to the collar temperature ``T_c``, with the mixing-cup
        mean at the inlet temperature
        (:meth:`~ross.bearings.film.energy.MarchedSystem.parabolic_inlet`).

    Examples
    --------
    >>> ThermalOptions(inlet_temperature=323.65).uniform_inlet
    True
    """

    hot_oil_lambda: float = 0.8
    inlet_temperature: object = None
    feed_type: str = "direct"
    oil_flow_v: object = None
    collar_temperature: object = "averaged_film_temperature"
    pad_thickness: object = None
    pad_conductivity: float = 50.0
    pad_convection: object = None
    pad_layers: int = 8
    film_points: int = 21
    inlet_profile: str = "uniform"

    def __post_init__(self):
        if not 0.0 <= float(self.hot_oil_lambda) <= 1.0:
            raise ValueError(
                f"hot_oil_lambda must be in [0, 1], got {self.hot_oil_lambda}"
            )
        if self.feed_type not in FEED_TYPES:
            raise ValueError(
                f"feed_type must be one of {list(FEED_TYPES)}, got {self.feed_type!r}"
            )
        if self.feed_type == "flooded":
            if self.oil_flow_v is None or not float(self.oil_flow_v) > 0.0:
                raise ValueError('feed_type="flooded" requires a positive oil_flow_v')
        if self.inlet_temperature is not None:
            t = np.atleast_1d(np.asarray(self.inlet_temperature, dtype=float))
            if t.ndim != 1 or not np.all(t > 200.0):
                raise ValueError(
                    "inlet_temperature must be above 200 K (scalar or one per pad)"
                )
            object.__setattr__(self, "inlet_temperature", t)
        if isinstance(self.collar_temperature, str):
            if self.collar_temperature not in (
                "averaged_film_temperature",
                "no_heat_flux",
            ):
                raise ValueError(
                    "collar_temperature must be 'averaged_film_temperature', 'no_heat_flux' "
                    f"or a temperature in K, got {self.collar_temperature!r}"
                )
        elif not float(self.collar_temperature) > 200.0:
            raise ValueError("collar_temperature must be above 200 K")
        if self.pad_thickness is not None and not float(self.pad_thickness) > 0.0:
            raise ValueError("pad_thickness must be positive")
        if not float(self.pad_conductivity) > 0.0:
            raise ValueError("pad_conductivity must be positive")
        if self.pad_convection is not None and not float(self.pad_convection) > 0.0:
            raise ValueError("pad_convection must be positive")
        if int(self.pad_layers) < 1:
            raise ValueError("pad_layers must be at least 1")
        if int(self.film_points) < 3:
            raise ValueError("film_points must be at least 3")
        if self.inlet_profile not in INLET_PROFILES:
            raise ValueError(
                f"inlet_profile must be one of {list(INLET_PROFILES)}, got {self.inlet_profile!r}"
            )

    @property
    def uniform_inlet(self):
        """Whether every pad has the same inlet condition (mixing or one value)."""
        t = self.inlet_temperature
        return t is None or bool(np.all(t == t[0]))

    def inlet_override(self, pads):
        """Override of the inlet temperature of the given pads (None: mixing).

        Parameters
        ----------
        pads : array_like of int
            Pad indices.

        Returns
        -------
        numpy.ndarray or None
            One temperature per pad, K.
        """
        t = self.inlet_temperature
        if t is None:
            return None
        pads = np.asarray(pads, dtype=int)
        return np.full(pads.size, t[0]) if t.size == 1 else t[pads]


@dataclass
class PadThermal:
    """Flows, power and temperatures of one pad film.

    Parameters
    ----------
    temperature : numpy.ndarray
        ``(n_nodes,)`` film temperature, K.
    flows : dict
        Per edge ``inner``, ``outer``, ``leading``, ``trailing``: ``net``
        (outflow positive), ``in``, ``out`` (m^3/s) and the flow-weighted
        ``T_in``, ``T_out`` (K); ``T_in`` is the temperature the inflow carries
        in (the inlet temperature on the leading edge, the fresh-oil
        temperature elsewhere).
    power : float
        Shear power on the collar, W.
    dissipation : float
        Integral of the dissipation over the film, W.
    inlet_temperature : float
        Temperature imposed on the leading-edge inflow, K.
    fresh_temperature : float
        Temperature imposed on the other inflow nodes, K.
    leading_inflow_nodes, other_inflow_nodes : numpy.ndarray, optional
        Boolean masks of the inflow nodes on the leading edge (at
        ``inlet_temperature``) and on the other edges (at
        ``fresh_temperature``).
    temperature_max : numpy.ndarray, optional
        ``(n_nodes,)`` largest temperature across the film (marched models;
        the film-averaged models have ``temperature`` only).
    film : MarchedFilm, optional
        Marched film of the full and ``"adiabatic_resolved"`` models
        (temperature across the film, wall heat fluxes, edge enthalpies).
    pad_temperature : numpy.ndarray, optional
        ``(n_layers + 1, n_nodes)`` pad temperature of the full model, K (row
        0 on the film surface, the babbitt).
    convection : dict, optional
        Face convection coefficients of the pad (full model).
    ambient_temperature : float, optional
        Bath temperature of the pad convection, K (full model).
    trailing_bulk : float, optional
        Enthalpy-weighted trailing-edge outflow temperature of the marched
        film (marched models; used by the carry-over mixing), K.
    interface_temperature : numpy.ndarray, optional
        ``(n_nodes,)`` converged variable ``T* = T_wall - q/beta`` of the
        film-pad interface iteration (full model; warm start), K.
    pad_depth : numpy.ndarray, optional
        ``(n_layers + 1,)`` depths of the rows of ``pad_temperature`` below
        the film surface, m (full model).
    """

    temperature: np.ndarray
    flows: dict
    power: float
    dissipation: float
    inlet_temperature: float
    fresh_temperature: float
    leading_inflow_nodes: np.ndarray = None
    other_inflow_nodes: np.ndarray = None
    temperature_max: np.ndarray = None
    film: object = None
    pad_temperature: np.ndarray = None
    convection: dict = None
    ambient_temperature: float = None
    trailing_bulk: float = None
    interface_temperature: np.ndarray = None
    pad_depth: np.ndarray = None

    @property
    def leading_inflow(self):
        """Inflow through the leading edge, m^3/s."""
        return self.flows["leading"]["in"]

    @property
    def trailing_outflow(self):
        """Outflow through the trailing edge, m^3/s."""
        return self.flows["trailing"]["out"]

    @property
    def trailing_temperature(self):
        """Bulk (flow-weighted) trailing-edge outlet temperature, K."""
        if self.trailing_bulk is not None:
            return self.trailing_bulk
        return self.flows["trailing"]["T_out"]

    @property
    def other_inflow(self):
        """Inflow through the inner, outer and trailing edges, m^3/s."""
        return sum(self.flows[e]["in"] for e in ("inner", "outer", "trailing"))

    @property
    def outflow(self):
        """Total outflow, m^3/s."""
        return sum(self.flows[e]["out"] for e in _EDGES)

    @property
    def outlet_temperature(self):
        """Bulk (flow-weighted) temperature of all the outflow, K."""
        q = [
            (self.flows[e]["out"], self.flows[e]["T_out"])
            for e in _EDGES
            if self.flows[e]["out"] > 0.0
        ]
        if not q:
            return np.nan
        total = sum(v for v, _ in q)
        t0 = q[0][1]
        return t0 + sum(v * (t - t0) for v, t in q) / total

    @property
    def edge_net_flows(self):
        """Net outflow ``(inner, outer, leading, trailing)``, m^3/s."""
        return np.array([self.flows[e]["net"] for e in _EDGES])

    @property
    def T_max(self):
        """Maximum film temperature, K."""
        if self.temperature_max is not None:
            return float(np.max(self.temperature_max))
        return float(np.max(self.temperature))

    @property
    def T_max_pad(self):
        """Maximum pad surface (babbitt) temperature, K (NaN without the full model)."""
        if self.pad_temperature is None:
            return np.nan
        return float(np.max(self.pad_temperature[0]))

    @property
    def heat_to_pad(self):
        """Heat conducted from the film into the pad, W (full model; else 0)."""
        if self.film is None:
            return 0.0
        return -float(self.film.cell_area @ self.film.heat_flux_pad)

    @property
    def heat_to_collar(self):
        """Heat conducted from the film into the collar, W (full model; else 0)."""
        if self.film is None:
            return 0.0
        return -float(self.film.cell_area @ self.film.heat_flux_collar)

    @property
    def convected_heat(self):
        """Net enthalpy carried out of the film by the flow, W (full model; else NaN)."""
        if self.film is None:
            return np.nan
        return float(sum(self.film.edge_enthalpy.values()))


@dataclass
class ThermalState:
    """Thermal solution of one operating point.

    Parameters
    ----------
    thermal_type : str or None
        Model.
    pads : list of PadThermal
        Per solved pad.
    viscosity : list
        Viscosity per solved pad used by the equilibrium (scalar or nodal),
        Pa*s.
    inlet_temperature : numpy.ndarray
        Leading-edge inlet temperature per solved pad, K.
    fresh_temperature : float
        Fresh-oil temperature, K.
    bath_temperature : float
        Bath temperature (the supply temperature for a direct feed), K.
    collar_temperature : float
        Collar temperature, K.
    power_loss : float
        Total power loss of the bearing, W.
    supply_flow : float
        Required fresh-oil flow, m^3/s.
    carry_over_flow : float
        Total hot-oil carry-over, m^3/s.
    record : ConvergenceRecord or None
        Thermal-loop record (None for the isoviscous model).
    weight : float
        Pads represented by each solved pad (``n_pads`` in symmetric mode).
    """

    thermal_type: object
    pads: list
    viscosity: list
    inlet_temperature: np.ndarray
    fresh_temperature: float
    bath_temperature: float
    collar_temperature: float
    power_loss: float
    supply_flow: float
    carry_over_flow: float
    record: object = None
    weight: float = 1.0
    extras: dict = field(default_factory=dict)

    @property
    def temperature(self):
        """``(n_solved, n_nodes)`` film temperatures, K."""
        return np.array([pad.temperature for pad in self.pads])

    @property
    def T_max(self):
        """Maximum film temperature over the pads, K."""
        return max(pad.T_max for pad in self.pads)

    @property
    def T_max_pad(self):
        """Maximum pad surface (babbitt) temperature over the pads, K (NaN unless full)."""
        return max(pad.T_max_pad for pad in self.pads)

    @property
    def outlet_temperature(self):
        """Bulk temperature of the outflow of all pads, K."""
        q = np.array([pad.outflow for pad in self.pads])
        t = np.array([pad.outlet_temperature for pad in self.pads])
        total = float(q.sum())
        if total <= 0.0:
            return np.nan
        pos = q > 0.0
        t0 = float(t[pos][0])
        return t0 + float(q[pos] @ (t[pos] - t0) / total)

    @property
    def iterations(self):
        """Thermal-loop evaluations (0 for the isoviscous model)."""
        return 0 if self.record is None else int(self.record.iterations)


class _PadResponse:
    """Flows, power and the inflow responses of the energy equation of one pad."""

    def __init__(self, problem, solution, heat_capacity=None):
        mesh = problem.mesh
        self.mesh = mesh
        self.flow = film_flow(problem, solution)
        self.power = float(np.sum(self.flow.shear_power * mesh.gauss_area))
        self.dissipation = float(np.sum(self.flow.dissipation * mesh.gauss_area))
        self.flows = edge_flows(mesh, self.flow.node_flow)
        masks = edge_masks(mesh)
        inflow = self.flow.inflow
        self.lead = inflow & masks["leading"]
        self.other = inflow & ~masks["leading"]
        q = self.flow.node_flow
        trail = masks["trailing"] & (q > 0.0)
        self.trail_weights = np.where(trail, q, 0.0)
        if self.trail_weights.sum() > 0.0:
            self.trail_weights = self.trail_weights / self.trail_weights.sum()
        self.T0 = self.R = None
        if heat_capacity is not None:
            self.T0, self.R = adiabatic_responses(
                mesh, self.flow, heat_capacity, [self.lead], weak_sets=[self.other]
            )

    @property
    def leading_inflow(self):
        return self.flows["leading"]["in"]

    @property
    def trailing_outflow(self):
        return self.flows["trailing"]["out"]

    def trailing_coefficients(self):
        """``(a, b, c)`` of the trailing bulk temperature ``a + b T_in + c T_fresh``."""
        w = self.trail_weights
        return float(w @ self.T0), float(w @ self.R[:, 0]), float(w @ self.R[:, 1])

    def temperature(self, inlet_temperature, fresh_temperature):
        return (
            self.T0
            + inlet_temperature * self.R[:, 0]
            + fresh_temperature * self.R[:, 1]
        )

    def result(self, temperature, inlet_temperature, fresh_temperature):
        T = np.broadcast_to(
            np.asarray(temperature, dtype=float), (self.mesh.n_nodes,)
        ).copy()
        # enthalpy enters at the given temperatures (the weak inflow nodes of
        # the radial edges carry the fresh-oil temperature into the film)
        T_boundary = np.where(self.lead, float(inlet_temperature), T)
        T_boundary = np.where(self.other, float(fresh_temperature), T_boundary)
        return PadThermal(
            temperature=T,
            flows=edge_flows(self.mesh, self.flow.node_flow, T_boundary),
            power=self.power,
            dissipation=self.dissipation,
            inlet_temperature=float(inlet_temperature),
            fresh_temperature=float(fresh_temperature),
            leading_inflow_nodes=self.lead.copy(),
            other_inflow_nodes=self.other.copy(),
        )


def pad_thermal(
    problem,
    solution,
    temperature,
    inlet_temperature,
    fresh_temperature,
    heat_capacity=None,
):
    """Flows and power of a pad film; with ``heat_capacity`` also its energy solve.

    Parameters
    ----------
    problem : ReynoldsProblem
        Reynolds problem of the pad.
    solution : ReynoldsSolution
        Pad film solution.
    temperature : float or array_like
        Film temperature when no energy solve is made (isoviscous), K.
    inlet_temperature : float
        Temperature of the leading-edge inflow, K.
    fresh_temperature : float
        Temperature of the other inflow, K.
    heat_capacity : float or array_like, optional
        ``rho c_p`` (J/(m^3 K)), scalar or nodal. When given, the adiabatic
        energy equation is solved; otherwise ``temperature`` is used.

    Returns
    -------
    PadThermal
        Flows, power and temperatures.
    """
    resp = _PadResponse(problem, solution, heat_capacity)
    if heat_capacity is not None:
        temperature = resp.temperature(
            float(inlet_temperature), float(fresh_temperature)
        )
    return resp.result(temperature, inlet_temperature, fresh_temperature)


def mixed_inlet_temperatures(responses, fresh_temperature, hot_oil_lambda):
    """Inlet temperatures consistent with the carry-over mixing of a pad ring.

    With the trailing bulk temperature of pad ``u`` linear in its inlet
    temperature, ``T_tr,u = a_u + b_u T_in,u + c_u T_f``, and the mixing
    ``T_in,k = w_k T_tr,u + (1 - w_k) T_f`` with ``u = k - 1`` (cyclic),
    ``w_k = min(lambda Q_tr,u / Q_in,k, 1)``
    (:func:`ross.bearings.film.mixing.carryover_weights`, the rule of
    :func:`ross.bearings.film.mixing.temp_mixing_carryover`), the inlet
    temperatures solve a small linear system.

    Parameters
    ----------
    responses : list of _PadResponse
        Per pad, in pad order (one entry: the pad feeds itself).
    fresh_temperature : float
        Fresh-oil temperature, K.
    hot_oil_lambda : float
        Carry-over fraction.

    Returns
    -------
    numpy.ndarray
        Inlet temperature of each pad, K.
    """
    n = len(responses)
    T_f = float(fresh_temperature)
    M = np.eye(n)
    rhs = np.empty(n)
    upstream = upstream_pads(n)
    weights = carryover_weights(
        [r.leading_inflow for r in responses],
        hot_oil_lambda * np.array([r.trailing_outflow for r in responses]),
        upstream,
    )
    for k in range(n):
        u, w = upstream[k], weights[k]
        a, b, c = responses[u].trailing_coefficients()
        M[k, u] -= w * b
        rhs[k] = w * (a + c * T_f) + (1.0 - w) * T_f
    return np.linalg.solve(M, rhs)


def _supply_and_carryover(pads, solved, n_pads, symmetric, hot_oil_lambda):
    """Required fresh-oil flow and carry-over of the whole bearing."""
    q_in = np.array([p.leading_inflow for p in pads])
    q_tr = np.array([p.trailing_outflow for p in pads])
    other = np.array([p.other_inflow for p in pads])
    if symmetric:
        # one pad solved: it is its own upstream pad
        q_c = carryover_flows(q_in, hot_oil_lambda * q_tr)
        return n_pads * float(q_in[0] - q_c[0] + other[0]), n_pads * float(q_c[0])
    order = np.argsort(solved)
    q_in, q_tr, other = q_in[order], q_tr[order], other[order]
    q_c = carryover_flows(q_in, hot_oil_lambda * q_tr)
    return float(np.sum(q_in - q_c + other)), float(np.sum(q_c))


def _collar_temperature(options, mesh, pads):
    if not isinstance(options.collar_temperature, str):
        return float(options.collar_temperature)
    ones = np.ones(mesh.n_nodes)
    weights = mesh.mass_matvec(ones)
    return float(np.mean([weights @ p.temperature for p in pads]) / mesh.area)


def _prior_history(state, size):
    """Anderson secant columns of a neighbouring point's thermal loop (None if unusable)."""
    history = None if state is None else state.extras.get("anderson_history")
    if history is None or np.shape(history[0])[0] != size:
        return None
    return history


def isothermal_state(solver, equilibrium):
    """Thermal outputs of the isoviscous model (film at the supply temperature).

    Parameters
    ----------
    solver : ThrustSolver
        The solver of the operating point.
    equilibrium : object
        Equilibrium of the solver (solutions per solved pad).

    Returns
    -------
    ThermalState
        Temperatures equal to the supply temperature; power and flows from the
        film.
    """
    op = solver.operating
    t_s = float(op.oil_supply_temperature)
    options = solver.model.thermal
    pads = [
        pad_thermal(solver.problem, sol, t_s, t_s, t_s) for sol in equilibrium.solutions
    ]
    n_s = len(pads)
    weight = solver.geometry.n_pads / n_s
    supply, carry = _supply_and_carryover(
        pads,
        equilibrium.pads,
        solver.geometry.n_pads,
        solver.symmetric,
        options.hot_oil_lambda,
    )
    return ThermalState(
        thermal_type=None,
        pads=pads,
        viscosity=[solver.viscosity] * n_s,
        inlet_temperature=np.full(n_s, t_s),
        fresh_temperature=t_s,
        bath_temperature=t_s,
        collar_temperature=t_s,
        power_loss=weight * sum(p.power for p in pads),
        supply_flow=supply,
        carry_over_flow=carry,
        record=None,
        weight=weight,
    )


def adiabatic_point(solver, previous=None, initial=None):
    """Adiabatic thermal fixed point of one operating point.

    Parameters
    ----------
    solver : ThrustSolver
        The solver (geometry, operating point, model with lubricant and
        thermal options).
    previous : OperatingPointSolution, optional
        Solution at another speed or load, solved in the same mode: its film
        temperatures, inlet and bath temperatures start the loop and its film
        coefficients (scaled) start the first equilibrium.
    initial : array_like, optional
        Explicit initial ``(c_0, c_x, c_y)`` of the first equilibrium.

    Returns
    -------
    equilibrium : object
        Equilibrium at the last evaluated thermal state.
    state : ThermalState
        Thermal solution (``state.record`` is the thermal-loop record).
    """
    geo = solver.geometry
    mesh = geo.mesh
    op = solver.operating
    model = solver.model
    options = model.thermal
    lub = model.lubricant
    tol = model.tolerances
    t_s = float(op.oil_supply_temperature)
    lub.specific_heat_at(t_s)  # raises a clear error when c_p is missing
    flooded = options.feed_type == "flooded"
    rc_supply = float(lub.volumetric_heat_capacity(t_s))
    pads_solved = np.array([0]) if solver.symmetric else np.arange(geo.n_pads)
    n_s = pads_solved.size
    N = mesh.n_nodes
    weight = geo.n_pads / n_s
    override = options.inlet_override(pads_solved)

    prev_state = None if previous is None else getattr(previous, "thermal", None)
    reuse = (
        prev_state is not None
        and prev_state.thermal_type == "adiabatic"
        and len(prev_state.pads) == n_s
        and bool(previous.converged)
    )
    if reuse:
        fields0 = prev_state.temperature
        t_in0 = np.asarray(prev_state.inlet_temperature, float)
        bath0 = prev_state.bath_temperature
    else:
        t_in0 = np.full(n_s, t_s) if override is None else override.astype(float)
        fields0 = np.repeat(t_in0[:, None], N, axis=1)
        bath0 = t_s
    x0 = np.concatenate([fields0.ravel(), t_in0, [bath0]])
    n_th = x0.size

    if initial is not None:
        c_init = np.asarray(initial, float)
    elif reuse:
        c_init = np.asarray(previous.c, dtype=float) * solver._scale_from(
            previous, viscosity=previous.viscosity
        )
    else:
        c_init = solver.initial_guess(None if previous is None else previous)
    # pad deflection (TEHD): appended to the fixed-point vector
    coupling = solver.deflection_coupling(c_init)
    scale = np.ones(n_th)
    ramp = {}
    if coupling is not None:
        x0 = np.concatenate([x0, coupling.pack(solver.deflection_start(previous))])
        scale = np.concatenate([scale, coupling.scale()])
        ramp = {
            "ramp": solver.deflection_ramp(previous),
            "ramp_mask": coupling.ramp_mask(n_th),
        }
    memory = {"eq": None, "first": True, "newton": 0, "retries": 0, "good": None}

    def unpack(x):
        fields = x[: n_s * N].reshape(n_s, N)
        return fields, x[n_s * N : n_s * N + n_s], float(x[n_th - 1])

    def deflection_of(x):
        return None if coupling is None else coupling.unpack(x[n_th:])

    def g(x):
        fields, t_in, bath = unpack(x)
        if np.any(~np.isfinite(x)) or np.any(x[:n_th] <= 0.0):
            return x, None, False
        defl = deflection_of(x)
        viscosity = [np.asarray(lub.viscosity(f)) for f in fields]
        density = [np.asarray(lub.density_at(f)) for f in fields]
        if memory["first"]:
            eq = solver._film_equilibrium(
                viscosity,
                c_init,
                previous=previous,
                initial=initial,
                density=density,
                deflection=defl,
            )
            memory["first"] = False
        else:
            eq = solver._film_equilibrium(
                viscosity, c_init, warm=memory["eq"], density=density, deflection=defl
            )
            if not eq.converged:
                # a large thermal step can leave the warm start outside the
                # Newton basin (lifted pads, singular Jacobian): retry from the
                # cold initial guess at the current viscosity
                memory["newton"] += eq.newton_iterations
                memory["retries"] += 1
                eq = solver._film_equilibrium(
                    viscosity, c_init, density=density, deflection=defl
                )
        memory["newton"] += eq.newton_iterations
        if not eq.converged:
            return x, (eq, None, viscosity), False
        memory["eq"] = eq
        responses = [
            _PadResponse(solver.problem, sol, lub.volumetric_heat_capacity(fields[k]))
            for k, sol in enumerate(eq.solutions)
        ]
        power = weight * sum(r.power for r in responses)
        bath_new = (
            t_s + power / (rc_supply * float(options.oil_flow_v)) if flooded else t_s
        )
        t_fresh = bath_new if flooded else t_s
        if override is not None:
            t_in_new = override.astype(float)
        else:
            order = np.argsort(eq.pads)
            mixed = mixed_inlet_temperatures(
                [responses[k] for k in order], t_fresh, options.hot_oil_lambda
            )
            t_in_new = np.empty(n_s)
            t_in_new[order] = mixed
        pads = [
            r.result(r.temperature(t_in_new[k], t_fresh), t_in_new[k], t_fresh)
            for k, r in enumerate(responses)
        ]
        gx = np.concatenate(
            [np.ravel([p.temperature for p in pads]), t_in_new, [bath_new]]
        )
        if coupling is not None:
            new = coupling.deflections([sol.p for sol in eq.solutions])
            gx = np.concatenate([gx, coupling.image(x[n_th:], new)])
        memory["good"] = (gx, (eq, pads, viscosity))
        return gx, (eq, pads, viscosity), True

    result = anderson_fixed_point(
        g,
        x0,
        atol=tol.thermal_atol,
        scale=scale,
        **ramp,
        depth=tol.anderson_depth,
        max_iterations=tol.thermal_max_iterations,
        relaxation=tol.picard_relaxation,
        name="thermal",
        warn=False,
        prior=_prior_history(prev_state, x0.size) if reuse else None,
        step_limit=tol.anderson_step_limit,
    )
    record = result.record
    eq, pads, viscosity = result.info if result.info is not None else (None, None, None)
    fields, t_in, bath = unpack(result.x)
    gx = result.gx
    if pads is None and memory["good"] is not None:
        # the map failed after at least one good evaluation: report the last
        # good evaluation (its converged equilibrium and the matching thermal
        # state), not the failed Newton iterate, flagged as not converged
        gx, (eq, pads, viscosity) = memory["good"]
    if pads is not None:
        # the reported state is g(x): fields, inlet and bath temperatures that
        # are consistent with each other and with the equilibrium at x
        _, t_in, bath = unpack(gx)
    if eq is None or pads is None:
        # the very first evaluation failed: report its equilibrium with the
        # isothermal outputs at the initial state
        if eq is None:
            eq = solver._film_equilibrium(
                solver.viscosity,
                c_init,
                previous=previous,
                initial=initial,
                deflection=deflection_of(result.x),
            )
            viscosity = [solver.viscosity] * n_s
        pads = [
            pad_thermal(
                solver.problem, sol, fields[k], t_in[k], bath if flooded else t_s
            )
            for k, sol in enumerate(eq.solutions)
        ]
        eq.converged = False
        if eq.reason == "converged":
            eq.reason = "thermal_" + record.reason
    elif not record.converged:
        eq.converged = False
        eq.reason = "thermal_" + record.reason
    eq.newton_iterations = memory["newton"]
    supply, carry = _supply_and_carryover(
        pads, eq.pads, geo.n_pads, solver.symmetric, options.hot_oil_lambda
    )
    state = ThermalState(
        thermal_type="adiabatic",
        pads=pads,
        viscosity=viscosity,
        inlet_temperature=np.array(t_in, dtype=float),
        fresh_temperature=bath if flooded else t_s,
        bath_temperature=bath if flooded else t_s,
        collar_temperature=_collar_temperature(options, mesh, pads),
        power_loss=weight * sum(p.power for p in pads),
        supply_flow=supply,
        carry_over_flow=carry,
        record=record,
        weight=weight,
        extras={
            "equilibrium_retries": memory["retries"],
            "anderson_history": result.history,
        },
    )
    return eq, state


def back_face_coefficient(speed, radius, viscosity, pad_length):
    """Convection coefficient of the pad back face (Ettles and Anderson 1991).

    ``H_back = 25.5 (omega r)^0.7 mu^-0.2 L_pad^-0.4`` in SI units
    (Heinrichson 2007 eq. 2.18 with dimensional radius and viscosity).

    Parameters
    ----------
    speed : float
        Rotor speed, rad/s.
    radius : float or array_like
        Local radius, m.
    viscosity : float
        Oil viscosity at the bath temperature, Pa*s.
    pad_length : float
        Mean pad length ``(r_i + r_o) beta / 2``, m.

    Returns
    -------
    float or numpy.ndarray
        ``H_back``, W/(m^2 K).

    Examples
    --------
    Case G (Heinrichson 2007 Table 3.1) at the pivot radius, 1500 rpm:

    >>> import numpy as np
    >>> L = (0.05715 + 0.1143) * np.deg2rad(50.0) / 2
    >>> round(float(back_face_coefficient(1500 * np.pi / 30, 0.085725, 0.020, L)))
    971
    """
    return (
        25.5
        * (abs(float(speed)) * np.asarray(radius, dtype=float)) ** 0.7
        * float(viscosity) ** -0.2
        * float(pad_length) ** -0.4
    )


def radial_face_coefficient(
    speed, radius, pad_arc, density, viscosity, specific_heat, conductivity
):
    """Convection coefficient of an inner or outer radial pad face.

    Laminar flat-plate boundary layer with the free stream at the collar speed
    (Heinrichson 2007 eq. 2.17): ``H_r = 0.332 k Re^(1/2) Pr^(1/3) / L``,
    ``Re = rho omega r^2 beta / mu``, ``Pr = c_p mu / k``, ``L = r beta``.

    Parameters
    ----------
    speed : float
        Rotor speed, rad/s.
    radius : float
        Radius of the face, m.
    pad_arc : float
        Pad arc ``beta``, rad.
    density, viscosity, specific_heat, conductivity : float
        Oil properties at the bath temperature (SI).

    Returns
    -------
    float
        ``H_r``, W/(m^2 K).

    Examples
    --------
    >>> round(radial_face_coefficient(157.08, 0.05715, 0.8727, 855.0, 0.02, 2090.0, 0.13))
    820
    """
    r = float(radius)
    re = float(density) * abs(float(speed)) * r * r * float(pad_arc) / float(viscosity)
    pr = float(specific_heat) * float(viscosity) / float(conductivity)
    return (
        0.332
        * float(conductivity)
        * np.sqrt(re)
        * pr ** (1.0 / 3.0)
        / (r * float(pad_arc))
    )


def pad_convection_coefficients(
    geometry, speed, lubricant, temperature, pad_convection=None
):
    """Face convection coefficients of a pad (input of :class:`PadConduction`).

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry.
    speed : float
        Rotor speed, rad/s.
    lubricant : Lubricant
        Oil (viscosity, density, specific heat and conductivity at
        ``temperature``).
    temperature : float
        Bath (fresh-oil) temperature, K.
    pad_convection : float, optional
        One coefficient for every face, W/(m^2 K). Default None: back face
        :func:`back_face_coefficient` (varying with the radius as ``r^0.7``),
        leading and trailing faces twice that, inner and outer faces
        :func:`radial_face_coefficient` at their radii.

    Returns
    -------
    dict
        Face name to ``(coefficient, family)`` (``"power"``: times ``r^0.7``).
    """
    if pad_convection is not None:
        h = float(pad_convection)
        return dict.fromkeys(
            ("back", "leading", "trailing", "inner", "outer"), (h, "unit")
        )
    t = float(temperature)
    mu = float(lubricant.viscosity(t))
    rho = float(lubricant.density_at(t))
    cp = float(lubricant.specific_heat_at(t))
    k = float(lubricant.thermal_conductivity_at(t))
    ri, ro, beta = geometry.inner_radius, geometry.outer_radius, geometry.pad_arc
    back = back_face_coefficient(speed, 1.0, mu, 0.5 * (ri + ro) * beta)  # times r^0.7
    return {
        "back": (float(back), "power"),
        "leading": (2.0 * float(back), "power"),
        "trailing": (2.0 * float(back), "power"),
        "inner": (radial_face_coefficient(speed, ri, beta, rho, mu, cp, k), "unit"),
        "outer": (radial_face_coefficient(speed, ro, beta, rho, mu, cp, k), "unit"),
    }


_CONDUCTION_CACHE = weakref.WeakKeyDictionary()
#: Anderson depth of the interface iteration (a linear map at frozen flow).
INTERFACE_DEPTH = 10
#: Cap on the interface iterations per thermal evaluation.
INTERFACE_MAX_ITERATIONS = 60
#: Robin coefficient of the pad side of the interface iteration, in units of
#: the film conductance across the film ``1 / int dy/k_e``.
FILM_ROBIN_FACTOR = 4.0
#: Anderson depth of the restart of a failed interface loop (with Picard
#: relaxation 0.5 and twice the iterations).
INTERFACE_RETRY_DEPTH = 3
#: Tolerance of the interface loop, a fraction of ``thermal_atol``; with the
#: thermal bending of the pad (``deform_type="mechanical_thermal"``) the
#: tighter ``INTERFACE_ATOL_THERMAL_BENDING``: the pad temperature left by the
#: interface loop bends the pad, and 1 mK of it is about 5e-11 m of
#: deflection, above the deflection tolerance ``deformation_rtol h`` (2e-11 m
#: at 20 um), so the deflection entries of the outer loop could only cycle or
#: meet the tolerance by chance.
INTERFACE_ATOL = 0.1
INTERFACE_ATOL_THERMAL_BENDING = 1e-3
#: Restarts of the full model's outer loop after a failed (extrapolated) evaluation.
THERMAL_RESTARTS = 3


def pad_conduction(geometry, thickness, conductivity, n_layers=8):
    """The :class:`PadConduction` of a geometry, built once and cached.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry (its film mesh is extruded).
    thickness : float
        Pad thickness, m.
    conductivity : float
        Pad conductivity, W/(m K).
    n_layers : int, optional
        Layers through the thickness. Default is 8.

    Returns
    -------
    PadConduction
    """
    cache = _CONDUCTION_CACHE.setdefault(geometry, {})
    key = (float(thickness), float(conductivity), int(n_layers))
    if key not in cache:
        cache[key] = PadConduction(geometry.mesh, *key[:2], n_layers=key[2])
    return cache[key]


def _cup_temperature(film):
    """Nodal mixing-cup temperatures of the edge flows of a marched film.

    Along the motion (leading and trailing edges) the cross-film profile is
    weighted by the cell fluxes along the motion, across it (inner and outer
    edges) by the radial cell fluxes.
    """
    mesh = film.mesh
    T = film.temperature
    out = np.empty(mesh.n_nodes)
    masks = edge_masks(mesh)
    along = masks["leading"] | masks["trailing"]
    for axis, sel in ((1, along), (0, ~along)):
        q = np.abs(film.flow.cell_flux[sel, :, axis])
        den = q.sum(axis=1)
        mean = T[sel] @ _cross_film_weights(film.eta)
        out[sel] = np.where(
            den > 0.0, np.sum(q * T[sel], axis=1) / np.where(den > 0.0, den, 1.0), mean
        )
    return out


def _cross_film_weights(eta):
    d = np.diff(eta)
    w = np.zeros(eta.size)
    w[:-1] += 0.5 * d
    w[1:] += 0.5 * d
    return w


@dataclass
class _FullPad:
    """Marched film and pad conduction of one pad (internal to the full model)."""

    film: object
    pad_temperature: np.ndarray
    convection: dict
    ambient: float


def full_point(solver, previous=None, initial=None):
    """Full thermal (THD) fixed point of one operating point.

    The film temperature is resolved across the film and marched along the
    motion (:class:`ross.bearings.film.energy.MarchedSystem`), with the
    collar temperature on the moving surface; the pad conducts the heat that
    the film gives it to the oil bath
    (:class:`~ross.bearings.thrust.conduction.PadConduction`, face
    coefficients from :func:`pad_convection_coefficients` at the bath
    temperature). The Reynolds equation takes the cross-film viscosity
    ``mu(T(y))`` through its fluidity moments
    (:class:`ross.bearings.film.columns.ColumnFilm`).

    Two nested fixed points:

    - outer (properties): Anderson(m) on
      ``x = (T_film (n_solved, n_nodes, m), T_in (n_solved), T_bath, T_collar)``
      with tolerance ``thermal_atol`` on every entry, as in
      :func:`adiabatic_point`. One evaluation: viscosity columns and density
      from ``T_film``; equilibrium (warm-started, cold retry); bath
      temperature from the power loss (flooded feed); then the thermal
      problem at this frozen flow and these frozen properties, which is
      linear, solved to ``thermal_atol / 10`` by the inner loop;
    - inner (film-pad interface, frozen flow): the film sees the pad through a
      Robin condition, heat flux into the film ``alpha (T* - T_wall)``, and
      the pad takes the film's heat flux (Robin-Neumann iteration);
      ``T* = T_pad,surface + q_film / alpha`` is updated from the pad
      solution, with ``alpha = ROBIN_FACTOR / (t/k_pad + 1/H_back(r))`` (the
      1-D conductance of the pad to the bath). At the fixed point
      ``T_wall = T_pad,surface`` and the fluxes match. Each inner evaluation is
      one march and one pad solve, both with factors kept from the first
      solve; the inlet temperatures (carry-over mixing) and the collar
      temperature (``"averaged_film_temperature"``: the area-weighted
      cross-film-mean film temperature over the pads; ``"no_heat_flux"``:
      zero net heat into the collar; or fixed) are solved exactly in each
      inner evaluation by superposition of the march's responses to them
      (the march is affine in its boundary temperatures).

    Parameters
    ----------
    solver : ThrustSolver
        The solver (geometry, operating point, model; the thermal options must
        give the pad thickness).
    previous : OperatingPointSolution, optional
        Solution at another speed or load solved by the full model in the same
        mode: its thermal state starts the loops and its film coefficients
        (scaled) the first equilibrium.
    initial : array_like, optional
        Explicit initial ``(c_0, c_x, c_y)`` of the first equilibrium.

    Returns
    -------
    equilibrium : object
        Equilibrium at the last evaluated thermal state.
    state : ThermalState
        Thermal solution (``thermal_type="full"``; the pads carry the marched
        film and the pad temperature). ``state.extras`` holds the inner
        iteration counts (``"interface_iterations"``), the march solves and
        the pad factorisations.
    """
    geo = solver.geometry
    mesh = geo.mesh
    op = solver.operating
    model = solver.model
    options = model.thermal
    lub = model.lubricant
    tol = model.tolerances
    speed = float(op.speed)
    t_s = float(op.oil_supply_temperature)
    lub.specific_heat_at(t_s)
    lub.thermal_conductivity_at(t_s)
    if options.pad_thickness is None:
        raise ValueError('thermal_type="full" needs the pad thickness (pad_thickness)')
    flooded = options.feed_type == "flooded"
    rc_supply = float(lub.volumetric_heat_capacity(t_s))
    pads_solved = np.array([0]) if solver.symmetric else np.arange(geo.n_pads)
    n_s = pads_solved.size
    N = mesh.n_nodes
    weight = geo.n_pads / n_s
    override = options.inlet_override(pads_solved)
    mixing = override is None
    collar_mode = options.collar_temperature
    collar_free = isinstance(collar_mode, str)
    eta = cross_film_points(int(options.film_points))
    m = eta.size
    w_eta = _cross_film_weights(eta)
    area_weights = mesh.mass_matvec(np.ones(N)) / mesh.area
    conduction = pad_conduction(
        geo, options.pad_thickness, options.pad_conductivity, options.pad_layers
    )
    n_f = n_s * N * m
    factor0 = conduction.factorizations

    prev_state = None if previous is None else getattr(previous, "thermal", None)
    reuse = (
        prev_state is not None
        and prev_state.thermal_type == "full"
        and len(prev_state.pads) == n_s
        and bool(previous.converged)
        and prev_state.pads[0].film is not None
        and prev_state.pads[0].film.temperature.shape == (N, m)
    )
    if reuse:
        fields0 = np.array([p.film.temperature for p in prev_state.pads])
        star0 = np.array([p.interface_temperature for p in prev_state.pads])
        t_in0 = np.asarray(prev_state.inlet_temperature, float)
        bath0 = prev_state.bath_temperature
        collar0 = prev_state.collar_temperature
    else:
        t_in0 = np.full(n_s, t_s) if override is None else override.astype(float)
        fields0 = np.repeat(t_in0[:, None, None], N * m, axis=1).reshape(n_s, N, m)
        star0 = np.repeat(t_in0[:, None], N, axis=1)
        bath0 = t_s
        collar0 = float(np.mean(t_in0)) if collar_free else float(collar_mode)
    x0 = np.concatenate([fields0.ravel(), t_in0, [bath0, collar0]])
    n_th = x0.size

    if initial is not None:
        c_init = np.asarray(initial, float)
    elif reuse:
        c_init = np.asarray(previous.c, dtype=float) * solver._scale_from(
            previous, viscosity=previous.viscosity
        )
    else:
        c_init = solver.initial_guess(None if previous is None else previous)
    # pad deflection (TEHD): appended to the fixed-point vector
    coupling = solver.deflection_coupling(c_init)
    scale = np.ones(n_th)
    ramp = {}
    if coupling is not None:
        x0 = np.concatenate([x0, coupling.pack(solver.deflection_start(previous))])
        scale = np.concatenate([scale, coupling.scale()])
        ramp = {
            "ramp": solver.deflection_ramp(previous),
            "ramp_mask": coupling.ramp_mask(n_th),
        }
    memory = {
        "eq": None,
        "first": True,
        "newton": 0,
        "retries": 0,
        "good": None,
        "marches": 0,
        "star": star0,
        "inner": [],
        "interface_atol": tol.thermal_atol
        * (
            INTERFACE_ATOL_THERMAL_BENDING
            if coupling is not None and coupling.thermal
            else INTERFACE_ATOL
        ),
    }

    def unpack(x):
        fields = x[:n_f].reshape(n_s, N, m)
        return fields, x[n_f : n_f + n_s], float(x[n_th - 2]), float(x[n_th - 1])

    def deflection_of(x):
        return None if coupling is None else coupling.unpack(x[n_th:])

    def equilibrium(viscosity, columns, density, defl):
        if memory["first"]:
            memory["first"] = False
            return solver._film_equilibrium(
                viscosity,
                c_init,
                previous=previous,
                initial=initial,
                density=density,
                columns=columns,
                deflection=defl,
            )
        eq = solver._film_equilibrium(
            viscosity,
            c_init,
            warm=memory["eq"],
            density=density,
            columns=columns,
            deflection=defl,
        )
        if not eq.converged:
            memory["newton"] += eq.newton_iterations
            memory["retries"] += 1
            eq = solver._film_equilibrium(
                viscosity, c_init, density=density, columns=columns, deflection=defl
            )
        return eq

    def g(x):
        fields, t_in, bath, t_collar = unpack(x)
        if np.any(~np.isfinite(x)) or np.any(x[:n_th] <= 0.0):
            return x, None, False
        defl = deflection_of(x)
        mu_col = [np.asarray(lub.viscosity(f)) for f in fields]
        columns = [ColumnFilm.from_viscosity(eta, mu) for mu in mu_col]
        viscosity = [c.viscosity for c in columns]
        density = [np.asarray(lub.density_at(f @ w_eta)) for f in fields]
        eq = equilibrium(viscosity, columns, density, defl)
        memory["newton"] += eq.newton_iterations
        if not eq.converged:
            return x, (eq, None, viscosity, None), False
        memory["eq"] = eq
        responses = [_PadResponse(solver.problem, sol) for sol in eq.solutions]
        power = weight * sum(r.power for r in responses)
        bath_new = (
            t_s + power / (rc_supply * float(options.oil_flow_v)) if flooded else t_s
        )
        t_fresh = bath_new if flooded else t_s
        convection = pad_convection_coefficients(
            geo, speed, lub, t_fresh, options.pad_convection
        )
        t_c_ref = t_collar if collar_free else float(collar_mode)
        t_in_ref = t_in if mixing else override.astype(float)

        systems, d_in, d_c, first, beta = [], [], [], [], []
        for k, sol in enumerate(eq.solutions):
            h = eq.film(geo, k)
            eddy = cp = None
            if model.turbulence and eq.turbulence is not None:
                eddy = eddy_viscosity_profile(
                    eq.turbulence.films[k],
                    mesh,
                    h,
                    sol.p,
                    density[k],
                    speed,
                    model.re_laminar,
                    model.re_turbulent,
                    eta,
                )
                cp = lub.specific_heat_at(fields[k])
            system = MarchedSystem(
                mesh,
                h,
                sol.p,
                speed,
                mu_col[k],
                lub.volumetric_heat_capacity(fields[k]),
                lub.thermal_conductivity_at(fields[k]),
                pad=WallCondition.flux(0.0),
                collar=WallCondition.temperature(t_c_ref),
                eddy_viscosity=eddy,
                specific_heat=cp,
                eta=eta,
            )
            systems.append(system)
            # Robin coefficient of the pad side: a multiple of the film
            # conductance across the film, 1 / (h int deta / k_e)
            beta.append(
                FILM_ROBIN_FACTOR / (h * (w_eta @ (1.0 / system.conductivity.T)))
            )
            b0 = system.solve(
                _inlet(system, t_in_ref[k], t_c_ref, t_fresh, options),
                t_fresh,
                0.0,
                t_c_ref,
            )
            first.append(b0)
            memory["marches"] += 1
            wall0 = 0.0
            if mixing:
                d_in.append(
                    _MarchDifference(
                        system.solve(
                            _inlet(
                                system, t_in_ref[k] + 1.0, t_c_ref, t_fresh, options
                            ),
                            t_fresh,
                            wall0,
                            t_c_ref,
                        ),
                        b0,
                    )
                )
                memory["marches"] += 1
            if collar_free:
                d_c.append(
                    _MarchDifference(
                        system.solve(
                            _inlet(
                                system, t_in_ref[k], t_c_ref + 1.0, t_fresh, options
                            ),
                            t_fresh,
                            wall0,
                            t_c_ref + 1.0,
                        ),
                        b0,
                    )
                )
                memory["marches"] += 1
        gx, info, ok = _interface_evaluation(
            memory,
            systems,
            first,
            d_in,
            d_c,
            beta,
            responses,
            eq,
            viscosity,
            conduction,
            convection,
            t_in_ref,
            t_c_ref,
            t_fresh,
            bath_new,
            options,
            mixing,
            collar_mode,
            collar_free,
            area_weights,
            w_eta,
            tol,
            n_s,
            N,
        )
        if not ok:
            return x, info, False
        if coupling is not None:
            new = coupling.deflections(
                [sol.p for sol in eq.solutions],
                [pad.pad_temperature for pad in info[1]],
                conduction.depth,
            )
            gx = np.concatenate([gx, coupling.image(x[n_th:], new)])
            memory["good"] = (gx, info)
        return gx, info, ok

    result = anderson_fixed_point(
        g,
        x0,
        atol=tol.thermal_atol,
        scale=scale,
        **ramp,
        depth=tol.anderson_depth,
        max_iterations=tol.thermal_max_iterations,
        relaxation=tol.picard_relaxation,
        name="thermal",
        warn=False,
        restart_on_failure=THERMAL_RESTARTS,
        prior=_prior_history(prev_state, x0.size) if reuse else None,
        step_limit=tol.anderson_step_limit,
    )
    record = result.record
    eq, pads, viscosity, t_collar = (
        result.info if result.info is not None else (None, None, None, None)
    )
    gx = result.gx
    if pads is None and memory["good"] is not None:
        gx, (eq, pads, viscosity, t_collar) = memory["good"]
    if pads is None:
        # the very first evaluation failed: report its equilibrium with the
        # isothermal outputs at the supply temperature
        if eq is None:
            eq = solver._film_equilibrium(
                solver.viscosity,
                c_init,
                previous=previous,
                initial=initial,
                deflection=deflection_of(result.x),
            )
            viscosity = [solver.viscosity] * n_s
        pads = [pad_thermal(solver.problem, sol, t_s, t_s, t_s) for sol in eq.solutions]
        t_in, bath, t_collar = np.full(n_s, t_s), t_s, t_s
        eq.converged = False
        if eq.reason == "converged":
            eq.reason = "thermal_" + record.reason
    else:
        _, t_in, bath, t_collar = unpack(gx)
        if not record.converged:
            eq.converged = False
            eq.reason = "thermal_" + record.reason
        elif "interface_failed" in memory and not memory.get(
            "interface_converged", True
        ):
            eq.converged = False
            eq.reason = "thermal_interface_" + memory["interface_failed"]
    eq.newton_iterations = memory["newton"]
    supply, carry = _supply_and_carryover(
        pads, eq.pads, geo.n_pads, solver.symmetric, options.hot_oil_lambda
    )
    state = ThermalState(
        thermal_type="full",
        pads=pads,
        viscosity=viscosity,
        inlet_temperature=np.array(t_in, dtype=float),
        fresh_temperature=bath if flooded else t_s,
        bath_temperature=bath if flooded else t_s,
        collar_temperature=float(t_collar),
        power_loss=weight * sum(p.power for p in pads),
        supply_flow=supply,
        carry_over_flow=carry,
        record=record,
        weight=weight,
        extras={
            "equilibrium_retries": memory["retries"],
            "marches": memory["marches"],
            "interface_iterations": list(memory["inner"]),
            "pad_factorizations": conduction.factorizations - factor0,
            "anderson_history": result.history,
        },
    )
    return eq, state


def _interface_evaluation(
    memory,
    systems,
    first,
    d_in,
    d_c,
    beta,
    responses,
    eq,
    viscosity,
    conduction,
    convection,
    t_in_ref,
    t_c_ref,
    t_fresh,
    bath_new,
    options,
    mixing,
    collar_mode,
    collar_free,
    area_weights,
    w_eta,
    tol,
    n_s,
    N,
):
    """Interface iteration with the Robin condition on the pad side (internal).

    The film takes a heat flux ``q`` from the pad (flux wall); the pad takes
    ``beta (T* - T_s)`` with ``beta`` close to the film conductance, so that
    ``T* = T_wall - q/beta`` is the iteration variable.
    """
    star0 = memory["star"]
    interface_atol = memory["interface_atol"]
    state = {}
    cell_area = first[0].cell_area
    robin = [b * cell_area for b in beta]

    def combine(base, du, k, name):
        v = (
            getattr(base[k], name).copy()
            if name != "wall"
            else base[k].temperature[:, 0].copy()
        )
        if mixing:
            dv = getattr(d_in[k], name) if name != "wall" else d_in[k].temperature[:, 0]
            v = v + du[k] * dv
        if collar_free:
            dv = getattr(d_c[k], name) if name != "wall" else d_c[k].temperature[:, 0]
            v = v + du[-1] * dv
        return v

    def interface(s):
        s = s.reshape(n_s, N)
        q_film = np.empty((n_s, N))
        pad_fields = []
        for k in range(n_s):
            T_pad = conduction.solve(
                np.zeros(N), t_fresh, convection, robin=robin[k], robin_temperature=s[k]
            )
            pad_fields.append(T_pad)
            q_film[k] = -beta[k] * (s[k] - T_pad[0])  # heat flux into the film
        base = []
        for k, system in enumerate(systems):
            base.append(
                system.solve(
                    _inlet(system, t_in_ref[k], t_c_ref, t_fresh, options),
                    t_fresh,
                    q_film[k],
                    t_c_ref,
                )
            )
            memory["marches"] += 1
        t_in_new, t_c_new, du = _closures(
            responses,
            base,
            d_in,
            d_c,
            t_in_ref,
            t_c_ref,
            t_fresh,
            options,
            mixing,
            collar_mode,
            collar_free,
            area_weights,
            w_eta,
            eq.pads,
        )
        out = np.empty((n_s, N))
        for k in range(n_s):
            out[k] = combine(base, du, k, "wall") - q_film[k] / beta[k]
        state["last"] = (t_in_new, t_c_new, q_film)
        return out.ravel(), None, bool(np.all(np.isfinite(out)))

    inner = anderson_fixed_point(
        interface,
        np.asarray(star0, float).ravel(),
        atol=interface_atol,
        depth=INTERFACE_DEPTH,
        max_iterations=INTERFACE_MAX_ITERATIONS,
        relaxation=1.0,
        name="interface",
        warn=False,
    )
    iterations = inner.record.iterations
    if not inner.record.converged:
        # at a low Peclet number (conduction dominated, low speed) the deep
        # Anderson history can drive the Robin iteration away (residual growing
        # to 1e7 K); a shallow,
        # damped restart from the same start converges there
        inner = anderson_fixed_point(
            interface,
            np.asarray(star0, float).ravel(),
            atol=interface_atol,
            depth=INTERFACE_RETRY_DEPTH,
            max_iterations=2 * INTERFACE_MAX_ITERATIONS,
            relaxation=0.5,
            name="interface",
            warn=False,
        )
        iterations += inner.record.iterations
    memory["inner"].append(iterations)
    memory["interface_converged"] = bool(inner.record.converged)
    star_new = np.asarray(inner.gx, dtype=float).reshape(n_s, N)
    failed = (None, (eq, None, viscosity, None), False)
    if "last" not in state:
        memory["interface_failed"] = inner.record.reason
        return failed
    t_in_new, t_c_new, q_film = state["last"]
    if not inner.record.converged:
        memory["interface_failed"] = inner.record.reason
    if not (
        np.all(np.isfinite(star_new))
        and np.all(np.isfinite(t_in_new))
        and np.all(np.asarray(t_in_new) > 0.0)
        and np.isfinite(t_c_new)
        and t_c_new > 0.0
    ):
        # a diverged interface loop (low Peclet number, conduction dominated)
        # gives non-physical inlet or collar temperatures; the map fails (the
        # outer loop flags the point)
        # instead of marching them (which raises)
        memory["interface_failed"] = inner.record.reason
        memory["interface_nonphysical"] = True
        return failed
    memory["star"] = star_new
    pads, films = [], []
    for k, system in enumerate(systems):
        T_pad = conduction.solve(
            np.zeros(N),
            t_fresh,
            convection,
            robin=robin[k],
            robin_temperature=star_new[k],
        )
        q = -beta[k] * (star_new[k] - T_pad[0])
        try:
            film = system.solve(
                _inlet(system, t_in_new[k], t_c_new, t_fresh, options),
                t_fresh,
                q,
                t_c_new,
            )
        except ValueError:
            memory["interface_failed"] = inner.record.reason
            memory["interface_nonphysical"] = True
            return failed
        memory["marches"] += 1
        films.append(film)
        pad = _full_pad_thermal(
            responses[k],
            film,
            t_in_new[k],
            T_pad,
            convection,
            t_fresh,
            conduction.depth,
        )
        pad.interface_temperature = star_new[k]
        pads.append(pad)
    gx = np.concatenate(
        [np.ravel([f.temperature for f in films]), t_in_new, [bath_new, t_c_new]]
    )
    info = (eq, pads, viscosity, t_c_new)
    memory["good"] = (gx, info)
    return gx, info, True


def adiabatic_resolved_point(solver, previous=None, initial=None):
    """Adiabatic fixed point with the film resolved across its thickness.

    The film energy and the viscosity columns of :func:`full_point`, with both
    walls adiabatic and no pad or collar solve; the carry-over and the feed of
    :func:`adiabatic_point`. Anderson(m) on
    ``x = (T_film (n_solved, n_nodes, m), T_in (n_solved), T_bath)`` and, with
    ``deform_type="mechanical"``, the pad deflections. One evaluation: viscosity
    columns and density from ``T_film``; equilibrium (warm-started, cold retry);
    bath temperature from the power loss (flooded feed); then one march per pad.
    With the carry-over mixing, the inlet temperatures are solved exactly by
    superposition of the march's response to them, as in :func:`full_point`.

    Parameters
    ----------
    solver : ThrustSolver
        The solver (geometry, operating point, model; the lubricant must give
        the specific heat and the thermal conductivity).
    previous : OperatingPointSolution, optional
        Solution at another speed or load solved by this model in the same
        mode: its thermal state starts the loop and its film coefficients
        (scaled) the first equilibrium.
    initial : array_like, optional
        Explicit initial ``(c_0, c_x, c_y)`` of the first equilibrium.

    Returns
    -------
    equilibrium : object
        Equilibrium at the last evaluated thermal state.
    state : ThermalState
        Thermal solution (``thermal_type="adiabatic_resolved"``; the pads carry
        the marched film and no pad temperature). ``state.extras`` holds the
        march count (``"marches"``).
    """
    geo = solver.geometry
    mesh = geo.mesh
    op = solver.operating
    model = solver.model
    options = model.thermal
    lub = model.lubricant
    tol = model.tolerances
    speed = float(op.speed)
    t_s = float(op.oil_supply_temperature)
    lub.specific_heat_at(t_s)
    lub.thermal_conductivity_at(t_s)
    flooded = options.feed_type == "flooded"
    rc_supply = float(lub.volumetric_heat_capacity(t_s))
    pads_solved = np.array([0]) if solver.symmetric else np.arange(geo.n_pads)
    n_s = pads_solved.size
    N = mesh.n_nodes
    weight = geo.n_pads / n_s
    override = options.inlet_override(pads_solved)
    mixing = override is None
    eta = cross_film_points(int(options.film_points))
    m = eta.size
    w_eta = _cross_film_weights(eta)
    n_f = n_s * N * m

    prev_state = None if previous is None else getattr(previous, "thermal", None)
    reuse = (
        prev_state is not None
        and prev_state.thermal_type == "adiabatic_resolved"
        and len(prev_state.pads) == n_s
        and bool(previous.converged)
        and prev_state.pads[0].film is not None
        and prev_state.pads[0].film.temperature.shape == (N, m)
    )
    if reuse:
        fields0 = np.array([p.film.temperature for p in prev_state.pads])
        t_in0 = np.asarray(prev_state.inlet_temperature, float)
        bath0 = prev_state.bath_temperature
    else:
        t_in0 = np.full(n_s, t_s) if override is None else override.astype(float)
        fields0 = np.repeat(t_in0[:, None, None], N * m, axis=1).reshape(n_s, N, m)
        bath0 = t_s
    x0 = np.concatenate([fields0.ravel(), t_in0, [bath0]])
    n_th = x0.size

    if initial is not None:
        c_init = np.asarray(initial, float)
    elif reuse:
        c_init = np.asarray(previous.c, dtype=float) * solver._scale_from(
            previous, viscosity=previous.viscosity
        )
    else:
        c_init = solver.initial_guess(None if previous is None else previous)
    # pad deflection (TEHD): appended to the fixed-point vector
    coupling = solver.deflection_coupling(c_init)
    scale = np.ones(n_th)
    ramp = {}
    if coupling is not None:
        x0 = np.concatenate([x0, coupling.pack(solver.deflection_start(previous))])
        scale = np.concatenate([scale, coupling.scale()])
        ramp = {
            "ramp": solver.deflection_ramp(previous),
            "ramp_mask": coupling.ramp_mask(n_th),
        }
    memory = {
        "eq": None,
        "first": True,
        "newton": 0,
        "retries": 0,
        "good": None,
        "marches": 0,
    }

    def unpack(x):
        fields = x[:n_f].reshape(n_s, N, m)
        return fields, x[n_f : n_f + n_s], float(x[n_th - 1])

    def deflection_of(x):
        return None if coupling is None else coupling.unpack(x[n_th:])

    def equilibrium(viscosity, columns, density, defl):
        if memory["first"]:
            memory["first"] = False
            return solver._film_equilibrium(
                viscosity,
                c_init,
                previous=previous,
                initial=initial,
                density=density,
                columns=columns,
                deflection=defl,
            )
        eq = solver._film_equilibrium(
            viscosity,
            c_init,
            warm=memory["eq"],
            density=density,
            columns=columns,
            deflection=defl,
        )
        if not eq.converged:
            memory["newton"] += eq.newton_iterations
            memory["retries"] += 1
            eq = solver._film_equilibrium(
                viscosity, c_init, density=density, columns=columns, deflection=defl
            )
        return eq

    def march(system, inlet_temperature, fresh_temperature):
        memory["marches"] += 1
        return system.solve(inlet_temperature, fresh_temperature)

    def g(x):
        fields, t_in, _ = unpack(x)
        if np.any(~np.isfinite(x)) or np.any(x[:n_th] <= 0.0):
            return x, None, False
        defl = deflection_of(x)
        mu_col = [np.asarray(lub.viscosity(f)) for f in fields]
        columns = [ColumnFilm.from_viscosity(eta, mu) for mu in mu_col]
        viscosity = [c.viscosity for c in columns]
        density = [np.asarray(lub.density_at(f @ w_eta)) for f in fields]
        eq = equilibrium(viscosity, columns, density, defl)
        memory["newton"] += eq.newton_iterations
        if not eq.converged:
            return x, (eq, None, viscosity), False
        memory["eq"] = eq
        responses = [_PadResponse(solver.problem, sol) for sol in eq.solutions]
        power = weight * sum(r.power for r in responses)
        bath_new = (
            t_s + power / (rc_supply * float(options.oil_flow_v)) if flooded else t_s
        )
        t_fresh = bath_new if flooded else t_s
        t_in_ref = t_in if mixing else override.astype(float)

        systems, base, d_in = [], [], []
        for k, sol in enumerate(eq.solutions):
            h = eq.film(geo, k)
            eddy = cp = None
            if model.turbulence and eq.turbulence is not None:
                eddy = eddy_viscosity_profile(
                    eq.turbulence.films[k],
                    mesh,
                    h,
                    sol.p,
                    density[k],
                    speed,
                    model.re_laminar,
                    model.re_turbulent,
                    eta,
                )
                cp = lub.specific_heat_at(fields[k])
            system = MarchedSystem(
                mesh,
                h,
                sol.p,
                speed,
                mu_col[k],
                lub.volumetric_heat_capacity(fields[k]),
                lub.thermal_conductivity_at(fields[k]),
                pad=WallCondition.adiabatic(),
                collar=WallCondition.adiabatic(),
                eddy_viscosity=eddy,
                specific_heat=cp,
                eta=eta,
            )
            systems.append(system)
            base.append(march(system, t_in_ref[k], t_fresh))
            if mixing:
                d_in.append(
                    _MarchDifference(march(system, t_in_ref[k] + 1.0, t_fresh), base[k])
                )
        t_in_new, _, _ = _closures(
            responses,
            base,
            d_in,
            [],
            t_in_ref,
            t_fresh,
            t_fresh,
            options,
            mixing,
            None,
            False,
            None,
            w_eta,
            eq.pads,
        )
        if not (np.all(np.isfinite(t_in_new)) and np.all(t_in_new > 0.0)):
            return x, (eq, None, viscosity), False
        films = (
            [march(s, t_in_new[k], t_fresh) for k, s in enumerate(systems)]
            if mixing
            else base
        )
        pads = [
            _full_pad_thermal(responses[k], film, t_in_new[k])
            for k, film in enumerate(films)
        ]
        gx = np.concatenate(
            [np.ravel([f.temperature for f in films]), t_in_new, [bath_new]]
        )
        if coupling is not None:
            new = coupling.deflections([sol.p for sol in eq.solutions])
            gx = np.concatenate([gx, coupling.image(x[n_th:], new)])
        info = (eq, pads, viscosity)
        memory["good"] = (gx, info)
        return gx, info, True

    result = anderson_fixed_point(
        g,
        x0,
        atol=tol.thermal_atol,
        scale=scale,
        **ramp,
        depth=tol.anderson_depth,
        max_iterations=tol.thermal_max_iterations,
        relaxation=tol.picard_relaxation,
        name="thermal",
        warn=False,
        restart_on_failure=THERMAL_RESTARTS,
        prior=_prior_history(prev_state, x0.size) if reuse else None,
        step_limit=tol.anderson_step_limit,
    )
    record = result.record
    eq, pads, viscosity = result.info if result.info is not None else (None, None, None)
    gx = result.gx
    if pads is None and memory["good"] is not None:
        gx, (eq, pads, viscosity) = memory["good"]
    if pads is None:
        # the very first evaluation failed: report its equilibrium with the
        # isothermal outputs at the supply temperature
        if eq is None:
            eq = solver._film_equilibrium(
                solver.viscosity,
                c_init,
                previous=previous,
                initial=initial,
                deflection=deflection_of(result.x),
            )
            viscosity = [solver.viscosity] * n_s
        pads = [pad_thermal(solver.problem, sol, t_s, t_s, t_s) for sol in eq.solutions]
        t_in, bath = np.full(n_s, t_s), t_s
        eq.converged = False
        if eq.reason == "converged":
            eq.reason = "thermal_" + record.reason
    else:
        _, t_in, bath = unpack(gx)
        if not record.converged:
            eq.converged = False
            eq.reason = "thermal_" + record.reason
    eq.newton_iterations = memory["newton"]
    supply, carry = _supply_and_carryover(
        pads, eq.pads, geo.n_pads, solver.symmetric, options.hot_oil_lambda
    )
    state = ThermalState(
        thermal_type="adiabatic_resolved",
        pads=pads,
        viscosity=viscosity,
        inlet_temperature=np.array(t_in, dtype=float),
        fresh_temperature=bath if flooded else t_s,
        bath_temperature=bath if flooded else t_s,
        collar_temperature=_collar_temperature(options, mesh, pads),
        power_loss=weight * sum(p.power for p in pads),
        supply_flow=supply,
        carry_over_flow=carry,
        record=record,
        weight=weight,
        extras={
            "equilibrium_retries": memory["retries"],
            "marches": memory["marches"],
            "anderson_history": result.history,
        },
    )
    return eq, state


def _inlet(system, inlet_temperature, collar_temperature, fresh_temperature, options):
    """Leading-edge inflow of the march: uniform, or Heinrichson's parabolic
    profile with its pad side not below the fresh-oil temperature."""
    if options.inlet_profile == "parabolic":
        return system.parabolic_inlet(
            inlet_temperature, collar_temperature, floor=fresh_temperature
        )
    return inlet_temperature


class _MarchDifference:
    """Response of the march quantities used by the closures to a unit input."""

    def __init__(self, film, base):
        self.temperature = film.temperature - base.temperature
        self.heat_flux_pad = film.heat_flux_pad - base.heat_flux_pad
        self.heat_flux_collar = film.heat_flux_collar - base.heat_flux_collar
        self.trailing_bulk_temperature = (
            film.trailing_bulk_temperature - base.trailing_bulk_temperature
        )
        self.cell_area = base.cell_area


def _closures(
    responses,
    base,
    d_in,
    d_c,
    t_in_ref,
    t_c_ref,
    t_fresh,
    options,
    mixing,
    collar_mode,
    collar_free,
    area_weights,
    w_eta,
    solved,
):
    """Inlet and collar temperatures of the full model by superposition.

    Unknowns ``u = (dT_in,1..n [mixing], dT_c [free collar])`` about the
    reference values; every closure is linear in them at frozen flow.

    Returns
    -------
    t_in : numpy.ndarray
        Inlet temperature per solved pad, K.
    t_c : float
        Collar temperature, K.
    du : numpy.ndarray
        The unknowns (empty when nothing is free).
    """
    n_s = len(base)
    n_u = (n_s if mixing else 0) + (1 if collar_free else 0)
    if n_u == 0:
        return np.asarray(t_in_ref, float), float(t_c_ref), np.zeros(0)
    A = np.zeros((n_u, n_u))
    rhs = np.zeros(n_u)
    ic = n_u - 1  # index of dT_c when free
    if mixing:
        order = np.argsort(solved)
        position = np.empty(n_s, dtype=int)
        position[order] = np.arange(n_s)
        # upstream pad in the ring of the solved pads (symmetric: the pad itself)
        upstream = order[upstream_pads(n_s)[position]]
        weights = carryover_weights(
            [r.leading_inflow for r in responses],
            options.hot_oil_lambda * np.array([r.trailing_outflow for r in responses]),
            upstream,
        )
        for k in range(n_s):
            u, w = upstream[k], weights[k]
            # T_in,k = w T_tr,u + (1 - w) T_f
            A[k, k] += 1.0
            A[k, u] -= w * d_in[u].trailing_bulk_temperature
            if collar_free:
                A[k, ic] -= w * d_c[u].trailing_bulk_temperature
            rhs[k] = (
                w * base[u].trailing_bulk_temperature
                + (1.0 - w) * t_fresh
                - t_in_ref[k]
            )
    if collar_free:
        row = ic
        if collar_mode == "no_heat_flux":
            # net heat into the collar = 0 (the films' heat flux through the
            # moving surface, summed over the pads)
            def collar_heat(f):
                return float(base[0].cell_area @ f.heat_flux_collar)

            for k in range(n_s):
                if mixing:
                    A[row, k] += collar_heat(d_in[k])
                A[row, ic] += collar_heat(d_c[k])
                rhs[row] -= collar_heat(base[k])
        else:
            # averaged film temperature: T_c = mean over pads of the area-
            # weighted cross-film-mean film temperature
            def mean_t(f):
                return float(area_weights @ (f.temperature @ w_eta))

            A[row, ic] += 1.0
            for k in range(n_s):
                if mixing:
                    A[row, k] -= mean_t(d_in[k]) / n_s
                A[row, ic] -= mean_t(d_c[k]) / n_s
                rhs[row] += mean_t(base[k]) / n_s
            rhs[row] -= t_c_ref
    du = np.linalg.solve(A, rhs)
    t_in = np.asarray(t_in_ref, float) + (du[:n_s] if mixing else 0.0)
    t_c = float(t_c_ref + du[ic]) if collar_free else float(t_c_ref)
    return t_in, t_c, du


def _full_pad_thermal(
    response,
    film,
    inlet_temperature,
    pad_temperature=None,
    convection=None,
    ambient=None,
    depth=None,
):
    """PadThermal of a marched film: film flows from the Reynolds solution,
    temperatures from the marched film and, in the full model, the pad."""
    mesh = film.mesh
    lead = response.lead
    other = response.other
    t_cup = _cup_temperature(film)
    t_boundary = np.where(lead, float(inlet_temperature), t_cup)
    t_boundary = np.where(other, float(film.fresh_temperature), t_boundary)
    return PadThermal(
        temperature=film.temperature @ _cross_film_weights(film.eta),
        flows=edge_flows(mesh, response.flow.node_flow, t_boundary),
        power=response.power,
        dissipation=response.dissipation,
        inlet_temperature=float(inlet_temperature),
        fresh_temperature=float(film.fresh_temperature),
        leading_inflow_nodes=lead.copy(),
        other_inflow_nodes=other.copy(),
        temperature_max=film.temperature.max(axis=1),
        film=film,
        pad_temperature=pad_temperature,
        convection=convection,
        ambient_temperature=None if ambient is None else float(ambient),
        trailing_bulk=float(film.trailing_bulk_temperature),
        pad_depth=None if depth is None else np.asarray(depth, dtype=float),
    )
