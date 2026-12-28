"""Fluid-film thrust (axial) bearings.

Built on the geometry-agnostic film core :mod:`ross.bearings.film`.

=================  ==========================================================
Module             Responsibility
=================  ==========================================================
``geometry``       ``ThrustPadGeometry``: sector pads (tilting on point or
                   line pivots, or fixed), pivot frame, film basis
                   ``{1, x, y}``, minimum film, collar map; ``FilmProfile``
                   (taper-land, step, crown, user).
``equilibrium``    Pad equilibrium: damped Newton with the exact Jacobian,
                   bracketed pitch fallback, inclined-slider initial guess.
``thermal``        Thermal models: isoviscous outputs (power, flows),
                   adiabatic film energy with hot-oil carry-over and direct
                   or flooded feed; adiabatic with the film resolved across
                   its thickness; full THD (film energy across the film,
                   pad conduction, convection correlations, collar
                   temperature); Anderson-accelerated thermal loops.
``conduction``     ``PadConduction``: steady 3-D conduction in a pad
                   (extruded film mesh, banded Cholesky).
``plate``          ``MindlinPlate`` (MITC4 Mindlin-Reissner plate on the film
                   mesh), ``PadPlate``: pad bending on a pivot contact patch,
                   line strip or Winkler foundation; compliance matrices of
                   the film pressure and of the pad temperature (TEHD).
``pivot``          Flexible pivots (linear, Hertz sphere on a flat or
                   conformal seat) and the pad mass matrix about the pivot
                   contact point.
``solver``         ``ThrustSolver`` (one operating point),
                   ``OperatingPointSolution``; ``solve_sweep`` (warm-started
                   sweeps, optionally over worker processes).
``results``        ``ThrustBearingResults``: operating and pad tables,
                   fields, plots, re-condensation of the coefficients,
                   save/load (also ``ross.bearings.bearing_results.
                   ThrustPadResults``).
``bearing``        ``FluidFilmThrustBearing`` (a ``BearingElement``),
                   ``FixedPadThrust``, ``ThrustPad`` (tilting pads, legacy
                   argument order) and the examples.
=================  ==========================================================

``ross.bearings.thrust_pad`` re-exports ``ThrustPad`` and
``thrust_pad_example`` (the legacy import path).
"""

from ross.bearings.thrust.bearing import (
    FixedPadThrust,
    FluidFilmThrustBearing,
    ThrustPad,
    fixed_thrust_bearing_example,
    thrust_bearing_example,
    thrust_pad_example,
)
from ross.bearings.thrust.geometry import FilmProfile
from ross.bearings.thrust.solver import ThrustSolver

# FilmProfile is importable from this package but not exported to ``ross``
__all__ = [
    "FluidFilmThrustBearing",
    "FixedPadThrust",
    "ThrustPad",
    "ThrustSolver",
    "thrust_bearing_example",
    "fixed_thrust_bearing_example",
    "thrust_pad_example",
]
