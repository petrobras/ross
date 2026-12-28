"""Tilting-pad thrust bearing (legacy import path).

:class:`ThrustPad` is the tilting-pad configuration of
:class:`ross.bearings.thrust.FluidFilmThrustBearing`
(:mod:`ross.bearings.thrust.bearing`); this module re-exports it and
:func:`thrust_pad_example` so that ``from ross.bearings.thrust_pad import
ThrustPad`` keeps working.
"""

from ross.bearings.thrust.bearing import ThrustPad, thrust_pad_example

__all__ = ["ThrustPad", "thrust_pad_example"]
