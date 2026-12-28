__version__ = "3.3.0.dev0"
import sys
from plotly import io as _pio

import ross.plotly_theme

from .bearing_seal_element import *
from .faults import *
from .disk_element import *
from .materials import *
from .point_mass import *
from .probe import *
from .results import *
from .rotor_assembly import *
from .shaft_element import *
from .coupling_element import *
from .units import Q_
from .utils import get_data_from_figure, visualize_matrix
from .multi_rotor.multi_rotor import *
from .multi_rotor.gear_element import *
from .multi_rotor.mesh import *
from .bearings.magnetic.amb_models import *
from ross.bearings.magnetic.amb_utils import *
from ross.bearings.magnetic.amb_controllers import laplace_variable
from ross.bearings.lubricants import lubricants_dict
from ross.bearings.bearing_results import *
from ross.bearings.fluid_film_bearing import *
from ross.bearings.fixed_geometry import *
from ross.bearings.plain_journal import *
from ross.bearings.tilting_pad import *
from ross.bearings.squeeze_film_damper import *
from ross.model_reduction import *
from ross.seals.labyrinth_seal import *
from ross.seals.holepattern_seal import *
from ross.seals.hybrid_seal import *
from ross.motors.motor_element import *
from ross.motors.parameter_estimation import *
from ross.motors.results import *

# Names exported lazily: their package is imported at the first access
# (``ross.FluidFilmThrustBearing``, ``from ross import ...``, ``getattr``), so
# ``import ross`` does not pay for the thrust-bearing modules and their numba
# kernels. The thrust tuple equals ``ross.bearings.thrust.__all__`` (tested);
# ``ThrustPadResults`` is the lazy alias of ``ross.bearings.bearing_results``.
_LAZY_EXPORTS = {
    "ross.bearings.bearing_results": ("ThrustPadResults",),
    "ross.bearings.thrust": (
        "FluidFilmThrustBearing",
        "FixedPadThrust",
        "ThrustPad",
        "ThrustSolver",
        "thrust_bearing_example",
        "fixed_thrust_bearing_example",
        "thrust_pad_example",
    ),
}
_LAZY_NAMES = {
    name: module for module, names in _LAZY_EXPORTS.items() for name in names
}


def __getattr__(name):
    module = _LAZY_NAMES.get(name)
    if module is None:
        raise AttributeError(f"module 'ross' has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_NAMES))


__all__ = sorted({n for n in globals() if not n.startswith("_")} | set(_LAZY_NAMES))

_pio.templates.default = "ross"
if "ipykernel" in sys.modules:
    _pio.renderers.default = "notebook"
elif "google.colab" in sys.modules:
    _pio.renderers.default = "colab"
else:
    _pio.renderers.default = "browser"
