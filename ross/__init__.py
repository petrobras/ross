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
from ross.bearings.thrust_pad import *
from ross.bearings.tilting_pad import *
from ross.bearings.squeeze_film_damper import *
from ross.model_reduction import *
from ross.seals.labyrinth_seal import *
from ross.seals.holepattern_seal import *
from ross.seals.hybrid_seal import *
from ross.motors.electric_motor import *
from ross.motors.parameter_estimation import *
from ross.motors.results import *

_pio.templates.default = "ross"
if "ipykernel" in sys.modules:
    _pio.renderers.default = "notebook"
elif "google.colab" in sys.modules:
    _pio.renderers.default = "colab"
else:
    _pio.renderers.default = "browser"
