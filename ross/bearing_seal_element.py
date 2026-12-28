"""Bearing Element module.

This module defines the BearingElement classes which will be used to represent the rotor
bearings and seals.
"""

import numpy as np
import pint
import re
import warnings
from inspect import signature
from prettytable import PrettyTable
from numpy.polynomial import Polynomial
from plotly import graph_objects as go
from scipy import interpolate as interpolate
from scipy.optimize import brentq

from ross.bearings.magnetic.amb_controllers import laplace_variable
from ross.element import Element
from ross.plotly_theme import color_shades
from ross.units import Q_, check_units, rotational_coefficient_units, units
from ross.utils import (
    read_table_file,
    is_scalar,
    is_scalar_or_list,
    is_transfer_function_or_none,
    is_list_or_none,
)

__all__ = [
    "MIN_RECOMMENDED_AXIS_POINTS",
    "BearingCoefficient",
    "BearingElement",
    "SealElement",
    "BallBearingElement",
    "RollerBearingElement",
    "MagneticBearingElement",
    "CylindricalBearing",
]


MIN_RECOMMENDED_AXIS_POINTS = 5
INTERPOLATION_METHODS = ("pchip", "linear")
SPEED_EXTRAPOLATIONS = ("linear", "hold_above")

# Degrees of freedom of a bearing node, in the rotor node order, and the
# one-letter symbols used in the coefficient names (a = alpha, rotation about
# x; b = beta, rotation about y).
_DOF_NAMES = ("x_0", "y_0", "z_0", "alpha_0", "beta_0")
_DOF_SYMBOLS = ("x", "y", "z", "a", "b")

# Rotational coefficients: given by keyword, created only when nonzero.
# fmt: off
_ROTATIONAL_PAIRS = (
    "aa", "ab", "ba", "bb",                          # tilt-tilt
    "za", "zb", "az", "bz",                          # axial-tilt
    "xa", "xb", "ya", "yb", "ax", "bx", "ay", "by",  # lateral-tilt (reserved)
)
# fmt: on
ROTATIONAL_COEFFICIENTS = tuple(
    f"{prefix}{pair}" for prefix in "kcm" for pair in _ROTATIONAL_PAIRS
)
_ROTATIONAL_KEYS = tuple(f"{name}_interpolated" for name in ROTATIONAL_COEFFICIENTS)
_ROTATIONAL_KEY_SET = frozenset(_ROTATIONAL_KEYS)
_TRANSLATIONAL_PAIRS = frozenset(("xx", "xy", "yx", "yy", "zz"))
_COEFFICIENT_NAME = re.compile(r"^[kcm][xyzab]{2}$")
_DEFAULT_UNITS_BY_KIND = {"k": "N/m", "c": "N*s/m", "m": "kg"}


def coefficient_units(name):
    """Return the SI unit of a bearing coefficient from its name.

    Parameters
    ----------
    name : str
        Coefficient name, e.g. ``"kxx"``, ``"kaa"`` or ``"cza"``.

    Returns
    -------
    unit : str
        Unit string understood by pint.

    Examples
    --------
    >>> coefficient_units("kxx"), coefficient_units("kaa"), coefficient_units("kza")
    ('N/m', 'N*m/rad', 'N/rad')
    """
    if name in rotational_coefficient_units:
        return rotational_coefficient_units[name]
    if _COEFFICIENT_NAME.match(name) and name in units:
        return units[name]
    return _DEFAULT_UNITS_BY_KIND[name[0]]


def _display_units(name, requested):
    """Unit used to show a coefficient: ``requested`` when compatible, else SI."""
    si_units = coefficient_units(name)
    if requested is None or requested == si_units:
        return si_units
    try:
        Q_(1.0, si_units).to(requested)
    except pint.DimensionalityError:
        return si_units
    return requested


class _AxisInterpolator:
    """Interpolate a table along its first axis with linear end extrapolation.

    Parameters
    ----------
    axis : array
        Strictly increasing tabulation points, shape ``(n,)``.
    values : array
        Table values, shape ``(n, ...)``.
    interpolation : str
        ``"pchip"`` (shape-preserving piecewise cubic Hermite, falling back to
        linear with two points) or ``"linear"``.
    """

    def __init__(self, axis, values, interpolation):
        self.axis = np.asarray(axis, dtype=np.float64)
        self.values = np.asarray(values, dtype=np.float64)
        self.lower, self.upper = self.axis[0], self.axis[-1]

        if len(self.axis) == 1:
            self._interpolated = None
            self._slopes = None
        elif len(self.axis) == 2 or interpolation == "linear":
            self._interpolated = interpolate.interp1d(
                self.axis, self.values, axis=0, kind="linear", fill_value="extrapolate"
            )
            self._slopes = None
        else:
            self._interpolated = interpolate.PchipInterpolator(
                self.axis, self.values, axis=0, extrapolate=True
            )
            derivative = self._interpolated.derivative()
            self._slopes = (derivative(self.lower), derivative(self.upper))

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        if self._interpolated is None:
            return np.broadcast_to(
                self.values[0], x.shape + self.values.shape[1:]
            ).copy()
        if self._slopes is None:
            return self._interpolated(x)

        clipped = np.clip(x, self.lower, self.upper)
        result = self._interpolated(clipped)
        trailing = (None,) * (self.values.ndim - 1)
        offset = (x - clipped)[(...,) + trailing]
        below = (x < self.lower)[(...,) + trailing]
        slope = np.where(below, self._slopes[0], self._slopes[1])
        return result + offset * slope


class BearingCoefficient:
    """One interpolated bearing coefficient with its tabulation axes.

    Wraps a single dynamic coefficient (e.g. kxx) together with the axes it
    is tabulated on. The kind of table is defined by the axes given at
    construction:

    - no axis: constant coefficient;
    - ``speed``: 1-D table over the rotor speed axis (base flow);
    - ``frequency``: 1-D table over the excitation (whirl) frequency axis;
    - both axes: 2-D table with shape ``(len(speed), len(frequency))``.

    Evaluating the object follows the axes it carries: a 1-D speed table is
    interpolated at the rotor speed and is constant with respect to the whirl
    frequency, a 1-D frequency table is interpolated at the whirl frequency
    and is constant with respect to the speed, and a 2-D table is
    interpolated on both axes (along the speed axis first, then along the
    frequency axis). When a single value is given, the synchronous diagonal
    (``speed == frequency``) is evaluated, which preserves the behavior of
    the single-axis interpolators used before the two axes were decoupled.

    Tables are interpolated with a shape-preserving piecewise cubic Hermite
    polynomial (PCHIP) on each axis, which passes through the tabulated
    values and does not overshoot between them; two points give linear
    interpolation. Outside the tabulated range the coefficient is
    extrapolated linearly from the end slope. Coefficient tables of bearings
    and seals are smooth and mostly monotonic, so at least
    ``MIN_RECOMMENDED_AXIS_POINTS`` points per axis, spanning the analysis
    range, give reliable interpolation.

    Parameters
    ----------
    coefficient : float, array
        Coefficient table. A scalar is broadcast to the axes shape; 1-D and
        2-D arrays must match the axes lengths.
    speed : array, optional
        Rotor speed axis (rad/s).
        Default is None.
    frequency : array, optional
        Excitation (whirl) frequency axis (rad/s).
        Default is None.
    interpolation : str, optional
        ``"pchip"`` (default) or ``"linear"`` interpolation along each axis.

    Attributes
    ----------
    kind : str
        ``"constant"``, ``"speed"``, ``"frequency"`` or ``"grid"``.
    values : list
        The coefficient table as a (nested) list of floats.

    Examples
    --------
    >>> import numpy as np
    >>> coefficient = BearingCoefficient(
    ...     [[1e6, 2e6], [3e6, 4e6]], speed=[100.0, 200.0], frequency=[50.0, 150.0]
    ... )
    >>> float(coefficient(frequency=100.0, speed=100.0))
    1500000.0
    >>> float(coefficient(150.0))
    3000000.0
    """

    def __init__(self, coefficient, speed=None, frequency=None, interpolation="pchip"):
        self.speed = speed
        self.frequency = frequency
        if interpolation not in INTERPOLATION_METHODS:
            raise ValueError(
                f"interpolation must be one of {INTERPOLATION_METHODS}, "
                f"not {interpolation!r}"
            )
        self.interpolation = interpolation

        dimension_error = ValueError(
            "Arguments (coefficients, speed and frequency) must have the same dimension"
        )

        if isinstance(coefficient, (int, float)):
            if speed is not None and frequency is not None:
                coefficient = np.full((len(speed), len(frequency)), float(coefficient))
            elif speed is not None:
                coefficient = np.full(len(speed), float(coefficient))
            elif frequency is not None:
                coefficient = np.full(len(frequency), float(coefficient))
            else:
                coefficient = np.array([float(coefficient)])

        try:
            coefficient = np.asarray(coefficient, dtype=np.float64)
        except (TypeError, ValueError):
            raise dimension_error

        for name, axis in (("speed", speed), ("frequency", frequency)):
            if axis is not None and len(axis) > 1 and np.any(np.diff(axis) <= 0):
                raise ValueError(
                    f"The {name} axis must be strictly increasing for coefficient tables"
                )

        if speed is not None and frequency is not None:
            if coefficient.shape != (len(speed), len(frequency)):
                raise dimension_error
            self.kind = "grid"
            self._interpolated = _AxisInterpolator(speed, coefficient, interpolation)
        elif speed is not None or frequency is not None:
            axis = speed if speed is not None else frequency
            if coefficient.shape != (len(axis),):
                raise dimension_error
            self.kind = "speed" if speed is not None else "frequency"
            self._interpolated = _AxisInterpolator(axis, coefficient, interpolation)
        else:
            if coefficient.shape != (1,):
                raise dimension_error
            self.kind = "constant"
            self._interpolated = None

        self.values = coefficient.tolist()

    def __call__(self, frequency=None, speed=None):
        """Evaluate the coefficient.

        Parameters
        ----------
        frequency : float, array, optional
            Excitation (whirl) frequency (rad/s). Default is ``speed``
            (synchronous evaluation).
        speed : float, array, optional
            Rotor speed (rad/s). Default is ``frequency`` (synchronous
            evaluation).

        Returns
        -------
        value : np.ndarray
            The interpolated coefficient, with the broadcast shape of the
            inputs (a 0-d array for scalar inputs).

        Examples
        --------
        >>> coefficient = BearingCoefficient([1e6, 2e6], speed=[100.0, 200.0])
        >>> float(coefficient(150.0))
        1500000.0
        >>> float(coefficient(frequency=1000.0, speed=150.0))
        1500000.0
        """
        if frequency is None and speed is None:
            if self.kind == "constant":
                return np.asarray(self.values[0])
            raise TypeError(
                "A frequency or speed is required to evaluate a tabulated coefficient"
            )
        if frequency is None:
            frequency = speed
        if speed is None:
            speed = frequency

        if self.kind == "constant":
            return np.full(np.shape(frequency), self.values[0])
        if self.kind == "speed":
            return self._interpolated(speed)
        if self.kind == "frequency":
            return self._interpolated(frequency)

        frequency, speed = np.broadcast_arrays(
            np.asarray(frequency, dtype=np.float64),
            np.asarray(speed, dtype=np.float64),
        )
        rows = self._interpolated(speed.ravel())
        result = np.array(
            [
                _AxisInterpolator(self.frequency, row, self.interpolation)(f)
                for row, f in zip(rows, frequency.ravel(), strict=True)
            ]
        )
        return result.reshape(frequency.shape)

    def extrapolates(self, frequency=None, speed=None):
        """Tell whether evaluating at the given values leaves the table axes.

        Parameters
        ----------
        frequency : float, array, optional
            Excitation (whirl) frequencies (rad/s) to check against the
            frequency axis.
        speed : float, array, optional
            Rotor speeds (rad/s) to check against the speed axis.

        Returns
        -------
        bool
        """
        for axis, values in ((self.speed, speed), (self.frequency, frequency)):
            if axis is None or values is None:
                continue
            values = np.asarray(values, dtype=np.float64)
            if np.min(values) < np.min(axis) or np.max(values) > np.max(axis):
                return True
        return False

    def __repr__(self):
        return f"BearingCoefficient(kind={self.kind!r}, values={self.values})"


class BearingElement(Element):
    """A bearing element.

    This class will create a bearing element.
    Parameters can be a constant value or speed / frequency dependent.

    Attributes
    ----------
    _save_attrs : list
        Extra instance attributes to persist on save/load, beyond __init__
        parameters and coefficients. Subclasses can extend this to include
        derived quantities that are expensive to recompute.
    _legend_group : str
        Name of the legend entry under which the element is drawn in
        :py:meth:`ross.Rotor.plot_rotor`.

    The coefficient table is declared by the axis arguments:

    - ``speed`` only: a 1-D table over the rotor speed (the base flow), which
      is what fluid-film bearings and seals produce. The coefficients are
      interpolated at the rotor speed and are constant with respect to the
      excitation (whirl) frequency.
    - ``frequency`` only: a 1-D table over the excitation (whirl) frequency,
      which is what elements reacting to the vibration frequency produce
      (e.g. magnetic bearings and squeeze film dampers). The coefficients are
      interpolated at the whirl frequency and are constant with respect to
      the rotor speed.
    - both ``speed`` and ``frequency``: a 2-D table with shape
      ``(len(speed), len(frequency))`` interpolated on both axes.

    In synchronous analyses (the default of every ``run_*`` method) the speed
    and the frequency are the same value, so the three kinds of table give the
    same results as long as they describe the same coefficients.

    Tables are interpolated along each axis with a shape-preserving cubic
    (PCHIP) that passes through the tabulated values without overshooting,
    and extrapolated linearly from the end slopes; ``interpolation="linear"``
    selects piecewise-linear interpolation instead. Give at least
    ``MIN_RECOMMENDED_AXIS_POINTS`` (5) points per axis spanning the analysis
    range: analyses interpolating sparser tables issue a warning.

    Parameters
    ----------
    n : int
        Node which the bearing will be located in
    kxx : float, array, pint.Quantity
        Direct stiffness in the x direction (N/m).
    cxx : float, array, pint.Quantity
        Direct damping in the x direction (N*s/m).
    mxx : float, array, pint.Quantity
        Direct mass in the x direction (kg).
        Default is 0.
    kyy : float, array, pint.Quantity, optional
        Direct stiffness in the y direction (N/m).
        Default is kxx.
    cyy : float, array, pint.Quantity, optional
        Direct damping in the y direction (N*s/m).
        Default is cxx.
    myy : float, array, pint.Quantity, optional
        Direct mass in the y direction (kg).
        Default is mxx.
    kxy : float, array, pint.Quantity, optional
        Cross coupled stiffness in the x direction (N/m).
        Default is 0.
    cxy : float, array, pint.Quantity, optional
        Cross coupled damping in the x direction (N*s/m).
        Default is 0.
    mxy : float, array, pint.Quantity, optional
        Cross coupled mass in the x direction (kg).
        Default is 0.
    kyx : float, array, pint.Quantity, optional
        Cross coupled stiffness in the y direction (N/m).
        Default is 0.
    cyx : float, array, pint.Quantity, optional
        Cross coupled damping in the y direction (N*s/m).
        Default is 0.
    myx : float, array, pint.Quantity, optional
        Cross coupled mass in the y direction (kg).
        Default is 0.
    kzz : float, array, pint.Quantity, optional
        Direct stiffness in the z direction (N/m).
        Default is 0.
    czz : float, array, pint.Quantity, optional
        Direct damping in the z direction (N*s/m).
        Default is 0.
    mzz : float, array, pint.Quantity, optional
        Direct mass in the z direction (kg).
        Default is 0.
    speed : array, pint.Quantity, optional
        Rotor speed axis of the coefficient table (rad/s).
        Default is None.
    frequency : array, pint.Quantity, optional
        Excitation (whirl) frequency axis of the coefficient table (rad/s).
        Default is None.
    tag : str, optional
        A tag to name the element
        Default is None.
    n_link : int, optional
        Node to which the bearing will connect. If None the bearing is
        connected to ground.
        Default is None.
    scale_factor : float, optional
        The scale factor is used to scale the bearing drawing.
        Default is 1.
    color : str, optional
        A color to be used when the element is represented.
        Default is '#355d7a' (Cardinal).
    interpolation : str, optional
        Interpolation of the coefficient tables along each axis: ``"pchip"``
        (shape-preserving cubic, default) or ``"linear"``.
    radial_clearance : float, pint.Quantity, optional
        Radial clearance between the rotor and the stationary part at this
        element (m). When given, the element is treated as a close-clearance
        location by :meth:`ross.Rotor.run_clearance_analysis`.
        Default is None.
    speed_extrapolation : str, optional
        Keyword-only, passed through ``**kwargs``. Extrapolation of the speed
        axis of the tables: ``"linear"`` (default, the end slopes) or
        ``"hold_above"``, which holds the coefficients at their values of the
        last tabulated speed above it (and warns once per element) while
        keeping the linear extrapolation below the first speed. Fluid-film
        thrust bearings use ``"hold_above"``: their coefficients fall roughly
        as ``speed**-0.5``, so a linear end extrapolation crosses zero. It is
        saved with the element (only when not ``"linear"``).
    **kwargs : float, array, pint.Quantity, optional
        Rotational coefficients, by name (``a`` is alpha, the rotation about
        x; ``b`` is beta, the rotation about y), each a constant or a table
        on the same axes as the translational coefficients:

        - tilt-tilt ``kaa, kab, kba, kbb`` (N*m/rad), ``caa, ...``
          (N*m*s/rad), ``maa, ...`` (kg*m**2);
        - axial-tilt ``kza, kzb`` (N/rad) and ``kaz, kbz`` (N), and the
          ``c`` (times s) and ``m`` (kg*m/rad, kg*m) terms;
        - lateral-tilt ``kxa, kxb, kya, kyb`` (N/rad) and ``kax, kbx, kay,
          kby`` (N), likewise for ``c`` and ``m`` (reserved; no ROSS element
          produces them yet).

        A rotational coefficient exists only when it is given and not
        identically zero. When at least one exists the element has the five
        degrees of freedom ``x, y, z, alpha, beta`` (see
        :meth:`dof_mapping`); otherwise it keeps ``x, y, z`` and every output
        (matrices, tables, saved files) is the same as without them. Any other
        name of the form ``[kcm][xyzab][xyzab]`` raises ``TypeError``.

    Examples
    --------
    >>> # A bearing element located in the first rotor node, with these
    >>> # following stiffness and damping coefficients and speed range from
    >>> # 0 to 200 rad/s
    >>> import ross as rs
    >>> kxx = 1e6
    >>> kyy = 0.8e6
    >>> cxx = 2e2
    >>> cyy = 1.5e2
    >>> speed = np.linspace(0, 200, 11)
    >>> bearing0 = rs.BearingElement(n=0, kxx=kxx, kyy=kyy, cxx=cxx, cyy=cyy, speed=speed)
    >>> bearing0.K(speed[-1])
    array([[1000000.,       0.,       0.],
           [      0.,  800000.,       0.],
           [      0.,       0.,       0.]])
    >>> bearing0.C(speed[-1])
    array([[200.,   0.,   0.],
           [  0., 150.,   0.],
           [  0.,   0.,   0.]])

    A 2-D table declares both axes; the coefficients are then evaluated at
    a (frequency, speed) pair, and at the synchronous diagonal when a single
    value is given:
    >>> bearing2d = rs.BearingElement(
    ...     n=0,
    ...     kxx=[[1e6, 2e6], [3e6, 4e6]],
    ...     cxx=[[1e2, 2e2], [3e2, 4e2]],
    ...     speed=[100.0, 200.0],
    ...     frequency=[50.0, 150.0],
    ... )
    >>> bearing2d.K(frequency=100.0, speed=200.0)[0, 0]
    3500000.0
    >>> bearing2d.K(150.0)[0, 0]
    3000000.0

    Rotational coefficients add the alpha and beta degrees of freedom:
    >>> tilt = rs.BearingElement(n=0, kxx=1e6, cxx=0, kzz=1e5, kaa=2e4, kbb=2e4)
    >>> list(tilt.dof_mapping())
    ['x_0', 'y_0', 'z_0', 'alpha_0', 'beta_0']
    >>> tilt.K(0)[3:, 3:]
    array([[20000.,     0.],
           [    0., 20000.]])
    """

    _save_attrs = []
    _legend_group = "Bearing"

    @check_units
    def __init__(
        self,
        n,
        kxx,
        cxx,
        mxx=0,
        kyy=None,
        kxy=0,
        kyx=0,
        cyy=None,
        cxy=0,
        cyx=0,
        myy=None,
        mxy=0,
        myx=0,
        kzz=0,
        czz=0,
        mzz=0,
        speed=None,
        frequency=None,
        tag=None,
        n_link=None,
        scale_factor=1,
        color="#355d7a",
        interpolation="pchip",
        radial_clearance=None,
        **kwargs,
    ):
        self.speed = self._axis_array(speed)
        self.frequency = self._axis_array(frequency)
        self.interpolation = interpolation

        if kyy is None:
            kyy = kxx
        if cyy is None:
            cyy = cxx
        if myy is None:
            myy = mxx

        args = [
            "kxx",
            "kyy",
            "kxy",
            "kyx",
            "kzz",
            "cxx",
            "cyy",
            "cxy",
            "cyx",
            "czz",
            "mxx",
            "myy",
            "mxy",
            "myx",
            "mzz",
        ]

        # all args to coefficients.  output of locals() should be READ ONLY
        args_dict = locals()

        for arg in args:
            interpolated = BearingCoefficient(
                args_dict[arg],
                speed=self.speed,
                frequency=self.frequency,
                interpolation=interpolation,
            )
            setattr(self, arg, interpolated.values)
            setattr(self, f"{arg}_interpolated", interpolated)

        speed_extrapolation = kwargs.pop("speed_extrapolation", "linear")
        if speed_extrapolation not in SPEED_EXTRAPOLATIONS:
            raise ValueError(
                f"speed_extrapolation must be one of {SPEED_EXTRAPOLATIONS}, "
                f"not {speed_extrapolation!r}"
            )
        if speed_extrapolation != "linear":
            # stored only when not the default, so other elements (and their
            # saved files) are unchanged
            self.speed_extrapolation = speed_extrapolation
        self._set_rotational_coefficients(kwargs)

        self.n = n
        self.n_link = n_link
        self.tag = tag
        self.color = color
        self.scale_factor = scale_factor
        self.dof_global_index = None
        if radial_clearance is not None or not hasattr(self, "radial_clearance"):
            self.radial_clearance = radial_clearance

    def _set_rotational_coefficients(self, kwargs):
        """Create the rotational coefficients given in ``kwargs``.

        Only coefficients that are given and not identically zero get a
        ``BearingCoefficient`` (lazy creation), so an element without them has
        exactly the attributes, matrices and saved data of a 3-DOF element.

        Parameters
        ----------
        kwargs : dict
            Keyword arguments passed to ``__init__`` beyond the named ones.

        Raises
        ------
        TypeError
            For a coefficient-like name (``[kcm][xyzab][xyzab]``) that is not
            a bearing coefficient.
        """
        unknown = sorted(
            name
            for name in kwargs
            if _COEFFICIENT_NAME.match(name) and name not in ROTATIONAL_COEFFICIENTS
        )
        if unknown:
            raise TypeError(
                f"Unknown bearing coefficient(s) {unknown}. Translational "
                "coefficients are kxx, kyy, kxy, kyx, kzz (and c, m likewise); "
                f"rotational coefficients are {list(ROTATIONAL_COEFFICIENTS)}."
            )

        for name in ROTATIONAL_COEFFICIENTS:
            value = kwargs.get(name)
            if value is None:
                continue
            interpolated = BearingCoefficient(
                value,
                speed=self.speed,
                frequency=self.frequency,
                interpolation=self.interpolation,
            )
            if not np.any(np.asarray(interpolated.values) != 0):
                continue
            setattr(self, name, interpolated.values)
            setattr(self, f"{name}_interpolated", interpolated)

    def _evaluate_coefficient(self, name, frequency=None, speed=None):
        """Evaluate a coefficient by name; an absent rotational one is zero."""
        interpolated = getattr(self, f"{name}_interpolated", None)
        if interpolated is None:
            if name not in ROTATIONAL_COEFFICIENTS:
                raise AttributeError(
                    f"{type(self).__name__} has no coefficient {name!r}"
                )
            return np.zeros(np.broadcast(frequency, speed).shape)
        if self.__dict__.get("speed_extrapolation") == "hold_above":
            # the same hold as K(), C() (format_table, plot use this path)
            speed = self._hold_above_speed(frequency, speed)
        return interpolated(frequency, speed)

    def _rotational_coefficient_list(self):
        """Names of the rotational coefficients this element has."""
        return [
            name
            for name, key in zip(ROTATIONAL_COEFFICIENTS, _ROTATIONAL_KEYS, strict=True)
            if key in self.__dict__
        ]

    def _dof_symbols(self):
        """One-letter symbols of the element DOFs (x, y, z[, a, b])."""
        if not _ROTATIONAL_KEY_SET.isdisjoint(self.__dict__):
            return _DOF_SYMBOLS
        return _DOF_SYMBOLS[:3]

    def _coefficient_matrix(self, prefix, frequency, speed):
        """Assemble the K, C or M matrix of the element DOFs.

        Entry ``(i, j)`` is the coefficient ``prefix + s_i + s_j`` with the
        DOF symbols ``s`` of :meth:`_dof_symbols`; pairs without a coefficient
        (e.g. ``xz``) are zero. With ``n_link`` the block form
        ``[[A, -A], [-A, A]]`` is returned.
        """
        symbols = self._dof_symbols()
        if self.__dict__.get("speed_extrapolation") == "hold_above":
            speed = self._hold_above_speed(frequency, speed)

        def value(pair):
            if pair in _TRANSLATIONAL_PAIRS:
                interpolated = getattr(self, f"{prefix}{pair}_interpolated")
            else:
                interpolated = self.__dict__.get(f"{prefix}{pair}_interpolated")
            if interpolated is None:
                return 0
            return interpolated(frequency, speed)

        matrix = np.array(
            [[value(f"{row}{col}") for col in symbols] for row in symbols]
        )

        if self.n_link is not None:
            # fmt: off
            matrix = np.vstack((np.hstack([matrix, -matrix]),
                                np.hstack([-matrix, matrix])))
            # fmt: on
            if self.__dict__.get("_link_tilt_grounded", False):
                # the link node has no alpha, beta (a point mass): drop them,
                # which grounds the tilt block at the element node
                n_dof = len(symbols)
                keep = list(range(n_dof + 3))
                matrix = matrix[np.ix_(keep, keep)]

        return matrix

    def _hold_above_speed(self, frequency, speed):
        """Speed clamped to the last tabulated speed (``"hold_above"``).

        A speed above the table warns once per element. Without a speed axis
        of two or more points the input is returned unchanged.
        """
        axis = self.__dict__.get("speed")
        given = speed if speed is not None else frequency
        if axis is None or np.size(axis) < 2 or given is None:
            return speed
        top = float(np.max(axis))
        values = np.asarray(given, dtype=float)
        if not np.any(values > top * (1.0 + 1e-9)):
            return speed
        if not self.__dict__.get("_warned_above_speeds", False):
            self._warned_above_speeds = True
            warnings.warn(
                f"{type(self).__name__} {self.tag!r}: coefficients evaluated at "
                f"{float(np.max(values)):.6g} rad/s, above the last tabulated "
                f"speed {top:.6g} rad/s; they are held at the last tabulated "
                "values (speed_extrapolation='hold_above'; tabulate the "
                "element over the analysis speed range)",
                UserWarning,
                stacklevel=5,
            )
        return np.minimum(values, top)

    def _set_link_tilt_grounded(self, grounded):
        """Ground the tilt block of an ``n_link`` element (set by the rotor).

        :class:`~ross.Rotor` calls it when it maps the DOFs: an element with
        rotational coefficients linked to a point-mass node (x, y, z only)
        keeps the alpha, beta rows and columns of its own node and drops
        those of the link node, so ``K``, ``C`` and ``M`` are 8 x 8. The flag
        is stored only when True, so other elements are unchanged.

        Parameters
        ----------
        grounded : bool
            True to ground the tilt block of the link.
        """
        if grounded:
            self._link_tilt_grounded = True
        else:
            self.__dict__.pop("_link_tilt_grounded", None)

    @property
    def radial_support(self):
        """Whether the element supports the rotor radially (x, y).

        False when ``kxx`` and ``kyy`` are zero over the whole table and no
        other lateral coefficient (any stiffness, damping or mass term with an
        x or y index, e.g. ``kxy``, ``cxx``, ``kxa``) is set, as for a thrust
        bearing. ``run_static`` and ``run_ucs`` skip elements without radial
        support, and the analyses that read "the first bearing" use the first
        radial support.

        Returns
        -------
        bool

        Examples
        --------
        >>> bearing_example().radial_support
        True
        >>> BearingElement(n=0, kxx=0, cxx=0, kzz=1e9).radial_support
        False
        """
        for key, interpolated in self.__dict__.items():
            name = key[: -len("_interpolated")]
            if not key.endswith("_interpolated") or not _COEFFICIENT_NAME.match(name):
                continue
            if "x" not in name[1:] and "y" not in name[1:]:
                continue
            if np.any(np.asarray(interpolated.values, dtype=float) != 0):
                return True
        return False

    @staticmethod
    def _axis_array(axis):
        """Return a tabulation axis as a 1-D float array (or None)."""
        if axis is None:
            return None
        return np.atleast_1d(np.asarray(axis, dtype=np.float64))

    def _get_coefficient_list(self, ignore_mass=False):
        """List with all bearing coefficients as strings

        Parameters
        ----------
        ignore_mass : bool, optional
            If True, mass coefficients are excluded from the list.
            Default is False.
        """
        coefficients = [
            attr.replace("_interpolated", "")
            for attr in self.__dict__.keys()
            if "_interpolated" in attr
        ]

        if ignore_mass:
            coefficients = [coeff for coeff in coefficients if "m" not in coeff]

        return coefficients

    def plot(
        self,
        coefficients=None,
        frequency_units="rad/s",
        stiffness_units="N/m",
        damping_units="N*s/m",
        mass_units="kg",
        fig=None,
        **kwargs,
    ):
        """Plot coefficient vs speed or frequency.

        Coefficients are plotted against the axis they are tabulated on:
        the rotor speed axis, the excitation (whirl) frequency axis, or, for
        2-D tables, one curve per rotor speed against the frequency axis.

        Parameters
        ----------
        coefficients : list, str
            List or str with the coefficients to plot.
        frequency_units : str, optional
            Units for the speed or frequency axis.
            Default is rad/s.
        stiffness_units : str, optional
            Stiffness units.
            Default is N/m. Rotational coefficients whose unit is not
            compatible with it (e.g. ``kaa`` in N*m/rad) are plotted in their
            own SI unit; coefficients with different units cannot share a plot.
        damping_units : str, optional
            Damping units.
            Default is N*s/m. Same rule as ``stiffness_units``.
        mass_units : str, optional
            Mass units.
            Default is kg. Same rule as ``stiffness_units``.
        **kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.

        Example
        -------
        >>> bearing = bearing_example()
        >>> fig = bearing.plot('kxx')
        >>> # fig.show()
        """
        if fig is None:
            fig = go.Figure()

        if isinstance(coefficients, str):
            coefficients = [coefficients]
        # check coefficients consistency
        coefficients_set = set([coeff[0] for coeff in coefficients])
        if len(coefficients_set) > 1:
            raise ValueError(
                "Can only plot stiffness, damping or mass in the same plot."
            )

        coeff_to_plot = coefficients_set.pop()

        units_set = {coefficient_units(coeff) for coeff in coefficients}
        if len(units_set) > 1:
            raise ValueError(
                "Can only plot coefficients with the same units in the same plot "
                f"(got {sorted(units_set)})."
            )
        default_units = units_set.pop()
        requested_units = {"k": stiffness_units, "c": damping_units, "m": mass_units}
        y_units = _display_units(coefficients[0], requested_units[coeff_to_plot])

        if self.speed is None and self.frequency is None:
            raise ValueError("Plot requires an element with a speed or frequency axis")

        if self.speed is not None and self.frequency is not None:
            _x_range = np.linspace(min(self.frequency), max(self.frequency), 30)
            x_label = "Frequency"
            curves = [(speed, f" (speed={speed:.1f} rad/s)") for speed in self.speed]
        elif self.speed is not None:
            _x_range = np.linspace(min(self.speed), max(self.speed), 30)
            x_label = "Speed"
            curves = [(None, "")]
        else:
            _x_range = np.linspace(min(self.frequency), max(self.frequency), 30)
            x_label = "Frequency"
            curves = [(None, "")]

        x_range = Q_(_x_range, "rad/s").to(frequency_units).m

        for coeff in coefficients:
            for speed, name_suffix in curves:
                y_value = self._evaluate_coefficient(coeff, _x_range, speed)
                y_value = Q_(y_value, default_units).to(y_units).m

                fig.add_trace(
                    go.Scatter(
                        x=x_range,
                        y=y_value,
                        mode="lines",
                        showlegend=True,
                        hovertemplate=(
                            f"{x_label} ({frequency_units}): %{{x:.2f}}<br>"
                            f" Coefficient ({y_units}): %{{y:.3e}}"
                        ),
                        name=f"{coeff}{name_suffix}",
                    )
                )

        fig.update_xaxes(title_text=f"{x_label} ({frequency_units})")
        fig.update_yaxes(exponentformat="power")
        fig.update_layout(**kwargs)

        return fig

    @check_units
    def format_table(
        self,
        speed=None,
        frequency=None,
        coefficients=None,
        frequency_units="rad/s",
        stiffness_units="N/m",
        damping_units="N*s/m",
        mass_units="kg",
    ):
        """Return speed / frequency vs coefficients in table format.

        The table lists the coefficients along the axes the element is
        tabulated on: the rotor speed, the excitation (whirl) frequency, or
        every (speed, frequency) pair for 2-D tables.

        Parameters
        ----------
        speed : array, pint.Quantity, optional
            Array with rotor speeds (rad/s).
            Default is 5 values from min to max speed.
        frequency : array, pint.Quantity, optional
            Array with excitation (whirl) frequencies (rad/s).
            Default is 5 values from min to max frequency.
        coefficients : list, str, optional
            List or str with the coefficients to include.
            Defaults is a list of stiffness and damping coefficients.
        frequency_units : str, optional
            Units for the speed and frequency columns.
            Default is rad/s.
        stiffness_units : str, optional
            Stiffness units.
            Default is N/m. Rotational coefficients whose unit is not
            compatible with it (e.g. ``kaa`` in N*m/rad) are plotted in their
            own SI unit; coefficients with different units cannot share a plot.
        damping_units : str, optional
            Damping units.
            Default is N*s/m. Same rule as ``stiffness_units``.
        mass_units : str, optional
            Mass units.
            Default is kg. Same rule as ``stiffness_units``.

        Returns
        -------
        table : PrettyTable object
            Table object with bearing coefficients to be printed.

        Example
        -------
        >>> bearing = bearing_example()
        >>> table = bearing.format_table(
        ...     speed=[0, 50, 100, 150, 200],
        ...     coefficients=['kxx', 'kxy', 'cxx', 'cxy']
        ... )
        >>> print(table)
        +---------------+-----------+-----------+-------------+-------------+
        | Speed [rad/s] | kxx [N/m] | kxy [N/m] | cxx [N*s/m] | cxy [N*s/m] |
        +---------------+-----------+-----------+-------------+-------------+
        |      0.0      | 1000000.0 |    0.0    |    200.0    |     0.0     |
        |      50.0     | 1000000.0 |    0.0    |    200.0    |     0.0     |
        |     100.0     | 1000000.0 |    0.0    |    200.0    |     0.0     |
        |     150.0     | 1000000.0 |    0.0    |    200.0    |     0.0     |
        |     200.0     | 1000000.0 |    0.0    |    200.0    |     0.0     |
        +---------------+-----------+-----------+-------------+-------------+
        """
        if isinstance(coefficients, str):
            coefficients = [coefficients]
        elif coefficients is None:
            coefficients = self._get_coefficient_list(ignore_mass=True)

        requested_units = {"k": stiffness_units, "c": damping_units, "m": mass_units}

        def default_axis(values, axis):
            if values is not None:
                return np.atleast_1d(values)
            if axis is None:
                return np.array([0.0])
            min_val = min(axis)
            max_val = max(axis)
            num = 1 if min_val == max_val else 5
            return np.linspace(min_val, max_val, num)

        headers = []
        data = []

        if self.speed is not None and self.frequency is not None:
            speed = default_axis(speed, self.speed)
            frequency = default_axis(frequency, self.frequency)
            speed_col, frequency_col = (
                axis.ravel() for axis in np.meshgrid(speed, frequency, indexing="ij")
            )
            headers += [
                f"Speed [{frequency_units}]",
                f"Frequency [{frequency_units}]",
            ]
            data += [
                Q_(speed_col, "rad/s").to(frequency_units).m,
                Q_(frequency_col, "rad/s").to(frequency_units).m,
            ]
        elif self.frequency is not None:
            frequency_col = default_axis(frequency, self.frequency)
            speed_col = frequency_col
            headers.append(f"Frequency [{frequency_units}]")
            data.append(Q_(frequency_col, "rad/s").to(frequency_units).m)
        else:
            speed_col = default_axis(speed, self.speed)
            frequency_col = speed_col
            headers.append(f"Speed [{frequency_units}]")
            data.append(Q_(speed_col, "rad/s").to(frequency_units).m)

        table = PrettyTable()

        for coeff in coefficients:
            y_units = _display_units(coeff, requested_units[coeff[0]])
            headers.append(f"{coeff} [{y_units}]")
            columns = (
                Q_(
                    self._evaluate_coefficient(coeff, frequency_col, speed_col),
                    coefficient_units(coeff),
                )
                .to(y_units)
                .m
            )
            data.append(columns)

        table.field_names = headers
        for row in np.array(data).T:
            table.add_row(row.round(5))

        return table

    def __repr__(self):
        """Return a string representation of a bearing element.

        Returns
        -------
        A string representation of a bearing element object.

        Examples
        --------
        >>> bearing = bearing_example()
        >>> bearing # doctest: +ELLIPSIS
        BearingElement(n=0, n_link=None,
         kxx=[...
        """
        return (
            f"{self.__class__.__name__}"
            f"(n={self.n}, n_link={self.n_link},\n"
            f" kxx={self.kxx}, kxy={self.kxy},\n"
            f" kyx={self.kyx}, kyy={self.kyy},\n"
            f" kzz={self.kzz}, cxx={self.cxx},\n"
            f" cxy={self.cxy}, cyx={self.cyx},\n"
            f" cyy={self.cyy}, czz={self.czz},\n"
            f" mxx={self.mxx}, mxy={self.mxy},\n"
            f" myx={self.myx}, myy={self.myy},\n"
            f" mzz={self.mzz},\n"
            + "".join(
                f" {name}={getattr(self, name)},\n"
                for name in self._rotational_coefficient_list()
            )
            + f" speed={self.speed}, frequency={self.frequency}, tag={self.tag!r})"
        )

    def __eq__(self, other):
        """Equality method for comparisons.

        Parameters
        ----------
        other: object
            The second object to be compared with.

        Returns
        -------
        bool
            True if the comparison is true; False otherwise.

        Examples
        --------
        >>> bearing1 = bearing_example()
        >>> bearing2 = bearing_example()
        >>> bearing1 == bearing2
        True
        """
        attributes_comparison = False

        if isinstance(other, self.__class__):
            init_args = set(signature(self.__init__).parameters).intersection(
                self.__dict__.keys()
            )

            # the union, so that a rotational coefficient present in only one
            # of the elements makes them differ
            coefficients = set(self._get_coefficient_list()).union(
                other._get_coefficient_list()
            )

            compared_attributes = list(coefficients.union(init_args))
            compared_attributes.sort()

            # the extrapolation option changes K(), C() above the table
            if self.__dict__.get("speed_extrapolation", "linear") != (
                other.__dict__.get("speed_extrapolation", "linear")
            ):
                return False

            for attr in compared_attributes:
                self_attr = np.array(getattr(self, attr, None))
                other_attr = np.array(getattr(other, attr, None))

                if self_attr.shape == other_attr.shape:
                    attributes_comparison = (self_attr == other_attr).all()
                else:
                    attributes_comparison = False

                if not attributes_comparison:
                    return attributes_comparison

        return attributes_comparison

    def __hash__(self):
        return hash(self.tag)

    def save(self, file):
        from ross.utils import load_data, dump_data, cast_numpy_types

        try:
            data = load_data(file)
        except FileNotFoundError:
            data = {}

        # save initialization args and coefficients
        init_args = set(signature(self.__init__).parameters).intersection(
            self.__dict__.keys()
        )

        coefficients = set(self._get_coefficient_list())

        extra_attrs = {
            attr
            for attr in [*self._save_attrs, "speed_extrapolation"]
            if attr in self.__dict__
        }

        args = list(coefficients.union(init_args).union(extra_attrs))
        args.sort()

        brg_data = cast_numpy_types({arg: self.__dict__[arg] for arg in args})

        diff_args = set(signature(self.__init__).parameters).difference(
            self.__dict__.keys()
        )
        diff_args.discard("kwargs")

        class_name = (
            self.__class__.__name__
            if not diff_args
            else self.__class__.__bases__[0].__name__
        )

        data[f"{class_name}_{self.tag}"] = brg_data

        dump_data(data, file)

    def save_coefficient_table(self, file):
        """Save the element as a plain coefficient-table BearingElement.

        Solver-based bearings (``FluidFilmBearing`` and its configuration
        classes, ``ThrustPad``, ``SqueezeFilmDamper``) use this as their
        ``save()``: the file holds the solved dynamic-coefficient table under
        a ``BearingElement_<tag>`` section, so loading it restores the
        rotordynamic behavior instantly instead of re-running the solver.
        Re-create the object from its constructor to change the bearing model.

        Parameters
        ----------
        file : str or pathlib.Path
            File to write (created or updated).
        """
        from ross.utils import dump_data, load_data

        try:
            data = load_data(file)
        except FileNotFoundError:
            data = {}

        args = sorted(
            set(self._get_coefficient_list())
            | {
                "n",
                "speed",
                "frequency",
                "tag",
                "n_link",
                "scale_factor",
                "color",
                "radial_clearance",
                "speed_extrapolation",
            }
        )
        element_data = {}
        for arg in args:
            value = self.__dict__.get(arg)
            if value is None:
                continue
            if isinstance(value, np.generic):
                value = value.item()
            elif isinstance(value, np.ndarray):
                value = value.tolist()
            else:
                try:
                    value = [item.item() for item in value]
                except (TypeError, AttributeError):
                    pass
            element_data[arg] = value

        data[f"BearingElement_{self.tag}"] = element_data
        dump_data(data, file)

    @classmethod
    def load(cls, file):
        """Load an element from a .toml or .json file.

        Classes whose ``save()`` writes a plain coefficient table (see
        :meth:`save_coefficient_table`) read it back as the class named in
        the file, so ``PlainJournal.load`` or ``SqueezeFilmDamper.load``
        returns the saved ``BearingElement`` table instead of re-running the
        solver. Other subclasses keep building themselves, as before.

        Parameters
        ----------
        file : str, pathlib.Path
            The name of the file the element will be loaded from.

        Returns
        -------
        The element object.

        Examples
        --------
        >>> from tempfile import tempdir
        >>> from pathlib import Path
        >>> bearing = bearing_example()
        >>> file = Path(tempdir) / 'bearing_load.toml'
        >>> bearing.save(file)
        >>> BearingElement.load(file) == bearing
        True
        """
        import ross
        from ross.utils import load_data

        data = load_data(file)
        section_name, section = next(iter(data.items()))
        element_class = cls
        if cls.save is not BearingElement.save:
            class_name = section_name.split("_")[0]
            element_class = getattr(ross, class_name, cls)
        return element_class.read_toml_data(section)

    @classmethod
    def read_toml_data(cls, data):
        """Read and parse data stored in a .toml or .json file.

        Overrides the base Element method to pass extra saved keys (e.g.
        pre-computed coefficients) as kwargs to the constructor. This allows
        subclasses to skip expensive computation when coefficients are already
        available from a saved file.

        Parameters
        ----------
        data : dict
            Dictionary obtained from toml.load() or json.load().

        Returns
        -------
        The element object.
        """
        init_params = set(signature(cls.__init__).parameters)
        init_params.discard("kwargs")
        init_params.discard("self")

        matched = {k: v for k, v in data.items() if k in init_params}
        extra = {k: v for k, v in data.items() if k not in init_params}

        return cls(**matched, **extra)

    def dof_mapping(self):
        """Degrees of freedom mapping.

        Returns a dictionary with a mapping between degree of freedom and its
        index.

        Returns
        -------
        dof_mapping : dict
            A dictionary containing the degrees of freedom and their indexes.

        Examples
        --------
        The numbering of the degrees of freedom for each node.

        Being the following their ordering for a node:

        x_0 - horizontal translation
        y_0 - vertical translation
        z_0 - axial translation
        alpha_0 - rotation about x (only with rotational coefficients)
        beta_0 - rotation about y (only with rotational coefficients)

        >>> bearing = bearing_example()
        >>> bearing.dof_mapping()
        {'x_0': 0, 'y_0': 1, 'z_0': 2}
        """
        n_dof = len(self._dof_symbols())
        return {name: index for index, name in enumerate(_DOF_NAMES[:n_dof])}

    @check_units
    def M(self, frequency, speed=None):
        """Mass matrix for an instance of a bearing element.

        This method returns the mass matrix for an instance of a bearing
        element.

        Parameters
        ----------
        frequency : float
            The excitation (whirl) frequency (rad/s).
        speed : float, optional
            The rotor speed (rad/s). Default is the excitation frequency
            (synchronous evaluation).

        Returns
        -------
        M : np.ndarray
            Mass matrix on the element DOFs (:meth:`dof_mapping`): 3x3 on
            (x, y, z) in kg, or 5x5 on (x, y, z, alpha, beta) when the element
            has rotational coefficients (kg, kg*m, kg*m**2 blocks); doubled to
            the ``[[M, -M], [-M, M]]`` block form with ``n_link``.

        Examples
        --------
        >>> bearing = bearing_example()
        >>> bearing.M(0)
        array([[0., 0., 0.],
               [0., 0., 0.],
               [0., 0., 0.]])
        """
        return self._coefficient_matrix("m", frequency, speed)

    @check_units
    def K(self, frequency, speed=None):
        """Stiffness matrix for an instance of a bearing element.

        This method returns the stiffness matrix for an instance of a bearing
        element.

        Parameters
        ----------
        frequency : float
            The excitation (whirl) frequency (rad/s).
        speed : float, optional
            The rotor speed (rad/s). Default is the excitation frequency
            (synchronous evaluation).

        Returns
        -------
        K : np.ndarray
            A 3x3 matrix of floats containing the kxx, kxy, kyx, kyy and kzz
            values (N/m), or 5x5 on (x, y, z, alpha, beta) when the element
            has rotational coefficients (entry ``(i, j)`` is ``k<i><j>``);
            doubled to the ``[[K, -K], [-K, K]]`` block form with ``n_link``.

        Examples
        --------
        >>> bearing = bearing_example()
        >>> bearing.K(0)
        array([[1000000.,       0.,       0.],
               [      0.,  800000.,       0.],
               [      0.,       0.,  100000.]])
        """
        return self._coefficient_matrix("k", frequency, speed)

    @check_units
    def C(self, frequency, speed=None):
        """Damping matrix for an instance of a bearing element.

        This method returns the damping matrix for an instance of a bearing
        element.

        Parameters
        ----------
        frequency : float
            The excitation (whirl) frequency (rad/s).
        speed : float, optional
            The rotor speed (rad/s). Default is the excitation frequency
            (synchronous evaluation).

        Returns
        -------
        C : np.ndarray
            A 3x3 matrix of floats containing the cxx, cxy, cyx, cyy, and czz
            values (N*s/m), or 5x5 on (x, y, z, alpha, beta) when the element
            has rotational coefficients; doubled to the
            ``[[C, -C], [-C, C]]`` block form with ``n_link``.

        Examples
        --------
        >>> bearing = bearing_example()
        >>> bearing.C(0)
        array([[200.,   0.,   0.],
               [  0., 150.,   0.],
               [  0.,   0.,  50.]])
        """
        return self._coefficient_matrix("c", frequency, speed)

    def G(self):
        """Gyroscopic matrix for an instance of a bearing element.

        This method returns the mass matrix for an instance of a bearing
        element.

        Returns
        -------
        G : np.ndarray
            A 3x3 matrix of floats.

        Examples
        --------
        >>> bearing = bearing_example()
        >>> bearing.G()
        array([[0., 0., 0.],
               [0., 0., 0.],
               [0., 0., 0.]])
        """
        G = np.zeros_like(self.K(0))

        return G

    def _axis_bounds(self):
        """Return the label and the first / last values of the table axis.

        The speed axis is used when present, otherwise the frequency axis;
        constant elements report zero.
        """
        if self.speed is not None:
            return "Speed", self.speed[0], self.speed[-1]
        if self.frequency is not None:
            return "Frequency", self.frequency[0], self.frequency[-1]
        return "Speed", 0.0, 0.0

    def _hover_info(self, frequency=None):
        """Generate hover information for bearing element.

        This method can be overridden by subclasses to customize the hover
        information displayed when hovering over the bearing element in plots.

        Parameters
        ----------
        frequency : float, optional
            Frequency at which to display coefficients (rad/s).
            Not used - displays coefficients at the first and last values of
            the table axis.

        Returns
        -------
        customdata : list
            Data to attach to hover trace.
        hovertemplate : str
            Template string for hover display with HTML formatting.

        Examples
        --------
        >>> bearing = bearing_example()
        >>> customdata, hovertemplate = bearing._hover_info()
        >>> customdata[0]  # node number
        0
        """
        axis_label, freq_0, freq_1 = self._axis_bounds()

        # Convert axis values to RPM
        freq_0_rpm = Q_(freq_0, "rad/s").to("RPM").m
        freq_1_rpm = Q_(freq_1, "rad/s").to("RPM").m

        # Build hover template directly without intermediate list
        hovertemplate = f"Bearing at Node: {self.n}<br>"
        if self.tag is not None:
            hovertemplate = f"Tag: {self.tag}<br>" + hovertemplate

        hovertemplate += f"{axis_label}: {freq_0_rpm:.2f} ... {freq_1_rpm:.2f} RPM<br>"
        hovertemplate += (
            f"Kxx: {self.kxx_interpolated(freq_0):.3e} ... {self.kxx_interpolated(freq_1):.3e} N/m<br>"
            f"Kyy: {self.kyy_interpolated(freq_0):.3e} ... {self.kyy_interpolated(freq_1):.3e} N/m<br>"
            f"Cxx: {self.cxx_interpolated(freq_0):.3e} ... {self.cxx_interpolated(freq_1):.3e} N·s/m<br>"
            f"Cyy: {self.cyy_interpolated(freq_0):.3e} ... {self.cyy_interpolated(freq_1):.3e} N·s/m<br>"
        )

        rotational = self._rotational_coefficient_list()
        if rotational:
            # group: axial terms, then the rotational (tilt) terms in SI units
            hovertemplate += "Axial:<br>"
            for name in ("kzz", "czz"):
                coefficient = getattr(self, f"{name}_interpolated")
                hovertemplate += (
                    f"{name.capitalize()}: {coefficient(freq_0):.3e} ... "
                    f"{coefficient(freq_1):.3e} {coefficient_units(name).replace('*', '·')}<br>"
                )
            hovertemplate += "Rotational:<br>"
            for name in rotational:
                coefficient = getattr(self, f"{name}_interpolated")
                hovertemplate += (
                    f"{name.capitalize()}: {coefficient(freq_0):.3e} ... "
                    f"{coefficient(freq_1):.3e} {coefficient_units(name).replace('*', '·')}<br>"
                )

        # customdata is still needed for plotly, but can be minimal
        customdata = [self.n]

        return customdata, hovertemplate

    def _classic_glyph(self, position):
        """Build the classic spring/damper drawing of the bearing.

        The glyph mirrors the pedestal footprint: a spring and a damper in
        parallel between the shaft surface and the support, with a hatched
        ground line when the bearing is not linked to another element. Points
        are returned as single polylines with None separators so the whole
        drawing fits the same traces as the pedestal.

        Parameters
        ----------
        position : tuple
            Position (z, y_low, y_upp, y_center) in which the glyph will be
            drawn.

        Returns
        -------
        body : tuple
            x and y lists with the spring, damper and base lines.
        ground : tuple
            x and y lists with the ground line and its hatching.
        """
        zpos, ypos, ypos_s, yc_pos = position

        icon_h = ypos_s - ypos
        icon_w = icon_h / 2
        coils = 6
        step = icon_w / (coils + 1)
        z_spring = zpos - 0.4 * icon_w
        z_damper = zpos + 0.4 * icon_w
        y_base = ypos + 0.25 * icon_h
        y_top = ypos + 0.75 * icon_h

        x_body = []
        y_body = []
        x_ground = []
        y_ground = []
        for sign in (1, -1):

            def add(xs, ys, x_list=x_body, y_list=y_body):
                x_list += list(xs) + [None]
                y_list += [yc_pos + sign * y if y is not None else None for y in ys] + [
                    None
                ]

            add(
                [zpos, zpos, None, z_spring, z_damper],
                [ypos, y_base, None, y_base, y_base],
            )
            add(
                [z_spring, z_damper, None, zpos, zpos],
                [y_top, y_top, None, y_top, ypos_s],
            )

            zigzag = [z_spring + (-1) ** i * step for i in range(coils)]
            add(
                [z_spring] + zigzag + [z_spring],
                np.linspace(y_base, y_top, coils + 2),
            )

            cup = 1.6 * step
            add(
                [z_damper, z_damper, None]
                + [z_damper - cup, z_damper - cup, z_damper + cup]
                + [z_damper + cup, None, z_damper - cup, z_damper + cup]
                + [None, z_damper, z_damper],
                [y_base, y_base + 2 * step, None]
                + [y_base + 5 * step, y_base + 2 * step, y_base + 2 * step]
                + [y_base + 5 * step, None, y_base + 4 * step, y_base + 4 * step]
                + [None, y_base + 4 * step, y_top],
            )

            z0 = z_spring - step
            z1 = z_damper + step
            add([z0, z1], [ypos_s, ypos_s], x_ground, y_ground)
            hatches = 5
            pitch = (z1 - z0) / hatches
            for i in range(hatches):
                add(
                    [z0 + i * pitch, z0 + (i + 1) * pitch],
                    [ypos_s, ypos_s + 1.6 * step],
                    x_ground,
                    y_ground,
                )

        return (x_body, y_body), (x_ground, y_ground)

    def _patch(self, position, fig):
        """Bearing element patch.

        Patch that will be used to draw the bearing element using Plotly library.
        The bearing is drawn as a pedestal reaching from the shaft surface to
        its support, closed by a ground bar when it is not linked to another
        element. Each trace also carries the classic spring/damper drawing in
        its meta attribute, so the button added by `Rotor.plot_rotor` can
        restyle the same traces between the two representations without
        touching their visibility, which belongs to the legend.

        Parameters
        ----------
        position : tuple
            Position (z, y_low, y_upp, y_center) in which the patch will be
            drawn.
        fig : plotly.graph_objects.Figure
            The figure object which traces are added on.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The figure object which traces are added on.
        """
        zpos, ypos, ypos_s, yc_pos = position
        shades = color_shades(self.color)

        icon_h = ypos_s - ypos
        icon_w = 0.22 * icon_h

        x_body = []
        y_body = []
        x_ground = []
        y_ground = []
        for sign in (1, -1):
            y0 = sign * ypos + yc_pos
            y1 = sign * ypos_s + yc_pos
            y_neck = y0 + sign * 0.16 * icon_h
            x_body += [zpos, zpos - icon_w, zpos - icon_w, zpos + icon_w, zpos + icon_w]
            x_body += [zpos, None]
            y_body += [y0, y_neck, y1, y1, y_neck, y0, None]
            x_ground += [zpos - 1.3 * icon_w, zpos + 1.3 * icon_w, None]
            y_ground += [y1, y1, None]

        classic_body, classic_ground = self._classic_glyph(position)

        customdata, hovertemplate = self._hover_info()

        fig.add_trace(
            go.Scatter(
                x=x_body,
                y=y_body,
                mode="lines",
                fill="toself",
                fillcolor=shades["dark"],
                line=dict(width=1.0, color=shades["edge"]),
                name=self.tag,
                legendgroup=self._legend_group,
                showlegend=False,
                hoverinfo="skip",
                meta={
                    "bearing_style": {
                        "pedestal": {
                            "x": x_body,
                            "y": y_body,
                            "fill": "toself",
                            "line.width": 1.0,
                        },
                        "spring_damper": {
                            "x": classic_body[0],
                            "y": classic_body[1],
                            "fill": "none",
                            "line.width": 1.4,
                        },
                    }
                },
            )
        )

        if self.n_link is None:
            fig.add_trace(
                go.Scatter(
                    x=x_ground,
                    y=y_ground,
                    mode="lines",
                    line=dict(width=3.5, color=shades["edge"]),
                    name=self.tag,
                    legendgroup=self._legend_group,
                    showlegend=False,
                    hoverinfo="skip",
                    meta={
                        "bearing_style": {
                            "pedestal": {
                                "x": x_ground,
                                "y": y_ground,
                                "line.width": 3.5,
                            },
                            "spring_damper": {
                                "x": classic_ground[0],
                                "y": classic_ground[1],
                                "line.width": 1.4,
                            },
                        }
                    },
                )
            )

        marker_size = min(max(icon_h * 200, 14.0), 34.0)
        fig.add_trace(
            go.Scatter(
                x=[zpos, zpos],
                y=[
                    (ypos + ypos_s) / 2 + yc_pos,
                    -(ypos + ypos_s) / 2 + yc_pos,
                ],
                mode="markers",
                marker=dict(size=marker_size, color=self.color, opacity=0),
                customdata=[customdata] * 2,
                text=hovertemplate,
                hovertemplate=hovertemplate,
                hoverinfo="text",
                hoverlabel=dict(bgcolor=shades["dark"], font=dict(color="white")),
                name=self.tag,
                legendgroup=self._legend_group,
                showlegend=False,
            )
        )

        return fig

    @classmethod
    def table_to_toml(cls, n, file):
        """Convert bearing parameters to toml.

        Convert a table with parameters of a bearing element to a dictionary ready to
        save to a toml file that can be later loaded by ross.

        Parameters
        ----------
        n : int
            The node in which the bearing will be located in the rotor.
        file : str
            Path to the file containing the bearing parameters.

        Returns
        -------
        data : dict
            A dict that is ready to save to toml and readable by ross.

        Examples
        --------
        >>> import os
        >>> file_path = os.path.dirname(os.path.realpath(__file__)) + '/data/bearing_seal_si.xls'
        >>> BearingElement.table_to_toml(0, file_path) # doctest: +ELLIPSIS
        {'n': 0, 'kxx': [13798100.0, ...
        """
        b_elem = cls.from_table(n, file)
        data = {
            "n": b_elem.n,
            "kxx": b_elem.kxx,
            "cxx": b_elem.cxx,
            "kyy": b_elem.kyy,
            "kxy": b_elem.kxy,
            "kyx": b_elem.kyx,
            "cyy": b_elem.cyy,
            "cxy": b_elem.cxy,
            "cyx": b_elem.cyx,
            "speed": None if b_elem.speed is None else b_elem.speed.tolist(),
        }
        return data

    @classmethod
    def from_table(
        cls,
        n,
        file,
        sheet_name=0,
        tag=None,
        n_link=None,
        scale_factor=1,
        color="#355d7a",
    ):
        """Instantiate a bearing using inputs from an Excel table.

        A header with the names of the columns is required. These names should match the
        names expected by the routine (usually the names of the parameters, but also
        similar ones). The program will read every row bellow the header
        until they end or it reaches a NaN.

        Parameters
        ----------
        n : int
            The node in which the bearing will be located in the rotor.
        file : str
            Path to the file containing the bearing parameters.
        sheet_name : int or str, optional
            Position of the sheet in the file (starting from 0) or its name. If none is
            passed, it is assumed to be the first sheet in the file.
        tag : str, optional
            A tag to name the element.
            Default is None.
        n_link : int, optional
            Node to which the bearing will connect. If None the bearing is connected to
            ground.
            Default is None.
        scale_factor : float, optional
            The scale factor is used to scale the bearing drawing.
            Default is 1.
        color : str, optional
            A color to be used when the element is represented.
            Default is '#355d7a' (Cardinal).

        Returns
        -------
        bearing : rs.BearingElement
            A bearing object.

        Examples
        --------
        >>> import os
        >>> file_path = os.path.dirname(os.path.realpath(__file__)) + '/data/bearing_seal_si.xls'
        >>> BearingElement.from_table(0, file_path, n_link=1) # doctest: +ELLIPSIS
        BearingElement(n=0, n_link=1,
         kxx=[13798100.0, ...
        """
        parameters = read_table_file(file, "bearing", sheet_name, n)
        return cls(
            n=parameters["n"],
            kxx=parameters["kxx"],
            cxx=parameters["cxx"],
            kyy=parameters["kyy"],
            kxy=parameters["kxy"],
            kyx=parameters["kyx"],
            cyy=parameters["cyy"],
            cxy=parameters["cxy"],
            cyx=parameters["cyx"],
            speed=parameters["speed"],
            tag=tag,
            n_link=n_link,
            scale_factor=scale_factor,
            color=color,
        )


class SealElement(BearingElement):
    """A seal element.

    This class will create a seal element.
    Parameters can be a constant value or speed dependent.
    For speed dependent parameters, each argument should be passed
    as an array and the correspondent speed values should also be
    passed as an array.
    Values for each parameter will be_interpolated for the speed.

    SealElement objects are handled differently in the Rotor class, even though it
    inherits from BearingElement class. Seal elements are not considered in static
    analysis, i.e., it does not add reaction forces (only bearings support the rotor).
    In stability level 1 analysis, seal elements are removed temporarily from the model,
    so that the cross coupled coefficients are calculated and replace the seals from
    the rotor model.
    SealElement data is stored in an individual data frame, separate from other
    bearing elements.

    Notes
    -----
    SealElement class is strongly recommended to represent seals.
    Avoid using BearingElement class for this purpose.

    Parameters
    ----------
    n: int
        Node which the bearing will be located in
    kxx : float, array, pint.Quantity
        Direct stiffness in the x direction (N/m).
    cxx : float, array, pint.Quantity
        Direct damping in the x direction (N*s/m).
    mxx : float, array, pint.Quantity
        Direct mass in the x direction (kg).
        Default is 0.
    kyy : float, array, pint.Quantity, optional
        Direct stiffness in the y direction (N/m).
        Default is kxx.
    cyy : float, array, pint.Quantity, optional
        Direct damping in the y direction (N*s/m).
        Default is cxx.
    myy : float, array, pint.Quantity, optional
        Direct mass in the y direction (kg).
        Default is mxx.
    kxy : float, array, pint.Quantity, optional
        Cross coupled stiffness in the x direction (N/m).
        Default is 0.
    cxy : float, array, pint.Quantity, optional
        Cross coupled damping in the x direction (N*s/m).
        Default is 0.
    mxy : float, array, pint.Quantity, optional
        Cross coupled mass in the x direction (kg).
        Default is 0.
    kyx : float, array, pint.Quantity, optional
        Cross coupled stiffness in the y direction (N/m).
        Default is 0.
    cyx : float, array, pint.Quantity, optional
        Cross coupled damping in the y direction (N*s/m).
        Default is 0.
    myx : float, array, pint.Quantity, optional
        Cross coupled mass in the y direction (kg).
        Default is 0.
    kzz : float, array, pint.Quantity, optional
        Direct stiffness in the z direction (N/m).
        Default is 0.
    czz : float, array, pint.Quantity, optional
        Direct damping in the z direction (N*s/m).
        Default is 0.
    mzz : float, array, pint.Quantity, optional
        Direct mass in the z direction (kg).
        Default is 0.
    seal_leakage : float, optional
        Seal leakage mass flow rate (kg/s).
    speed : array, pint.Quantity, optional
        Rotor speed axis of the coefficient table (rad/s).
        Default is None.
    frequency : array, pint.Quantity, optional
        Excitation (whirl) frequency axis of the coefficient table (rad/s).
        Default is None.
    tag : str, optional
        A tag to name the element
        Default is None.
    n_link : int, optional
        Node to which the bearing will connect. If None the bearing is
        connected to ground.
        Default is None.
    scale_factor : float, optional
        The scale factor is used to scale the bearing drawing.
        Defaults to half the parent BearingElement's scale factor if not provided.
    color : str, optional
        A color to be used when the element is represented.
        Default is "#77ACA2".
    interpolation : str, optional
        Interpolation of the coefficient tables along each axis: ``"pchip"``
        (shape-preserving cubic, default) or ``"linear"``.
    radial_clearance : float, pint.Quantity, optional
        Radial clearance between the rotor and the stationary part at this
        element (m). When given, the element is treated as a close-clearance
        location by :meth:`ross.Rotor.run_clearance_analysis`.
        Default is None.

    Examples
    --------
    >>> # A seal element located in the first rotor node, with these
    >>> # following stiffness and damping coefficients and speed range from
    >>> # 0 to 200 rad/s
    >>> import ross as rs
    >>> kxx = 1e6
    >>> kyy = 0.8e6
    >>> cxx = 2e2
    >>> cyy = 1.5e2
    >>> speed = np.linspace(0, 200, 11)
    >>> seal = rs.SealElement(n=0, kxx=kxx, kyy=kyy, cxx=cxx, cyy=cyy, speed=speed)
    >>> seal.K(speed[-1])
    array([[1000000.,       0.,       0.],
           [      0.,  800000.,       0.],
           [      0.,       0.,       0.]])
    >>> seal.C(speed[-1])
    array([[200.,   0.,   0.],
           [  0., 150.,   0.],
           [  0.,   0.,   0.]])
    """

    _legend_group = "Seal"
    _save_attrs = ["seal_leakage"]

    @check_units
    def __init__(
        self,
        n,
        kxx,
        cxx,
        mxx=0,
        kyy=None,
        kxy=0,
        kyx=0,
        cyy=None,
        cxy=0,
        cyx=0,
        myy=None,
        mxy=0,
        myx=0,
        kzz=0,
        czz=0,
        mzz=0,
        speed=None,
        frequency=None,
        seal_leakage=None,
        tag=None,
        n_link=None,
        scale_factor=None,
        color="#77ACA2",
        interpolation="pchip",
        radial_clearance=None,
        **kwargs,
    ):
        self.seal_leakage = seal_leakage

        super().__init__(
            n=n,
            speed=speed,
            frequency=frequency,
            kxx=kxx,
            kxy=kxy,
            kyx=kyx,
            kyy=kyy,
            kzz=kzz,
            cxx=cxx,
            cxy=cxy,
            cyx=cyx,
            cyy=cyy,
            czz=czz,
            mxx=mxx,
            mxy=mxy,
            myx=myx,
            myy=myy,
            mzz=mzz,
            tag=tag,
            n_link=n_link,
            color=color,
            interpolation=interpolation,
            radial_clearance=radial_clearance,
        )

        # make seals with half the bearing size as a default
        self.scale_factor = scale_factor if scale_factor else self.scale_factor / 2

    def _hover_info(self, frequency=None):
        """Generate hover information for seal element.

        Overrides the base class method to include seal-specific information
        such as cross-coupled coefficients and seal leakage.

        Parameters
        ----------
        frequency : float, optional
            Frequency at which to display coefficients (rad/s).
            Not used - displays coefficients at the first and last values of
            the table axis.

        Returns
        -------
        customdata : list
            Data to attach to hover trace.
        hovertemplate : str
            Template string for hover display with HTML formatting.
        """
        axis_label, freq_0, freq_1 = self._axis_bounds()

        # Convert axis values to RPM
        freq_0_rpm = Q_(freq_0, "rad/s").to("RPM").m
        freq_1_rpm = Q_(freq_1, "rad/s").to("RPM").m

        # Build hover template directly
        hovertemplate = f"Seal at Node: {self.n}<br>"
        if self.tag is not None:
            hovertemplate = f"Tag: {self.tag}<br>" + hovertemplate

        hovertemplate += f"{axis_label}: {freq_0_rpm:.2f} ... {freq_1_rpm:.2f} RPM<br>"
        hovertemplate += (
            f"Kxx: {self.kxx_interpolated(freq_0):.3e} ... {self.kxx_interpolated(freq_1):.3e} N/m<br>"
            f"Kyy: {self.kyy_interpolated(freq_0):.3e} ... {self.kyy_interpolated(freq_1):.3e} N/m<br>"
            f"Kxy: {self.kxy_interpolated(freq_0):.3e} ... {self.kxy_interpolated(freq_1):.3e} N/m<br>"
            f"Kyx: {self.kyx_interpolated(freq_0):.3e} ... {self.kyx_interpolated(freq_1):.3e} N/m<br>"
            f"Cxx: {self.cxx_interpolated(freq_0):.3e} ... {self.cxx_interpolated(freq_1):.3e} N·s/m<br>"
            f"Cyy: {self.cyy_interpolated(freq_0):.3e} ... {self.cyy_interpolated(freq_1):.3e} N·s/m<br>"
            f"Cxy: {self.cxy_interpolated(freq_0):.3e} ... {self.cxy_interpolated(freq_1):.3e} N·s/m<br>"
            f"Cyx: {self.cyx_interpolated(freq_0):.3e} ... {self.cyx_interpolated(freq_1):.3e} N·s/m<br>"
        )

        if self.seal_leakage is not None:
            if hasattr(self.seal_leakage, "__iter__"):
                hovertemplate += (
                    f"Seal Leakage: {self.seal_leakage[0]:.3e} ... "
                    f"{self.seal_leakage[-1]:.3e}<br>"
                )
            else:
                hovertemplate += f"Seal Leakage: {self.seal_leakage:.3e}<br>"

        customdata = [self.n]

        return customdata, hovertemplate

    _pressure_plot_label = "Seal"

    def plot_pressure_distribution(
        self, pressure_units="MPa", length_units="m", fig=None, **kwargs
    ):
        """Plot the axial pressure distribution along the seal.

        Available for seals whose solver computes a pressure distribution
        (e.g. :class:`~ross.LabyrinthSeal` and :class:`~ross.HolePatternSeal`).
        The distribution of the first speed in ``speed`` is plotted.

        Parameters
        ----------
        pressure_units : str, optional
            Pressure units for plotting.
            Default is "MPa".
        length_units : str, optional
            Length units for axial position.
            Default is "m".
        fig : Plotly graph_objects.Figure(), optional
            The figure object with the plot. If None, creates a new figure.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        if getattr(self, "p", None) is None or getattr(self, "z", None) is None:
            raise AttributeError(
                "This seal has no computed pressure distribution to plot. "
                "The distribution is only available for seals built from a "
                "flow model (not from directly supplied coefficients)."
            )

        if fig is None:
            fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=Q_(self.z, "m").to(length_units).m,
                y=Q_(self.p[0], "Pa").to(pressure_units).m,
                mode="lines+markers",
                name=self._pressure_plot_label,
                line=dict(width=2),
                hovertemplate="<b>Position:</b> %{x:.3f} "
                + length_units
                + "<br>"
                + f"<b>Pressure:</b> %{{y:.3f}} {pressure_units}<br>"
                + "<extra></extra>",
            )
        )

        fig.update_layout(
            title=dict(
                text=f"Pressure Distribution - {self._pressure_plot_label}",
            ),
            xaxis_title=f"Axial Position ({length_units})",
            yaxis_title=f"Pressure ({pressure_units})",
            showlegend=False,
            **kwargs,
        )

        return fig

    def _patch(self, position, fig):
        """Seal element patch.

        Patch that will be used to draw the seal element using Plotly library.
        The seal is drawn as a slim block with labyrinth teeth pointing at the
        shaft surface.

        Parameters
        ----------
        position : tuple
            Position (z, y_low, y_upp, y_center) in which the patch will be
            drawn.
        fig : plotly.graph_objects.Figure
            The figure object which traces are added on.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The figure object which traces are added on.
        """
        zpos, ypos, ypos_s, yc_pos = position
        shades = color_shades(self.color)

        icon_h = ypos_s - ypos
        icon_w = 0.15 * icon_h
        teeth = 4

        x_body = []
        y_body = []
        for sign in (1, -1):
            y0 = sign * ypos + yc_pos
            y_top = y0 + sign * 0.52 * icon_h
            y_root = y0 + sign * 0.20 * icon_h
            y_tip = y0 + sign * 0.04 * icon_h

            x_body += [zpos - icon_w, zpos + icon_w, zpos + icon_w]
            y_body += [y_top, y_top, y_root]
            for x_tooth in np.linspace(zpos + icon_w, zpos - icon_w, 2 * teeth + 1)[
                1::2
            ]:
                x_body += [x_tooth + 0.17 * icon_w, x_tooth, x_tooth - 0.17 * icon_w]
                y_body += [y_root, y_tip, y_root]
            x_body += [zpos - icon_w, zpos - icon_w, None]
            y_body += [y_root, y_top, None]

        customdata, hovertemplate = self._hover_info()

        fig.add_trace(
            go.Scatter(
                x=x_body,
                y=y_body,
                mode="lines",
                fill="toself",
                fillcolor=shades["base"],
                line=dict(width=1.0, color=shades["edge"]),
                name=self.tag,
                legendgroup=self._legend_group,
                showlegend=False,
                hoverinfo="skip",
            )
        )

        marker_size = min(max(icon_h * 200, 14.0), 34.0)
        fig.add_trace(
            go.Scatter(
                x=[zpos, zpos],
                y=[
                    (ypos + ypos_s) / 2 + yc_pos,
                    -(ypos + ypos_s) / 2 + yc_pos,
                ],
                mode="markers",
                marker=dict(size=marker_size, color=self.color, opacity=0),
                customdata=[customdata] * 2,
                text=hovertemplate,
                hovertemplate=hovertemplate,
                hoverinfo="text",
                hoverlabel=dict(bgcolor=shades["base"], font=dict(color="white")),
                name=self.tag,
                legendgroup=self._legend_group,
                showlegend=False,
            )
        )

        return fig


class BallBearingElement(BearingElement):
    """A bearing element for ball bearings.

    This class will create a bearing element based on some geometric and
    constructive parameters of ball bearings. The main difference is that
    cross-coupling stiffness and damping are not modeled in this case.

    The theory used to calculate the stiffness coeficients is based on
    :cite:`friswell2010dynamics` (pages 182-185). Damping is low in rolling-element
    bearings and the direct damping coefficient is typically in the range of
    (0.25 ~ 2.5) x 10e-5 x Kxx (or Kyy).

    Parameters
    ----------
    n : int
        Node which the bearing will be located in.
    n_balls : float
        Number of steel spheres in the bearing.
    d_balls : float
        Diameter of the steel sphere.
    fs : float,optional
        Static bearing loading force.
    alpha : float, optional
        Contact angle between the steel sphere and the inner / outer raceway.
    cxx : float, optional
        Direct stiffness in the x direction.
        Default is 1.25*10e-5 * kxx.
    cyy : float, optional
        Direct damping in the y direction.
        Default is 1.25*10e-5 * kyy.
    tag : str, optional
        A tag to name the element
        Default is None.
    n_link : int, optional
        Node to which the bearing will connect. If None the bearing is
        connected to ground.
        Default is None.
    scale_factor : float, optional
        The scale factor is used to scale the bearing drawing.
        Default is 1.
    color : str, optional
        A color to be used when the element is represented.
        Default is '#355d7a'.

    References
    ----------
    .. bibliography::
        :filter: docname in docnames

    Examples
    --------
    >>> n = 0
    >>> n_balls= 8
    >>> d_balls = 0.03
    >>> fs = 500.0
    >>> alpha = np.pi / 6
    >>> tag = "ballbearing"
    >>> bearing = BallBearingElement(n=n, n_balls=n_balls, d_balls=d_balls,
    ...                              fs=fs, alpha=alpha, tag=tag)
    >>> bearing.K(0)
    array([[4.64168838e+07, 0.00000000e+00, 0.00000000e+00],
           [0.00000000e+00, 1.00906269e+08, 0.00000000e+00],
           [0.00000000e+00, 0.00000000e+00, 0.00000000e+00]])
    """

    def __init__(
        self,
        n,
        n_balls,
        d_balls,
        fs,
        alpha,
        cxx=None,
        cyy=None,
        tag=None,
        n_link=None,
        scale_factor=1,
        color="#355d7a",
        **kwargs,
    ):
        self.n_balls = n_balls
        self.d_balls = d_balls
        self.fs = fs
        self.alpha = alpha

        # if coefficients are provided (e.g. loading from saved file), skip computation
        if kwargs.get("kxx") is not None:
            super().__init__(
                n=n,
                cxx=cxx,
                cyy=cyy,
                tag=tag,
                n_link=n_link,
                scale_factor=scale_factor,
                color=color,
                **kwargs,
            )
            return

        Kb = 13.0e6
        kyy = (
            Kb
            * n_balls ** (2.0 / 3)
            * d_balls ** (1.0 / 3)
            * fs ** (1.0 / 3)
            * (np.cos(alpha)) ** (5.0 / 3)
        )

        nb = [8, 12, 16]
        ratio = [0.46, 0.64, 0.73]
        dict_ratio = dict(zip(nb, ratio, strict=True))

        if n_balls in dict_ratio.keys():
            kxx = dict_ratio[n_balls] * kyy
        else:
            f = interpolate.interp1d(nb, ratio, "quadratic", fill_value="extrapolate")
            kxx = f(n_balls) * kyy

        if cxx is None:
            cxx = 1.25e-5 * kxx
        if cyy is None:
            cyy = 1.25e-5 * kyy

        super().__init__(
            n=n,
            kxx=kxx,
            kxy=0.0,
            kyx=0.0,
            kyy=kyy,
            cxx=cxx,
            cxy=0.0,
            cyx=0.0,
            cyy=cyy,
            tag=tag,
            n_link=n_link,
            scale_factor=scale_factor,
            color=color,
        )

    def _hover_info(self, frequency=None):
        """Generate hover information for ball bearing element.

        Overrides the base class method to include ball bearing-specific
        geometric and operating parameters.

        Parameters
        ----------
        frequency : float, optional
            Frequency at which to display coefficients (rad/s).
            Not used for ball bearings (frequency-independent).

        Returns
        -------
        customdata : list
            Data to attach to hover trace.
        hovertemplate : str
            Template string for hover display with HTML formatting.
        """
        hovertemplate = f"Ball Bearing at Node: {self.n}<br>"
        if self.tag is not None:
            hovertemplate = f"Tag: {self.tag}<br>" + hovertemplate

        hovertemplate += (
            f"Number of Balls: {self.n_balls:.0f}<br>"
            f"Ball Diameter: {self.d_balls:.4f} m<br>"
            f"Static Load: {self.fs:.2f} N<br>"
            f"Contact Angle: {self.alpha:.3f} rad<br>"
            f"Kxx: {self.kxx[0]:.3e} N/m<br>"
            f"Kyy: {self.kyy[0]:.3e} N/m<br>"
            f"Cxx: {self.cxx[0]:.3e} N·s/m<br>"
            f"Cyy: {self.cyy[0]:.3e} N·s/m<br>"
        )

        customdata = [self.n]

        return customdata, hovertemplate


class RollerBearingElement(BearingElement):
    """A bearing element for roller bearings.

    This class will create a bearing element based on some geometric and
    constructive parameters of roller bearings. The main difference is that
    cross-coupling stiffness and damping are not modeled in this case.

    The theory used to calculate the stiffness coeficients is based on
    :cite:`friswell2010dynamics` (pages 182-185). Damping is low in rolling-element
    bearings and the direct damping coefficient is typically in the range of
    (0.25 ~ 2.5) x 10e-5 x Kxx (or Kyy).

    Parameters
    ----------
    n : int
        Node which the bearing will be located in.
    n_rollers : float
        Number of steel spheres in the bearing.
    l_rollers : float
        Length of the steel rollers.
    fs : float, optional
        Static bearing loading force.
    alpha : float, optional
        Contact angle between the steel sphere and the inner / outer raceway.
    cxx : float, optional
        Direct stiffness in the x direction.
        Default is 1.25*10e-5 * kxx.
    cyy : float, optional
        Direct damping in the y direction.
        Default is 1.25*10e-5 * kyy.
    tag : str, optional
        A tag to name the element
        Default is None.
    n_link : int, optional
        Node to which the bearing will connect. If None the bearing is
        connected to ground.
        Default is None.
    scale_factor : float, optional
        The scale factor is used to scale the bearing drawing.
        Default is 1.
    color : str, optional
        A color to be used when the element is represented.
        Default is '#355d7a'.

    References
    ----------
    .. bibliography::
        :filter: docname in docnames

    Examples
    --------
    >>> n = 0
    >>> n_rollers = 8
    >>> l_rollers = 0.03
    >>> fs = 500.0
    >>> alpha = np.pi / 6
    >>> tag = "rollerbearing"
    >>> bearing = RollerBearingElement(n=n, n_rollers=n_rollers, l_rollers=l_rollers,
    ...                            fs=fs, alpha=alpha, tag=tag)
    >>> bearing.K(0)
    array([[2.72821927e+08, 0.00000000e+00, 0.00000000e+00],
           [0.00000000e+00, 5.56779444e+08, 0.00000000e+00],
           [0.00000000e+00, 0.00000000e+00, 0.00000000e+00]])
    """

    def __init__(
        self,
        n,
        n_rollers,
        l_rollers,
        fs,
        alpha,
        cxx=None,
        cyy=None,
        tag=None,
        n_link=None,
        scale_factor=1,
        color="#355d7a",
        **kwargs,
    ):
        self.n_rollers = n_rollers
        self.l_rollers = l_rollers
        self.fs = fs
        self.alpha = alpha

        # if coefficients are provided (e.g. loading from saved file), skip computation
        if kwargs.get("kxx") is not None:
            super().__init__(
                n=n,
                cxx=cxx,
                cyy=cyy,
                tag=tag,
                n_link=n_link,
                scale_factor=scale_factor,
                color=color,
                **kwargs,
            )
            return

        Kb = 1.0e9
        kyy = Kb * n_rollers**0.9 * l_rollers**0.8 * fs**0.1 * (np.cos(alpha)) ** 1.9

        nr = [8, 12, 16]
        ratio = [0.49, 0.66, 0.74]
        dict_ratio = dict(zip(nr, ratio, strict=True))

        if n_rollers in dict_ratio.keys():
            kxx = dict_ratio[n_rollers] * kyy
        else:
            f = interpolate.interp1d(nr, ratio, "quadratic", fill_value="extrapolate")
            kxx = f(n_rollers) * kyy

        if cxx is None:
            cxx = 1.25e-5 * kxx
        if cyy is None:
            cyy = 1.25e-5 * kyy

        super().__init__(
            n=n,
            kxx=kxx,
            kxy=0.0,
            kyx=0.0,
            kyy=kyy,
            cxx=cxx,
            cxy=0.0,
            cyx=0.0,
            cyy=cyy,
            tag=tag,
            n_link=n_link,
            scale_factor=scale_factor,
            color=color,
        )


class MagneticBearingElement(BearingElement):
    """
    Magnetic Bearing Element.

    This class represents an active magnetic bearing (AMB) modeled from
    its electromagnetic and control parameters. It automatically converts
    the physical parameters of the electromagnet and the controller
    (PID or custom transfer function) into equivalent stiffness and damping
    coefficients as functions of frequency.

    If a transfer function is not supplied, the user must define the
    proportional, integral, and derivative gains of the PID controller,
    including the cutoff frequency of the derivative filter.
    The class also computes the transformation of the stiffness and damping
    matrices according to the magnetic pole angle.

    Parameters
    ----------
    n : int
        Node index where the magnetic bearing is mounted on the rotor.
    g0 : float
        Nominal air gap (m).
    i0 : float or list of float
        Bias current applied to the coils (A). Can be a scalar value
        or a list of two values, one for each control axis (the sensor
        axes, rotated by ``sensors_axis_rotation``).
    ag : float
        Area of one pole face (m²).
    nw : int or float
        Number of turns of one electromagnet, i.e. of all the coils that
        carry the current of one control axis.
    frequency : array_like, optional
        Frequency vector in rad/s used to evaluate the controller
        frequency response and build the equivalent stiffness and damping
        coefficients. If not provided, it is set automatically as a
        logarithmic vector between 10⁰ and 10⁴ rad/s.
    alpha : float, optional
        Angular position of the magnetic pole relative to the rotor x
        axis (radians). Default is 0.39269908 (approximately 22.5°).
    k_amp : float or list of float, optional
        Power amplifier gain (A/V): coil current per unit of controller
        output. Can be a scalar value or a list of two values, one for
        each axis. Default is 1.
    k_sense : float or list of float, optional
        Displacement sensor gain (V/m). Can be a scalar value or a list
        of two values, one for each axis. Default is 1.
    kp_pid : float or int, optional
        Proportional gain of the PID controller. Default is 0.
    kd_pid : float or int, optional
        Derivative gain of the PID controller. Default is 0.
    ki_pid : float or int, optional
        Integral gain of the PID controller. Default is 0.
    n_f : float, optional
        Cutoff frequency of the derivative low-pass filter (rad/s)
        used in the PID controller. Default is 10 000.
    controller_transfer_function : control.TransferFunction, optional
        Continuous-time transfer function that represents a custom
        controller associated with the AMB. When provided, it overrides
        the PID gains for the computation of the controller frequency
        response and the equivalent coefficients.
    sensors_axis_rotation : float, optional
        Angular rotation between the rotor x–y axes and the sensor/actuator
        axes (radians). This angle is used to transform the equivalent
        isotropic stiffness and damping into the anisotropic matrices
        in the rotor coordinates. Default is pi/4 (45°).
    sensor_node : int, optional
        Node where the displacement used for feedback is measured.
        If not provided, it defaults to the actuator node ``n``,
        representing a collocated sensor-actuator configuration.
    static_load : array_like, optional
        Static force (Fx, Fy) that the bearing exerts on the rotor in
        equilibrium (N), in the global x and y directions; to carry a rotor
        weight W, use (0, W). When given, ``ki`` and ``ks`` are linearized
        at the operating point that holds this load instead of at the
        nominal point (centered rotor, no control current). Default is
        None.
    tag : str, optional
        Label used to identify the element in the rotor model.
    n_link : int, optional
        Node connected to the bearing. If not specified, the bearing
        is considered grounded. Default is None.
    scale_factor : float, optional
        Scale factor for graphical representation. Default is 1.
    color : str, optional
        Color used for graphical representation. Default is "#355d7a".
    **kwargs
        Additional keyword arguments forwarded to the base class
        constructor.

    Attributes
    ----------
    g0 : float
        Nominal air gap (m).
    i0 : float or numpy.ndarray
        Bias current applied to the coils (A) in each controlled axis.
    ag : float
        Area of one pole face (m²).
    nw : float
        Number of turns of one electromagnet.
    alpha : float
        Magnetic pole angle relative to the rotor x axis (radians).
    k_amp : numpy.ndarray
        Amplifier gains for each axis (A/V).
    k_sense : numpy.ndarray
        Sensor gains for each axis (V/m).
    kp_pid, kd_pid, ki_pid : float
        PID controller gains.
    n_f : float
        Cutoff frequency of the derivative filter (rad/s).
    sensors_axis_rotation : float
        Rotation angle between rotor and sensor/actuator axes (radians).
    frequency : numpy.ndarray
        Frequency vector in rad/s used to compute the equivalent
        stiffness and damping matrices.
    ks : float or numpy.ndarray
        Negative electromagnetic stiffness (N/m) obtained from the
        linearization of the magnetic force; one value per control axis
        when the axes differ.
    ki : float or numpy.ndarray
        Electromagnetic current-to-force gain (N/A); one value per control
        axis when the axes differ.
    k_eq, c_eq : numpy.ndarray
        Equivalent stiffness (N/m) and damping (N·s/m) in the control axes
        over ``frequency``; shape ``(2, len(frequency))`` when the two axes
        differ.
    kxx, kxy, kyx, kyy : numpy.ndarray
        Frequency-dependent stiffness coefficients in the rotor x–y
        coordinates (N/m).
    cxx, cxy, cyx, cyy : numpy.ndarray
        Frequency-dependent damping coefficients in the rotor x–y
        coordinates (N·s/m).
    controller_transfer_function_num : numpy.ndarray or None
        Numerator coefficients of the custom controller transfer
        function, if provided.
    controller_transfer_function_den : numpy.ndarray or None
        Denominator coefficients of the custom controller transfer
        function, if provided.
    A_c, B_c, C_c, D_c : numpy.ndarray or None
        Discrete-time state-space matrices of the controller model
        obtained after discretization.
    x_c : list of numpy.matrix or None
        List with two state vectors (one for each AMB axis) used in
        the discrete-time controller update.
    control_signal : list
        Time history of the control current signals, stored as a list
        of pairs of lists, one pair for each time step.
    magnetic_force_xy : list
        Time history of the magnetic forces expressed in the rotor
        x–y coordinates.
    magnetic_force_vw : list
        Time history of the magnetic forces expressed in the local
        pole coordinates.
    sensor_node : int
        Node where the displacement used for feedback is measured.
        It is equal to ``n`` for a collocated configuration.
    is_non_collocated : bool
        Whether the sensor and actuator are located at different nodes.
    static_load : numpy.ndarray or None
        Static force (Fx, Fy) held by the bearing (N).
    static_current : numpy.ndarray
        Static control current of each control axis at the operating
        point (A); zero without ``static_load``.
    static_displacement : numpy.ndarray
        Static rotor displacement along each control axis at the operating
        point (m); zero when the controller has integral action.

    Notes
    -----
    - The electromagnetic coefficients ks and ki are computed following
      Schweitzer and Maslen, Magnetic Bearings: Theory, Design, and
      Application to Rotating Machinery, Springer, pages 69–80 and 343.
    - The frequency-dependent stiffness and damping coefficients are
      obtained from the real and imaginary parts of the closed-loop
      controller frequency response.
    - The same controller is assumed for both controlled axes.
    - With ``static_load``, each control axis is linearized at its
      equilibrium. The bias is symmetric and the amplifiers are unipolar:
      when the control current exceeds the bias, the opposite coil carries
      no current and a single electromagnet holds the load. With integral
      action the rotor stays centered; without it, the rotor moves until
      the static controller force, ``-k_amp * k_sense * C(0) * x``, holds
      the load. Fringing, iron reluctance and magnetic saturation are not
      modeled.
    - The method get_analog_controller builds the continuous-time
      controller associated with the element, build_controller creates
      the discrete-time state-space representation, and compute_amb_controller
      uses this representation to compute the magnetic forces for
      time-domain simulations.

    See Also
    --------
    get_analog_controller
        Build or retrieve the analog controller transfer function.
    build_controller
        Discretize the analog controller and initialize the internal
        state-space representation.
    compute_amb_controller
        Compute the control force generated by the AMB controller
        for a single axis.

    Examples
    --------
    Create an AMB element using PID gains and inspect one of the
    equivalent stiffness coefficients:

        >>> import ross as rs
        >>> n = 0
        >>> g0 = 1e-3
        >>> i0 = 1.0
        >>> ag = 1e-4
        >>> nw = 200
        >>> alpha = 0.39269908
        >>> kp_pid = 1.0
        >>> kd_pid = 1.0
        >>> k_amp = 1.0
        >>> k_sense = 1.0
        >>> mb = rs.MagneticBearingElement(
        ...     n=n, g0=g0, i0=i0, ag=ag, nw=nw, alpha=alpha,
        ...     kp_pid=kp_pid, kd_pid=kd_pid, k_amp=k_amp, k_sense=k_sense
        ... )
        >>> mb.kxx[0]  # doctest: +ELLIPSIS
        -4639.28...

    Use a custom controller transfer function instead of PID gains:

        >>> import control as ct
        >>> import numpy as np
        >>> C_s = ct.TransferFunction([1.0, 10.0], [1.0, 2.0, 3.0])
        >>> mb_custom = rs.MagneticBearingElement(
        ...     n=0, g0=1e-3, i0=1.0, ag=1e-4, nw=200,
        ...     controller_transfer_function=C_s
        ... )
        >>> isinstance(mb_custom.get_analog_controller(), ct.TransferFunction)
        True
    """

    def __init__(
        self,
        n,
        g0,
        i0,
        ag,
        nw,
        frequency=None,
        alpha=0.39269908,
        k_amp=1,
        k_sense=1,
        kp_pid=0,
        kd_pid=0,
        ki_pid=0,
        n_f=10_000,
        controller_transfer_function=None,
        sensors_axis_rotation=np.pi / 4,
        sensor_node=None,
        static_load=None,
        tag=None,
        n_link=None,
        scale_factor=1,
        color="#355d7a",
        **kwargs,
    ):

        self.g0 = is_scalar(g0, "g0")
        self.i0 = is_scalar_or_list(i0, 2, "i0")
        self.ag = is_scalar(ag, "ag")
        self.nw = is_scalar(nw, "nw")
        self.alpha = is_scalar(alpha, "alpha")
        self.kp_pid = is_scalar(kp_pid, "kp_pid")
        self.kd_pid = is_scalar(kd_pid, "kd_pid")
        self.ki_pid = is_scalar(ki_pid, "ki_pid")
        self.n_f = is_scalar(n_f, "n_f")
        self.k_amp = is_scalar_or_list(k_amp, 2, "k_amp")
        self.k_sense = is_scalar_or_list(k_sense, 2, "k_sense")
        is_transfer_function_or_none(
            controller_transfer_function, "controller_transfer_function"
        )
        self.sensors_axis_rotation = is_scalar(
            sensors_axis_rotation, "sensors_axis_rotation"
        )
        is_list_or_none(frequency, "frequency")

        self.controller_transfer_function_num = (
            np.array(controller_transfer_function.num).squeeze()
            if controller_transfer_function is not None
            else None
        )
        self.controller_transfer_function_den = (
            np.array(controller_transfer_function.den).squeeze()
            if controller_transfer_function is not None
            else None
        )
        if isinstance(sensor_node, bool) or (
            sensor_node is not None and not isinstance(sensor_node, (int, np.integer))
        ):
            raise TypeError("sensor_node must be an integer or None.")
        self.sensor_node = int(n if sensor_node is None else sensor_node)

        # Control system (state matrices and state vector)
        self.A_c = None
        self.B_c = None
        self.C_c = None
        self.D_c = None
        self.x_c = None

        # From: "Magnetic Bearings. Theory, Design, and Application to Rotating Machinery"
        # Authors: Gerhard Schweitzer and Eric H. Maslen
        # Page: 343
        ks = (
            -4.0
            * self.i0**2.0
            * np.cos(self.alpha)
            * 4.0
            * np.pi
            * 1e-7
            * self.nw**2.0
            * self.ag
            / (4.0 * self.g0**3)
        )

        ki = (
            4.0
            * self.i0
            * np.cos(self.alpha)
            * 4.0
            * np.pi
            * 1e-7
            * self.nw**2.0
            * self.ag
            / (4.0 * self.g0**2)
        )

        self.static_load = None
        self.static_current = np.zeros(2)
        self.static_displacement = np.zeros(2)
        if static_load is not None:
            self.static_load = np.asarray(static_load, dtype=float)
            if self.static_load.shape != (2,):
                raise ValueError("static_load must have two values (Fx, Fy).")
            ki, ks = self._linearize_at_static_load()

        self.ks = ks
        self.ki = ki

        # if coefficients are provided (e.g. loading from saved file), skip computation
        if kwargs.get("kxx") is not None:
            super().__init__(
                n=n,
                frequency=frequency,
                tag=tag,
                n_link=n_link,
                scale_factor=scale_factor,
                color=color,
                **kwargs,
            )
            return

        if (
            self.kp_pid == 0
            and self.ki_pid == 0
            and self.kd_pid == 0
            and controller_transfer_function is None
        ):
            raise ValueError(
                "You need to provide either the gains k_p, k_i, and k_d, or the transfer function of the "
                "controller you intend to associate with the Magnetic Bearing. Neither has been provided."
            )

        C_s = self.get_analog_controller()
        omega = frequency if frequency is not None else np.logspace(0, 4)
        import control as ct

        mag, phase, _ = ct.frequency_response(C_s, omega)
        Hjw = (mag * np.exp(1j * phase)).squeeze()
        C_real = Hjw.real
        C_imag = Hjw.imag

        loop_gain = np.array(
            [
                self.axis_gain(ki, axis)
                * self.axis_gain(self.k_amp, axis)
                * self.axis_gain(self.k_sense, axis)
                for axis in range(2)
            ]
        )
        position_stiffness = np.array([self.axis_gain(ks, axis) for axis in range(2)])
        k_axes = position_stiffness[:, None] + loop_gain[:, None] * C_real
        c_axes = loop_gain[:, None] * C_imag * np.divide(1, omega)

        isotropic = np.array_equal(k_axes[0], k_axes[1]) and np.array_equal(
            c_axes[0], c_axes[1]
        )
        self.k_eq = k_axes[0] if isotropic else k_axes
        self.c_eq = c_axes[0] if isotropic else c_axes

        rotation_matrix = np.array(
            [
                [
                    np.cos(self.sensors_axis_rotation),
                    np.sin(self.sensors_axis_rotation),
                ],
                [
                    -np.sin(self.sensors_axis_rotation),
                    np.cos(self.sensors_axis_rotation),
                ],
            ]
        )
        inv_rotation_matrix = np.linalg.inv(rotation_matrix)

        k_xx = []
        k_xy = []
        k_yx = []
        k_yy = []
        c_xx = []
        c_xy = []
        c_yx = []
        c_yy = []
        for k_v, k_w, c_v, c_w in zip(*k_axes, *c_axes, strict=True):
            k_equivalent_matrix = np.diag([k_v, k_w])
            c_equivalent_matrix = np.diag([c_v, c_w])

            k_xy_axis_matrix = (
                inv_rotation_matrix @ k_equivalent_matrix @ rotation_matrix
            )
            c_xy_axis_matrix = (
                inv_rotation_matrix @ c_equivalent_matrix @ rotation_matrix
            )

            k_xx.append(k_xy_axis_matrix[0, 0])
            k_xy.append(k_xy_axis_matrix[0, 1])
            k_yx.append(k_xy_axis_matrix[1, 0])
            k_yy.append(k_xy_axis_matrix[1, 1])

            c_xx.append(c_xy_axis_matrix[0, 0])
            c_xy.append(c_xy_axis_matrix[0, 1])
            c_yx.append(c_xy_axis_matrix[1, 0])
            c_yy.append(c_xy_axis_matrix[1, 1])

        super().__init__(
            n=n,
            frequency=omega,
            kxx=k_xx,
            kxy=k_xy,
            kyx=k_yx,
            kyy=k_yy,
            cxx=c_xx,
            cxy=c_xy,
            cyx=c_yx,
            cyy=c_yy,
            tag=tag,
            n_link=n_link,
            scale_factor=scale_factor,
            color=color,
        )

    def _controller_static_gain(self):
        """Return the DC gain C(0) of the analog controller, inf with integral action."""
        controller = self.get_analog_controller()
        num = np.atleast_1d(np.squeeze(np.array(controller.num, dtype=float)))
        den = np.atleast_1d(np.squeeze(np.array(controller.den, dtype=float)))
        while num.size > 1 and den.size > 1 and num[-1] == 0 and den[-1] == 0:
            num, den = num[:-1], den[:-1]
        if den[-1] == 0:
            return np.inf
        return num[-1] / den[-1]

    def _linearize_at_static_load(self):
        """Linearize each control axis at the equilibrium that holds ``static_load``.

        Returns
        -------
        ki, ks : float or numpy.ndarray
            Current gain (N/A) and position stiffness (N/m) at the operating
            point; one value per control axis when the axes differ.
        """
        magnet = np.pi * 1e-7 * self.nw**2 * self.ag * np.cos(self.alpha)
        g0 = float(self.g0)
        angle = float(self.sensors_axis_rotation)
        rotation = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        axis_loads = rotation @ self.static_load
        static_gain = self._controller_static_gain()

        def coil_currents(control_current, axis):
            bias = self.axis_gain(self.i0, axis)
            return max(bias + control_current, 0.0), max(bias - control_current, 0.0)

        def force(displacement, control_current, axis):
            top, bottom = coil_currents(control_current, axis)
            return magnet * (
                top**2 / (g0 - displacement) ** 2 - bottom**2 / (g0 + displacement) ** 2
            )

        ki_axes, ks_axes = np.zeros(2), np.zeros(2)
        for axis, load in enumerate(axis_loads):
            bias = self.axis_gain(self.i0, axis)
            loop_gain = (
                self.axis_gain(self.k_amp, axis)
                * self.axis_gain(self.k_sense, axis)
                * static_gain
            )
            if np.isinf(loop_gain):
                displacement = 0.0
                control_current = load * g0**2 / (4 * magnet * bias)
                if abs(control_current) > bias:
                    control_current = np.sign(load) * (
                        g0 * np.sqrt(abs(load) / magnet) - bias
                    )
            else:

                def residual(x, axis=axis, load=load, loop_gain=loop_gain):
                    return force(x, -loop_gain * x, axis) - load

                grid = np.linspace(-0.999 * g0, 0.999 * g0, 4001)
                values = np.array([residual(x) for x in grid])
                brackets = np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:]))
                if brackets.size == 0:
                    raise ValueError(
                        f"The controller cannot hold a static load of {load:.4g} N "
                        f"on control axis {axis}."
                    )
                nearest = brackets[np.argmin(np.abs(grid[brackets]))]
                displacement = brentq(
                    residual, grid[nearest], grid[nearest + 1], xtol=1e-15 * g0
                )
                control_current = -loop_gain * displacement

            top, bottom = coil_currents(control_current, axis)
            gap_top, gap_bottom = g0 - displacement, g0 + displacement
            ki_axes[axis] = 2 * magnet * (top / gap_top**2 + bottom / gap_bottom**2)
            ks_axes[axis] = (
                -2 * magnet * (top**2 / gap_top**3 + bottom**2 / gap_bottom**3)
            )
            if (
                not np.isinf(loop_gain)
                and ks_axes[axis] + ki_axes[axis] * loop_gain <= 0
            ):
                raise ValueError(
                    f"The controller cannot hold a static load of {load:.4g} N "
                    f"on control axis {axis}: the static stiffness at the "
                    "equilibrium is not positive."
                )
            self.static_current[axis] = control_current
            self.static_displacement[axis] = displacement

        same_axes = np.allclose(ki_axes[0], ki_axes[1], rtol=1e-12, atol=0) and (
            np.allclose(ks_axes[0], ks_axes[1], rtol=1e-12, atol=0)
        )
        if same_axes:
            return ki_axes[0], ks_axes[0]
        return ki_axes, ks_axes

    @property
    def is_non_collocated(self):
        """Return whether the sensor and actuator are at different nodes."""
        return self.sensor_node != self.n

    def _hover_info(self, frequency=None):
        """Generate hover information for magnetic bearing element.

        Overrides the base class method to include magnetic bearing-specific
        electromagnetic and control parameters.

        Parameters
        ----------
        frequency : float, optional
            Frequency at which to display coefficients (rad/s).
            Not used for magnetic bearings (frequency-independent).

        Returns
        -------
        customdata : list
            Data to attach to hover trace.
        hovertemplate : str
            Template string for hover display with HTML formatting.
        """
        hovertemplate = f"Magnetic Bearing at Node: {self.n}<br>"
        if self.tag is not None:
            hovertemplate = f"Tag: {self.tag}<br>" + hovertemplate

        bias = ", ".join(f"{i:.2f}" for i in np.atleast_1d(self.i0))
        static_load = ""
        if self.static_load is not None:
            fx, fy = self.static_load
            static_load = f"Static Load (x, y): {fx:.2f}, {fy:.2f} N<br>"

        hovertemplate += (
            f"Air Gap (g0): {self.g0:.4e} m<br>"
            f"Bias Current (i0): {bias} A<br>"
            f"{static_load}"
            f"Pole Area: {self.ag:.4e} m²<br>"
            f"Windings: {self.nw:.0f}<br>"
            f"PID Kp: {self.kp_pid:.3e}<br>"
            f"PID Kd: {self.kd_pid:.3e}<br>"
            f"Kxx: {self.kxx[0]:.3e} N/m<br>"
            f"Kyy: {self.kyy[0]:.3e} N/m<br>"
            f"Cxx: {self.cxx[0]:.3e} N·s/m<br>"
            f"Cyy: {self.cyy[0]:.3e} N·s/m<br>"
        )

        customdata = [self.n]

        return customdata, hovertemplate

    def compute_amb_controller(
        self, current_offset, setpoint, disp, dof_index, disp_actuator=None
    ):
        """Compute AMB control force for one axis using the discrete controller.

        This routine evaluates the discrete-time controller output for the selected
        degree of freedom (x or y) and converts it to the corresponding magnetic
        force. The controller must have been previously discretized and initialized
        with build_controller so that the internal state-space matrices and
        state vectors are available.

        The calculation follows:

        1) Compute the control output for the sensed error,
           ``u = C_c @ x_c[dof_index] + D_c * error``, where
           ``error = k_sense * (setpoint - disp)``.
        2) Update the controller state,
           ``x_c[dof_index] = A_c @ x_c[dof_index] + B_c * error``.
        3) Form the coil current through the power amplifier,
           ``signal_pid = current_offset + k_amp * u``.
        4) Map current to force,
           ``F = ki * signal_pid - ks * disp_actuator``.

        Steps 1 and 3 apply the same sensor and amplifier gains as the
        frequency-domain model, so for a static error the force equals
        ``-k_eq(0) * disp`` with ``k_eq = ks + ki * k_amp * k_sense * C``.
        ``k_amp`` and ``k_sense`` may be given per axis; ``dof_index``
        selects the value.

        ``ks`` is negative (ISO 14839-1) and is treated as a stiffness, the
        same quantity that enters ``k_eq = ks + ki * k_amp * k_sense * C``.
        The corresponding force is ``-ks * disp_actuator``, which has the
        same sign as the displacement: the rotor is pulled toward the
        closer pole (destabilizing negative stiffness).

        Parameters
        ----------
        current_offset : float
            Static offset added to the controller signal (for example, bias current).
        setpoint : float
            Reference position for the controlled axis (usually zero).
        disp : float
            Measured displacement at the *sensor* node, used to compute the
            control error. For a non-collocated AMB this is generally not
            the same physical point as the actuator.
        dof_index : int
            Axis selector within the AMB element: 0 for x, 1 for y.
        disp_actuator : float, optional
            Displacement at the *actuator* node, used only for the ``ks``
            term. ``ks`` is the electromagnet's own negative stiffness, a
            physical property of the real air gap at the actuator pole
            faces, so it must always be evaluated at the actuator's own
            displacement -- never at the sensor's, even when sensor and
            actuator are not collocated. If omitted, defaults to ``disp``,
            which reproduces the previous (collocated) behavior.

        Returns
        -------
        float
            Magnetic force for the selected AMB axis.

        Notes
        -----
        - build_controller(dt) must be called beforehand; this method expects
          the attributes A_c, B_c, C_c, D_c and the list
          x_c to be initialized.
        - The electromagnetic coefficients ki (current-to-force gain) and
          ks (negative stiffness) must be defined in the element.
        - This method appends the latest control signal to
          self.control_signal[-1][dof_index]. Ensure that
          self.control_signal has a trailing item shaped like [[], []]
          (one list per axis) before the first call in a new time step.

        Examples
        --------
        >>> import ross as rs
        >>> import numpy as np
        >>> mb = rs.MagneticBearingElement(
        ...     n=0, g0=1e-3, i0=1.0, ag=1e-4, nw=200,
        ...     kp_pid=1.0, ki_pid=5.0, kd_pid=0.01, n_f=1e4
        ... )
        >>> mb.build_controller(dt=1e-3)
        >>> force, current = mb.compute_amb_controller(
        ...     current_offset=0.0, setpoint=0.0, disp=2e-4, dof_index=0
        ... )
        >>> force  # doctest: +ELLIPSIS
        0.912374...
        >>> current  # doctest: +ELLIPSIS
        -0.003533...
        """
        if disp_actuator is None:
            disp_actuator = disp

        k_sense = self.axis_gain(self.k_sense, dof_index)
        k_amp = self.axis_gain(self.k_amp, dof_index)
        ki = self.axis_gain(self.ki, dof_index)
        ks = self.axis_gain(self.ks, dof_index)

        err = k_sense * (setpoint - disp)
        u = self.C_c @ self.x_c[dof_index] + self.D_c * err
        self.x_c[dof_index] = self.A_c @ self.x_c[dof_index] + self.B_c * err

        signal_pid = current_offset + k_amp * u
        magnetic_force = ki * signal_pid - ks * disp_actuator

        return magnetic_force.item(), signal_pid.item()

    @staticmethod
    def axis_gain(gain, dof_index):
        """Return the value of a per-axis parameter for one control axis.

        Used for the sensor and amplifier gains and for the electromagnetic
        coefficients ``ki`` and ``ks``.

        Parameters
        ----------
        gain : float or array_like
            Scalar value shared by both axes, or two values (one per axis).
        dof_index : int
            Axis selector: 0 for the first axis, 1 for the second.

        Returns
        -------
        float
            Value of the selected axis.

        Examples
        --------
        >>> MagneticBearingElement.axis_gain(1.75, 1)
        1.75
        >>> MagneticBearingElement.axis_gain([60.0, 80.0], 1)
        80.0
        """
        gain = np.atleast_1d(np.asarray(gain, dtype=float))
        return float(gain[dof_index] if gain.size == 2 else gain[0])

    def get_analog_controller(self):
        """
        Return the continuous-time (analog) controller transfer function.

        This method builds or retrieves the analog controller C(s) associated with
        the magnetic bearing element. If a custom controller transfer function has
        been provided, it will be returned directly. Otherwise, the method constructs
        a PID controller with a low-pass filter applied to the derivative term,
        expressed as:

            C(s) = Kp + Ki / s + Kd * s * (1 / (1 + (1 / n_f) * s))

        where:
            - Kp is the proportional gain
            - Ki is the integral gain
            - Kd is the derivative gain
            - n_f is the cutoff frequency of the derivative filter

        Returns
        -------
        control.TransferFunction
            Continuous-time controller transfer function C(s).

        Notes
        -----
        - If both a custom transfer function and PID gains are defined,
          the custom transfer function takes precedence.
        - The Laplace variable 's' is obtained from laplace_variable().
        - The output of this method is used in build_controller() to generate
          the corresponding discrete-time (sampled) version of the controller.

        See Also
        --------
        build_controller : Discretizes the analog controller and initializes its state matrices.
        compute_amb_controller : Uses the controller to compute active magnetic bearing control forces.

        Examples
        --------
        >>> import control as ct
        >>> import ross as rs
        >>> mb = rs.MagneticBearingElement(
        ...     n=0, g0=1e-3, i0=1.0, ag=1e-4, nw=200,
        ...     kp_pid=1.0, ki_pid=10.0, kd_pid=0.01, n_f=1e4
        ... )
        >>> C_s = mb.get_analog_controller()
        >>> isinstance(C_s, ct.TransferFunction)
        True

        >>> # Example with custom transfer function
        >>> mb.controller_transfer_function_num = [1, 5]
        >>> mb.controller_transfer_function_den = [1, 2, 3]
        >>> C_custom = mb.get_analog_controller()
        >>> C_custom.num[0][0]
        array([1, 5])
        """
        if (
            self.controller_transfer_function_num is None
            or self.controller_transfer_function_den is None
        ):
            s = laplace_variable()
            C_s = (
                self.kp_pid
                + self.ki_pid / s
                + self.kd_pid * s * (1 / (1 + (1 / self.n_f) * s))
            )
        else:
            import control as ct

            C_s = ct.TransferFunction(
                self.controller_transfer_function_num,
                self.controller_transfer_function_den,
            )

        return C_s

    def build_controller(self, dt):
        """
        Discretize the analog controller and initialize its state-space representation.

        This method retrieves the continuous-time (analog) controller from the
        get_analog_controller() method, discretizes it using the Tustin (bilinear)
        transformation for the specified sampling period, converts it to a
        state-space representation, and initializes the internal controller states
        for the two active magnetic bearing (AMB) axes (x and y).

        Parameters
        ----------
        dt : float
            Sampling period in seconds used to discretize the controller.

        Effects
        --------
        This method updates the following object attributes:

        - A_c : numpy.ndarray
          Discrete-time state matrix of the controller (shape: (n_x, n_x)).
        - B_c : numpy.ndarray
          Discrete-time input matrix (shape: (n_x, n_u)).
        - C_c : numpy.ndarray
          Discrete-time output matrix (shape: (n_y, n_x)).
        - D_c : numpy.ndarray
          Discrete-time feedthrough matrix (shape: (n_y, n_u)).
        - x_c : list of numpy.matrix
          List with two zero-initialized state vectors (one for each AMB axis), each
          of size (n_x, 1).

        Notes
        -----
        - The controller is discretized using control.sample_system() with the
          method set to "tustin".
        - The resulting discrete-time controller is represented in state-space form
          using control.ss().
        - This method must be called before executing any function that updates the
          controller states, such as compute_amb_controller().

        See Also
        --------
        get_analog_controller : Builds or returns the analog controller transfer function.
        compute_amb_controller : Computes the control force generated by the AMB controller.

        Examples
        --------
        >>> import ross as rs
        >>> mb = rs.MagneticBearingElement(
        ...     n=0, g0=1e-3, i0=1.0, ag=1e-4, nw=200,
        ...     kp_pid=1.0, kd_pid=0.1, ki_pid=0.5, n_f=1e4
        ... )
        >>> mb.build_controller(dt=1e-3)
        >>> mb.A_c.shape[0] == mb.x_c[0].shape[0]
        True
        """
        import control as ct

        C_s = self.get_analog_controller()
        C_z = ct.sample_system(C_s, dt, method="tustin")
        C_z_ss = ct.ss(C_z)
        self.A_c = C_z_ss.A
        self.B_c = C_z_ss.B
        self.C_c = C_z_ss.C
        self.D_c = C_z_ss.D

        self.x_c = [
            np.zeros((self.A_c.shape[0], 1)) for _ in range(2)
        ]  # for x and y directions


class CylindricalBearing(BearingElement):
    """Cylindrical hydrodynamic bearing - Simplified analytical model.

    This class provides a **fast, simplified** bearing model suitable for preliminary
    design and basic analysis. Uses closed-form analytical solutions from
    :cite:`friswell2010dynamics` (page 177).

    **When to use this class:**
    - Quick calculations and preliminary design
    - Educational purposes and basic understanding
    - Simple bearing geometries
    - When computational speed is critical

    **For advanced analysis, consider using PlainJournal instead, which provides:**
    - Thermo-hydro-dynamic (THD) effects
    - Multiple bearing geometries (circular, lobe, elliptical)
    - Multi-pad configurations
    - Turbulence models
    - Oil starvation/flooding conditions

    Assumptions
    -----------
    - the flow is laminar and Reynolds's equation applies
    - the bearing is very short, so that L /D << 1, where L is the bearing length and
    D is the bearing diameter, which means that the pressure gradients are much
    larger in the axial than in the circumferential direction
    - the lubricant pressure is zero at the edges of the bearing
    - the bearing is operating under steady running conditions
    - the lubricant properties do not vary substantially throughout the oil film (isothermal)
    - the shaft does not tilt in the bearing

    Parameters
    ----------
    n : int
        Node which the bearing will be located in.
    speed : list, pint.Quantity
        List with shaft speeds frequency (rad/s).
    weight : float, pint.Quantity
        Gravity load (N).
        It is a positive value in the -Y direction. For a symmetric rotor that is
        supported by two journal bearings, it is half of the total rotor weight.
    bearing_length : float, pint.Quantity
        Bearing axial length (m).
    journal_diameter : float, pint.Quantity
        Journal diameter (m).
    radial_clearance : float, pint.Quantity
        Bore assembly radial clearance (m).
    oil_viscosity : float, pint.Quantity
        Oil viscosity (Pa.s).
    tag : str, optional
        A tag to name the element
        Default is None.
    scale_factor : float, optional
        The scale factor is used to scale the bearing drawing.
        Default is 1.
    color : str, optional
        A color to be used when the element is represented.
        Default is '#355d7a'.

    Returns
    -------
        CylindricalBearing element.

    References
    ----------
    .. bibliography::
        :filter: docname in docnames

    Examples
    --------
    >>> import ross as rs
    >>> Q_ = rs.Q_
    >>> cylindrical = rs.CylindricalBearing(
    ...     n=0,
    ...     speed=Q_([1500, 2000], "RPM"),
    ...     weight=525,
    ...     bearing_length=Q_(30, "mm"),
    ...     journal_diameter=Q_(100, "mm"),
    ...     radial_clearance=Q_(0.1, "mm"),
    ...     oil_viscosity=0.1,
    ... )
    >>> cylindrical.K(Q_(1500, "RPM")) # doctest: +ELLIPSIS
    array([[ 12807959...,  16393593...],
           [-25060393...,   8815302...]])
    """

    _save_attrs = [
        "eccentricity",
        "attitude_angle",
        "sommerfeld",
        "modified_sommerfeld",
    ]

    @check_units
    def __init__(
        self,
        n,
        speed=None,
        weight=None,
        bearing_length=None,
        journal_diameter=None,
        radial_clearance=None,
        oil_viscosity=None,
        tag=None,
        scale_factor=1,
        color="#355d7a",
        **kwargs,
    ):
        self.n = n

        self.speed = list(speed)
        self.weight = weight
        self.bearing_length = bearing_length
        self.journal_diameter = journal_diameter
        self.radial_clearance = radial_clearance
        self.oil_viscosity = oil_viscosity

        # if coefficients are provided (e.g. loading from saved file), skip computation
        if kwargs.get("kxx") is not None:
            for attr in self._save_attrs:
                if attr in kwargs:
                    setattr(self, attr, kwargs.pop(attr))
            super().__init__(
                n,
                speed=self.speed,
                tag=tag,
                scale_factor=scale_factor,
                color=color,
                **kwargs,
            )
            return

        # modified Sommerfeld number or the Ocvirk number
        Ss = (
            journal_diameter
            * speed
            * oil_viscosity
            * bearing_length**3
            / (8 * radial_clearance**2 * weight)
        )

        self.modified_sommerfeld = Ss
        self.sommerfeld = (Ss / np.pi) * (journal_diameter / bearing_length) ** 2

        # find roots
        self.roots = []
        for s in Ss:
            poly = Polynomial(
                [
                    1,
                    -(4 + np.pi**2 * s**2),
                    (6 - s**2 * (16 - np.pi**2)),
                    -4,
                    1,
                ]
            )
            self.roots.append(poly.roots())

        # select the real root between 0 and 1, one per speed
        self.root = []
        for spd, roots in zip(self.speed, self.roots, strict=True):
            real_roots = [np.real(r) for r in roots if np.isreal(r) and 0 < r < 1]
            if spd <= 0 or len(real_roots) != 1:
                raise ValueError(
                    "CylindricalBearing has no equilibrium eccentricity at "
                    f"{spd:g} rad/s. The short bearing solution needs a rotating "
                    "journal, so every speed must be greater than zero."
                )
            self.root.append(real_roots[0])

        self.eccentricity = [np.sqrt(root) for root in self.root]
        self.attitude_angle = [
            np.arctan(np.pi * np.sqrt(1 - e**2) / 4 * e) for e in self.eccentricity
        ]

        coefficients = [
            "kxx",
            "kxy",
            "kyx",
            "kyy",
            "cxx",
            "cxy",
            "cyx",
            "cyy",
        ]
        coefficients_dict = {coeff: [] for coeff in coefficients}

        for e, spd in zip(self.eccentricity, self.speed, strict=True):
            π = np.pi
            # fmt: off
            h0 = 1 / (π ** 2 * (1 - e ** 2) + 16 * e ** 2) ** (3 / 2)
            auu = h0 * 4 * (π ** 2 * (2 - e ** 2) + 16 * e ** 2)
            auv = h0 * π * (π ** 2 * (1 - e ** 2) ** 2 - 16 * e ** 4) / (e * np.sqrt(1 - e ** 2))
            avu = - h0 * π * (π ** 2 * (1 - e ** 2) * (1 + 2 * e ** 2) + 32 * e ** 2 * (1 + e ** 2)) / (e * np.sqrt(1 - e ** 2))
            avv = h0 * 4 * (π ** 2 * (1 + 2 * e ** 2) + 32 * e ** 2 * (1 + e ** 2) / (1 - e ** 2))
            buu = h0 * 2 * π * np.sqrt(1 - e ** 2) * (π ** 2 * (1 + 2 * e ** 2) - 16 * e ** 2) / e
            buv = bvu = -h0 * 8 * (π ** 2 * (1 + 2 * e ** 2) - 16 * e ** 2)
            bvv = h0 * 2 * π * (π ** 2 * (1 - e ** 2) ** 2 + 48 * e ** 2) / (e * np.sqrt(1 - e ** 2))
            # fmt: on
            for coeff, term in zip(
                coefficients, [auu, auv, avu, avv, buu, buv, bvu, bvv], strict=True
            ):
                if coeff[0] == "k":
                    coefficients_dict[coeff].append(weight / radial_clearance * term)
                elif coeff[0] == "c":
                    coefficients_dict[coeff].append(
                        weight / (radial_clearance * spd) * term
                    )

        super().__init__(
            n,
            speed=self.speed,
            tag=tag,
            scale_factor=scale_factor,
            color=color,
            **coefficients_dict,
            **kwargs,
        )

    def _hover_info(self, frequency=None):
        """Generate hover information for cylindrical bearing element.

        Overrides the base class method to include cylindrical bearing-specific
        fluid film parameters and operating conditions.

        Parameters
        ----------
        frequency : float, optional
            Frequency at which to display coefficients (rad/s).
            Not used - displays coefficients at first and last speeds.

        Returns
        -------
        customdata : list
            Data to attach to hover trace.
        hovertemplate : str
            Template string for hover display with HTML formatting.
        """
        # Get first and last speeds
        freq_0 = self.speed[0]
        freq_1 = self.speed[-1]
        idx_0 = 0
        idx_1 = -1

        # Convert speeds to RPM
        freq_0_rpm = Q_(freq_0, "rad/s").to("RPM").m
        freq_1_rpm = Q_(freq_1, "rad/s").to("RPM").m

        hovertemplate = f"Cylindrical Bearing at Node: {self.n}<br>"
        if self.tag is not None:
            hovertemplate = f"Tag: {self.tag}<br>" + hovertemplate

        hovertemplate += (
            f"Length: {self.bearing_length:.4f} m<br>"
            f"Journal Diameter: {self.journal_diameter:.4f} m<br>"
            f"Radial Clearance: {self.radial_clearance:.4e} m<br>"
            f"Oil Viscosity: {self.oil_viscosity:.4f} Pa·s<br>"
            f"Load: {self.weight:.2f} N<br>"
            f"Speed: {freq_0_rpm:.2f} ... {freq_1_rpm:.2f} RPM<br>"
            f"Eccentricity: {self.eccentricity[idx_0]:.4f} ... {self.eccentricity[idx_1]:.4f}<br>"
            f"Attitude Angle: {self.attitude_angle[idx_0]:.4f} ... {self.attitude_angle[idx_1]:.4f} rad<br>"
            f"Sommerfeld: {self.sommerfeld[idx_0]:.3e} ... {self.sommerfeld[idx_1]:.3e}<br>"
        )

        hovertemplate += (
            f"Kxx: {self.kxx_interpolated(freq_0):.3e} ... {self.kxx_interpolated(freq_1):.3e} N/m<br>"
            f"Kyy: {self.kyy_interpolated(freq_0):.3e} ... {self.kyy_interpolated(freq_1):.3e} N/m<br>"
            f"Cxx: {self.cxx_interpolated(freq_0):.3e} ... {self.cxx_interpolated(freq_1):.3e} N·s/m<br>"
            f"Cyy: {self.cyy_interpolated(freq_0):.3e} ... {self.cyy_interpolated(freq_1):.3e} N·s/m<br>"
        )

        customdata = [self.n]

        return customdata, hovertemplate


def bearing_example():
    """Create an example of bearing element.

    This function returns an instance of a simple seal. The purpose is to make
    available a simple model so that doctest can be written using it.

    Returns
    -------
    An instance of a bearing object.

    Examples
    --------
    >>> bearing = bearing_example()
    >>> bearing.speed[0]
    0.0
    """
    w = np.linspace(0, 200, 11)
    bearing = BearingElement(
        n=0, kxx=1e6, kyy=0.8e6, cxx=2e2, cyy=1.5e2, kzz=1e5, czz=0.5e2, speed=w
    )
    return bearing


def seal_example():
    """Create an example of seal element.

    This function returns an instance of a simple seal. The purpose is to make
    available a simple model so that doctest can be written using it.

    Returns
    -------
    seal : ross.SealElement
        An instance of a bearing object.

    Examples
    --------
    >>> seal = seal_example()
    >>> seal.speed[0]
    0.0
    """
    w = np.linspace(0, 200, 11)
    seal = SealElement(n=0, kxx=1e6, kyy=0.8e6, cxx=2e2, cyy=1.5e2, speed=w)
    return seal
