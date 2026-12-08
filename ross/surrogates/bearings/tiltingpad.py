"""Surrogate model for tilting-pad bearings solved with ``ross.TiltingPad``."""

from ross.bearings.fluid_film_bearing import FluidFilmBearing
from ross.bearings.tilting_pad import TiltingPad
from ross.units import Q_, check_units
from ross.surrogates.surrogate_core import CoefficientSurrogate


class TiltingPadSurrogate(CoefficientSurrogate):
    """Surrogate of the coefficients of a tilting-pad journal bearing.

    The training samples are computed with :class:`ross.bearings.tilting_pad.TiltingPad`.
    ``predict()`` returns a ``BearingElement`` with the predicted stiffness and damping
    coefficients.

    Parameters
    ----------
    metamodel : str, optional
        Metamodel fitted to each coefficient: "KGR" (local Kriging, :class:`~ross.surrogates.kriging.Kriging`) or "gaussian"
        (scikit-learn Gaussian process). Default is "KGR".
    save_sample : str, optional
        Name of a csv file where inputs and coefficients of each sample are saved.
        If it already exists, its samples are reused and only the missing ones are
        computed.
    input_variable : list of str
        Variables varied to build the metamodel, at most two. Each one is given as a
        tuple (min, max).
    distribution : str, optional
        "LHS" (Latin Hypercube sampling) or "FullFactorial" (regular grid). Default is
        "LHS".
    corr : str, optional
        Correlation function of the Kriging model: "pow_exp", "abs_exp", "squar_exp",
        "matern52" or "matern32". Default is "squar_exp".
    num_inital_samples : int, optional
        Number of samples used to train the metamodel. Default is 100.
    step_num_inital_samples : int, optional
        Not used. Kept for compatibility with ``rossml``.
    coef_R2 : float, optional
        Not used. Kept for compatibility with ``rossml``.
    n : int, optional
        Node where the bearing is located. Default is 0.
    frequency : list of float, pint.Quantity
        Range [min, max] of rotor speeds, passed to the solver as ``speed``. Default
        unit is rad/s.
    print_result : bool, optional
        If True, print each bearing after it is computed. Default is False.
    print_time : bool, optional
        If True, print the total time spent computing the samples. Default is False.

    Other Parameters
    ----------------
    journal_diameter, radial_clearance, pad_thickness, pad_axial_length,
    oil_supply_temperature, oil_flow_v, ...
        The remaining parameters are those of
        :class:`ross.bearings.tilting_pad.TiltingPad` and of
        :class:`ross.bearings.fluid_film_bearing.FluidFilmBearing`, with the same
        names, meaning and SI units. ``eccentricity``, ``attitude_angle`` and
        ``num_processes`` are not available.

    Any of the bearing parameters may be given as (min, max) when it is listed in
    ``input_variable``.

    See Also
    --------
    ross.bearings.tilting_pad.TiltingPad : Solver that generates the samples.

    Examples
    --------
    >>> import ross.surrogates as sg
    >>> from ross.units import Q_
    >>> surrogate = sg.TiltingPadSurrogate(
    ...     metamodel="gaussian",
    ...     num_inital_samples=6,
    ...     input_variable=["radial_clearance", "oil_supply_temperature"],
    ...     n=1,
    ...     frequency=Q_([3000, 3500], "RPM"),
    ...     equilibrium_type="match_load",
    ...     thermal_type="adiabatic",
    ...     journal_diameter=101.6e-3,
    ...     radial_clearance=(70e-6, 80e-6),
    ...     pad_thickness=12.7e-3,
    ...     pivot_angle=Q_([18, 90, 162, 234, 306], "deg"),
    ...     pad_arc=Q_([60] * 5, "deg"),
    ...     pad_axial_length=[50.8e-3] * 5,
    ...     preload=[0.5] * 5,
    ...     offset=[0.5] * 5,
    ...     lubricant="ISOVG32",
    ...     oil_supply_temperature=(303.15, 323.15),
    ...     oil_flow_v=Q_(10, "l/min"),
    ...     fxs_load=8.8405e02,
    ...     fys_load=-2.6704e03,
    ...     total_ex_film=20,
    ...     total_ez_film=10,
    ...     total_ey_pad=10,
    ...     total_ey_film=10,
    ... )  # doctest: +SKIP
    >>> bearing = surrogate.predict(
    ...     frequency=Q_(3200, "RPM"),
    ...     radial_clearance=75e-6,
    ...     oil_supply_temperature=313.15,
    ... )  # doctest: +SKIP
    """

    _bearing_class = TiltingPad

    _solver_classes = (TiltingPad, FluidFilmBearing)
    _excluded_arguments = (
        "self",
        "speed",
        "eccentricity",
        "attitude_angle",
        "num_processes",
        "initial_position",
    )
    _default_overrides = {"bearing_type": "conventional_tilting_pad"}

    @check_units
    def __init__(
        self,
        metamodel="KGR",
        save_sample=None,
        input_variable=None,
        distribution="LHS",
        corr="squar_exp",
        num_inital_samples=100,
        step_num_inital_samples=None,
        coef_R2=0.01,
        frequency=None,
        print_result=False,
        print_time=False,
        **bearing_arguments,
    ):
        super().__init__()
        if bearing_arguments.get("probes") is not None:
            bearing_arguments["probes"] = [
                (pad, theta, radius.to("m").m if isinstance(radius, Q_) else radius)
                for pad, theta, radius in bearing_arguments["probes"]
            ]
        bearing_arguments = self._complete_bearing_arguments(bearing_arguments)

        self.input_parameters = {
            "model": "tiltingpad",
            "metamodel": metamodel,
            "input_variable": input_variable,
            "save_sample": save_sample,
            "distribution": distribution,
            "corr": corr,
            "num_inital_samples": num_inital_samples,
            "step_num_inital_samples": step_num_inital_samples,
            "coef_R2": coef_R2,
            "frequency": frequency,
            "print_result": print_result,
            "print_time": print_time,
        }
        for name in self._bearing_arguments:
            self.input_parameters[name] = bearing_arguments[name]

        if input_variable is not None:
            self.run()
