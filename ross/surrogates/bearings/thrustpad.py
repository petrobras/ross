"""Surrogate model for tilting-pad thrust bearings solved with ``ross.ThrustPad``."""

from ross.bearings.thrust.bearing import FluidFilmThrustBearing
from ross.bearings.thrust_pad import ThrustPad
from ross.units import check_units
from ross.surrogates.surrogate_core import CoefficientSurrogate


class ThrustPadSurrogate(CoefficientSurrogate):
    """Surrogate of the axial coefficients of a tilting-pad thrust bearing.

    The training samples are computed with :class:`ross.bearings.thrust_pad.ThrustPad`.
    ``predict()`` returns a ``BearingElement`` with the predicted ``kzz`` and ``czz``.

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
    pad_inner_radius, pad_outer_radius, pad_pivot_radius, pad_arc, pivot_angle,
    oil_supply_temperature, lubricant, n_pads, n_theta, n_radial, axial_load,
    thermal_type, deform_type, pad_thickness, ...
        The remaining parameters are those of
        :class:`ross.bearings.thrust_pad.ThrustPad` and of
        :class:`ross.bearings.thrust.bearing.FluidFilmThrustBearing`, with the
        same names, meaning and SI units. ``n_jobs`` and ``tolerances`` are not
        available.

    Any of the bearing parameters may be given as (min, max) when it is listed in
    ``input_variable``.

    See Also
    --------
    ross.bearings.thrust_pad.ThrustPad : Solver that generates the samples.

    Examples
    --------
    >>> import ross.surrogates as sg
    >>> from ross.units import Q_
    >>> surrogate = sg.ThrustPadSurrogate(
    ...     metamodel="gaussian",
    ...     num_inital_samples=6,
    ...     input_variable=["axial_load", "oil_supply_temperature"],
    ...     n=1,
    ...     frequency=Q_([80, 100], "RPM"),
    ...     pad_inner_radius=Q_(1150, "mm"),
    ...     pad_outer_radius=Q_(1725, "mm"),
    ...     pad_pivot_radius=Q_(1442.5, "mm"),
    ...     pad_arc=Q_(26, "deg"),
    ...     pivot_angle=Q_(15, "deg"),
    ...     lubricant="ISOVG68",
    ...     n_pads=12,
    ...     n_theta=20,
    ...     n_radial=16,
    ...     axial_load=(10e6, 16e6),
    ...     oil_supply_temperature=(308.15, 323.15),
    ... )  # doctest: +SKIP
    >>> bearing = surrogate.predict(
    ...     frequency=Q_(90, "RPM"),
    ...     axial_load=13e6,
    ...     oil_supply_temperature=313.15,
    ... )  # doctest: +SKIP
    """

    coef_names = ("kzz", "czz")

    _bearing_class = ThrustPad

    _solver_classes = (ThrustPad, FluidFilmThrustBearing)
    _excluded_arguments = (
        "self",
        "speed",
        "pivot_radius",
        "pad_type",
        "n_jobs",
        "tolerances",
    )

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
        bearing_arguments = self._complete_bearing_arguments(bearing_arguments)

        self.input_parameters = {
            "model": "thrustpad",
            "metamodel": metamodel,
            "coef_names": list(self.coef_names),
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
