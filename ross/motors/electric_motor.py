"""Electric Motor Element module.

This module defines the ElectricMotor class which represents a 3-phase Induction Electric Motor
simulated using a 4th-order Runge-Kutta method, considering magnetic fluxes and currents.
"""

import re
from functools import lru_cache
import warnings
from pathlib import Path

import numpy as np
from numba import njit
from inspect import signature
from plotly import graph_objects as go

from ross.disk_element import DiskElement
from ross.element import Element
from ross.units import Q_, check_units

from . import parameter_estimation
from .motor_drive import SourceAC, InverterVF, InverterFOC
from .results import MotorResponseResults
from .utils import (
    phase_to_line,
    line_to_dc_bus,
    clarke_transform,
    park_transform,
    rk4_step,
)

__all__ = ["ElectricMotor", "motor_example"]


class ElectricMotor:
    """Create a 3-phase induction motor element for rotordynamic analysis.

    This class represents a Three-Phase Induction Motor (TPIM) using a synchronous
    reference frame for rotor flux orientation.

    Parameters
    ----------
    n : int
        Node of the rotor where the motor is placed. With the lumped model, the
        mass, the inertias and the torque of the motor are applied at this node.
        With ``shaft_elements``, it is the node of the rotor to which the motor
        model will be connected.
    power_rated : float, pint.Quantity
        Rated power [W].
    voltage_rated : float
        Rated voltage [V].
    speed_rated : float, pint.Quantity
        Rated machine speed [rad/s].
    stator_resistance : float
        Stator resistance [Ohm].
    rotor_resistance : float
        Rotor resistance [Ohm].
    stator_reactance : float
        Stator self-reactance at frequency [Ohm].
    rotor_reactance : float
        Rotor self-reactance at frequency [Ohm].
    mutual_reactance : float
        Mutual reactance at frequency [Ohm].
    m : float, pint.Quantity, optional
        Mass of the motor [kg]. Lumped model: it is required together with
        ``Ip`` and cannot be given with ``shaft_elements``.
    Ip : float, pint.Quantity, optional
        Polar Moment of inertia related to motor axis [kg.m²]. Lumped model: it
        is required together with ``m`` and cannot be given with
        ``shaft_elements``.
    Id : float, pint.Quantity, optional
        Diametral moment of inertia of the motor [kg.m²]. Lumped model only.
        Default is 0.
    shaft_elements : list of ross.ShaftElement, optional
        Shaft elements of the motor. They are assembled as a rotor
        (``motor.mechanical_model``) that is later connected to the rotor of the
        load. It replaces ``m``, ``Ip`` and ``Id``.
    disk_elements : list of ross.DiskElement, optional
        Disk elements of the motor rotor. Only with ``shaft_elements``.
    bearing_elements : list of ross.BearingElement, optional
        Bearing elements of the motor rotor. Only with ``shaft_elements``.
    point_mass_elements : list of ross.PointMass, optional
        Point mass elements of the motor rotor. Only with ``shaft_elements``.
    core_nodes : list of int, optional
        Nodes of the motor rotor that limit the rotor core, where the
        electromagnetic torque is generated. Only with ``shaft_elements``. The
        core goes from the first to the last of these nodes. Default is None.
    frequency_rated : float, optional, pint.Quantity
        Rated frequency [rad/s].
        Default is 60 Hz.
    n_poles : int, optional
        Number of machine's poles.
        Default is 4.
    viscosity_coeff : float, optional, pint.Quantity
        Viscous friction coefficient [N.m.s/rad]; the motor model subtracts
        ``viscosity_coeff`` times the motor speed from the electric torque.
        Default is 0.
    voltage_net : float, optional
        Electrical tension of Power Supply [V], used to compute the network
        short-circuit impedance. The direct-on-line supply voltage is the
        `voltage_net` argument of ``.run_direct_on_line()``.
        Default is None, which adopts the motor's rated voltage (`voltage_rated`).
    initial_angle_net : float, optional, pint.Quantity
        Initial angular phase frequency of Power Supply [rad].
        Default is 20 degrees.
    short_circuit_ratio_net : float, optional
        Short-Circuit Ratio at common coupling point with power supply.
        Default is 50.
    XR_ratio_net : float, optional
        Reactance (X) / Resistance (R) Ratio at coupling point with power supply.
        Default is 80.
    tag : str, optional
        Tag to name the element.
        Default is None.
    scale_factor : float, optional
        Scale factor used to draw the motor in the rotor plot.
        Default is 1.
    color : str, optional
        Color used when the element is represented in the rotor plot.
        It needs to be in hex format. Default is "#001969".

    Notes
    -----
    This class models the electromechanical behavior of a TPIM and computes
    electric torque in time. It also carries the structure of the motor, its
    ``mechanical_model``, which ``Rotor.add_motor`` adds to the rotor.

    The attribute ``mechanical_model`` holds the mechanical model of the motor.
    With the lumped model, it is a disk element with the mass ``m``, the
    diametral inertia ``Id`` and the polar inertia ``Ip`` at node ``n``. With
    ``shaft_elements``, it is the rotor assembled from the elements. The
    attribute ``n_c`` is the node where the motor is connected to the
    load: ``n`` with the lumped model, and the node of the motor rotor shared
    with the rotor of the load otherwise (None until ``Rotor.add_motor``
    connects them). The attribute ``core_nodes`` is where
    the electromagnetic torque is generated: ``[n]`` with the lumped model, and
    ``[n_c]`` with ``shaft_elements`` unless ``core_nodes`` is given. After
    ``Rotor.add_motor``, it has the nodes of the rotor that contains the motor.

    The node ``n`` is where the motor is placed in the rotor.
    :py:meth:`ross.Rotor.run_with_motor` simulates the motor
    and applies its torque to the rotor. ``.run_direct_on_line()``,
    ``.run_with_inverter_vf()`` and ``.run_with_inverter_foc()`` simulate the
    motor alone.

    Examples
    --------
    >>> from ross import ElectricMotor
    >>> from ross.units import Q_

    >>> motor = ElectricMotor(
    ...     n=0,
    ...     tag=None,
    ...     power_rated=Q_(1.5, "cv"),
    ...     voltage_rated=127,
    ...     speed_rated=Q_(1725, "RPM"),
    ...     frequency_rated=Q_(60.0, "Hz"),
    ...     n_poles=4,
    ...     stator_resistance=2.5,
    ...     rotor_resistance=1.8,
    ...     stator_reactance=1.3,
    ...     rotor_reactance=1.3,
    ...     mutual_reactance=43.08,
    ...     m=10.0,
    ...     Ip=0.0372,
    ...     viscosity_coeff=0.0,
    ...     voltage_net=127,
    ... )

    >>> motor.power_rated
    1103.248125
    """

    _legend_group = "Electric Motor"

    @check_units
    def __init__(
        self,
        n,
        power_rated,
        voltage_rated,
        speed_rated,
        stator_resistance,
        rotor_resistance,
        stator_reactance,
        rotor_reactance,
        mutual_reactance,
        m=None,
        Ip=None,
        Id=None,
        shaft_elements=None,
        disk_elements=None,
        bearing_elements=None,
        point_mass_elements=None,
        core_nodes=None,
        frequency_rated=None,
        n_poles=4,
        viscosity_coeff=0.0,
        voltage_net=None,
        initial_angle_net=None,
        short_circuit_ratio_net=50.0,
        XR_ratio_net=80.0,
        tag="Motor",
        scale_factor=1,
        color="#001969",
    ):

        self._core_nodes = None

        # Numerical Validation of RATP entries
        self.power_rated = float(power_rated)
        self.voltage_rated = float(voltage_rated)
        self.speed_rated = float(speed_rated)
        self.n_poles = int(n_poles)
        self.stator_resistance = float(stator_resistance)
        self.rotor_resistance = float(rotor_resistance)
        self.stator_reactance = float(stator_reactance)
        self.rotor_reactance = float(rotor_reactance)
        self.mutual_reactance = float(mutual_reactance)

        if shaft_elements is None:
            if (
                disk_elements is not None
                or bearing_elements is not None
                or point_mass_elements is not None
            ):
                raise ValueError(
                    "'disk_elements', 'bearing_elements' and 'point_mass_elements' "
                    "are only used with 'shaft_elements'."
                )
            if core_nodes is not None:
                raise ValueError("'core_nodes' is only used with 'shaft_elements'.")
            if m is None or Ip is None:
                raise ValueError(
                    "Pass either 'm' and 'Ip' (lumped model) or 'shaft_elements' "
                    "(finite element model)."
                )

            self._mechanical_model_type = "lumped"
            self.mechanical_model = DiskElement(
                n=n, m=m, Id=Id or 0.0, Ip=Ip, color=color
            )
            self.m = float(m)
            self.Ip = float(Ip)
        else:
            if m is not None or Ip is not None or Id is not None:
                raise ValueError(
                    "'m', 'Ip' and 'Id' cannot be given with 'shaft_elements'; "
                    "they are computed from the elements."
                )
            from ross.rotor_assembly import Rotor

            self._mechanical_model_type = "fem"
            self.mechanical_model = Rotor(
                shaft_elements,
                disk_elements,
                bearing_elements,
                point_mass_elements,
                tag=tag,
            )
            self.m = float(self.mechanical_model.m)
            self.Ip = float(self.mechanical_model.Ip)
            self.n_c = None

            if core_nodes is not None:
                core_nodes = list(core_nodes)
                missing = set(core_nodes) - set(self.mechanical_model.nodes)
                if not core_nodes or missing:
                    raise ValueError(
                        "'core_nodes' must be a non-empty list of nodes of the motor "
                        f"rotor; nodes not found: {sorted(missing)}."
                    )
                self.core_nodes = core_nodes

        self.viscosity_coeff = float(viscosity_coeff)

        if frequency_rated is None:
            self.frequency_rated = Q_(60.0, "Hz").to("rad/s").m
        else:
            self.frequency_rated = float(frequency_rated)

        self.frequency_ref = self.frequency_rated

        # Numerical Validation of SCIP entries
        self.short_circuit_ratio_net = float(short_circuit_ratio_net)
        self.XR_ratio_net = float(XR_ratio_net)

        if voltage_net is None:
            self.voltage_net = self.voltage_rated
        else:
            self.voltage_net = float(voltage_net)

        if initial_angle_net is None:
            self.initial_angle_net = Q_(20.0, "deg").to("rad").m
        else:
            self.initial_angle_net = float(initial_angle_net)

        # Internal model inductances parameters derived from CEMP
        Lls = self.stator_reactance / self.frequency_rated
        Llr = self.rotor_reactance / self.frequency_rated
        self.Lm = self.mutual_reactance / self.frequency_rated
        self.Lss = Lls + self.Lm
        self.Lrr = Llr + self.Lm

        # Internal Electric Motor constants derived from RATP and CEMP
        srated = (
            1 - self.speed_rated * self.n_poles / (2 * self.frequency_rated)
        ) * 100
        wrated = (self.frequency_rated * (1 - srated / 100)) / (self.n_poles / 2)
        sigma = 1 - self.Lm**2 / (self.Lss * self.Lrr)
        self.T_rated = self.power_rated / wrated
        self.a = 1 / (sigma * self.Lss)
        self.b = 1 / (sigma * self.Lrr)
        self.c = self.Lm / (sigma * self.Lss * self.Lrr)

        # Short-Circuit Power and Impedances parameters derived from SCIP
        SCC_net = self.short_circuit_ratio_net * self.power_rated
        Zsc = self.voltage_net**2 / SCC_net
        Xsc = Zsc * self.XR_ratio_net / np.sqrt(1 + self.XR_ratio_net**2)
        self.short_circuit_resistance = Xsc / self.XR_ratio_net

        self.n = n
        self.tag = tag
        self.scale_factor = scale_factor
        self.color = color
        self.dof_global_index = None

    def __getattr__(self, name):
        """Forward to the motor rotor the attributes the motor does not define.

        Only called when ``name`` is not found on the motor, and only with the
        finite element model (``shaft_elements``). Attributes of the motor, such
        as ``m``, ``Ip``, ``tag`` and ``save``, take precedence, and so do the
        names of the ``__init__`` parameters, which ``save()`` reads from the
        motor: use ``motor.mechanical_model.shaft_elements``, for example.
        """
        is_fem = self.__dict__.get("_mechanical_model_type") == "fem"
        init_parameters = signature(type(self).__init__).parameters

        if is_fem and name not in init_parameters:
            return getattr(self.__dict__["mechanical_model"], name)
        else:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )

    def __dir__(self):
        """List the attributes of the motor, and of its rotor with ``shaft_elements``.

        Returns
        -------
        list of str
            Sorted names of the attributes of the motor. With the finite element
            model, it includes the names forwarded to the motor rotor.
        """
        names = set(super().__dir__())

        if self.__dict__.get("_mechanical_model_type") == "fem":
            names |= set(dir(self.mechanical_model))

        return sorted(names)

    @classmethod
    @check_units
    def from_nameplate(
        cls,
        n,
        power_rated,
        voltage_rated,
        speed_rated,
        efficiency,
        power_factor,
        current_rated=None,
        starting_current_ratio=6.0,
        motor_category="N",
        method="kueck",
        method_options=None,
        frequency_rated=None,
        n_poles=4,
        **kwargs,
    ):
        """Create a motor estimating its equivalent circuit from nameplate data.

        The stator and rotor resistances and reactances and the magnetizing
        reactance are estimated from the rated data of the motor. The core loss
        branch of the estimation methods is not represented in the motor model.

        All electrical quantities refer to the per-phase star equivalent circuit.
        For a star-connected motor the phase voltage is the line voltage divided
        by :math:`\\sqrt{3}` and the phase current is the line current. For a
        delta-connected motor, use the equivalent star values.

        Parameters
        ----------
        n : int
            Node at which the torque is applied to the shaft.
        power_rated : float, pint.Quantity
            Rated output power [W].
        voltage_rated : float
            Rated phase voltage [V].
        speed_rated : float, pint.Quantity
            Rated machine speed [rad/s].
        efficiency : float
            Rated efficiency, between zero and one.
        power_factor : float
            Rated power factor, between zero and one.
        current_rated : float, optional
            Rated phase current [A].
            Default is None, which computes it from the input power.
        starting_current_ratio : float, optional
            Ratio between starting and rated current.
            Default is 6.
        motor_category : str, optional
            Motor category, "N", "H" or "D", used to split the leakage reactance
            between stator and rotor. They correspond approximately to NEMA
            designs B, C and D.
            Default is "N".
        method : str, optional
            Estimation method: "asdp", "kueck" or "lee".
            Default is "kueck".
        method_options : dict, optional
            Options of the estimation method, such as ``{"known_stator_resistance": 2.44}``
            for "kueck" (see :py:mod:`ross.motors.parameter_estimation`).
        frequency_rated : float, optional, pint.Quantity
            Rated frequency [rad/s].
            Default is 60 Hz.
        n_poles : int, optional
            Number of machine's poles.
            Default is 4.
        **kwargs
            Other arguments of :py:class:`ElectricMotor`: the structure of the
            motor (``m`` and ``Ip``, or ``shaft_elements``) and, for example,
            ``tag``.

        Returns
        -------
        motor : ross.ElectricMotor

        Warns
        -----
        UserWarning
            If the estimation method does not converge.

        Notes
        -----
        "asdp" is the sequential nameplate adjustment [1]_, "kueck" is the NEQ
        method [2]_ and "lee" is the method of Lee et al. [3]_.

        References
        ----------
        .. [1] R. R. Bastos, "Aula 1 - Obtencao dos Parametros do Circuito
           Equivalente", lecture notes, 2021.
        .. [2] J. D. Kueck et al., Assessment of Methods for Estimating Motor
           Efficiency and Load Under Field Conditions, ORNL/TM-13165, 1996.
        .. [3] K. Lee et al., "Estimation of induction motor equivalent circuit
           parameters from nameplate data", NAPS, 2012.

        Examples
        --------
        >>> motor = ElectricMotor.from_nameplate(
        ...     n=0,
        ...     power_rated=Q_(25, "hp"),
        ...     voltage_rated=460 / np.sqrt(3),
        ...     speed_rated=Q_(1724.6, "RPM"),
        ...     efficiency=0.83,
        ...     power_factor=0.90,
        ...     m=10.0,
        ...     Ip=0.1,
        ...     current_rated=31.25,
        ...     starting_current_ratio=4.6,
        ...     method="kueck",
        ... )
        >>> motor.stator_resistance > 0
        True
        """
        frequency_rated = cls._default_frequency(frequency_rated)
        result = parameter_estimation.estimate_from_nameplate(
            method,
            power_rated=power_rated,
            voltage_rated=voltage_rated,
            speed_rated=speed_rated,
            frequency_rated=frequency_rated,
            n_poles=n_poles,
            efficiency=efficiency,
            power_factor=power_factor,
            current_rated=current_rated,
            starting_current_ratio=starting_current_ratio,
            motor_category=motor_category,
            method_options=method_options,
        )
        return cls._from_estimation(
            result,
            n=n,
            power_rated=power_rated,
            voltage_rated=voltage_rated,
            speed_rated=speed_rated,
            frequency_rated=frequency_rated,
            n_poles=n_poles,
            **kwargs,
        )

    @classmethod
    @check_units
    def from_catalog(
        cls,
        n,
        power_rated,
        voltage_rated,
        speed_rated,
        efficiency,
        power_factor,
        starting_torque_ratio=None,
        maximum_torque_ratio=None,
        efficiency_75=None,
        power_factor_75=None,
        efficiency_50=None,
        power_factor_50=None,
        current_rated=None,
        starting_current_ratio=6.0,
        motor_category="N",
        method="haque2",
        method_options=None,
        frequency_rated=None,
        n_poles=4,
        **kwargs,
    ):
        """Create a motor estimating its equivalent circuit from catalog data.

        The stator and rotor resistances and reactances and the magnetizing
        reactance are estimated from the rated data and from part-load and
        torque data of the manufacturer catalog. The core loss branch of the
        estimation methods is not represented in the motor model.

        All electrical quantities refer to the per-phase star equivalent circuit,
        as in :py:meth:`ElectricMotor.from_nameplate`.

        Parameters
        ----------
        n : int
            Node at which the torque is applied to the shaft.
        power_rated : float, pint.Quantity
            Rated output power [W].
        voltage_rated : float
            Rated phase voltage [V].
        speed_rated : float, pint.Quantity
            Rated machine speed [rad/s].
        efficiency : float
            Rated efficiency, between zero and one.
        power_factor : float
            Rated power factor, between zero and one.
        starting_torque_ratio : float, optional
            Ratio between starting and rated torque.
        maximum_torque_ratio : float, optional
            Ratio between maximum and rated torque.
        efficiency_75, efficiency_50 : float, optional
            Efficiency at 75 % and 50 % of the rated load.
        power_factor_75, power_factor_50 : float, optional
            Power factor at 75 % and 50 % of the rated load.
        current_rated : float, optional
            Rated phase current [A].
            Default is None, which computes it from the input power.
        starting_current_ratio : float, optional
            Ratio between starting and rated current. Not used by "haque2" and
            "natarajan_misra".
            Default is 6.
        motor_category : str, optional
            Motor category, "N", "H" or "D", used to split the leakage reactance
            between stator and rotor. Not used by "haque2".
            Default is "N".
        method : str, optional
            Estimation method: "haque1", "natarajan_misra" or "haque2".
            Default is "haque2".
        method_options : dict, optional
            Options of the estimation method (see
            :py:mod:`ross.motors.parameter_estimation`).
        frequency_rated : float, optional, pint.Quantity
            Rated frequency [rad/s].
            Default is 60 Hz.
        n_poles : int, optional
            Number of machine's poles.
            Default is 4.
        **kwargs
            Other arguments of :py:class:`ElectricMotor`: the structure of the
            motor (``m`` and ``Ip``, or ``shaft_elements``) and, for example,
            ``tag``.

        Returns
        -------
        motor : ross.ElectricMotor

        Raises
        ------
        ValueError
            If the catalog data required by ``method`` is missing. "haque1"
            requires ``starting_torque_ratio``, ``efficiency_50`` and
            ``power_factor_50``. "natarajan_misra" requires
            ``starting_torque_ratio``, ``maximum_torque_ratio`` and the 75 % and
            50 % efficiencies and power factors. "haque2" requires
            ``starting_torque_ratio`` and ``maximum_torque_ratio``.

        Warns
        -----
        UserWarning
            If the estimation method does not converge.

        Notes
        -----
        "haque1" and "haque2" follow Haque [1]_ [2]_ and "natarajan_misra"
        follows Natarajan and Misra [3]_, with the corrections of Wengerkievicz
        et al. [4]_. "haque2" does not use the motor category and estimates the
        leakage reactances independently. Its rotor parameters vary with slip
        in the method, but the motor model uses the reference values.

        References
        ----------
        .. [1] M. H. Haque, "Estimation of three-phase induction motor
           parameters", Electric Power Systems Research, 26, 1993.
        .. [2] M. H. Haque, "Determination of NEMA Design Induction Motor
           Parameters From Manufacturer Data", IEEE Trans. Energy Conversion,
           2008.
        .. [3] Natarajan and Misra, "Parameter Estimation of Induction Motors
           Using a Spreadsheet Program on a Personal Computer", Electric Power
           Systems Research, 16, 1989.
        .. [4] Wengerkievicz et al., "Assessment of Parameter Estimation Methods
           for Nonintrusive Loss Estimation of Induction Motors", IET Electric
           Power Applications, 2025.

        Examples
        --------
        >>> motor = ElectricMotor.from_catalog(
        ...     n=0,
        ...     power_rated=Q_(25, "hp"),
        ...     voltage_rated=460 / np.sqrt(3),
        ...     speed_rated=Q_(1724.6, "RPM"),
        ...     efficiency=0.83,
        ...     power_factor=0.90,
        ...     m=10.0,
        ...     Ip=0.1,
        ...     starting_torque_ratio=1.5,
        ...     maximum_torque_ratio=2.5,
        ... )
        >>> motor.rotor_resistance > 0
        True
        """
        frequency_rated = cls._default_frequency(frequency_rated)
        catalog = dict(
            starting_torque_ratio=starting_torque_ratio,
            maximum_torque_ratio=maximum_torque_ratio,
            efficiency_75=efficiency_75,
            power_factor_75=power_factor_75,
            efficiency_50=efficiency_50,
            power_factor_50=power_factor_50,
        )
        result = parameter_estimation.estimate_from_catalog(
            method,
            catalog,
            power_rated=power_rated,
            voltage_rated=voltage_rated,
            speed_rated=speed_rated,
            frequency_rated=frequency_rated,
            n_poles=n_poles,
            efficiency=efficiency,
            power_factor=power_factor,
            current_rated=current_rated,
            starting_current_ratio=starting_current_ratio,
            motor_category=motor_category,
            method_options=method_options,
        )
        return cls._from_estimation(
            result,
            n=n,
            power_rated=power_rated,
            voltage_rated=voltage_rated,
            speed_rated=speed_rated,
            frequency_rated=frequency_rated,
            n_poles=n_poles,
            **kwargs,
        )

    @staticmethod
    def _default_frequency(frequency_rated):
        if frequency_rated is None:
            return Q_(60.0, "Hz").to("rad/s").m
        return frequency_rated

    @classmethod
    def _from_estimation(cls, result, **kwargs):
        if not result.converged:
            warnings.warn(
                f"The {result.method} estimation did not converge. {result.warnings}",
                stacklevel=4,
            )
        return cls(
            stator_resistance=result.stator_resistance,
            rotor_resistance=result.rotor_resistance,
            stator_reactance=result.stator_reactance,
            rotor_reactance=result.rotor_reactance,
            mutual_reactance=result.mutual_reactance,
            **kwargs,
        )

    def __repr__(self):
        """Return a string representation of a motor element.

        Returns
        -------
        str
            A string representation of a motor element object.

        Examples
        --------
        >>> motor = motor_example()
        >>> motor # doctest: +ELLIPSIS
        ElectricMotor(n=0, tag=None...
        """
        return (
            f"{self.__class__.__name__}"
            f"(n={self.n}, tag={self.tag!r}, "
            f"power_rated={self.power_rated:{0}.{5}}, "
            f"voltage_rated={self.voltage_rated:{0}.{5}}, "
            f"speed_rated={self.speed_rated:{0}.{5}}, "
            f"frequency_rated={self.frequency_rated:{0}.{5}}, "
            f"n_poles={self.n_poles}, "
            f"stator_resistance={self.stator_resistance:{0}.{5}}, "
            f"rotor_resistance={self.rotor_resistance:{0}.{5}}, "
            f"stator_reactance={self.stator_reactance:{0}.{5}}, "
            f"rotor_reactance={self.rotor_reactance:{0}.{5}}, "
            f"mutual_reactance={self.mutual_reactance:{0}.{5}}, "
            f"m={self.m:{0}.{5}}, "
            f"Ip={self.Ip:{0}.{5}}, "
            f"viscosity_coeff={self.viscosity_coeff:{0}.{5}}, "
            f"voltage_net={self.voltage_net:{0}.{5}}, "
            f"initial_angle_net={self.initial_angle_net:{0}.{5}}, "
            f"short_circuit_ratio_net={self.short_circuit_ratio_net:{0}.{5}}, "
            f"XR_ratio_net={self.XR_ratio_net:{0}.{5}}, "
            f"scale_factor={self.scale_factor}, "
            f"color={self.color!r})"
        )

    def __str__(self):
        """Convert object into string.

        Returns
        -------
        str
            The object's parameters translated to strings.

        Examples
        --------
        >>> print(motor_example())  # doctest: +ELLIPSIS
        Tag:                                None
        Node:                               0
        --------- Rated Parameters (RATP) --------
        Rated Power (W):                    1103.2
        Rated Voltage (V):                  127.0
        Rated Rotation (rad/s):             179.07
        Rated Frequency (Hz):               60.0
        Number of Poles:                    4
        ...
        """
        return (
            f"Tag:                                {self.tag}"
            f"\nNode:                               {self.n}"
            f"\n--------- Rated Parameters (RATP) --------"
            f"\nRated Power (W):                    {self.power_rated:{2}.{5}}"
            f"\nRated Voltage (V):                  {self.voltage_rated:{2}.{5}}"
            f"\nRated Rotation (rad/s):             {self.speed_rated:{2}.{5}}"
            f"\nRated Frequency (Hz):               {Q_(self.frequency_rated, 'rad/s').to('Hz').m:{2}.{5}}"
            f"\nNumber of Poles:                    {self.n_poles}"
            f"\n-------- Circuit Parameters (CEMP) -------"
            f"\nStator Resistance (Ohm):            {self.stator_resistance:{2}.{5}}"
            f"\nRotor Resistance (Ohm):             {self.rotor_resistance:{2}.{5}}"
            f"\nStator Reactance (Ohm):             {self.stator_reactance:{2}.{5}}"
            f"\nRotor Reactance (Ohm):              {self.rotor_reactance:{2}.{5}}"
            f"\nMutual Reactance (Ohm):             {self.mutual_reactance:{2}.{5}}"
            f"\nMotor Mass (kg):                    {self.m:{2}.{5}}"
            f"\nMotor Inertia (kg.m²):              {self.Ip:{2}.{5}}"
            f"\nViscous Coefficient (N.m.s/rad):     {self.viscosity_coeff:{2}.{5}}"
            f"\n----- Power Supply Parameters (SCIP) -----"
            f"\nSupply Voltage (V):                 {self.voltage_net:{2}.{5}}"
            f"\nInitial Phase Angle (deg):          {Q_(self.initial_angle_net, 'rad').to('deg').m:{2}.{5}}"
            f"\nShort-Circuit Ratio (ad):           {self.short_circuit_ratio_net:{2}.{5}}"
            f"\nX/R Ratio (ad):                     {self.XR_ratio_net:{2}.{5}}"
        )

    def __eq__(self, other):
        """Equality method for comparisons.

        Node and tag are not considered when comparing motor elements.

        Parameters
        ----------
        other : object
            The second object to be compared with.

        Returns
        -------
        bool
            True if the comparison is true; False otherwise.

        Examples
        --------
        >>> motor1 = motor_example()
        >>> motor2 = motor_example()
        >>> motor1 == motor2
        True
        """
        if not isinstance(other, self.__class__):
            return False

        compared_attributes = set(signature(self.__init__).parameters) - {
            "self",
            "n",
            "tag",
        }
        compared_attributes = compared_attributes.intersection(self.__dict__.keys())

        for attr in compared_attributes:
            self_attr = getattr(self, attr)
            other_attr = getattr(other, attr)

            try:
                if not np.allclose(self_attr, other_attr):
                    return False
            except TypeError:
                if self_attr != other_attr:
                    return False

        return True

    def __hash__(self):
        """Return the hash value of the motor element.

        Returns
        -------
        int
            Hash value based on the element tag.
        """
        return hash(self.tag)

    @property
    def n(self):
        """Node where the motor is placed in the rotor.

        With the lumped model, setting it also sets ``n_c`` to the same node.
        """
        return self._n

    @n.setter
    def n(self, value):
        self._n = value
        if self._mechanical_model_type == "lumped":
            self.n_c = value

    @property
    def core_nodes(self):
        """Nodes that limit the rotor core, where the electromagnetic torque acts.

        It is ``[n]`` with the lumped model, and ``[n_c]`` with ``shaft_elements``
        unless the nodes were given. The torque is uniform from the first to the
        last node.
        """
        if self._mechanical_model_type == "lumped":
            return [self.n]
        if self._core_nodes is None:
            return None if self.n_c is None else [self.n_c]
        return list(self._core_nodes)

    @core_nodes.setter
    def core_nodes(self, value):
        self._core_nodes = None if value is None else [int(n) for n in value]

    summary = Element.summary
    load = Element.__dict__["load"]

    def save(self, file, **more_args):
        """Save the motor in a .toml or .json file.

        The file has the arguments needed to build the motor again, the model
        of its structure and the node where the torque is applied. A motor with
        ``shaft_elements`` is saved with the equivalent mass and inertia, because
        its elements belong to the rotor it is connected to.

        Parameters
        ----------
        file : str, pathlib.Path
            The name of the file the motor will be saved in.
        more_args : dict, optional
            More arguments to be saved if needed.

        Raises
        ------
        ValueError
            If the motor has ``shaft_elements`` and is not connected to a rotor.

        Examples
        --------
        >>> from tempfile import tempdir
        >>> from pathlib import Path
        >>> file = Path(tempdir) / "motor.toml"
        >>> motor = motor_example()
        >>> motor.save(file)
        >>> ElectricMotor.load(file) == motor
        True
        """
        if self._mechanical_model_type == "fem" and self.n_c is None:
            raise ValueError(
                "A motor with shaft_elements is saved with the rotor it is "
                "connected to."
            )

        Id = 0.0
        if self._mechanical_model_type == "lumped":
            Id = self.mechanical_model.Id

        Element.save(
            self,
            file,
            structure=self._mechanical_model_type,
            n_c=self.n_c,
            Id=Id,
            **more_args,
        )

    def _to_dict(self, file_format=".toml"):
        """Return the motor data in the format written by ``save()``.

        Parameters
        ----------
        file_format : str, optional
            File format used to serialize the motor (".toml" or ".json").
            Default is ".toml".

        Returns
        -------
        data : dict
            Dictionary with one entry for the motor, keyed by its class and tag.
        """
        from tempfile import TemporaryDirectory
        from ross.utils import load_data

        with TemporaryDirectory() as tmp_dir:
            motor_file = Path(tmp_dir) / f"motor{file_format}"
            self.save(motor_file)
            return load_data(motor_file)

    @classmethod
    def read_toml_data(cls, data):
        """Read and parse data stored in a .toml or .json file.

        Parameters
        ----------
        data : dict
            Dictionary obtained from toml.load() or json.load(), in the format
            saved by :py:meth:`save`.

        Returns
        -------
        The motor object. A motor saved with ``shaft_elements`` has the equivalent
        mass and inertia as its structure and keeps its torque node.
        """
        data = dict(data)
        structure = data.pop("structure", "lumped")
        n_c = data.pop("n_c", None)
        core_nodes = data.pop("core_nodes", None)

        arguments = set(signature(cls.__init__).parameters).intersection(data)
        motor = cls(**{name: data[name] for name in arguments})

        if structure == "fem":
            motor._mechanical_model_type = "fem"
            motor.n_c = n_c
            motor.core_nodes = core_nodes

        return motor

    def _hover_info(self):
        """Return hover information for the motor patch.

        Returns
        -------
        customdata : list
            Values displayed in the hover tooltip.
        hovertemplate : str
            Plotly hover template string.
        """
        frequency_hz = Q_(self.frequency_rated, "rad/s").to("Hz").m
        customdata = [
            self.n_c,
            self.power_rated,
            self.voltage_rated,
            self.speed_rated,
            frequency_hz,
            self.n_poles,
            self.Ip,
        ]
        hovertemplate = (
            f"Motor Torque Node: {customdata[0]}<br>"
            f"Rated Power (W): {customdata[1]:.3f}<br>"
            f"Rated Voltage (V): {customdata[2]:.3f}<br>"
            f"Rated Speed (rad/s): {customdata[3]:.3f}<br>"
            f"Rated Frequency (Hz): {customdata[4]:.3f}<br>"
            f"Number of Poles: {customdata[5]}<br>"
            f"Motor Inertia (kg.m²): {customdata[6]:.3e}<br>"
        )
        return customdata, hovertemplate

    def _patch(self, position, fig):
        """Motor element patch.

        Patch used to draw the motor element in the rotor plot using Plotly.
        The motor icon is drawn from ``motor_icon.svg`` with filled traces,
        which share the legend group of the motor.

        Parameters
        ----------
        position : tuple
            Position ``(zpos, ypos, yc_pos, outer_diameter)`` in which the
            patch will be drawn. The icon is centered on ``(zpos, yc_pos)``,
            the position of node ``n_c``.
        fig : plotly.graph_objects.Figure
            The figure object which traces are added on.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The figure object which traces are added on.
        """
        zpos, ypos, yc_pos, outer_diameter = position

        customdata, hovertemplate = self._hover_info()

        image_height = outer_diameter * 0.9 * self.scale_factor
        image_width = image_height
        marker_size = image_height * 350

        for fill_color, polygons in _motor_icon_polygons():
            x = []
            y = []
            for polygon in polygons:
                x.extend(zpos + (polygon[:, 0] - 0.5) * image_width)
                y.extend(yc_pos - (polygon[:, 1] - 0.5) * image_height)
                x.append(None)
                y.append(None)

            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines",
                    fill="toself",
                    fillcolor=self.color if fill_color == "#61809A" else fill_color,
                    line=dict(width=1.5, color="black"),
                    opacity=0.9,
                    legendgroup=self._legend_group,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=[zpos],
                y=[yc_pos],
                mode="markers",
                marker=dict(size=marker_size, color=self.color, opacity=0),
                customdata=[customdata],
                hovertemplate=hovertemplate,
                hoverinfo="text",
                name=self.tag,
                legendgroup=self._legend_group,
                showlegend=False,
                hoverlabel=dict(bgcolor=self.color),
            )
        )

        return fig

    def calculate_electric_torque(self, Lds, Lqs, Ldr, Lqr):
        """Calculate the electric torque generated by the motor.

        Parameters
        ----------
        Lds : float
            d-axis stator inductance [H].
        Lqs : float
            q-axis stator inductance [H].
        Ldr : float
            d-axis rotor inductance [H].
        Lqr : float
            q-axis rotor inductance [H].

        Returns
        -------
        float
            Electric torque [N.m].
        """
        return calculate_electric_torque(Lds, Lqs, Ldr, Lqr, self.c, self.n_poles)

    def run(
        self,
        t,
        time_step=None,
        load_torque_entrance_time=None,
        load_torque_ratio=1.0,
        Ip_load=0.0,
        element=None,
    ):
        """Run a generic motor simulation for specified time points.

        Parameters
        ----------
        t : array-like
            Time points to store the computed solution [s].
        time_step : float, optional
            Time step for the simulation [s].
            Default is None, which uses the minimum time step between the time points.
        load_torque_entrance_time : float, optional
            Time when load torque is applied to the motor shaft [s].
            Default is half the simulation time.
        load_torque_ratio : float, optional
            Load torque ratio applied at the entrance time. This is a multiplier
            for the rated load torque, e.g., a value of 1.0 applies 100% of the
            rated torque at entrance time. Default is 1.0.
        Ip_load : float, pint.Quantity, optional
            Polar moment of inertia of the load driven by the motor [kg.m²].
            It is added to the inertia of the motor, ``Ip``, in the motor dynamics. Default is 0.
        element : SourceAC, InverterVF or InverterFOC
            Electrical source or inverter. Must implement ``get_current_state``.
            :class:`InverterFOC` is stepped in closed
            loop with rotor speed and stator current feedback;
            :class:`SourceAC` and :class:`InverterVF` are open-loop.

        Returns
        -------
        results : ross.MotorResponseResults
            For more information on attributes and methods available see:
            :py:class:`ross.MotorResponseResults`
        """

        if element is None:
            raise ValueError(
                "An element providing the 'get_current_state' method must be provided for simulation."
            )

        # Initial values
        wr0 = 0.0  # Rotor's angular speed
        thetar0 = 0.0  # Rotor's angular position
        flux_angle_0 = self.initial_angle_net - np.pi / 2  # Flux initial angle

        # Initial alpha-beta and dq currents (based in nulled instantaneous phase currents)
        ias, ibs, ics = 0, 0, 0
        i_alpha, i_beta = clarke_transform(ias, ibs, ics)
        ids, iqs = park_transform(i_alpha, i_beta, flux_angle_0)
        idr, iqr = 0, 0

        # Initial rotor and stator's inductances
        Lds0 = self.Lss * ids + self.Lm * idr
        Lqs0 = self.Lss * iqs + self.Lm * iqr
        Ldr0 = self.Lrr * idr + self.Lm * ids
        Lqr0 = self.Lrr * iqr + self.Lm * iqs

        # Get solution in time
        t_eval = np.array(t)

        n_sub = 1
        dt = t_eval[1] - t_eval[0]

        if time_step is not None and time_step < dt:
            n_sub = int(np.round(dt / time_step))
            dt = dt / n_sub

        nt = int((t_eval[-1] - t_eval[0]) / dt) + 1
        t_simul = np.linspace(t_eval[0], t_eval[-1], nt)

        # Load torque
        if load_torque_entrance_time is None:
            load_torque_entrance_time = t_simul[nt // 2]

        Tl_full = self.T_rated * load_torque_ratio

        Rs = self.stator_resistance + self.short_circuit_resistance
        Ip = self.Ip + Ip_load

        is_closed_loop = isinstance(element, InverterFOC)

        if is_closed_loop:
            w_shaft = np.zeros(nt)
            vas = np.zeros(nt)
            vbs = np.zeros(nt)
            vcs = np.zeros(nt)

            outputs = _run_motor_time_closed_loop(
                t_simul,
                dt,
                flux_angle_0,
                Lds0,
                Lqs0,
                Ldr0,
                Lqr0,
                wr0,
                load_torque_entrance_time,
                Tl_full,
                w_shaft,
                vas,
                vbs,
                vcs,
                self.a,
                self.b,
                self.c,
                float(self.n_poles),
                Rs,
                self.rotor_resistance,
                self.viscosity_coeff,
                Ip,
                element,
            )
        else:
            w_shaft, vas, vbs, vcs = np.vectorize(element.get_current_state)(
                t_simul, flux_angle_0
            )

            outputs = _run_motor_time_open_loop(
                t_simul,
                dt,
                flux_angle_0,
                Lds0,
                Lqs0,
                Ldr0,
                Lqr0,
                wr0,
                load_torque_entrance_time,
                Tl_full,
                w_shaft,
                vas,
                vbs,
                vcs,
                self.a,
                self.b,
                self.c,
                float(self.n_poles),
                Rs,
                self.rotor_resistance,
                self.viscosity_coeff,
                Ip,
            )

        # Compute outputs
        speed, Lds, Lqs, Ldr, Lqr, load_torque, flux_angle, electric_torque = outputs

        angular_position = thetar0 + (speed * self.n_poles / 2) * t_simul

        voltages = dict()
        voltages["a"] = vas
        voltages["b"] = vbs
        voltages["c"] = vcs

        ids = self.a * Lds - self.c * Ldr
        iqs = self.a * Lqs - self.c * Lqr
        i_alpha = ids * np.cos(flux_angle) - iqs * np.sin(flux_angle)
        i_beta = ids * np.sin(flux_angle) + iqs * np.cos(flux_angle)
        ias = i_alpha
        ibs = -i_alpha / 2 + np.sqrt(3) * i_beta / 2
        ics = -i_alpha / 2 - np.sqrt(3) * i_beta / 2

        currents = dict()
        currents["a"] = ias
        currents["b"] = ibs
        currents["c"] = ics
        currents["alpha"] = i_alpha
        currents["beta"] = i_beta
        currents["d"] = ids
        currents["q"] = iqs

        results = MotorResponseResults(
            t_simul,
            electric_torque,
            load_torque,
            speed,
            currents,
            voltages,
            t_eval=t_eval,
        )

        return results

    @check_units
    def run_direct_on_line(
        self,
        t,
        time_step=None,
        load_torque_entrance_time=None,
        load_torque_ratio=1.0,
        Ip_load=0.0,
        voltage_net=None,
        frequency_net=None,
        initial_phase_angle=0.0,
        harmonics=None,
        unbalances=None,
    ):
        """Run motor simulation with AC source for specified time points.

        Parameters
        ----------
        t : array-like
            Time points to store the computed solution [s].
        time_step : float, optional
            Time step for the simulation [s].
            Default is None, which uses the minimum time step between the time points.
        load_torque_entrance_time : float, optional
            Time when load torque is applied to the motor shaft [s].
            Default is half the simulation time.
        load_torque_ratio : float, optional
            Load torque ratio applied at the entrance time. This is a multiplier
            for the rated load torque, e.g., a value of 1.0 applies 100% of the
            rated torque at entrance time. Default is 1.0.
        Ip_load : float, pint.Quantity, optional
            Polar moment of inertia of the load driven by the motor [kg.m²].
            It is added to the inertia of the motor, ``Ip``, in the motor dynamics. Default is 0.
        voltage_net : float, pint.Quantity, optional
            Power supply voltage [V]. If None, uses motor rated voltage.
        frequency_net : float, pint.Quantity, optional
            Power supply frequency [rad/s]. If None, uses motor rated frequency.
        initial_phase_angle : float, pint.Quantity, optional
            Initial power supply phase angle [rad]. Default is 0.
        harmonics : dict, optional
            Configuration for grid harmonic injection.
            Expected keys:

            - ``'enable'`` (bool): enable harmonics.
            - ``'orders'`` (list of int): harmonic orders (e.g., [5, 7, 11]
              for 5th, 7th, and 11th harmonics).
            - ``'amplitudes'`` (list of float): harmonic amplitudes as
              percentage of rated voltage (e.g., [10, 5, 2] for 10%, 5%,
              and 2%).
        unbalances : dict, optional
            Configuration for three-phase grid unbalance.
            Expected keys:

            - ``'enable'`` (bool): enable unbalances.
            - ``'voltage_percent'`` (list of float): voltage magnitude
              deviation per phase (A, B, C) relative to rated [%]. Must
              contain exactly 3 elements. Positive → higher voltage;
              Negative → lower voltage.
            - ``'angle_deviation'`` (list of float, pint.Quantity): angle
              deviation per phase (A, B, C) [rad]. Must contain exactly 3
              elements.

        Returns
        -------
        results : ross.MotorResponseResults
            For more information on attributes and methods available see:
            :py:class:`ross.MotorResponseResults`

        Examples
        --------
        >>> from ross.units import Q_
        >>> motor = motor_example()
        >>> dt = 1e-3
        >>> tf = 1.0
        >>> t = np.arange(0, tf + dt, dt)

        >>> results = motor.run_direct_on_line(
        ...     t,
        ...     load_torque_entrance_time=3.0,
        ...     load_torque_ratio=1.5,
        ...     initial_phase_angle=0.0,
        ...     harmonics={
        ...         "enable": True,
        ...         "orders": [5, 7],
        ...         "amplitudes": [3, 2],
        ...     },
        ...     unbalances={
        ...         "enable": True,
        ...         "voltage_percent": [-1, 2, 3],
        ...         "angle_deviation": Q_([1, 0, -2], "deg"),
        ...     },
        ... )

        Time domain plots
        >>> fig1 = results.plot_torque()
        >>> fig2 = results.plot_speed()
        >>> fig3 = results.plot_phase_currents(reference_frame="a-b-c")
        >>> fig4 = results.plot_phase_voltages()

        Frequency domain plots
        >>> fig5 = results.plot_torque(domain="frequency")
        >>> fig6 = results.plot_speed(domain="frequency")
        >>> fig7 = results.plot_phase_currents(domain="frequency")
        >>> fig8 = results.plot_phase_voltages(domain="frequency")
        """
        # Creating AC source instance
        if harmonics:
            harmonic_orders = harmonics.get("orders")
            harmonic_amplitudes = harmonics.get("amplitudes")
        else:
            harmonic_orders, harmonic_amplitudes = None, None

        if unbalances:
            unbalance_voltage_percent = unbalances.get("voltage_percent")
            unbalance_angle_deviation = unbalances.get("angle_deviation")
        else:
            unbalance_voltage_percent, unbalance_angle_deviation = None, None

        source = SourceAC(
            voltage_net=voltage_net or self.voltage_rated,
            frequency_net=frequency_net or self.frequency_rated,
            initial_phase_angle=initial_phase_angle,
            harmonic_orders=harmonic_orders,
            harmonic_amplitudes=harmonic_amplitudes,
            harmonic_enable=harmonics.get("enable") if harmonics else False,
            unbalance_voltage_percent=unbalance_voltage_percent,
            unbalance_angle_deviation=unbalance_angle_deviation,
            unbalance_enable=unbalances.get("enable") if unbalances else False,
        )

        results = self.run(
            t,
            time_step=time_step,
            load_torque_entrance_time=load_torque_entrance_time,
            load_torque_ratio=load_torque_ratio,
            Ip_load=Ip_load,
            element=source,
        )

        return results

    @check_units
    def run_with_inverter_vf(
        self,
        t,
        frequency_s,
        time_step=None,
        load_torque_entrance_time=None,
        load_torque_ratio=1.0,
        Ip_load=0.0,
        time_ramp=0.6667,
        frequency_ref=None,
    ):
        """Simulate motor with V/f adjustment technique.

        Runs motor simulation with a three-phase voltage source inverter employing
        Space Vector PWM modulation and V/f adjustment technique. The inverter
        generates three-phase voltages based on the reference frequency.

        Parameters
        ----------
        t : array-like
            Time points to store the computed solution [s].
        frequency_s : float or pint.Quantity
            IGBT switching frequency [rad/s].
        time_step : float, optional
            Time step for the simulation [s].
            Default is None, which uses the inverter switching period / 200.
        load_torque_entrance_time : float, optional
            Time when load torque is applied to the motor shaft [s].
            Default is half the simulation time.
        load_torque_ratio : float, optional
            Load torque ratio applied at the entrance time. This is a multiplier
            for the rated load torque, e.g., a value of 1 applies 100% of the
            rated torque. Default is 1.
        Ip_load : float, pint.Quantity, optional
            Polar moment of inertia of the load driven by the motor [kg.m²].
            It is added to the inertia of the motor, ``Ip``, in the motor dynamics. Default is 0.
        time_ramp : float, optional
            Acceleration ramp time [s] for frequency ramping. Default is 0.6667.
        frequency_ref : float or pint.Quantity, optional
            Reference frequency for V/f adjustment technique [rad/s].
            If None, uses half the motor rated frequency.

        Returns
        -------
        results : ross.MotorResponseResults
            Motor simulation results containing time-domain response data.
            For more information on attributes and methods available see:
            :py:class:`ross.MotorResponseResults`

        Examples
        --------
        >>> motor = motor_example()
        >>> dt = 1e-3
        >>> tf = 1.0
        >>> size = int(tf / dt) + 1
        >>> t = np.linspace(0, tf, size)

        >>> results = motor.run_with_inverter_vf(
        ...     t,
        ...     frequency_s=Q_(5000, "Hz"),
        ...     time_step=1e-4,
        ...     load_torque_entrance_time=0.5,
        ...     load_torque_ratio=1.0,
        ...     time_ramp=0.6667,
        ...     frequency_ref=Q_(30.0, "Hz")
        ... )

        Time domain plots
        >>> fig1 = results.plot_torque()
        >>> fig2 = results.plot_speed()
        >>> fig3 = results.plot_phase_currents(reference_frame="a-b-c")
        >>> fig4 = results.plot_phase_voltages()

        Frequency domain plots
        >>> fig5 = results.plot_torque(domain="frequency")
        >>> fig6 = results.plot_speed(domain="frequency")
        >>> fig7 = results.plot_phase_currents(domain="frequency")
        >>> fig8 = results.plot_phase_voltages(domain="frequency")
        """

        Vnl = phase_to_line(self.voltage_rated)
        voltage_dc = line_to_dc_bus(Vnl)

        inverter = InverterVF(
            voltage_dc=voltage_dc,
            frequency_s=float(frequency_s),
            voltage_rated=Vnl,
            frequency_rated=self.frequency_rated,
            time_ramp=time_ramp,
            frequency_ref=float(frequency_ref or self.frequency_rated / 2),
        )

        results = self.run(
            t,
            time_step=time_step or inverter.Ts / 200,
            load_torque_entrance_time=load_torque_entrance_time,
            load_torque_ratio=load_torque_ratio,
            Ip_load=Ip_load,
            element=inverter,
        )

        return results

    @check_units
    def run_with_inverter_foc(
        self,
        t,
        time_step=None,
        load_torque_entrance_time=None,
        load_torque_ratio=1.0,
        Ip_load=0.0,
        time_ramp=1.0,
        frequency_s=None,
        frequency_ref=None,
    ):
        """Simulate motor with an inverter under indirect Field-Oriented Control.

        Runs motor simulation with a three-phase voltage source inverter employing
        Space Vector PWM (SVPWM) modulation and indirect Field-Oriented Control
        (iFOC). Unlike `.run_with_inverter_vf()`, the inverter operates in closed
        loop: at every time step it receives the instantaneous rotor speed and
        stator currents fed back from the motor, and uses them to regulate the
        shaft speed towards `frequency_ref` through nested speed and current PI
        controllers.

        Parameters
        ----------
        t : array-like
            Time points to store the computed solution [s].
        time_step : float, optional
            Time step for the simulation [s].
            Default is None, which uses the inverter switching period / 200.
        load_torque_entrance_time : float, optional
            Time when load torque is applied to the motor shaft [s].
            Default is half the simulation time.
        load_torque_ratio : float, optional
            Load torque ratio applied at the entrance time. This is a multiplier
            for the rated load torque, e.g., a value of 1 applies 100% of the
            rated torque. Default is 1.
        Ip_load : float, pint.Quantity, optional
            Polar moment of inertia of the load driven by the motor [kg.m²].
            It is added to the inertia of the motor, ``Ip``, in the motor dynamics. Default is 0.
        time_ramp : float, optional
            Acceleration ramp time [s] for the mechanical speed reference.
            Default is 1.
        frequency_s : float or pint.Quantity
            IGBT switching frequency [rad/s].
        frequency_ref : float or pint.Quantity, optional
            Synchronous electrical frequency reference [rad/s].
            If None, uses half the motor rated frequency.

        Returns
        -------
        results : ross.MotorResponseResults
            Motor simulation results containing time-domain response data.
            For more information on attributes and methods available see:
            :py:class:`ross.MotorResponseResults`

        Examples
        --------
        >>> motor = motor_example()
        >>> dt = 1e-3
        >>> tf = 1.0
        >>> size = int(tf / dt) + 1
        >>> t = np.linspace(0, tf, size)

        >>> results = motor.run_with_inverter_foc(
        ...     t, # Evaluation time vector
        ...     frequency_s=Q_(5000, "Hz"),
        ...     time_step=1e-5,
        ...     load_torque_entrance_time=2.5,
        ...     load_torque_ratio=1.0,
        ...     time_ramp=0.6667,
        ...     frequency_ref=Q_(60.0, "Hz"),
        ... )

        Time domain plots
        >>> fig1 = results.plot_torque()
        >>> fig2 = results.plot_speed()
        >>> fig3 = results.plot_phase_currents(reference_frame="a-b-c")
        >>> fig4 = results.plot_phase_voltages()

        Frequency domain plots
        >>> fig5 = results.plot_torque(domain="frequency")
        >>> fig6 = results.plot_speed(domain="frequency")
        >>> fig7 = results.plot_phase_currents(domain="frequency")
        >>> fig8 = results.plot_phase_voltages(domain="frequency")
        """

        Vnl = phase_to_line(self.voltage_rated)
        voltage_dc = line_to_dc_bus(Vnl)

        inverter = InverterFOC(
            voltage_dc=voltage_dc,
            frequency_s=float(frequency_s),
            voltage_rated=Vnl,
            frequency_rated=self.frequency_rated,
            n_poles=self.n_poles,
            speed_rated=self.speed_rated,
            torque_rated=self.T_rated,
            stator_resistance=self.stator_resistance,
            rotor_resistance=self.rotor_resistance,
            stator_reactance=self.stator_reactance,
            rotor_reactance=self.rotor_reactance,
            mutual_reactance=self.mutual_reactance,
            Ip_rotor=self.Ip + Ip_load,
            time_ramp=time_ramp,
            frequency_ref=float(frequency_ref or self.frequency_rated / 2),
        )

        results = self.run(
            t,
            time_step=time_step or (2 * np.pi / frequency_s) / 200,
            load_torque_entrance_time=load_torque_entrance_time,
            load_torque_ratio=load_torque_ratio,
            Ip_load=Ip_load,
            element=inverter,
        )

        return results


@njit
def calculate_electric_torque(Lds, Lqs, Ldr, Lqr, c, n_poles):
    """Compute electric torque from flux linkages."""
    return 1.5 * c * (Lqs * Ldr - Lds * Lqr) * n_poles / 2


@njit
def motor_ode_system(y, args):
    """Return state derivatives for the motor ODE system."""
    Lds, Lqs, Ldr, Lqr, wr = y
    (
        vds,
        vqs,
        vdr,
        vqr,
        w_shaft,
        Tl,
        c,
        n_poles,
        Rs,
        a,
        b,
        Rr,
        viscosity_coeff,
        Ip,
    ) = args

    Te = calculate_electric_torque(Lds, Lqs, Ldr, Lqr, c, n_poles)

    dLds_dt = vds - Rs * a * Lds + Rs * c * Ldr + w_shaft * Lqs
    dLqs_dt = vqs - Rs * a * Lqs + Rs * c * Lqr - w_shaft * Lds

    w = w_shaft - wr * n_poles / 2

    dLdr_dt = vdr - Rr * b * Ldr + Rr * c * Lds + w * Lqr
    dLqr_dt = vqr - Rr * b * Lqr + Rr * c * Lqs - w * Ldr

    dwr_dt = (Te - viscosity_coeff * wr - Tl) / Ip

    return np.array([dLds_dt, dLqs_dt, dLdr_dt, dLqr_dt, dwr_dt])


@njit
def _run_motor_time_open_loop(
    t_simul,
    dt,
    flux_angle_0,
    Lds0,
    Lqs0,
    Ldr0,
    Lqr0,
    wr0,
    load_torque_entrance_time,
    Tl_full,
    w_shaft_arr,
    vas_arr,
    vbs_arr,
    vcs_arr,
    a,
    b,
    c,
    n_poles,
    Rs,
    Rr,
    viscosity_coeff,
    Ip,
):
    """Advance the motor ODE with pre-computed open-loop voltages.

    Used with :class:`SourceAC` and :class:`InverterVF`, whose voltages are
    fully determined from the time vector before the loop starts.
    """
    nt = len(t_simul)
    speed = np.zeros(nt)
    Lds_hist = np.zeros(nt)
    Lqs_hist = np.zeros(nt)
    Ldr_hist = np.zeros(nt)
    Lqr_hist = np.zeros(nt)
    load_torque = np.zeros(nt)
    flux_angle = np.zeros(nt)
    electric_torque = np.zeros(nt)

    Lds, Lqs, Ldr, Lqr, wr = Lds0, Lqs0, Ldr0, Lqr0, wr0
    f_ang = flux_angle_0
    vdr, vqr = 0.0, 0.0
    load_applied = False
    Tl = 0.0

    for step in range(1, nt):
        t = t_simul[step]

        if not load_applied and t >= load_torque_entrance_time:
            load_applied = True
            Tl = Tl_full

        w_shaft = w_shaft_arr[step]
        vas = vas_arr[step]
        vbs = vbs_arr[step]
        vcs = vcs_arr[step]

        v_alpha, v_beta = clarke_transform(vas, vbs, vcs)

        f_ang += w_shaft * dt
        vds, vqs = park_transform(v_alpha, v_beta, f_ang)

        Lds, Lqs, Ldr, Lqr, wr = rk4_step(
            motor_ode_system,
            dt,
            np.array([Lds, Lqs, Ldr, Lqr, wr]),
            np.array(
                [
                    vds,
                    vqs,
                    vdr,
                    vqr,
                    w_shaft,
                    Tl,
                    c,
                    n_poles,
                    Rs,
                    a,
                    b,
                    Rr,
                    viscosity_coeff,
                    Ip,
                ]
            ),
        )

        speed[step] = wr
        Lds_hist[step] = Lds
        Lqs_hist[step] = Lqs
        Ldr_hist[step] = Ldr
        Lqr_hist[step] = Lqr
        load_torque[step] = Tl
        flux_angle[step] = f_ang
        electric_torque[step] = calculate_electric_torque(
            Lds, Lqs, Ldr, Lqr, c, n_poles
        )

    return (
        speed,
        Lds_hist,
        Lqs_hist,
        Ldr_hist,
        Lqr_hist,
        load_torque,
        flux_angle,
        electric_torque,
    )


def _run_motor_time_closed_loop(
    t_simul,
    dt,
    flux_angle_0,
    Lds0,
    Lqs0,
    Ldr0,
    Lqr0,
    wr0,
    load_torque_entrance_time,
    Tl_full,
    w_shaft_arr,
    vas_arr,
    vbs_arr,
    vcs_arr,
    a,
    b,
    c,
    n_poles,
    Rs,
    Rr,
    viscosity_coeff,
    Ip,
    element,
):
    """Advance the motor ODE with closed-loop inverter voltages.

    Used with :class:`InverterFOC`. At every time step the inverter receives
    rotor speed and stator current feedback through ``get_current_state``.
    """
    nt = len(t_simul)
    speed = np.zeros(nt)
    Lds_hist = np.zeros(nt)
    Lqs_hist = np.zeros(nt)
    Ldr_hist = np.zeros(nt)
    Lqr_hist = np.zeros(nt)
    load_torque = np.zeros(nt)
    flux_angle = np.zeros(nt)
    electric_torque = np.zeros(nt)

    Lds, Lqs, Ldr, Lqr, wr = Lds0, Lqs0, Ldr0, Lqr0, wr0
    f_ang = flux_angle_0
    vdr, vqr = 0.0, 0.0
    load_applied = False
    Tl = 0.0

    element.initialize_control_state(dt, flux_angle_0)

    for step in range(1, nt):
        t = t_simul[step]

        if not load_applied and t >= load_torque_entrance_time:
            load_applied = True
            Tl = Tl_full

        ids_val = a * Lds - c * Ldr
        iqs_val = a * Lqs - c * Lqr
        i_alpha = ids_val * np.cos(f_ang) - iqs_val * np.sin(f_ang)
        i_beta = ids_val * np.sin(f_ang) + iqs_val * np.cos(f_ang)

        ias = i_alpha
        ibs = -i_alpha / 2 + np.sqrt(3) * i_beta / 2
        ics = -i_alpha / 2 - np.sqrt(3) * i_beta / 2

        w_shaft, vas, vbs, vcs = element.get_current_state(t, dt, wr, ias, ibs, ics)

        f_ang += w_shaft * dt

        w_shaft_arr[step] = w_shaft
        vas_arr[step] = vas
        vbs_arr[step] = vbs
        vcs_arr[step] = vcs

        v_alpha, v_beta = clarke_transform(vas, vbs, vcs)
        vds, vqs = park_transform(v_alpha, v_beta, f_ang)

        Lds, Lqs, Ldr, Lqr, wr = rk4_step(
            motor_ode_system,
            dt,
            np.array([Lds, Lqs, Ldr, Lqr, wr]),
            np.array(
                [
                    vds,
                    vqs,
                    vdr,
                    vqr,
                    w_shaft,
                    Tl,
                    c,
                    n_poles,
                    Rs,
                    a,
                    b,
                    Rr,
                    viscosity_coeff,
                    Ip,
                ]
            ),
        )

        speed[step] = wr
        Lds_hist[step] = Lds
        Lqs_hist[step] = Lqs
        Ldr_hist[step] = Ldr
        Lqr_hist[step] = Lqr
        load_torque[step] = Tl
        flux_angle[step] = f_ang
        electric_torque[step] = calculate_electric_torque(
            Lds, Lqs, Ldr, Lqr, c, n_poles
        )

    return (
        speed,
        Lds_hist,
        Lqs_hist,
        Ldr_hist,
        Lqr_hist,
        load_torque,
        flux_angle,
        electric_torque,
    )


MotorElement = ElectricMotor


def motor_example():
    """Create an example of motor element.

    This function returns an instance of a simple electric motor. The purpose is
    to make available a simple model so that doctest can be written using it.

    Returns
    -------
    motor : ross.ElectricMotor
        An instance of a motor object.

    Examples
    --------
    >>> motor = motor_example()
    >>> motor.frequency_rated  # doctest: +ELLIPSIS
    376.991...
    """

    return ElectricMotor(
        n=0,
        tag=None,
        power_rated=Q_(1.5, "cv"),
        voltage_rated=127,
        speed_rated=Q_(1710, "RPM"),
        frequency_rated=Q_(60.0, "Hz"),
        n_poles=4,
        stator_resistance=2.5,
        rotor_resistance=1.8,
        stator_reactance=1.3,
        rotor_reactance=1.3,
        mutual_reactance=43.08,
        m=10.0,
        Ip=0.0372,
        viscosity_coeff=0.0,
        voltage_net=127,
    )


@lru_cache(maxsize=1)
def _motor_icon_polygons():
    """Read the motor icon as filled polygons.

    The paths of ``motor_icon.svg`` are made of absolute moves and cubic
    Bezier curves. Each curve is sampled, so the icon can be drawn with
    traces, which the legend of the rotor plot can show and hide.

    Returns
    -------
    list of tuple
        One ``(fill_color, polygons)`` pair for each path of the icon, in
        drawing order. Each polygon is an array of points whose coordinates
        are fractions of the width (x) and of the height (y, downwards) of
        the icon.
    """
    svg = (Path(__file__).parent / "motor_icon.svg").read_text(encoding="utf-8")
    view_size = float(re.search(r'viewBox="0 0 ([\d.]+) ', svg).group(1))
    t = np.linspace(0, 1, 16)[1:, None]

    icon = []
    for attributes, path in re.findall(r"<path([^>]*?)\sd=\"([^\"]*)\"", svg, re.S):
        fill_color = re.search(r'fill="([^"]*)"', attributes).group(1)
        polygons = []
        for subpath in path.split("M")[1:]:
            numbers = np.array(re.findall(r"-?\d+\.?\d*", subpath), dtype=float)
            points = numbers.reshape(-1, 2)
            polygon = [points[0]]
            for p0, p1, p2, p3 in zip(
                points[:-1:3],
                points[1::3],
                points[2::3],
                points[3::3],
                strict=True,
            ):
                polygon.extend(
                    (1 - t) ** 3 * p0
                    + 3 * (1 - t) ** 2 * t * p1
                    + 3 * (1 - t) * t**2 * p2
                    + t**3 * p3
                )
            polygons.append(np.array(polygon) / view_size)
        icon.append((fill_color, polygons))

    return icon
