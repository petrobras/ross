from warnings import warn

import numpy as np

from ross import SealElement, HolePatternSeal, LabyrinthSeal
from ross.units import check_units
from prettytable import PrettyTable
from plotly import graph_objects as go
from plotly.subplots import make_subplots

__all__ = ["HybridSeal"]


class HybridSeal(SealElement):
    """Hybrid seal - Compressible flow model with rotordynamic coefficients.

    This class provides a model for hybrid seals that combine a hole-pattern seal
    (damping section) with a labyrinth seal (throttling section). The model iteratively
    determines the interface pressure between the two seal stages by matching their leakage
    rates, then combines their rotordynamic coefficients.

    **Theoretical Approach:**

    1. **Iterative Pressure Matching**:

       - Uses bisection method to find intermediate pressure between seal stages
       - Ensures mass conservation: leakage into hole-pattern = leakage from labyrinth
       - Convergence criterion based on relative leakage difference

    2. **Combined Rotordynamic Coefficients**:

       - Direct and cross-coupled stiffness (K) and damping (C) coefficients
       - Series combination: forces from both seals are added
       - Both stages store K and C at the whirl frequency, with zero mass
         terms. With ``frequency``, both are taken at each of its entries and
         the sum is the hybrid K and C there. For a 1-D table the labyrinth
         stage is at synchronous whirl and the hole-pattern stage at
         ``excitation_ratio * speed`` (1.0 by default, so the sum is the
         hybrid K and C at synchronous whirl)

    Parameters
    ----------

    **Common Parameters (both seal stages):**

    n : int
        Node in which the hybrid seal will be located.
    shaft_diameter : float, pint.Quantity
        Diameter of the shaft (m).
    inlet_pressure : float
        Total inlet pressure at labyrinth entrance (Pa).
    outlet_pressure : float
        Final outlet pressure at hole-pattern exit (Pa).
    inlet_temperature : float
        Inlet temperature (K).
    speed : float, list, pint.Quantity,
        Shaft rotational speed(s) (rad/s).
        Can be a single value or list of speeds.
    frequency : array, pint.Quantity, optional
        Whirl (excitation) frequencies (rad/s). The interface pressure is
        matched with the synchronous (1-D) stages; when ``frequency`` is
        given, both stages are then rebuilt at the converged pressure with a
        2-D (speed, frequency) coefficient table and the element carries the
        combined 2-D table. Default is None (1-D table over the speed axis).
    gas_composition : dict, optional
        Gas composition as a dictionary {component: molar_fraction}.
        Example: {"Nitrogen": 0.79, "Oxygen": 0.21} for air.
    molar_mass : float, pint.Quantity, optional
        Molecular mass (kg/kgmol). For Air: molar_mass=28.97 kg/kgmol.
        Required if gas_composition is None. Default is None.
    gamma : float, optional
        Gas constant gamma (Cp/Cv). For Air: gamma=1.4.
        Required if gas_composition is None. Default is None.

    **Hole-Pattern Seal Parameters (downstream damping stage):**

    hole_pattern_parameters : dict
        Other parameters for hole-pattern seal with the following keys:

        - radial_clearance : float, pint.Quantity, optional
            Uniform seal clearance (m). Omit when specifying a linear taper
            with ``inlet_clearance`` and ``outlet_clearance``.
        - inlet_clearance, outlet_clearance : float, pint.Quantity, optional
            Inlet and outlet radial clearances (m) for a linearly tapered
            hole-pattern section.
        - axial_length : float, pint.Quantity
            Axial length of the seal (m).
        - relative_roughness : float, optional
            Roughness of the rotor surface divided by the mean radial
            clearance, dimensionless (used under ``friction_model="moody"``).
            Default is 0.0.
        - cell_length : float, pint.Quantity, optional
            Typical length of a cell in the axial direction (m). Not used by
            the solver.
        - cell_width : float, pint.Quantity, optional
            Typical length of a cell in the azimuthal direction (m). Not used
            by the solver.
        - cell_depth : float, pint.Quantity, optional
            Volume-equivalent depth of the cells (m). Computed automatically
            from ``hole_depth * hole_area_ratio`` when omitted.
        - friction_model : {"blasius", "moody"}, optional
            Wall friction model (see :class:`~ross.seals.holepattern_seal.HolePatternSeal`).
        - stator_blasius, rotor_blasius : tuple of float, optional
            Explicit Blasius ``(n, m)`` pairs when ``friction_model="blasius"``.
        - hole_diameter, hole_depth : float, pint.Quantity, optional
            Stator hole diameter and depth (m) for automatic Blasius lookup.
        - hole_area_ratio : float, pint.Quantity, optional
            Fraction of stator area occupied by holes, in ``[0, 1]``.
        - stator_relative_roughness : float, optional
            Stator roughness divided by radial clearance under Moody. Default is 0.0.
        - stator_friction_scale : float, optional
            Positive multiplier applied to the stator Fanning friction factor.
            Default is 1.0.
        - gas_model : str, optional
            "ideal" (perfect gas with the Sutherland viscosity) or "real"
            (properties tabulated from the equation of state of ccp; requires
            gas_composition). Default is "ideal". With "real", the property
            table of the hole-pattern stage is rebuilt at every step of the
            interface-pressure search, which takes minutes for a
            multi-component natural gas under HEOS.
        - sutherland_b : float, optional
            b coefficient for the Sutherland viscosity model.
            Required if gas_composition is None. Default is None.
        - sutherland_s : float, optional
            s coefficient for the Sutherland viscosity model.
            Required if gas_composition is None. Default is None.
        - preswirl : float, optional
            Ratio of the circumferential velocity of the gas to the surface velocity of the shaft.
            Default is 0.0.
        - entrance_loss_coefficient : float, optional
            Entrance loss coefficient.
            Default is 0.1.
        - exit_loss_coefficient : float, optional
            Exit loss coefficient.
            Default is 0.5.
        - excitation_ratio : float, optional
            Ratio of the excitation (whirl) frequency to the rotational
            speed; 1.0 means synchronous excitation.
            Default is 1.0.
        - nz : int, optional
            Number of discretization points in the axial direction.
            Default is 80.
        - max_iterations : int, optional
            Maximum number of trial integrations of the outlet-pressure
            search. Default is 180.
        - tolerance : float, optional
            Largest outlet-pressure residual accepted at the end of the
            search, as a fraction of the pressure drop across the stage.
            Default is 0.0001.
        - first_step_size : float, optional
            The first trial entrance pressure is (1 - first_step_size) times
            the stage inlet pressure; the step is divided by 10 while that
            trial already passes the outlet pressure or chokes.
            Default is 0.01.
        - relaxation_factor : float, optional
            Not used: the outlet-pressure search has no relaxed secant step.
            Kept so that existing scripts and saved files build.
            Default is 0.1.

    **Labyrinth Seal Parameters (upstream throttling stage):**

    labyrinth_parameters : dict
        Other parameters for labyrinth seal with the following keys:

        - radial_clearance : float, pint.Quantity
            Nominal radial clearance (m).
        - n_teeth : int
            Number of teeth (throttlings). Must be at least 2.
        - pitch : float, pint.Quantity
            Seal pitch (length of land) or axial cavity length (m).
        - tooth_height : float, pint.Quantity
            Height of seal strip (m).
        - tooth_width : float, pint.Quantity
            Thickness of throttle (tip-width) (m), used in mass flow calculation.
        - seal_type : str
            Indicates where labyrinth teeth are located.
            Specify 'rotor' if teeth are on rotor only.
            Specify 'stator' if teeth are on stator only.
            Specify 'inter' for interlocking type labyrinths.
        - preswirl : float
            Inlet swirl velocity ratio. Positive values for swirl with shaft rotation
            and negative values for swirl against shaft rotations.
        - reference_temperatures : list of float, optional
            Temperature at states: [T_state1, T_state2] (deg K).
            Required if gas_composition is None.
            Default is None.
        - reference_viscosities : list of float, optional
            Dynamic viscosity at states: [mu_state1, mu_state2] (kg/(m·s)).
            Required if gas_composition is None.
            Default is None.
        - use_jenny_kanki : bool, optional
            If True, use the tangential momentum parameters introduced by
            Jenny and Kanki in the swirl velocity calculation.
            Default is False.

    **Hybrid Seal Control Parameters:**

    tolerance : float, optional
        Tolerance for pressure matching. Default is 1e-6.
    max_iterations : int, optional
        Maximum iterations for pressure matching. Default is 100.
    color : str, optional
        Color for element visualization. Default is "#787FF6".
    scale_factor : float, optional
        Scale factor for element drawing. Default is 0.75.
    kwargs : optional
        Additional keyword arguments passed to parent SealElement.

    Examples
    --------
    >>> from ross.seals.hybrid_seal import HybridSeal
    >>> from ross.units import Q_
    >>> gas_composition = {
    ...   "Nitrogen": 0.7812,
    ...   "Oxygen": 0.2096,
    ...   "Argon": 0.0092,
    ... }
    >>> holep_params = {
    ...   "radial_clearance": 0.0003,
    ...   "axial_length": 0.04,
    ...   "relative_roughness": 0.0001,
    ...   "cell_length": 0.003,
    ...   "cell_width": 0.003,
    ...   "cell_depth": 0.002,
    ...   "preswirl": 0.8,
    ...   "entrance_loss_coefficient": 0.5,
    ...   "exit_loss_coefficient": 1.0,
    ... }
    >>> laby_params = {
    ...   "radial_clearance": Q_(0.25, "mm"),
    ...   "n_teeth": 10,
    ...   "pitch": Q_(3, "mm"),
    ...   "tooth_height": Q_(3, "mm"),
    ...   "tooth_width": Q_(0.15, "mm"),
    ...   "seal_type": "inter",
    ...   "preswirl": 0.9,
    ...   "reference_temperatures": [300.0, 299.5],
    ...   "reference_viscosities": [1.85e-05, 1.84e-05],
    ... }
    >>> hybrid = HybridSeal(
    ...   n=0,
    ...   shaft_diameter=Q_(50, "mm"),
    ...   inlet_pressure=500000,
    ...   outlet_pressure=100000,
    ...   inlet_temperature=300.0,
    ...   speed=Q_([2000, 3000, 5000], "RPM"),
    ...   gas_composition=gas_composition,
    ...   hole_pattern_parameters=holep_params,
    ...   labyrinth_parameters=laby_params,
    ... )
    >>> hybrid.seal_leakage  # doctest: +ELLIPSIS
    0.0127...
    """

    @check_units
    def __init__(
        self,
        n,
        shaft_diameter,
        inlet_pressure,
        outlet_pressure,
        inlet_temperature,
        speed,
        hole_pattern_parameters,
        labyrinth_parameters,
        frequency=None,
        gas_composition=None,
        molar_mass=None,
        gamma=None,
        tolerance=1e-6,
        max_iterations=100,
        color="#787FF6",
        scale_factor=0.75,
        **kwargs,
    ):
        p_low = outlet_pressure
        p_high = inlet_pressure
        iteration = 0
        convergence_leakage = 1

        self.convergence_history = []
        self.pressure_history = []
        self.leakage_laby_history = []
        self.leakage_hole_history = []

        while convergence_leakage > tolerance and iteration < max_iterations:
            interface_pressure = (p_low + p_high) / 2

            holep = HolePatternSeal(
                n=n,
                inlet_pressure=inlet_pressure,
                outlet_pressure=interface_pressure,
                inlet_temperature=inlet_temperature,
                speed=speed,
                shaft_diameter=shaft_diameter,
                gas_composition=gas_composition,
                molar_mass=molar_mass,
                gamma=gamma,
                **hole_pattern_parameters,
            )

            laby = LabyrinthSeal(
                n=n,
                inlet_pressure=interface_pressure,
                outlet_pressure=outlet_pressure,
                inlet_temperature=inlet_temperature,
                speed=speed,
                shaft_diameter=shaft_diameter,
                gas_composition=gas_composition,
                molar_mass=molar_mass,
                gamma=gamma,
                **labyrinth_parameters,
            )

            hole_leakage = holep.seal_leakage[0]
            laby_leakage = laby.seal_leakage[0]

            if hole_leakage > 0:
                convergence_leakage = abs(laby_leakage - hole_leakage) / hole_leakage

            if hole_leakage > laby_leakage:
                p_low = interface_pressure
            else:
                p_high = interface_pressure

            iteration += 1

            self.convergence_history.append(convergence_leakage)
            self.pressure_history.append(interface_pressure)
            self.leakage_laby_history.append(laby_leakage)
            self.leakage_hole_history.append(hole_leakage)

        if convergence_leakage > tolerance:
            warn(
                f"The interface pressure did not converge after {iteration} "
                f"iterations (relative leakage mismatch {convergence_leakage:.3e}, "
                f"tolerance {tolerance:.3e})."
            )

        if frequency is not None:
            holep = HolePatternSeal(
                n=n,
                inlet_pressure=inlet_pressure,
                outlet_pressure=interface_pressure,
                inlet_temperature=inlet_temperature,
                speed=speed,
                frequency=frequency,
                shaft_diameter=shaft_diameter,
                gas_composition=gas_composition,
                molar_mass=molar_mass,
                gamma=gamma,
                **hole_pattern_parameters,
            )
            laby = LabyrinthSeal(
                n=n,
                inlet_pressure=interface_pressure,
                outlet_pressure=outlet_pressure,
                inlet_temperature=inlet_temperature,
                speed=speed,
                frequency=frequency,
                shaft_diameter=shaft_diameter,
                gas_composition=gas_composition,
                molar_mass=molar_mass,
                gamma=gamma,
                **labyrinth_parameters,
            )

        self.laby = laby
        self.hole_pattern = holep
        self.interface_pressure = interface_pressure
        self.n_iterations = iteration

        coefficients_dict = {
            c: (np.array(getattr(laby, c)) + np.array(getattr(holep, c))).tolist()
            for c in laby._get_coefficient_list()
        }

        super().__init__(
            n,
            speed=speed,
            frequency=frequency,
            seal_leakage=laby_leakage,
            color=color,
            scale_factor=scale_factor,
            **coefficients_dict,
            **kwargs,
        )

    def summary_results(self):
        """Print summary of hybrid seal analysis results.

        This method displays a comprehensive summary of the hybrid seal calculation,
        including convergence information, seal leakage, interface pressure.

        Returns
        -------
        table : PrettyTable object
            Formatted table of results.
        """
        # Convergence summary
        table = PrettyTable()
        table.field_names = ["Parameter", "Value"]
        table.align["Parameter"] = "l"
        table.align["Value"] = "r"

        table.add_row(["Number of Iterations", f"{self.n_iterations}"])
        table.add_row(["Final Convergence", f"{self.convergence_history[-1]:.6e}"])
        table.add_row(["Interface Pressure (Pa)", f"{self.interface_pressure:.2f}"])
        table.add_row(["Seal Leakage (kg/s)", f"{self.seal_leakage:.6e}"])

        return table

    def plot_convergence(self):
        """Plot convergence history.

        This method creates a unified figure with three subplots showing:
        convergence history, interface pressure evolution, and leakage comparison.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            Plotly figure object with combined subplots.
        """

        fig = make_subplots(
            rows=3,
            cols=1,
            subplot_titles=(
                "Convergence History",
                "Leakage Rate Convergence",
                "Interface Pressure Evolution",
            ),
            vertical_spacing=0.12,
            specs=[[{"type": "scatter"}], [{"type": "scatter"}], [{"type": "scatter"}]],
        )

        iterations = list(range(1, len(self.convergence_history) + 1))

        fig.add_trace(
            go.Scatter(
                x=iterations,
                y=self.convergence_history,
                mode="lines+markers",
                name="Convergence Error",
                line=dict(width=2),
                marker=dict(size=6),
                legendgroup="group1",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=iterations,
                y=self.leakage_hole_history,
                mode="lines+markers",
                name="Hole-Pattern Seal",
                line=dict(width=2),
                marker=dict(size=6),
                legendgroup="group2",
            ),
            row=2,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=iterations,
                y=self.leakage_laby_history,
                mode="lines+markers",
                name="Labyrinth Seal",
                line=dict(width=2),
                marker=dict(size=6),
                legendgroup="group2",
            ),
            row=2,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=iterations,
                y=self.pressure_history,
                mode="lines+markers",
                name="Interface Pressure",
                line=dict(width=2),
                marker=dict(size=6),
                legendgroup="group3",
            ),
            row=3,
            col=1,
        )

        fig.update_xaxes(title_text="Iteration", row=3, col=1)
        fig.update_xaxes(showticklabels=False, row=1, col=1)
        fig.update_xaxes(showticklabels=False, row=2, col=1)

        fig.update_yaxes(
            title_text="Relative Leakage Error",
            type="log",
            exponentformat="e",
            row=1,
            col=1,
        )
        fig.update_yaxes(
            title_text="Leakage Rate (kg/s)",
            exponentformat="e",
            row=2,
            col=1,
        )
        fig.update_yaxes(
            title_text="Pressure (Pa)",
            exponentformat="e",
            row=3,
            col=1,
        )

        fig.update_layout(
            height=900,
            showlegend=True,
            title_text="Hybrid Seal Analysis Results",
            title_x=0.5,
            title_font=dict(size=18),
        )

        return fig

    def plot_pressure_distribution(
        self, pressure_units="MPa", length_units="m", fig=None, **kwargs
    ):
        """Plot pressure distribution for the hybrid seal.

        Parameters
        ----------
        pressure_units : str, optional
            Units for the pressure.
            Default is "MPa".
        length_units : str, optional
            Units for the length.
            Default is "m".
        fig : go.Figure, optional
            Plotly figure object with the plot.
            Default is None.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            Plotly figure object.
        """

        if fig is None:
            fig = go.Figure()

        hole_data = self.hole_pattern.plot_pressure_distribution(
            pressure_units=pressure_units, length_units=length_units
        ).data[0]
        laby_data = self.laby.plot_pressure_distribution(
            pressure_units=pressure_units, length_units=length_units
        ).data[0]

        laby_data["x"] += hole_data["x"][-1]

        fig.add_trace(hole_data)
        fig.add_trace(laby_data)

        fig.update_xaxes(title_text=f"Axial Position ({length_units})")
        fig.update_yaxes(title_text=f"Pressure ({pressure_units})")

        fig.update_layout(
            title_text="Pressure Distribution - Hybrid Seal",
            title_font=dict(size=18),
            **kwargs,
        )

        return fig
