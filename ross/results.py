"""ROSS plotting module.

This module returns graphs for each type of analyses in rotor_assembly.py.
"""

import copy
import inspect
from abc import ABC
from collections.abc import Iterable
from warnings import warn

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit
from numpy import linalg as la
from plotly import graph_objects as go
from plotly.subplots import make_subplots
from prettytable import PrettyTable
from scipy.integrate import cumulative_trapezoid
from pathlib import Path

from ross.plotly_theme import (
    SHAPE_3D_ASPECT,
    axes_indicator_3d,
    coolwarm_r,
    tableau_colors,
)
from ross.bearings.magnetic.amb_utils import get_ambs
from ross.probe import check_probes
from ross.units import Q_, check_units
from ross.utils import (
    intersection,
    compute_dfft,
    limit_data_range,
    compute_freq_resp,
    downsample_figure,
)

__all__ = [
    "Orbit",
    "Shape",
    "CriticalSpeedResults",
    "ModalResults",
    "CampbellResults",
    "ClearanceResults",
    "FrequencyResponseResults",
    "ForcedResponseResults",
    "StaticResults",
    "SummaryResults",
    "MeshConvergenceResults",
    "TimeResponseResults",
    "AmbTimeResponseResults",
    "UCSResults",
    "HarmonicBalanceResults",
    "Level1Results",
    "SensitivityResults",
    "AmbNonCollocationResults",
]

# Define reference circle for orbits
NUM_POINTS = 360
CIRCLE = np.exp(1j * np.linspace(0, 2 * np.pi, NUM_POINTS, endpoint=False))
# A circular orbit drawn through 10 samples of one revolution (9 chords) stays
# within 1 - cos(pi / 9), about 6 %, of its radius; fewer samples do not show
# the orbit shape.
MIN_WINDOW_SAMPLES = 10


class Results(ABC):
    """Results class.

    This class is a general abstract class to be implemented in other classes
    for post-processing results, in order to add saving and loading data options.
    """

    def save(self, file):
        """Save results in a .toml or .json file.

        This function will save the simulation results to a .toml or .json file.
        The file will have all the argument's names and values that are needed to
        reinstantiate the class.

        Parameters
        ----------
        file : str, pathlib.Path
            The name of the file the results will be saved in.
            The format is determined by the file extension (.toml or .json).

        Examples
        --------
        >>> # Example running a unbalance response
        >>> from tempfile import tempdir
        >>> from pathlib import Path
        >>> import ross as rs

        >>> # Running an example
        >>> rotor = rs.rotor_example()
        >>> speed = np.linspace(0, 1000, 101)
        >>> response = rotor.run_unbalance_response(node=3,
        ...                                         unbalance_magnitude=0.001,
        ...                                         unbalance_phase=0.0,
        ...                                         speed_range=speed)

        >>> # create path for a temporary file
        >>> file = Path(tempdir) / 'unb_resp.toml'
        >>> response.save(file)
        """
        from ross.utils import load_data, dump_data_numpy

        # get __init__ arguments
        signature = inspect.signature(self.__init__)
        args_list = list(signature.parameters)
        args = {arg: getattr(self, arg) for arg in args_list}
        try:
            data = load_data(file)
        except FileNotFoundError:
            data = {}

        data[f"{self.__class__.__name__}"] = args

        try:
            del data["CampbellResults"]["modal_results"]
        except KeyError:
            pass

        # Replace rotor object with placeholder before dumping (saved separately)
        rotor_obj = args.pop("rotor", None)
        if rotor_obj is not None:
            data[f"{self.__class__.__name__}"]["rotor"] = "__rotor__"

        dump_data_numpy(data, file)

        if rotor_obj is not None:
            args["rotor"] = rotor_obj  # restore
            file_path = Path(file)
            aux_file = str(file_path.with_suffix("")) + "_rotor" + file_path.suffix
            rotor_obj.save(aux_file)

    @classmethod
    def read_toml_data(cls, data):
        """Read and parse data stored in a .toml file.

        The data passed to this method needs to be according to the
        format saved in the .toml file by the .save() method.

        Parameters
        ----------
        data : dict
            Dictionary obtained from toml.load().

        Returns
        -------
        The result object.
        """
        return cls(**data)

    @classmethod
    def load(cls, file):
        """Load results from a .toml or .json file.

        This function will load the simulation results from a .toml or .json file.
        The file must have all the argument's names and values that are needed to
        reinstantiate the class.

        Parameters
        ----------
        file : str, pathlib.Path
            The name of the file the results will be loaded from.

        Examples
        --------
        >>> # Example running a stochastic unbalance response
        >>> from tempfile import tempdir
        >>> from pathlib import Path
        >>> import ross as rs
        >>> # Running an example
        >>> rotor = rs.rotor_example()
        >>> freq_range = np.linspace(0, 500, 31)
        >>> n = 3
        >>> m = 0.01
        >>> p = 0.0
        >>> results = rotor.run_unbalance_response(n, m, p, freq_range)
        >>> # create path for a temporary file
        >>> file = Path(tempdir) / 'unb_resp.toml'
        >>> results.save(file)
        >>> # Loading file
        >>> results2 = rs.ForcedResponseResults.load(file)
        >>> abs(results2.forced_resp).all() == abs(results.forced_resp).all()
        True
        """
        from ross.utils import load_data

        def remove_npformat(v):  # remove type info related to numpy format
            if v.startswith("np."):
                idx = v.find("(")
            else:
                idx = -1
            return v[idx:] if idx != -1 else v

        data = load_data(file)
        data = list(data.values())[0]
        if cls == CampbellResults:
            data["modal_results"] = None
        for key, value in data.items():
            if key == "rotor":
                file_path = Path(file)
                aux_file = str(file_path.with_suffix("")) + "_rotor" + file_path.suffix
                from ross.rotor_assembly import Rotor

                data[key] = Rotor.load(aux_file)

            elif isinstance(value, Iterable):
                try:
                    data[key] = np.array(value)
                    if np.isdtype(data[key].dtype, np.str_):
                        fvalue = np.vectorize(remove_npformat)(data[key])
                        data[key] = fvalue.astype(np.complex128)
                except:
                    data[key] = value

        return cls.read_toml_data(data)


class Orbit(Results):
    r"""Class used to construct orbits for a node in a mode or deflected shape.

    The matrix H contains information about the whirl direction,
    the orbit minor and major axis and the orbit inclination.
    The matrix is calculated by :math:`H = T.T^T` where the
    matrix T is constructed using the eigenvector corresponding
    to the natural frequency of interest:

    .. math::

       \begin{eqnarray}
          \begin{bmatrix}
          u(t)\\
          v(t)
          \end{bmatrix}
          = \mathfrak{R}\Bigg(
          \begin{bmatrix}
          r_u e^{j\eta_u}\\
          r_v e^{j\eta_v}
          \end{bmatrix}\Bigg)
          e^{j\omega_i t}
          =
          \begin{bmatrix}
          r_u cos(\eta_u + \omega_i t)\\
          r_v cos(\eta_v + \omega_i t)
          \end{bmatrix}
          = {\bf T}
          \begin{bmatrix}
          cos(\omega_i t)\\
          sin(\omega_i t)
          \end{bmatrix}
       \end{eqnarray}

    Where :math:`r_u e^{j\eta_u}` e :math:`r_v e^{j\eta_v}` are the
    elements of the *i*\th eigenvector, corresponding to the node and
    natural frequency of interest (mode).

    .. math::

        {\bf T} =
        \begin{bmatrix}
        r_u cos(\eta_u) & -r_u sin(\eta_u)\\
        r_u cos(\eta_u) & -r_v sin(\eta_v)
        \end{bmatrix}


    Parameters
    ----------
    node : int
        Orbit node in the rotor.
    node_pos : float
        Orbit node position in the rotor.
    ru_e : complex
        Element in the vector corresponding to the x direction.
    rv_e : complex
        Element in the vector corresponding to the y direction.
    """

    def __init__(self, *, node, node_pos, ru_e, rv_e):
        self.node = node
        self.node_pos = node_pos
        self.ru_e = ru_e
        self.rv_e = rv_e

        (
            self.x_circle,
            self.y_circle,
            self.angle,
            self.major_x,
            self.major_y,
            self.major_angle,
            self.minor_angle,
            self.major_index,
            self.nu,
            self.nv,
            self.minor_axis,
            self.major_axis,
            self.kappa,
        ) = _init_orbit(ru_e, rv_e)  # separated call to use with numba

        self.whirl = "Forward" if self.kappa > 0 else "Backward"
        self.color = (
            tableau_colors["blue"] if self.whirl == "Forward" else tableau_colors["red"]
        )

    @check_units
    def calculate_amplitude(self, angle):
        """Calculates the amplitude for a given angle of the orbit.

        Parameters
        ----------
        angle : float, str, pint.Quantity

        Returns
        -------
        amplitude, phase : tuple
            Tuple with (amplitude, phase) value.
            The amplitude units are the same as the ru_e and rv_e used to create the orbit.
        """

        if angle == "major":
            return self.major_axis, self.major_angle
        elif angle == "minor":
            return self.minor_axis, self.minor_angle

        amp_complex = self.ru_e * np.cos(angle) + self.rv_e * np.sin(angle)
        amp_abs = np.abs(self.ru_e * np.cos(angle) + self.rv_e * np.sin(angle))
        phase = 2 * np.pi - np.mod(np.angle(amp_complex), 2 * np.pi)
        return amp_abs, phase

    def plot_orbit(self, fig=None):
        if fig is None:
            fig = go.Figure()

        xc = self.x_circle
        yc = self.y_circle

        fig.add_trace(
            go.Scatter(
                x=xc[:-10],
                y=yc[:-10],
                mode="lines",
                line=dict(color=self.color),
                name=f"node {self.node}<br>{self.whirl}",
                showlegend=False,
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[xc[0]],
                y=[yc[0]],
                mode="markers",
                marker=dict(color=self.color),
                name="node {}".format(self.node),
                showlegend=False,
            )
        )

        return fig


@njit(cache=True)
def _init_orbit(ru_e, rv_e):
    """Helper function to initialize orbit parameters for plotting.

    Parameters
    ----------
    ru_e : complex
        Element in the vector corresponding to the x direction.
    rv_e : complex
        Element in the vector corresponding to the y direction.

    Returns
    -------
    tuple
        A tuple containing (x_circle, y_circle, angle, major_x, major_y,
        major_angle, minor_angle, major_index, nu, nv, minor_axis,
        major_axis, kappa).
    """
    # data for plotting
    x_circle = np.real(ru_e * CIRCLE)
    y_circle = np.real(rv_e * CIRCLE)
    angle = np.arctan2(y_circle, x_circle)
    angle[angle < 0] = angle[angle < 0] + 2 * np.pi

    # calculate T matrix
    ru = np.absolute(ru_e)
    rv = np.absolute(rv_e)

    nu = np.angle(ru_e)
    nv = np.angle(rv_e)
    nu = nu
    nv = nv
    # fmt: off
    T = np.array([[ru * np.cos(nu), -ru * np.sin(nu)],
                  [rv * np.cos(nv), -rv * np.sin(nv)]])
    # fmt: on
    H = T @ T.T

    # H is symmetric, so eigh is used: eig returns complex arrays with
    # numpy >= 2.5, which numba cannot compare or argmax
    lam, vecs = la.eigh(H)
    # lam is the eigenvalue -> sqrt(lam) is the minor/major axis.
    # kappa encodes the relation between the axis and the precession.
    minor = np.sqrt(max(np.real(lam.min()), 0.0))
    major = np.sqrt(max(np.real(lam.max()), 0.0))

    diff = nv - nu

    # we need to evaluate if 0 < nv - nu < pi.
    if diff < -np.pi:
        diff += 2 * np.pi
    elif diff > np.pi:
        diff -= 2 * np.pi

    # if nv = nu or nv = nu + pi then the response is a straight line.
    if diff == 0 or diff == np.pi:
        kappa = 0
    # if 0 < nv - nu < pi, then a backward rotating mode exists.
    elif 0 < diff < np.pi:
        kappa = -minor / major
    else:
        kappa = minor / major

    minor_axis = np.real(minor)
    major_axis = np.real(major)
    kappa = np.real(kappa)

    major_index = np.argmax(lam)
    v = vecs[:, major_index]
    v = np.real(v)
    v = v / la.norm(v)
    # the eigenvector sign is arbitrary, so it is flipped if needed to
    # keep the major axis angle in the upper half plane [0, pi)
    if v[1] < 0 or (v[1] == 0 and v[0] < 0):
        v = -v

    major_x = major * v[0]
    major_y = major * v[1]
    major_angle = np.arctan2(major_y, major_x)
    if major_angle < 0:
        major_angle += 2 * np.pi
    minor_angle = major_angle + np.pi / 2

    return (
        x_circle,
        y_circle,
        angle,
        major_x,
        major_y,
        major_angle,
        minor_angle,
        major_index,
        nu,
        nv,
        minor_axis,
        major_axis,
        kappa,
    )


class Shape(Results):
    """Class used to construct a mode or a deflected shape from a eigen or response vector.

    Parameters
    ----------
    vector : np.array
        Complex array with the eigenvector or response vector from a forced response analysis.
        Array shape should be equal to the number of degrees of freedom of
        the complete rotor (ndof * number_of_nodes).
    nodes : list
        List of nodes number.
    nodes_pos : list
        List of nodes positions.
    shaft_elements_length : list
        List with Rotor shaft elements lengths.
    normalize : bool, optional
        If True the vector is normalized.
        Default is False.
    center_line_pos : list, optional
        Lateral position of the center line of each node (m). When the nodes lie on
        different center lines, as in a multi-rotor, the 3D plot draws each center
        line side by side, spaced by the shape amplitude.
        Default is None, which places every node on the same center line.
    """

    def __init__(
        self,
        vector,
        nodes,
        nodes_pos,
        shaft_elements_length,
        number_dof,
        normalize=False,
        center_line_pos=None,
    ):
        self.vector = vector
        self.center_line_pos = center_line_pos
        self.nodes = nodes
        self.nodes_pos = nodes_pos
        self.shaft_elements_length = shaft_elements_length
        self.normalize = normalize
        self.number_dof = number_dof
        evec = np.copy(vector)

        if self.normalize:
            modex = evec[0 :: self.number_dof]
            modey = evec[1 :: self.number_dof]
            xmax, ixmax = max(abs(modex)), np.argmax(abs(modex))
            ymax, iymax = max(abs(modey)), np.argmax(abs(modey))

            if ymax > xmax:
                evec /= modey[iymax]
            else:
                evec /= modex[ixmax]

        self._evec = evec
        self.orbits = None
        self.whirl = None
        self.color = None
        self.xn = None
        self.yn = None
        self.zn = None
        self.major_axis = None
        self.node_offsets = np.zeros(len(nodes_pos))
        self.center_line_offsets = np.zeros(1)
        self._classify()

        if number_dof > 3:
            self._calculate()

    def _classify(self):
        """Classify the mode type.

        Classifies the mode type as Lateral, Axial, or Torsional based on the
        predominant degree of freedom in the eigenvector.
        """
        self.mode_type = "Lateral"

        if self.number_dof == 6:
            size = len(self.vector)

            norm_vec = abs(self.vector) / la.norm(abs(self.vector))
            nonzero_dofs = np.where(norm_vec > 0.08)[0]

            dofs_count = [
                sum(np.isin(np.arange(i, size, self.number_dof), nonzero_dofs))
                for i in range(self.number_dof)
            ]

            axial_percent = dofs_count[2] / sum(dofs_count)
            torsional_percent = dofs_count[5] / sum(dofs_count)

            if axial_percent > 0.9:
                self.mode_type = "Axial"
                self.color = tableau_colors["orange"]

            elif torsional_percent > 0.9:
                self.mode_type = "Torsional"
                self.color = tableau_colors["green"]

        elif self.number_dof == 1:
            self.mode_type = "Torsional"
            self.color = tableau_colors["green"]

    def _calculate_orbits(self):
        """Calculate orbits for each node in the shape."""
        orbits = []
        whirl = []

        for node, node_pos in zip(self.nodes, self.nodes_pos, strict=True):
            ru_e, rv_e = self._evec[self.number_dof * node : self.number_dof * node + 2]
            orbit = Orbit(node=node, node_pos=node_pos, ru_e=ru_e, rv_e=rv_e)
            orbits.append(orbit)
            whirl.append(orbit.whirl)

        self.orbits = orbits
        # check shape whirl
        if all(w == "Forward" for w in whirl):
            self.whirl = "Forward"
            self.color = tableau_colors["blue"]
        elif all(w == "Backward" for w in whirl):
            self.whirl = "Backward"
            self.color = tableau_colors["red"]
        else:
            self.whirl = "Mixed"
            self.color = tableau_colors["gray"]

    def _calculate(self):
        """Calculate shape data for plotting.

        Includes calculation of orbits and node positions for visualization.
        """
        if self.mode_type == "Lateral":
            evec = self._evec
            nodes = self.nodes
            shaft_elements_length = self.shaft_elements_length
            nodes_pos = self.nodes_pos
            num_dof = self.number_dof

            # calculate each orbit
            self._calculate_orbits()

            # plot lines
            nn = 5  # number of points in each line between nodes
            zeta = np.linspace(0, 1, nn)
            onn = np.ones_like(zeta)

            zeta = zeta.reshape(nn, 1)
            onn = onn.reshape(nn, 1)

            shape = nn * len(shaft_elements_length)

            xn = np.zeros(shape)
            yn = np.zeros(shape)
            xn_complex = np.zeros(shape, dtype=np.complex128)
            yn_complex = np.zeros(shape, dtype=np.complex128)
            zn = np.zeros(shape)
            major = np.zeros(shape)
            major_x = np.zeros(shape)
            major_y = np.zeros(shape)
            major_angle = np.zeros(shape)
            x0 = np.zeros(shape)
            y0 = np.zeros(shape)
            angle_0 = np.zeros(shape)

            N1 = onn - 3 * zeta**2 + 2 * zeta**3
            N2 = zeta - 2 * zeta**2 + zeta**3
            N3 = 3 * zeta**2 - 2 * zeta**3
            N4 = -(zeta**2) + zeta**3

            n_div, get_node_index, _ = self._fix_mode_shape_intersections()

            if self.center_line_pos is None:
                center_line_rank = np.zeros(len(nodes_pos), dtype=int)
            else:
                center_line_rank = np.unique(
                    np.round(self.center_line_pos, 9), return_inverse=True
                )[1]
            point_rank = np.zeros(shape, dtype=int)

            n0 = 0
            e0 = 0
            k = 0
            for j in range(n_div):
                n1 = get_node_index(j)
                e1 = n1 - (j + 1)

                for Le, n in zip(
                    shaft_elements_length[e0:e1], nodes[n0:n1], strict=False
                ):
                    node_pos = nodes_pos[n]
                    Nx = np.hstack((N1, Le * N2, N3, Le * N4))
                    Ny = np.hstack((N1, -Le * N2, N3, -Le * N4))

                    ind = num_dof * n
                    xx = [
                        ind + 0,
                        ind + int(num_dof / 2) + 1,
                        ind + num_dof + 0,
                        ind + int(3 * num_dof / 2) + 1,
                    ]
                    yy = [
                        ind + 1,
                        ind + int(num_dof / 2) + 0,
                        ind + num_dof + 1,
                        ind + int(3 * num_dof / 2) + 0,
                    ]

                    pos0 = nn * k
                    pos1 = nn * (k + 1)

                    xn[pos0:pos1] = Nx @ evec[xx].real
                    yn[pos0:pos1] = Ny @ evec[yy].real
                    zn[pos0:pos1] = (node_pos * onn + Le * zeta).reshape(nn)
                    point_rank[pos0:pos1] = center_line_rank[n]

                    # major axes calculation
                    xn_complex[pos0:pos1] = Nx @ evec[xx]
                    yn_complex[pos0:pos1] = Ny @ evec[yy]

                    k += 1
                    for i in range(pos0, pos1):
                        orb = Orbit(
                            node=0, node_pos=0, ru_e=xn_complex[i], rv_e=yn_complex[i]
                        )

                        major[i] = orb.major_axis
                        major_x[i] = orb.major_x
                        major_y[i] = orb.major_y
                        major_angle[i] = orb.major_angle

                        x0[i] = orb.x_circle[0]
                        y0[i] = orb.y_circle[0]
                        angle_0[i] = orb.angle[0]

                n0 = n1
                e0 = e1

            spacing = 6 * np.max(major)
            reference = center_line_rank[0] * spacing
            self.center_line_offsets = (
                np.arange(center_line_rank.max() + 1) * spacing - reference
            )
            self.node_offsets = center_line_rank * spacing - reference
            self.yc_n = point_rank * spacing - reference
            self.xn = xn
            self.yn = yn
            self.zn = zn
            self.major_axis = major
            self.major_x = major_x
            self.major_y = major_y
            self.major_angle = major_angle
            self.x0 = x0
            self.y0 = y0
            self.angle_0 = angle_0

        else:
            self.whirl = "None"

    def plot_orbit(self, nodes=None, fig=None):
        """Plot orbits.

        Orbits are only available for lateral modes. For torsional and axial
        modes a warning is issued and a figure with an annotation explaining
        that the mode has no orbit is returned.

        Parameters
        ----------
        nodes : list, optional
            List with nodes for which the orbits will be plotted.
            Default is None, which plots the orbits of all nodes.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        # only perform calculation if necessary
        if fig is None:
            fig = go.Figure()

        if self.orbits is None:
            warn(
                f"This is a {self.mode_type.lower()} mode and has no orbit. "
                "Orbits are only available for lateral modes."
            )
            fig.add_annotation(
                text=f"{self.mode_type} mode has no orbit.",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
            )
            return fig

        if nodes is None:
            nodes = self.nodes

        selected_orbits = [orbit for orbit in self.orbits if orbit.node in nodes]

        for orbit in selected_orbits:
            fig = orbit.plot_orbit(fig=fig)

        return fig

    def _fix_mode_shape_intersections(self):
        """This function is used to fix the mode shape plot, especially for multi rotors
        for which the mode curves of each rotor may intersect"""
        nodes_pos = np.array(self.nodes_pos)

        intersecting_nodes = np.where(nodes_pos[:-1] >= nodes_pos[1:])[0] + 1
        n_plot = len(intersecting_nodes) + 1

        get_node_index = lambda i: (
            intersecting_nodes[i] if i + 1 < n_plot else len(nodes_pos)
        )

        symbols = [
            "circle",
            "square",
            "diamond",
            "circle-open",
            "square-open",
            "diamond-open",
        ]

        get_plot_mode = lambda i: (
            dict(mode="lines+markers", marker=dict(symbol=symbols[i % len(symbols)]))
            if n_plot > 1
            else dict()
        )

        return n_plot, get_node_index, get_plot_mode

    def _plot_axial(
        self, plot_dimension=None, animation=False, length_units="m", fig=None
    ):
        """Plot axial mode shape.

        Parameters
        ----------
        plot_dimension : int, optional
            Dimension of the plot (2 or 3).
        animation : bool, optional
            If True, creates an animated plot.
            Default is False.
        length_units : str, optional
            Length units for the plot.
            Default is 'm'.
        fig : plotly.graph_objects.Figure, optional
            Plotly figure object to add the plot to.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The figure object with the axial plot.
        """
        if fig is None:
            fig = go.Figure()

        size = len(self.vector)
        axial_dofs = np.arange(2, size, self.number_dof)

        rel_disp = np.abs(self.vector[axial_dofs]) * np.sign(
            np.angle(self.vector[axial_dofs])
        )
        rel_disp /= max(np.abs(rel_disp))

        nodes_pos = Q_(self.nodes_pos, "m").to(length_units).m

        n_plot, get_node_index, get_plot_mode = self._fix_mode_shape_intersections()
        showlegend = n_plot > 1

        if plot_dimension == 2:
            # Plot 2d
            n0 = 0
            for i in range(n_plot):
                n1 = get_node_index(i)

                legend_name = f"Rotor {i + 1}"

                fig.add_trace(
                    go.Scatter(
                        x=nodes_pos[n0:n1],
                        y=rel_disp[n0:n1],
                        line=dict(color=self.color),
                        hovertemplate=(f"Relative angle: %{{y:.2f}}<extra></extra>"),
                        name=legend_name,
                        legendgroup=legend_name,
                        showlegend=showlegend,
                        **get_plot_mode(i),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[nodes_pos[n0], nodes_pos[n0]],
                        y=[0, rel_disp[n0]],
                        mode="lines",
                        line=dict(color=self.color, dash="dash"),
                        legendgroup=legend_name,
                        showlegend=False,
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[nodes_pos[n1 - 1], nodes_pos[n1 - 1]],
                        y=[0, rel_disp[n1 - 1]],
                        mode="lines",
                        line=dict(color=self.color, dash="dash"),
                        legendgroup=legend_name,
                        showlegend=False,
                    )
                )

                n0 = n1

            fig.add_trace(
                go.Scatter(
                    x=nodes_pos,
                    y=nodes_pos * 0,
                    mode="lines",
                    line=dict(color="black", dash="dashdot"),
                    name="centerline",
                    hoverinfo="none",
                    showlegend=False,
                )
            )

            fig.update_yaxes(title_text="Relative Displacement", range=[-1, 1])
            fig.update_xaxes(title_text=f"Rotor Length ({length_units})")

            return fig

        # Plot 3d
        variation = np.concatenate(
            [
                np.linspace(1, 0, 5),
                np.linspace(0, -1, 5),
                np.linspace(-1, 0, 5),
                np.linspace(0, 1, 5),
            ]
        )
        variation *= 0.5

        frames = []
        initial_state = []
        for j, var in enumerate(variation):
            zt = np.array(nodes_pos) + rel_disp * var
            node_data = []

            n0 = 0
            for i in range(n_plot):
                xn = []

                n1 = get_node_index(i)

                legend_name = f"Rotor {i + 1}"

                for n in range(n0, n1):
                    node_data.append(
                        go.Scatter3d(
                            y=[nodes_pos[n], zt[n]],
                            x=[0, 0],
                            z=[0, 1],
                            mode="lines",
                            line=dict(width=2, color=self.color),
                            name=f"Node {self.nodes[n]}",
                            hovertemplate=(
                                f"Original position: {nodes_pos[n]:.2f} {length_units}<br>"
                                + f"Relative displacement: {rel_disp[n]:.2f}"
                            ),
                            legendgroup=legend_name,
                            showlegend=False,
                        )
                    )
                    xn.append(zt[n])

                n0 = n1

                plot_mode = dict(
                    mode="lines+markers", marker=dict(size=3, symbol="circle")
                )

                try:
                    plot_mode["marker"]["symbol"] = get_plot_mode(i)["marker"]["symbol"]
                except KeyError:
                    pass

                node_data.append(
                    go.Scatter3d(
                        y=xn,
                        x=np.zeros(len(nodes_pos)),
                        z=np.ones(len(nodes_pos)),
                        line=dict(width=2, color=self.color),
                        hoverinfo="none",
                        name=legend_name,
                        legendgroup=legend_name,
                        showlegend=showlegend,
                        **plot_mode,
                    )
                )

            frames.append(go.Frame(data=node_data))

            if j == 0:
                initial_state = node_data

        original = [
            go.Scatter3d(
                y=nodes_pos,
                x=nodes_pos * 0,
                z=nodes_pos * 0,
                mode="markers",
                marker=dict(size=3, color=tableau_colors["gray"]),
                showlegend=False,
                name="Axial mode",
                hoverinfo="none",
            )
        ]

        # Center line
        min_pos = min(nodes_pos) - 0.15 * abs(max(nodes_pos) - min(nodes_pos))
        max_pos = max(nodes_pos) + 0.15 * abs(max(nodes_pos) - min(nodes_pos))
        center_line = [
            go.Scatter3d(
                y=[min_pos, max_pos],
                x=[0, 0],
                z=[0, 0],
                mode="lines",
                line=dict(color="black", dash="dashdot"),
                hoverinfo="none",
                showlegend=False,
            ),
        ]

        fig.add_traces(data=[*initial_state, *original, *center_line])

        fig.update_layout(
            scene=dict(
                xaxis=dict(showticklabels=False),
                zaxis=dict(showticklabels=False),
            )
        )

        if plot_dimension == 3 and not animation:
            return fig

        fig.update(
            layout=dict(
                updatemenus=[
                    dict(
                        type="buttons",
                        buttons=[
                            dict(
                                args=[
                                    None,
                                    dict(
                                        frame=dict(duration=100, redraw=True),
                                        mode="immediate",
                                    ),
                                ],
                                label="Play",
                                method="animate",
                            ),
                            dict(
                                args=[
                                    [None],
                                    dict(
                                        frame=dict(duration=0, redraw=False),
                                        mode="immediate",
                                    ),
                                ],
                                label="Pause",
                                method="animate",
                            ),
                        ],
                        x=0.05,
                        y=0.25,
                    )
                ]
            ),
            frames=frames,
        )

        return fig

    def _plot_torsional(
        self, plot_dimension=None, animation=False, length_units="m", fig=None
    ):
        """Plot torsional mode shape.

        Parameters
        ----------
        plot_dimension : int, optional
            Dimension of the plot (2 or 3).
        animation : bool, optional
            If True, creates an animated plot.
            Default is False.
        length_units : str, optional
            Length units for the plot.
            Default is 'm'.
        fig : plotly.graph_objects.Figure, optional
            Plotly figure object to add the plot to.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The figure object with the torsional plot.
        """
        if fig is None:
            fig = go.Figure()

        size = len(self.vector)
        torsional_dofs = np.arange(5, size, self.number_dof)

        if self.number_dof == 1:
            torsional_dofs = np.arange(0, size, self.number_dof)

        theta = np.abs(self.vector[torsional_dofs]) * np.angle(
            self.vector[torsional_dofs]
        )
        theta /= max(np.abs(theta))

        nodes_pos = Q_(self.nodes_pos, "m").to(length_units).m

        n_plot, get_node_index, get_plot_mode = self._fix_mode_shape_intersections()
        showlegend = n_plot > 1

        if plot_dimension == 2:
            # Plot 2d
            n0 = 0
            for i in range(n_plot):
                n1 = get_node_index(i)

                legend_name = f"Rotor {i + 1}"

                fig.add_trace(
                    go.Scatter(
                        x=nodes_pos[n0:n1],
                        y=theta[n0:n1],
                        line=dict(color=self.color),
                        hovertemplate=(f"Relative angle: %{{y:.2f}}<extra></extra>"),
                        name=legend_name,
                        legendgroup=legend_name,
                        showlegend=showlegend,
                        **get_plot_mode(i),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[nodes_pos[n0], nodes_pos[n0]],
                        y=[0, theta[n0]],
                        mode="lines",
                        line=dict(color=self.color, dash="dash"),
                        legendgroup=legend_name,
                        showlegend=False,
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[nodes_pos[n1 - 1], nodes_pos[n1 - 1]],
                        y=[0, theta[n1 - 1]],
                        mode="lines",
                        line=dict(color=self.color, dash="dash"),
                        legendgroup=legend_name,
                        showlegend=False,
                    )
                )

                n0 = n1

            fig.add_trace(
                go.Scatter(
                    x=nodes_pos,
                    y=nodes_pos * 0,
                    mode="lines",
                    line=dict(color="black", dash="dashdot"),
                    name="centerline",
                    hoverinfo="none",
                    showlegend=False,
                )
            )

            fig.update_yaxes(title_text="Relative Angle", range=[-1, 1])
            fig.update_xaxes(title_text=f"Rotor Length ({length_units})")

            return fig

        # Plot 3d
        variation = np.concatenate(
            [
                np.linspace(1, 0, 5),
                np.linspace(0, -1, 5),
                np.linspace(-1, 0, 5),
                np.linspace(0, 1, 5),
            ]
        )

        xt = np.zeros((len(variation), len(theta)))
        yt = np.zeros((len(variation), len(theta)))

        for i, var in enumerate(variation):
            theta_i = theta * var
            xt[i, :] = np.cos(theta_i)
            yt[i, :] = np.sin(theta_i)

        frames = []
        initial_state = []
        for j in range(len(variation)):
            node_data = []

            n0 = 0
            for i in range(n_plot):
                xn = []
                yn = []
                zn = []

                n1 = get_node_index(i)

                legend_name = f"Rotor {i + 1}"

                for n in range(n0, n1):
                    node_data.append(
                        go.Scatter3d(
                            y=[nodes_pos[n], nodes_pos[n]],
                            x=[0, xt[j, n]],
                            z=[0, yt[j, n]],
                            mode="lines",
                            line=dict(width=2, color=self.color),
                            name=f"Node {self.nodes[n]}",
                            hovertemplate=(
                                "Nodal position: %{y:.2f}<br>"
                                + "X - Displacement: %{x:.2e}<br>"
                                + "Y - Displacement: %{z:.2e}<br>"
                                + f"Relative angle: {theta[n]:.2f}"
                            ),
                            legendgroup=legend_name,
                            showlegend=False,
                        )
                    )
                    xn.append(nodes_pos[n])
                    yn.append(xt[j, n])
                    zn.append(yt[j, n])

                n0 = n1

                plot_mode = dict(
                    mode="lines+markers", marker=dict(size=3, symbol="circle")
                )

                try:
                    plot_mode["marker"]["symbol"] = get_plot_mode(i)["marker"]["symbol"]
                except KeyError:
                    pass

                node_data.append(
                    go.Scatter3d(
                        y=xn,
                        x=yn,
                        z=zn,
                        line=dict(width=2, color=self.color),
                        hoverinfo="none",
                        name=legend_name,
                        legendgroup=legend_name,
                        showlegend=showlegend,
                        **plot_mode,
                    )
                )

            frames.append(go.Frame(data=node_data))

            if j == 0:
                initial_state = node_data

        # Center line
        min_pos = min(nodes_pos) - 0.15 * abs(max(nodes_pos) - min(nodes_pos))
        max_pos = max(nodes_pos) + 0.15 * abs(max(nodes_pos) - min(nodes_pos))
        center_line = [
            go.Scatter3d(
                y=[min_pos, max_pos],
                x=[0, 0],
                z=[0, 0],
                mode="lines",
                line=dict(color="black", dash="dashdot"),
                hoverinfo="none",
                showlegend=False,
            ),
        ]

        fig.add_traces(data=[*initial_state, *center_line])

        if plot_dimension == 3 and not animation:
            return fig

        fig.update(
            layout=dict(
                updatemenus=[
                    dict(
                        type="buttons",
                        buttons=[
                            dict(
                                args=[
                                    None,
                                    dict(
                                        frame=dict(duration=50, redraw=True),
                                        mode="immediate",
                                    ),
                                ],
                                label="Play",
                                method="animate",
                            ),
                            dict(
                                args=[
                                    [None],
                                    dict(
                                        frame=dict(duration=0, redraw=False),
                                        mode="immediate",
                                    ),
                                ],
                                label="Pause",
                                method="animate",
                            ),
                        ],
                        x=0.05,
                        y=0.25,
                    )
                ]
            ),
            frames=frames,
        )

        return fig

    def plot_2d(
        self, orientation="major", length_units="m", phase_units="rad", fig=None
    ):
        """Rotor shape 2d plot.

        Parameters
        ----------
        orientation : str, optional
            Orientation can be 'major', 'x' or 'y'.
            Default is 'major' to display the major axis.
        length_units : str, optional
            length units.
            Default is 'm'.
        phase_units : str, optional
            Phase units.
            Default is "rad"
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        if fig is None:
            fig = go.Figure()

        if self.mode_type == "Torsional":
            self._plot_torsional(plot_dimension=2, length_units=length_units, fig=fig)

        elif self.mode_type == "Axial":
            self._plot_axial(plot_dimension=2, length_units=length_units, fig=fig)

        else:
            nodes_pos = Q_(self.nodes_pos, "m").to(length_units).m
            zn = self.zn.copy()

            if orientation == "major":
                values = self.major_axis.copy()
            elif orientation == "x":
                values = self.x0.copy()
            elif orientation == "y":
                values = self.y0.copy()
            else:
                raise ValueError(f"Invalid orientation {orientation}.")

            n_plot, get_node_index, get_plot_mode = self._fix_mode_shape_intersections()
            aux = len(zn) // len(self.shaft_elements_length)
            showlegend = n_plot > 1

            n0 = 0
            for i in range(n_plot):
                n1 = (get_node_index(i) - (i + 1)) * aux

                legend_name = f"Rotor {i + 1}"

                fig.add_trace(
                    go.Scatter(
                        x=Q_(zn[n0:n1], "m").to(length_units).m,
                        y=values[n0:n1],
                        line=dict(color=self.color),
                        customdata=Q_(self.angle_0[n0:n1], "rad").to(phase_units).m,
                        hovertemplate=(
                            f"Displacement: %{{y:.2e}}<br>"
                            + f"Angle {phase_units}: %{{customdata:.2f}}"
                        ),
                        name=f"{orientation}",
                        legendgrouptitle=dict(text=legend_name),
                        legendgroup=legend_name,
                        showlegend=showlegend,
                        **get_plot_mode(i),
                    ),
                )
                fig.add_trace(
                    go.Scatter(
                        x=[zn[n0], zn[n0]],
                        y=[0, values[n0]],
                        mode="lines",
                        line=dict(color=self.color, dash="dash"),
                        legendgroup=legend_name,
                        showlegend=False,
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[zn[n1 - 1], zn[n1 - 1]],
                        y=[0, values[n1 - 1]],
                        mode="lines",
                        line=dict(color=self.color, dash="dash"),
                        legendgroup=legend_name,
                        showlegend=False,
                    )
                )

                n0 = n1

            # plot center line
            fig.add_trace(
                go.Scatter(
                    x=nodes_pos,
                    y=np.zeros(len(nodes_pos)),
                    mode="lines",
                    line=dict(color="black", dash="dashdot"),
                    name="centerline",
                    hoverinfo="none",
                    showlegend=False,
                )
            )

            fig.update_xaxes(title_text=f"Rotor Length ({length_units})")
            fig.update_yaxes(title_text="Relative Displacement")

        return fig

    def _plot_orbits(
        self, animation=False, length_units="m", phase_units="rad", fig=None
    ):
        """Plot orbits in 3D.

        Parameters
        ----------
        animation : bool, optional
            If True, creates an animated plot.
            Default is False.
        length_units : str, optional
            Length units for the plot.
            Default is 'm'.
        phase_units : str, optional
            Phase units for the plot.
            Default is 'rad'.
        fig : plotly.graph_objects.Figure, optional
            Plotly figure object to add the plot to.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The figure object with the orbits plot.
        """
        if fig is None:
            fig = go.Figure()

        xn = self.xn.copy()
        yn = self.yn.copy()
        zn = self.zn.copy()
        zn = Q_(zn, "m").to(length_units).m

        frames = []
        initial_state = []
        fixed_lines = []

        ntimes = 4  # number of times to animate
        step = 20  # step interval for showing orbit marker
        orbit_len = len(self.orbits[0].x_circle)
        orbit_range = np.tile(np.arange(0, orbit_len, step), ntimes)

        # plot orbits
        for n, i in enumerate(orbit_range):
            orbit_data = []
            first_orbit = True

            if n < orbit_len / step:
                j = np.arange(max(i - orbit_len, 0), i)
            else:
                j = np.arange(i - orbit_len, i)

            for orbit in self.orbits:
                zc_pos = np.repeat(orbit.node_pos, len(orbit.x_circle))
                zc_pos = Q_(zc_pos, "m").to(length_units).m
                offset = self.node_offsets[orbit.node]
                y_circle = orbit.y_circle + offset

                # add orbit point
                orbit_data.append(
                    go.Scatter3d(
                        y=[zc_pos[i]],
                        x=[orbit.x_circle[i]],
                        z=[y_circle[i]],
                        customdata=[orbit.y_circle[i]],
                        mode="markers",
                        marker=dict(color=orbit.color),
                        name="node {}".format(orbit.node),
                        showlegend=False,
                        hovertemplate=(
                            "Nodal Position: %{y:.2f}<br>"
                            + "X - Amplitude: %{x:.2e}<br>"
                            + "Y - Amplitude: %{customdata:.2e}"
                        ),
                    )
                )

                if n > 0:
                    orbit_data.append(
                        go.Scatter3d(
                            y=zc_pos[j],
                            x=orbit.x_circle[j],
                            z=y_circle[j],
                            customdata=orbit.y_circle[j],
                            mode="lines",
                            line=dict(color=orbit.color, dash="dashdot"),
                            name="node {}".format(orbit.node),
                            showlegend=False,
                            hovertemplate=(
                                "Nodal Position: %{y:.2f}<br>"
                                + "X - Amplitude: %{x:.2e}<br>"
                                + "Y - Amplitude: %{customdata:.2e}"
                            ),
                        )
                    )

                if n == 0:
                    orbit_data.append(
                        go.Scatter3d(
                            y=zc_pos,
                            x=orbit.x_circle,
                            z=y_circle,
                            customdata=orbit.y_circle,
                            mode="lines",
                            line=dict(color=orbit.color),
                            name="node {}".format(orbit.node),
                            showlegend=False,
                            hovertemplate=(
                                "Nodal Position: %{y:.2f}<br>"
                                + "X - Amplitude: %{x:.2e}<br>"
                                + "Y - Amplitude: %{customdata:.2e}"
                            ),
                        )
                    )

                    # add orbit major axis marker
                    fixed_lines.append(
                        go.Scatter3d(
                            y=[zc_pos[0]],
                            x=[orbit.major_x],
                            z=[orbit.major_y + offset],
                            mode="markers",
                            marker=dict(
                                color="black", symbol="cross", size=4, line_width=2
                            ),
                            name="Major axis",
                            showlegend=first_orbit,
                            legendgroup="major_axis",
                            customdata=np.array(
                                [
                                    orbit.major_axis,
                                    Q_(orbit.major_angle, "rad").to(phase_units).m,
                                ]
                            ).reshape(1, 2),
                            hovertemplate=(
                                "Nodal Position: %{y:.2f}<br>"
                                + "Major axis: %{customdata[0]:.2e}<br>"
                                + "Angle: %{customdata[1]:.2f}"
                            ),
                        )
                    )
                    first_orbit = False

            frames.append(go.Frame(data=orbit_data))

            if n == 0:
                initial_state = orbit_data

        n_plot, get_node_index, _ = self._fix_mode_shape_intersections()
        aux = len(zn) // len(self.shaft_elements_length)

        n0 = 0
        for i in range(n_plot):
            n1 = (get_node_index(i) - (i + 1)) * aux

            # plot line connecting orbits starting points
            fixed_lines.append(
                go.Scatter3d(
                    y=zn[n0:n1],
                    x=xn[n0:n1],
                    z=yn[n0:n1] + self.yc_n[n0:n1],
                    mode="lines",
                    line=dict(color="black", dash="dash"),
                    name="mode shape",
                    showlegend=False,
                )
            )

            # plot major axis line
            fixed_lines.append(
                go.Scatter3d(
                    y=zn[n0:n1],
                    x=self.major_x[n0:n1],
                    z=self.major_y[n0:n1] + self.yc_n[n0:n1],
                    mode="lines",
                    line=dict(color="black", dash="dashdot"),
                    hoverinfo="none",
                    legendgroup="major_axis",
                    showlegend=False,
                ),
            )

            n0 = n1

        # plot center line
        min_pos = min(zn) - 0.15 * abs(max(zn) - min(zn))
        max_pos = max(zn) + 0.15 * abs(max(zn) - min(zn))
        for offset in self.center_line_offsets:
            fixed_lines.append(
                go.Scatter3d(
                    y=[min_pos, max_pos],
                    x=[0, 0],
                    z=[offset, offset],
                    mode="lines",
                    line=dict(color="black", dash="dashdot"),
                    hoverinfo="none",
                    showlegend=False,
                ),
            )

        fig.add_traces(data=[*initial_state, *fixed_lines])

        if not animation:
            return fig

        fig.update(
            layout=dict(
                updatemenus=[
                    dict(
                        type="buttons",
                        buttons=[
                            dict(
                                args=[
                                    None,
                                    dict(
                                        frame=dict(duration=50, redraw=True),
                                        mode="immediate",
                                    ),
                                ],
                                label="Play",
                                method="animate",
                            ),
                            dict(
                                args=[
                                    [None],
                                    dict(
                                        frame=dict(duration=0, redraw=False),
                                        mode="immediate",
                                    ),
                                ],
                                label="Pause",
                                method="animate",
                            ),
                        ],
                        x=0.05,
                        y=0.25,
                    )
                ]
            ),
            frames=frames,
        )

        return fig

    def _axes_indicator_3d(self, fig, length_units, half_range):
        """Draw the rotor frame triad in a 3-D shape plot.

        Shape plots lay the scene out as a rotation of the rotor frame (see
        :py:meth:`plot_3d`): rotor x on the scene x axis, which runs
        reversed, the rotor length on the scene y axis and rotor y on the
        scene z axis. The triad sits on the rotor axis at z = 0 (or at the
        first node when the rotor does not start there) and has a legend
        entry which toggles it.

        Parameters
        ----------
        fig : plotly.graph_objects.Figure
            The figure object with the shape plot.
        length_units : str
            Length units of the scene y axis.
        half_range : float
            Half extent of the displacement axes.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The figure object with the triad.
        """
        nodes_pos = Q_(self.nodes_pos, "m").to(length_units).m
        length = max(np.max(nodes_pos) - np.min(nodes_pos), 1e-12)
        z0 = 0.0 if np.min(nodes_pos) <= 0.0 <= np.max(nodes_pos) else np.min(nodes_pos)
        aspect = SHAPE_3D_ASPECT
        return axes_indicator_3d(
            fig,
            origin=dict(x=0.0, y=z0, z=0.0),
            size=0.15,
            scales=dict(
                x=2 * half_range / aspect["x"],
                y=length / aspect["y"],
                z=2 * half_range / aspect["z"],
            ),
            scene_axes={"x": "x", "y": "z", "z": "y"},
        )

    def plot_3d(
        self,
        length_units="m",
        phase_units="rad",
        animation=False,
        fig=None,
        **kwargs,
    ):
        if fig is None:
            fig = go.Figure()

        if self.mode_type == "Torsional":
            fig = self._plot_torsional(
                plot_dimension=3,
                animation=animation,
                length_units=length_units,
                fig=fig,
            )

        elif self.mode_type == "Axial":
            fig = self._plot_axial(
                plot_dimension=3,
                animation=animation,
                length_units=length_units,
                fig=fig,
            )

        else:
            fig = self._plot_orbits(
                animation=animation,
                length_units=length_units,
                phase_units=phase_units,
                fig=fig,
            )

        # the scene is a rotation of the rotor frame, never a mirror: rotor x
        # runs on the scene x axis, reversed, the rotor length on the scene y
        # axis and rotor y on the scene z axis. Laid out this way, plotly's
        # own default camera, which the modebar "reset camera to default"
        # returns to, shows node 0 at the far left with the shaft receding
        # to the right and y up
        fig.update_layout(
            scene=dict(
                aspectratio=SHAPE_3D_ASPECT,
            ),
            **kwargs,
        )

        return fig


class CriticalSpeedResults(Results):
    """Class used to store results from run_critical_speed() method.

    Parameters
    ----------
    _wn : array
        Undamped critical speeds array.
    _wd : array
        Damped critical speeds array.
    log_dec : array
        Logarithmic decrement for each critical speed.
    damping_ratio : array
        Damping ratio for each critical speed.
    whirl_direction : array
        Whirl direction for each critical speed. Can be forward, backward or mixed.
    """

    def __init__(self, _wn, _wd, log_dec, damping_ratio, whirl_direction):
        self._wn = _wn
        self._wd = _wd
        self.log_dec = log_dec
        self.damping_ratio = damping_ratio
        self.whirl_direction = whirl_direction

    def wn(self, frequency_units="rad/s"):
        """Convert units for undamped critical speeds.

        Parameters
        ----------
        frequency_units : str, optional
            Critical speeds units.
            Default is rad/s

        Returns
        -------
        wn : array
            Undamped critical speeds array.
        """
        return Q_(self.__dict__["_wn"], "rad/s").to(frequency_units).m

    def wd(self, frequency_units="rad/s"):
        """Convert units for damped critical speeds.

        Parameters
        ----------
        frequency_units : str, optional
            Critical speeds units.
            Default is rad/s

        Returns
        -------
        wd : array
            Undamped critical speeds array.
        """
        return Q_(self.__dict__["_wd"], "rad/s").to(frequency_units).m


class ModalResults(Results):
    """Class used to store results and provide plots for Modal Analysis.

    Two options for plotting are available: plot_mode3D (mode shape 3D view)
    and plot_mode2D (mode shape 2D view). The user chooses between them using
    the respective methods.

    Parameters
    ----------
    speed : float
        Rotor speed.
    evalues : array
        Eigenvalues array.
    evectors : array
        Eigenvectors array.
    wn : array
        Undamped natural frequencies array.
    wd : array
        Damped natural frequencies array.
    log_dec : array
        Logarithmic decrement for each mode.
    damping_ratio : array
        Damping ratio for each mode.
    ndof : int
        Number of degrees of freedom.
    nodes : list
        List of nodes number.
    nodes_pos : list
        List of nodes positions.
    shaft_elements_length : list
        List with Rotor shaft elements lengths.
    number_dof : int
        Number of degrees of freedom per node.
    whirl_frequency : array, optional
        Whirl (excitation) frequency at which the frequency-dependent
        coefficients were evaluated for each mode. Default is the rotor
        speed for every mode (synchronous coefficients).
    """

    def __init__(
        self,
        speed,
        evalues,
        evectors,
        wn,
        wd,
        damping_ratio,
        log_dec,
        ndof,
        nodes,
        nodes_pos,
        shaft_elements_length,
        number_dof,
        whirl_frequency=None,
    ):
        self.speed = speed
        self.evalues = evalues
        self.evectors = evectors
        self.wn = wn
        self.wd = wd
        self.damping_ratio = damping_ratio
        self.log_dec = log_dec
        self.ndof = ndof
        self.nodes = nodes
        self.nodes_pos = nodes_pos
        self.shaft_elements_length = shaft_elements_length
        self.number_dof = number_dof
        if whirl_frequency is None:
            whirl_frequency = np.full(len(wd), float(speed))
        self.whirl_frequency = np.asarray(whirl_frequency, dtype=np.float64)
        self.update_mode_shapes()

    def update_mode_shapes(self):
        """Update mode shapes based on eigenvectors."""
        self.modes = self.evectors[: self.ndof]
        self.shapes = []
        for mode in range(len(self.wn)):
            self.shapes.append(
                Shape(
                    vector=self.modes[:, mode],
                    nodes=self.nodes,
                    nodes_pos=self.nodes_pos,
                    shaft_elements_length=self.shaft_elements_length,
                    normalize=True,
                    number_dof=self.number_dof,
                )
            )

    @staticmethod
    @np.vectorize
    def whirl_to_cmap(whirl):
        """Map the whirl to a value.

        Parameters
        ----------
        whirl: string
            A string indicating the whirl direction related to the kappa_mode.
            If whirl is None, it does not correspond to a Lateral mode.

        Returns
        -------
        An array with reference index for the whirl direction.
        If index is Nan, it does not correspond to a Lateral mode.

        Example
        -------
        >>> whirl = 'Backward'
        >>> whirl_to_cmap(whirl)
        array(1.)
        """
        if whirl == "Forward":
            return 0.0
        elif whirl == "Backward":
            return 1.0
        elif whirl == "Mixed":
            return 0.5
        else:
            return np.nan

    def kappa(self, node, w, wd=True):
        r"""Calculate kappa for a given node and natural frequency.

        frequency is the the index of the natural frequency of interest.
        The function calculates the orbit parameter :math:`\kappa`:

        .. math::

            \kappa = \pm \sqrt{\lambda_2 / \lambda_1}

        Where :math:`\sqrt{\lambda_1}` is the length of the semiminor axes
        and :math:`\sqrt{\lambda_2}` is the length of the semimajor axes.

        If :math:`\kappa = \pm 1`, the orbit is circular.

        If :math:`\kappa` is positive we have a forward rotating orbit
        and if it is negative we have a backward rotating orbit.

        Parameters
        ----------
        node: int
            Node for which kappa will be calculated.
        w: int
            Index corresponding to the natural frequency
            of interest.
        wd: bool
            If True, damping natural frequencies are used.

            Default is true.

        Returns
        -------
        kappa: dict
            A dictionary with values for the natural frequency,
            major axis, minor axis and kappa.
        """
        if wd:
            nat_freq = self.wd[w]
        else:
            nat_freq = self.wn[w]

        k = {
            "Frequency": nat_freq,
            "Minor axis": self.shapes[w].orbits[node].minor_axis,
            "Major axis": self.shapes[w].orbits[node].major_axis,
            "kappa": self.shapes[w].orbits[node].kappa,
        }

        return k

    def kappa_mode(self, w):
        r"""Evaluate kappa values.

        This function evaluates kappa given the index of the natural frequency
        of interest.
        Values of kappa are evaluated for each node of the
        corresponding frequency mode.

        Parameters
        ----------
        w: int
            Index corresponding to the natural frequency
            of interest.

        Returns
        -------
        kappa_mode: list
            A list with the value of kappa for each node related
            to the mode/natural frequency of interest.
        """
        kappa_mode = [orb.kappa for orb in self.shapes[w].orbits]
        return kappa_mode

    def whirl_direction(self):
        r"""Get the whirl direction for each frequency.

        Returns
        -------
        whirl_w : array
            An array of strings indicating the direction of precession related
            to the mode shape. Backward, Mixed or Forward. It can also indicate
            None if it does not correspond to a Lateral mode (e.g. Torsional or Axial).
        """
        # whirl direction/values are methods because they are expensive.
        whirl_w = [self.shapes[wd].whirl for wd in range(len(self.wd))]

        return np.array(whirl_w)

    def whirl_values(self):
        r"""Get the whirl value (0., 0.5, or 1.) for each frequency.

        Returns
        -------
        whirl_to_cmap
            0.0 - if the whirl is Forward
            0.5 - if the whirl is Mixed
            1.0 - if the whirl is Backward
            Nan - if it does not correspond to a Lateral mode
        """
        return self.whirl_to_cmap(self.whirl_direction())

    def data_mode(
        self,
        mode=None,
        frequency_units="rad/s",
        damping_parameter="log_dec",
    ):
        """Return the mode shapes in DataFrame format.

        Parameters
        ----------
        mode : int
            The n'th vibration mode
        frequency_units : str, optional
            Frequency units.
            Default is "rad/s".
        damping_parameter : str, optional
            Define which value to show for damping. We can use "log_dec" or "damping_ratio".
            Default is "log_dec".

        Returns
        -------
        df : pd.DataFrame
            DataFrame storing mode shapes data arrays.
        """
        data = {}

        damping_name = "Log. Dec."
        damping_value = self.log_dec[mode]
        if damping_parameter == "damping_ratio":
            damping_name = "Damping ratio"
            damping_value = self.damping_ratio[mode]
        data["damping_name"] = damping_name
        data["damping_value"] = damping_value

        data["wd"] = Q_(self.wd[mode], "rad/s").to(frequency_units).m
        data["wn"] = Q_(self.wn[mode], "rad/s").to(frequency_units).m
        data["speed"] = Q_(self.speed, "rad/s").to(frequency_units).m

        data[mode] = {}
        for _key, _values in self.shapes[mode].__dict__.items():
            data[mode][_key] = _values

        df = pd.DataFrame(data)

        return df

    def format_table(
        self,
        frequency_units="rad/s",
    ):
        """Return natural frequencies and damping ratios of modes in table format

        Parameters
        ----------
        frequency_units : str, optional
            Frequency units.
            Default is "rad/s".

        Returns
        -------
        table : PrettyTable object
            Table object with natural frequencies and damping ratios of modes.
        """

        wn = Q_(self.wn, "rad/s").to(frequency_units).m
        wd = Q_(self.wd, "rad/s").to(frequency_units).m
        damping_ratio = self.damping_ratio
        log_dec = self.log_dec

        headers = [
            "Mode",
            f"Undamped natural frequencies [{frequency_units}]",
            f"Damped natural frequencies [{frequency_units}]",
            "Damping ratio",
            "Logarithmic decrement",
        ]

        table = PrettyTable()
        table.field_names = headers
        for row in zip(range(len(wn)), wn, wd, damping_ratio, log_dec, strict=True):
            table.add_row(row)

        return table

    def plot_mode_3d(
        self,
        mode=None,
        frequency_type="wd",
        title=None,
        length_units="m",
        phase_units="rad",
        frequency_units="rad/s",
        damping_parameter="log_dec",
        animation=False,
        fig=None,
        **kwargs,
    ):
        """Plot (3D view) the mode shapes.

        Parameters
        ----------
        mode : int
            The n'th vibration mode
            Default is None
        frequency_type : str, optional
            "wd" calculates the map for the damped natural frequencies.
            "wn" calculates the map for the undamped natural frequencies.
            Defaults is "wd".
        title : str, optional
            A brief title to the mode shape plot, it will be displayed above other
            relevant data in the plot area. It does not modify the figure layout from
            Plotly.
        length_units : str, optional
            length units.
            Default is 'm'.
        phase_units : str, optional
            Phase units.
            Default is "rad"
        frequency_units : str, optional
            Frequency units that will be used in the plot title.
            Default is rad/s.
        damping_parameter : str, optional
            Define which value to show for damping. We can use "log_dec" or "damping_ratio".
            Default is "log_dec".
        animation : boolean, optional
            Plot with animation.
            Default is False.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        if fig is None:
            fig = go.Figure()

        df = self.data_mode(mode, frequency_units, damping_parameter)

        damping_name = df["damping_name"].values[0]
        damping_value = df["damping_value"].values[0]

        wd = df["wd"].values
        wn = df["wn"].values
        speed = df["speed"].values

        frequency = {
            "wd": f"ω<sub>d</sub> = {wd[0]:.2f}",
            "wn": f"ω<sub>n</sub> = {wn[0]:.2f}",
            "speed": f"Speed = {speed[0]:.2f}",
        }

        shape = self.shapes[mode]
        fig = shape.plot_3d(
            length_units=length_units,
            phase_units=phase_units,
            animation=animation,
            fig=fig,
        )

        if title is None:
            title = ""

        mode_type = (
            f"whirl: {self.whirl_direction()[mode]}"
            if shape.mode_type == "Lateral"
            else f"{shape.mode_type} mode"
        )

        fig = shape._axes_indicator_3d(fig, length_units, half_range=2)

        fig.update_layout(
            margin=dict(b=60, l=40, r=40, t=60),
            scene=dict(
                xaxis=dict(
                    title=dict(text="Relative Displacement"), range=[2, -2], nticks=5
                ),
                yaxis=dict(
                    title=dict(text=f"Rotor Length ({length_units})"),
                    nticks=5,
                ),
                zaxis=dict(
                    title=dict(text="Relative Displacement"), range=[-2, 2], nticks=5
                ),
                aspectmode="manual",
                aspectratio=SHAPE_3D_ASPECT,
            ),
            legend=dict(x=0.85, y=0.95),
            title=dict(
                text=(
                    f"{title}<br>"
                    f"Mode {mode} | "
                    f"{frequency['speed']} {frequency_units} | "
                    f"{mode_type} | "
                    f"{frequency[frequency_type]} {frequency_units} | "
                    f"{damping_name} = {damping_value:.2f}"
                ),
                x=0.5,
                xanchor="center",
            ),
            **kwargs,
        )

        return fig

    def plot_mode_2d(
        self,
        mode=None,
        fig=None,
        orientation="major",
        frequency_type="wd",
        title=None,
        frequency_units="rad/s",
        damping_parameter="log_dec",
        **kwargs,
    ):
        """Plot (2D view) the mode shapes.

        Parameters
        ----------
        mode : int
            The n'th vibration mode
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        orientation : str, optional
            Orientation can be 'major', 'x' or 'y'.
            Default is 'major' to display the major axis.
        frequency_type : str, optional
            "wd" calculates the damped natural frequencies.
            "wn" calculates the undamped natural frequencies.
            Defaults is "wd".
        title : str, optional
            A brief title to the mode shape plot, it will be displayed above other
            relevant data in the plot area. It does not modify the figure layout from
            Plotly.
        frequency_units : str, optional
            Frequency units that will be used in the plot title.
            Default is rad/s.
        damping_parameter : str, optional
            Define which value to show for damping. We can use "log_dec" or "damping_ratio".
            Default is "log_dec".
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """

        df = self.data_mode(mode, frequency_units, damping_parameter)

        damping_name = df["damping_name"].values[0]
        damping_value = df["damping_value"].values[0]

        if fig is None:
            fig = go.Figure()

        wd = df["wd"].values
        wn = df["wn"].values
        speed = df["speed"].values

        frequency = {
            "wd": f"ω<sub>d</sub> = {wd[0]:.2f}",
            "wn": f"ω<sub>n</sub> = {wn[0]:.2f}",
            "speed": f"Speed = {speed[0]:.2f}",
        }

        shape = self.shapes[mode]
        fig = shape.plot_2d(fig=fig, orientation=orientation)

        if title is None:
            title = ""

        mode_type = (
            f"whirl: {self.whirl_direction()[mode]}"
            if shape.mode_type == "Lateral"
            else f"{shape.mode_type} mode"
        )

        fig.update_layout(
            title=dict(
                text=(
                    f"{title}<br>"
                    f"Mode {mode} | "
                    f"{frequency['speed']} {frequency_units} | "
                    f"{mode_type} | "
                    f"{frequency[frequency_type]} {frequency_units} | "
                    f"{damping_name} = {damping_value:.2f}"
                ),
                x=0.5,
                xanchor="center",
            ),
            **kwargs,
        )

        return fig

    def plot_orbit(
        self,
        mode=None,
        nodes=None,
        fig=None,
        **kwargs,
    ):
        """Plot (2D view) the mode shapes.

        Parameters
        ----------
        mode : int
            The n'th vibration mode
            Default is None
        nodes : int, list(ints), optional
            Int or list of ints with the nodes selected to be plotted.
            Default is None, which plots the orbits of all nodes.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        if fig is None:
            fig = go.Figure()

        shape = self.shapes[mode]

        if nodes is None:
            nodes = list(shape.nodes)
        elif not isinstance(nodes, Iterable):
            nodes = [nodes]

        fig = shape.plot_orbit(nodes, fig=fig)

        fig.update_layout(
            autosize=False,
            width=500,
            height=500,
            xaxis=dict(range=[-1, 1], title=dict(text="<i>x</i>")),
            yaxis=dict(range=[-1, 1], title=dict(text="<i>y</i>")),
            title={
                "text": f"Mode {mode} - Nodes {nodes}",
                "x": 0.5,
                "xanchor": "center",
            },
            **kwargs,
        )

        return fig


class CampbellResults(Results):
    """Class used to store results and provide plots for Campbell Diagram.

    It's possible to visualize multiples harmonics in a single plot to check
    other speeds which also excite a specific natural frequency.

    Parameters
    ----------
    speed_range : array
        Array with the speed range in rad/s.
    wd : array
        Array with the damped natural frequencies
    log_dec : array
        Array with the Logarithmic decrement
    whirl_values : array
        Array with the whirl values (0, 0.5 or 1)
    modal_results : dict
        Dictionary with the modal results for each speed in the speed range.
    numer_dof : int
        Number of degrees of freedom of model.
    run_modal : callable
        Function that runs the modal analysis.
    campbell_torsional : CampbellResults, optional
        If True, the Campbell Diagram includes torsional modes of separated
        analysis. Default is None, which means that torsional modes obtained
        in the separated analysis are not included.

    Returns
    -------
    fig : Plotly graph_objects.Figure()
        The figure object with the plot.
    """

    def __init__(
        self,
        speed_range,
        wd,
        log_dec,
        damping_ratio,
        whirl_values,
        modal_results,
        number_dof,
        run_modal,
        campbell_torsional=None,
    ):
        self.speed_range = speed_range
        self.wd = wd
        self.log_dec = log_dec
        self.damping_ratio = damping_ratio
        self.whirl_values = whirl_values
        self.modal_results = modal_results
        self.number_dof = number_dof
        self.run_modal = run_modal
        self.campbell_torsional = campbell_torsional

    def sort_by_mode_type(self):
        """Sort by mode type.

        Sort the Campbell result arrays (`wd`, `log_dec`, `damping_ratio`, `whirl_values`)
        by mode type, so as to force the axial and torsional modes to be at the end
        of the arrays.

        Returns
        -------
        mode_type : np.ndarray
            Array with mode types after sorting.
        """

        wd = self.wd
        ld = self.log_dec
        dr = self.damping_ratio
        wv = self.whirl_values
        mode_type = []

        for i in range(wd.shape[0]):
            mode_type.append(
                [
                    self.modal_results[self.speed_range[i]].shapes[j].mode_type
                    for j in range(wd.shape[1])
                ]
            )
        mode_type = np.array(mode_type)

        mode_shapes = self.modal_results[self.speed_range[0]].shapes[: wd.shape[1]]
        target_values = wd[0, [shape.mode_type != "Lateral" for shape in mode_shapes]]

        for value in target_values:
            for i in range(0, wd.shape[0]):
                idx = np.where(wd[i].round(3) == value.round(3))[0][0]
                wd[i] = np.append(np.delete(wd[i], idx), wd[i, idx])
                ld[i] = np.append(np.delete(ld[i], idx), ld[i, idx])
                dr[i] = np.append(np.delete(dr[i], idx), dr[i, idx])
                wv[i] = np.append(np.delete(wv[i], idx), wv[i, idx])
                mode_type[i] = np.append(
                    np.delete(mode_type[i], idx), mode_type[i, idx]
                )

        return mode_type

    @check_units
    def plot(
        self,
        harmonics=[1],
        frequency_units="RPM",
        speed_units="RPM",
        damping_parameter="log_dec",
        frequency_range=None,
        damping_range=None,
        fig=None,
        **kwargs,
    ):
        """Create Campbell Diagram figure using Plotly.

        Parameters
        ----------
        harmonics: list, optional
            List withe the harmonics to be plotted.
            The default is to plot 1x.
        frequency_units : str, optional
            Frequency units.
            Default is "RPM".
        speed_units : str, optional
            Speed units.
            Default is "RPM".
        damping_parameter : str, optional
            Define which value to show for damping. We can use "log_dec" or "damping_ratio".
            Default is "log_dec".
        frequency_range : tuple, pint.Quantity(tuple), optional
            Tuple with (min, max) values for the frequencies that will be plotted.
            Frequencies that are not within the range are filtered out and are not plotted.
            It is possible to use a pint Quantity (e.g. Q_((2000, 1000), "RPM")).
            Default is None (no filter).
        damping_range : tuple, optional
            Tuple with (min, max) values for the damping parameter that will be plotted.
            Damping values that are not within the range are filtered out and are not plotted.
            Default is None (no filter).
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.

        Examples
        --------
        >>> import ross as rs
        >>> import numpy as np
        >>> Q_ = rs.Q_
        >>> rotor = rs.rotor_example()
        >>> speed = np.linspace(0, 400, 101)
        >>> camp = rotor.run_campbell(speed)
        >>> fig = camp.plot(
        ...     harmonics=[1, 2],
        ...     damping_parameter="damping_ratio",
        ...     frequency_range=Q_((2000, 10000), "RPM"),
        ...     damping_range=(-0.1, 100),
        ...     frequency_units="Hz",
        ...     speed_units="RPM",
        ... )
        """
        if damping_parameter == "log_dec":
            damping_values = self.log_dec
            title_text = "<b>Log Dec</b>"
        elif damping_parameter == "damping_ratio":
            damping_values = self.damping_ratio
            title_text = "<b>Damping Ratio</b>"
        else:
            raise ValueError(
                f"damping_parameter can be 'log_dec' or 'damping_ratio'. {damping_parameter} is not valid"
            )

        wd = self.wd
        num_frequencies = wd.shape[1]

        whirl = self.whirl_values
        speed_range = self.speed_range

        if fig is None:
            fig = go.Figure()

        default_values = dict(
            coloraxis_cmin=0.0,
            coloraxis_cmax=1.0,
            coloraxis_colorscale=coolwarm_r,
            coloraxis_colorbar=dict(title=dict(text=title_text, side="right")),
        )
        for k, v in default_values.items():
            kwargs.setdefault(k, v)

        crit_x = []
        crit_y = []
        for i in range(num_frequencies):
            w_i = wd[:, i]

            for harm in harmonics:
                x1 = speed_range
                y1 = w_i
                x2 = speed_range
                y2 = harm * speed_range

                x, y = intersection(x1, y1, x2, y2)
                crit_x.extend(x)
                crit_y.extend(y)

        # filter frequency range
        if frequency_range is not None:
            crit_x_filtered = []
            crit_y_filtered = []
            for x, y in zip(crit_x, crit_y, strict=True):
                if frequency_range[0] < y < frequency_range[1]:
                    crit_x_filtered.append(x)
                    crit_y_filtered.append(y)
            crit_x = crit_x_filtered
            crit_y = crit_y_filtered

        if len(crit_x) and len(crit_y):
            fig.add_trace(
                go.Scatter(
                    x=Q_(crit_x, "rad/s").to(speed_units).m,
                    y=Q_(crit_y, "rad/s").to(frequency_units).m,
                    mode="markers",
                    marker=dict(symbol="x", color="black"),
                    name="Crit. Speed",
                    legendgroup="Crit. Speed",
                    showlegend=True,
                    hovertemplate=(
                        f"Frequency ({frequency_units}): %{{y:.2f}}<br>Critical Speed ({speed_units}): %{{x:.2f}}"
                    ),
                )
            )

        whirl_direction = [0.0, 0.5, 1.0, None, None]
        scatter_marker = [
            "triangle-up",
            "circle",
            "triangle-down",
            "diamond-wide",
            "bowtie",
        ]
        legends = ["Forward", "Mixed", "Backward", "Axial", "Torsional"]

        for whirl_dir, mark, legend in zip(
            whirl_direction, scatter_marker, legends, strict=True
        ):
            for i in range(num_frequencies):
                w_i = wd[:, i]
                whirl_i = whirl[:, i]
                damping_values_i = damping_values[:, i]

                mode_shape = np.array(
                    [self.modal_results[j].shapes[i].mode_type for j in speed_range]
                )
                mode_mask_g = np.array([mode in legends for mode in mode_shape])

                mode_mask = mode_shape == legend
                if any(mode_mask):
                    mask = mode_mask
                else:
                    whirl_mask = whirl_i == whirl_dir
                    mask = whirl_mask
                    if frequency_range is not None:
                        frequency_mask = (w_i > frequency_range[0]) & (
                            w_i < frequency_range[1]
                        )
                        mask = mask & frequency_mask
                    if damping_range is not None:
                        damping_mask = (damping_values_i > damping_range[0]) & (
                            damping_values_i < damping_range[1]
                        )
                        mask = mask & damping_mask

                    mask = mask & ~mode_mask_g

                if any(check for check in mask):
                    fig.add_trace(
                        go.Scatter(
                            x=Q_(speed_range[mask], "rad/s").to(speed_units).m,
                            y=Q_(w_i[mask], "rad/s").to(frequency_units).m,
                            marker=dict(
                                symbol=mark,
                                color=damping_values_i[mask],
                                coloraxis="coloraxis",
                            ),
                            mode="markers",
                            name=legend,
                            legendgroup=legend,
                            showlegend=False,
                            hoverinfo="none",
                        )
                    )
                else:
                    continue

        for j, h in enumerate(harmonics):
            fig.add_trace(
                go.Scatter(
                    x=Q_(speed_range, "rad/s").to(speed_units).m,
                    y=h * Q_(speed_range, "rad/s").to(frequency_units).m,
                    mode="lines",
                    line=dict(dash="dashdot", color=list(tableau_colors)[j]),
                    name="{}x speed".format(h),
                    hoverinfo="none",
                )
            )
        # turn legend glyphs black
        for mark, legend in zip(scatter_marker, legends, strict=True):
            fig.add_trace(
                go.Scatter(
                    x=[0],
                    y=[0],
                    mode="markers",
                    name=legend,
                    legendgroup=legend,
                    marker=dict(symbol=mark, color="black"),
                    hoverinfo="none",
                )
            )

        fig.update_xaxes(
            title_text=f"Rotor Speed ({speed_units})",
            range=[
                np.min(Q_(speed_range, "rad/s").to(speed_units).m),
                np.max(Q_(speed_range, "rad/s").to(speed_units).m),
            ],
            exponentformat="none",
        )
        fig.update_yaxes(
            title_text=f"Natural Frequencies ({frequency_units})",
            range=[0, 1.1 * np.max(Q_(wd, "rad/s").to(frequency_units).m)],
        )
        fig.update_layout(
            legend=dict(
                orientation="h",
                xanchor="center",
                yanchor="bottom",
                x=0.5,
                y=-0.3,
                yref="container",
            ),
            **kwargs,
        )

        if self.campbell_torsional:
            torsional_fig = self.campbell_torsional.plot(
                harmonics=[],
                frequency_units=frequency_units,
                speed_units=speed_units,
                frequency_range=frequency_range,
                damping_range=damping_range,
                fig=None,
                **kwargs,
            )

            for trace in torsional_fig.data:
                if trace.name == "Torsional":
                    new_name = "Torsional Analysis"
                    trace.name = new_name
                    trace.legendgroup = new_name
                    trace.marker.symbol = "bowtie-open"
                    fig.add_trace(trace)

        return fig

    def _plot_with_mode_shape(
        self,
        harmonics=[1],
        frequency_units="RPM",
        speed_units="RPM",
        damping_parameter="log_dec",
        frequency_range=None,
        damping_range=None,
        campbell_layout=None,
        mode_3d_layout=None,
        animation=False,
        fig=None,
        **kwargs,
    ):
        """Helper method to plot Campbell diagram with mode shape.

        Parameters
        ----------
        harmonics : list, optional
            List with the harmonics to be plotted.
        frequency_units : str, optional
            Frequency units.
        speed_units : str, optional
            Speed units.
        damping_parameter : str, optional
            Damping parameter to show.
        frequency_range : tuple, optional
            Frequency range to plot.
        damping_range : tuple, optional
            Damping range to plot.
        campbell_layout : dict, optional
            Layout applied on top of the Campbell plot.
        mode_3d_layout : dict, optional
            Layout applied on top of the 3D mode shape figures. Default is None,
            which keeps the view plot_mode_3d draws, so the modebar's "reset
            camera" returns to the same picture.
        animation : bool, optional
            If True, enables animation.
        fig : plotly.graph_objects.Figure, optional
            Plotly figure object.

        Returns
        -------
        tuple
            A tuple containing (camp_fig, update_mode_3d).
        """
        camp_fig = self.plot(
            harmonics=harmonics,
            frequency_units=frequency_units,
            speed_units=speed_units,
            damping_parameter=damping_parameter,
            frequency_range=frequency_range,
            damping_range=damping_range,
            fig=fig,
            **kwargs,
        )
        camp_fig.update_layout(campbell_layout)

        modal_results_crit = {}
        crit_speeds = camp_fig.data[0]["x"]
        for w in crit_speeds:
            w_si = Q_(w, speed_units).to("rad/s").m
            modal_results_crit[w_si] = self.run_modal(w_si)

        def update_mode_3d(clicked_point=None):
            if clicked_point is None:
                mode_3d_fig = self.modal_results[self.speed_range[0]].plot_mode_3d(
                    0,
                    frequency_units=frequency_units,
                    damping_parameter=damping_parameter,
                    animation=animation,
                )
                mode_3d_fig.update_layout(mode_3d_layout)

                return mode_3d_fig

            speed = clicked_point["x"]
            natural_frequency = clicked_point["y"]

            curve_id = clicked_point.get(
                "curveNumber", clicked_point.get("curve_number")
            )

            if camp_fig.data[curve_id].name == "Torsional Analysis":
                update_func = self.campbell_torsional._update_plot_mode_3d
            else:
                update_func = self._update_plot_mode_3d

            update_fig = update_func(
                speed,
                natural_frequency,
                modal_results_crit,
                speed_units,
                frequency_units,
                damping_parameter,
                animation,
            )
            update_fig.update_layout(mode_3d_layout)

            return update_fig

        return camp_fig, update_mode_3d

    def _update_plot_mode_3d(
        self,
        speed,
        natural_frequency,
        modal_results_crit,
        speed_units,
        frequency_units,
        damping_parameter,
        animation,
    ):
        """Helper method to update 3D mode shape plot.

        Parameters
        ----------
        speed : float
            Speed value.
        natural_frequency : float
            Natural frequency value.
        modal_results_crit : dict
            Modal results for critical speeds.
        speed_units : str
            Speed units.
        frequency_units : str
            Frequency units.
        damping_parameter : str
            Damping parameter to show.
        animation : bool
            If True, enables animation.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            Updated 3D mode shape figure.
        """
        try:
            speed_key = min(
                self.modal_results.keys(),
                key=lambda k: abs(k - Q_(speed, speed_units).to("rad/s").m),
            )
            modal = self.modal_results[speed_key]
        except:
            speed_key = min(
                modal_results_crit.keys(),
                key=lambda k: abs(k - Q_(speed, speed_units).to("rad/s").m),
            )
            modal = modal_results_crit[speed_key]

        idx = (
            np.abs(modal.wd - Q_(natural_frequency, frequency_units).to("rad/s").m)
        ).argmin()

        updated_fig = modal.plot_mode_3d(
            idx,
            frequency_units=frequency_units,
            damping_parameter=damping_parameter,
            animation=animation,
        )

        return updated_fig

    def plot_with_mode_shape(
        self,
        harmonics=[1],
        frequency_units="RPM",
        speed_units="RPM",
        damping_parameter="log_dec",
        frequency_range=None,
        damping_range=None,
        animation=False,
        fig=None,
        **kwargs,
    ):
        try:
            import random

            from dash import Dash, dcc, html
            from dash.dependencies import Input, Output
        except ImportError:
            raise ImportError("Please install dash to use this feature.")

        campbell_layout = dict(margin=dict(l=0, r=0, t=30, b=0))

        camp_fig, update_mode_3d = self._plot_with_mode_shape(
            harmonics=harmonics,
            frequency_units=frequency_units,
            speed_units=speed_units,
            damping_parameter=damping_parameter,
            frequency_range=frequency_range,
            damping_range=damping_range,
            campbell_layout=campbell_layout,
            animation=animation,
            fig=fig,
            **kwargs,
        )

        plot_mode_3d = update_mode_3d()

        # Initialize the Dash app
        app = Dash("ross")

        # Layout of the app
        app.layout = html.Div(
            [
                html.Div(
                    [
                        dcc.Graph(
                            id="campbell", figure=camp_fig, style={"height": "100%"}
                        )
                    ],
                ),
                html.Div(
                    [
                        dcc.Graph(
                            id="mode_3d", figure=plot_mode_3d, style={"height": "100%"}
                        )
                    ],
                ),
            ],
            className="campbell-mode-shape",
        )

        # Callback to update plot_mode_3d based on campbell diagram click
        @app.callback(Output("mode_3d", "figure"), [Input("campbell", "clickData")])
        def plot_with_mode_shape_callback(clickData):
            if clickData is None:
                return update_mode_3d()
            else:
                return update_mode_3d(clickData["points"][0])

        # Run app
        port = random.randint(8000, 9000)
        app.run(port=port, debug=False, jupyter_mode="inline", jupyter_height=768)

    def save(self, file):
        # TODO save modal results
        warn(
            "The CampbellResults.save method is not saving the attribute 'modal_results' for now."
        )
        super().save(file)

    @classmethod
    def load(cls, file):
        warn(
            "The CampbellResults.save method is not saving the attribute 'modal_results' for now."
        )
        return super().load(file)


class FrequencyResponseResults(Results):
    """Class used to store results and provide plots for Frequency Response.

    Parameters
    ----------
    freq_resp : array
        Displacement frequency response, shape (ndof, ndof, len(speed_range)).
        ``freq_resp[out, inp, i]`` is the response at degree of freedom ``out``
        to a unit force at degree of freedom ``inp`` at ``speed_range[i]``.
    velc_resp : array
        Velocity frequency response, indexed as ``freq_resp``.
    accl_resp : array
        Acceleration frequency response, indexed as ``freq_resp``.
    speed_range : array
        Array with the speed range in rad/s.
    number_dof : int
        Number of degrees of freedom per node.

    Returns
    -------
    subplots : Plotly graph_objects.make_subplots()
        Plotly figure with Amplitude vs Frequency and Phase vs Frequency plots.
    """

    def __init__(self, freq_resp, velc_resp, accl_resp, speed_range, number_dof):
        self.freq_resp = freq_resp
        self.velc_resp = velc_resp
        self.accl_resp = accl_resp
        self.speed_range = speed_range
        self.number_dof = number_dof

        self.dof_dict = {"0": "x", "1": "y", "2": "z", "3": "α", "4": "β", "5": "θ"}

    def plot_magnitude(
        self,
        inp,
        out,
        frequency_units="rad/s",
        amplitude_units="m/N",
        fig=None,
        line_shape="spline",
        **mag_kwargs,
    ):
        """Plot frequency response (magnitude) using Plotly.

        This method plots the frequency response magnitude given an output and
        an input using Plotly.
        It is possible to plot the magnitude with different units, depending on the unit entered in 'amplitude_units'. If '[length]/[force]', it displays the displacement unit (m); If '[speed]/[force]', it displays the velocity unit (m/s); If '[acceleration]/[force]', it displays the acceleration  unit (m/s**2).

        Parameters
        ----------
        inp : int
            Global degree of freedom where the unit force is applied.
        out : int
            Global degree of freedom where the response is read.
        frequency_units : str, optional
            Units for the x axis.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the magnitude with units (m/N);

            '[speed]' - Displays the magnitude with units (m/s/N);

            '[acceleration]' - Displays the magnitude with units (m/s**2/N).

            Default is "m/N" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm/N pkpk')
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        line_shape : str, optional
            Line interpolation style for the Plotly trace (e.g. "linear", "spline").
            Default is "spline".
        mag_kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        inpn = inp // self.number_dof
        idof = self.dof_dict[str(inp % self.number_dof)]
        outn = out // self.number_dof
        odof = self.dof_dict[str(out % self.number_dof)]

        frequency_range = Q_(self.speed_range, "rad/s").to(frequency_units).m

        dummy_var = Q_(1, amplitude_units)
        y_label = "Magnitude"
        if dummy_var.check("[length]/[force]"):
            mag = np.abs(self.freq_resp)
            mag = Q_(mag, "m/N").to(amplitude_units).m
        elif dummy_var.check("[speed]/[force]"):
            mag = np.abs(self.velc_resp)
            mag = Q_(mag, "m/s/N").to(amplitude_units).m
        elif dummy_var.check("[acceleration]/[force]"):
            mag = np.abs(self.accl_resp)
            mag = Q_(mag, "m/s**2/N").to(amplitude_units).m
        else:
            raise ValueError(
                "Not supported unit. Options are '[length]/[force]', '[speed]/[force]', '[acceleration]/[force]'"
            )

        if fig is None:
            fig = go.Figure()
        idx = len(fig.data)

        fig.add_trace(
            go.Scatter(
                x=frequency_range,
                y=mag[out, inp, :],
                mode="lines",
                line=dict(color=list(tableau_colors)[idx], shape=line_shape),
                name=f"inp: node {inpn} | dof: {idof}<br>out: node {outn} | dof: {odof}",
                legendgroup=f"inp: node {inpn} | dof: {idof}<br>out: node {outn} | dof: {odof}",
                showlegend=True,
                hovertemplate=f"Frequency ({frequency_units}): %{{x:.2f}}<br>Amplitude ({amplitude_units}): %{{y:.2e}}",
            )
        )

        fig.update_xaxes(
            title_text=f"Frequency ({frequency_units})",
            range=[np.min(frequency_range), np.max(frequency_range)],
        )
        fig.update_yaxes(title_text=f"{y_label} ({amplitude_units})")
        fig.update_layout(**mag_kwargs)

        return fig

    def plot_phase(
        self,
        inp,
        out,
        frequency_units="rad/s",
        amplitude_units="m/N",
        phase_units="rad",
        fig=None,
        **phase_kwargs,
    ):
        """Plot frequency response (phase) using Plotly.

        This method plots the frequency response phase given an output and
        an input using Plotly.

        Parameters
        ----------
        inp : int
            Global degree of freedom where the unit force is applied.
        out : int
            Global degree of freedom where the response is read.
        frequency_units : str, optional
            Units for the x axis.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the magnitude with units (m/N);

            '[speed]' - Displays the magnitude with units (m/s/N);

            '[acceleration]' - Displays the magnitude with units (m/s**2/N).

            Default is "m/N" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm/N pkpk')
        phase_units : str, optional
            Units for the x axis.
            Default is "rad"
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        phase_kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        inpn = inp // self.number_dof
        idof = self.dof_dict[str(inp % self.number_dof)]
        outn = out // self.number_dof
        odof = self.dof_dict[str(out % self.number_dof)]

        frequency_range = Q_(self.speed_range, "rad/s").to(frequency_units).m

        dummy_var = Q_(1, amplitude_units)
        if dummy_var.check("[length]/[force]"):
            phase = np.angle(self.freq_resp[out, inp, :])
        elif dummy_var.check("[speed]/[force]"):
            phase = np.angle(self.velc_resp[out, inp, :])
        elif dummy_var.check("[acceleration]/[force]"):
            phase = np.angle(self.accl_resp[out, inp, :])
        else:
            raise ValueError(
                "Not supported unit. Options are '[length]/[force]', '[speed]/[force]', '[acceleration]/[force]'"
            )

        phase = Q_(phase, "rad").to(phase_units).m

        if phase_units in ["rad", "radian", "radians"]:
            phase = [i + 2 * np.pi if i < 0 else i for i in phase]
        else:
            phase = [i + 360 if i < 0 else i for i in phase]

        if fig is None:
            fig = go.Figure()
        idx = len(fig.data)

        fig.add_trace(
            go.Scatter(
                x=frequency_range,
                y=phase,
                mode="lines",
                line=dict(color=list(tableau_colors)[idx]),
                name=f"inp: node {inpn} | dof: {idof}<br>out: node {outn} | dof: {odof}",
                legendgroup=f"inp: node {inpn} | dof: {idof}<br>out: node {outn} | dof: {odof}",
                showlegend=True,
                hovertemplate=f"Frequency ({frequency_units}): %{{x:.2f}}<br>Phase: %{{y:.2e}}",
            )
        )

        fig.update_xaxes(
            title_text=f"Frequency ({frequency_units})",
            range=[np.min(frequency_range), np.max(frequency_range)],
        )
        fig.update_yaxes(title_text=f"Phase ({phase_units})")
        fig.update_layout(**phase_kwargs)

        return fig

    def plot_polar_bode(
        self,
        inp,
        out,
        frequency_units="rad/s",
        amplitude_units="m/N",
        phase_units="rad",
        fig=None,
        **polar_kwargs,
    ):
        """Plot frequency response (polar) using Plotly.

        This method plots the frequency response (polar graph) given an output and
        an input using Plotly.
        It is possible to plot displacement, velocity and accelaration responses,
        depending on the unit entered in 'amplitude_units'. If '[length]/[force]',
        it displays the displacement; If '[speed]/[force]', it displays the velocity;
        If '[acceleration]/[force]', it displays the acceleration.

        Parameters
        ----------
        inp : int
            Global degree of freedom where the unit force is applied.
        out : int
            Global degree of freedom where the response is read.
        frequency_units : str, optional
            Units for the x axis.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m/N" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm/N pkpk')
        phase_units : str, optional
            Units for the x axis.
            Default is "rad"
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        polar_kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        inpn = inp // self.number_dof
        idof = self.dof_dict[str(inp % self.number_dof)]
        outn = out // self.number_dof
        odof = self.dof_dict[str(out % self.number_dof)]

        frequency_range = Q_(self.speed_range, "rad/s").to(frequency_units).m

        dummy_var = Q_(1, amplitude_units)
        if dummy_var.check("[length]/[force]"):
            mag = np.abs(self.freq_resp[out, inp, :])
            mag = Q_(mag, "m/N").to(amplitude_units).m
            phase = np.angle(self.freq_resp[out, inp, :])
            y_label = "Displacement"
        elif dummy_var.check("[speed]/[force]"):
            mag = np.abs(self.velc_resp[out, inp, :])
            mag = Q_(mag, "m/s/N").to(amplitude_units).m
            phase = np.angle(self.velc_resp[out, inp, :])
            y_label = "Velocity"
        elif dummy_var.check("[acceleration]/[force]"):
            mag = np.abs(self.accl_resp[out, inp, :])
            mag = Q_(mag, "m/s**2/N").to(amplitude_units).m
            phase = np.angle(self.accl_resp[out, inp, :])
            y_label = "Acceleration"
        else:
            raise ValueError(
                "Not supported unit. Options are '[length]/[force]', '[speed]/[force]', '[acceleration]/[force]'"
            )

        phase = Q_(phase, "rad").to(phase_units).m

        if phase_units in ["rad", "radian", "radians"]:
            polar_theta_unit = "radians"
            phase = [i + 2 * np.pi if i < 0 else i for i in phase]
        else:
            polar_theta_unit = "degrees"
            phase = [i + 360 if i < 0 else i for i in phase]

        if fig is None:
            fig = go.Figure()
        idx = len(fig.data)

        fig.add_trace(
            go.Scatterpolar(
                r=mag,
                theta=phase,
                customdata=frequency_range,
                thetaunit=polar_theta_unit,
                mode="lines+markers",
                marker=dict(color=list(tableau_colors)[idx]),
                line=dict(color=list(tableau_colors)[idx]),
                name=f"inp: node {inpn} | dof: {idof}<br>out: node {outn} | dof: {odof}",
                legendgroup=f"inp: node {inpn} | dof: {idof}<br>out: node {outn} | dof: {odof}",
                showlegend=True,
                hovertemplate=f"Amplitude ({amplitude_units}): %{{r:.2e}}<br>Phase: %{{theta:.2f}}<br>Frequency ({frequency_units}): %{{customdata:.2f}}",
            )
        )

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    title=dict(text=f"{y_label} ({amplitude_units})"),
                    exponentformat="power",
                ),
                angularaxis=dict(thetaunit=polar_theta_unit),
            ),
            **polar_kwargs,
        )

        return fig

    def plot(
        self,
        inp,
        out,
        frequency_units="rad/s",
        amplitude_units="m/N",
        phase_units="rad",
        fig=None,
        mag_kwargs=None,
        phase_kwargs=None,
        polar_kwargs=None,
        fig_kwargs=None,
    ):
        """Plot frequency response.

        This method plots the frequency response given an output and an input
        using Plotly.

        This method returns a subplot with:
            - Frequency vs Amplitude;
            - Frequency vs Phase Angle;
            - Polar plot Amplitude vs Phase Angle;

        Amplitude magnitude unit can be displacement, velocity or accelaration responses,
        depending on the unit entered in 'amplitude_units'. If '[length]/[force]', it displays the displacement unit (m); If '[speed]/[force]', it displays the velocity unit (m/s); If '[acceleration]/[force]', it displays the acceleration  unit (m/s**2).

        Parameters
        ----------
        inp : int
            Global degree of freedom where the unit force is applied.
        out : int
            Global degree of freedom where the response is read.
        frequency_units : str, optional
            Units for the x axis.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the magnitude with units (m/N);

            '[speed]' - Displays the magnitude with units (m/s/N);

            '[acceleration]' - Displays the magnitude with units (m/s**2/N).

            Default is "m/N" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm/N pkpk')
        phase_units : str, optional
            Units for the x axis.
            Default is "rad"
        mag_kwargs : optional
            Additional key word arguments can be passed to change the magnitude plot
            layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        phase_kwargs : optional
            Additional key word arguments can be passed to change the phase plot
            layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        polar_kwargs : optional
            Additional key word arguments can be passed to change the polar plot
            layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        fig_kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...). This kwargs override "mag_kwargs",
            "phase_kwargs" and "polar_kwargs" dictionaries.
            *See Plotly Python make_subplots Reference for more information.

        Returns
        -------
        subplots : Plotly graph_objects.make_subplots()
            Plotly figure with Amplitude vs Frequency and Phase vs Frequency and
            polar Amplitude vs Phase plots.
        """
        mag_kwargs = {} if mag_kwargs is None else copy.copy(mag_kwargs)
        phase_kwargs = {} if phase_kwargs is None else copy.copy(phase_kwargs)
        polar_kwargs = {} if polar_kwargs is None else copy.copy(polar_kwargs)
        fig_kwargs = {} if fig_kwargs is None else copy.copy(fig_kwargs)

        fig0 = self.plot_magnitude(
            inp, out, frequency_units, amplitude_units, None, **mag_kwargs
        )
        fig1 = self.plot_phase(
            inp,
            out,
            frequency_units,
            amplitude_units,
            phase_units,
            None,
            **phase_kwargs,
        )
        fig2 = self.plot_polar_bode(
            inp,
            out,
            frequency_units,
            amplitude_units,
            phase_units,
            None,
            **polar_kwargs,
        )

        if fig is None:
            fig = make_subplots(
                rows=2,
                cols=2,
                specs=[[{}, {"type": "polar", "rowspan": 2}], [{}, None]],
            )

        for data in fig0["data"]:
            fig.add_trace(data, row=1, col=1)
        for data in fig1["data"]:
            data.showlegend = False
            fig.add_trace(data, row=2, col=1)
        for data in fig2["data"]:
            data.showlegend = False
            fig.add_trace(data, row=1, col=2)

        fig.update_xaxes(fig0.layout.xaxis, row=1, col=1)
        fig.update_yaxes(fig0.layout.yaxis, row=1, col=1)
        fig.update_xaxes(fig1.layout.xaxis, row=2, col=1)
        fig.update_yaxes(fig1.layout.yaxis, row=2, col=1)
        fig.update_layout(
            polar=dict(
                radialaxis=fig2.layout.polar.radialaxis,
                angularaxis=fig2.layout.polar.angularaxis,
            ),
            **fig_kwargs,
        )

        return fig


class ForcedResponseResults(Results):
    """Class used to store results and provide plots for Forced Response analysis.

    Parameters
    ----------
    rotor : ross.Rotor object
        The Rotor object
    force_resp : array
        Array with the forced response (displacement) for each node for each frequency.
    velc_resp : array
        Array with the forced response (velocity) for each node for each frequency.
    accl_resp : array
        Array with the forced response (acceleration) for each node for each frequency.
    speed_range : array
        Array with the frequencies.
    unbalance : array, optional
        Array with the unbalance data (node, magnitude and phase) to be plotted
        with deflected shape. This argument is set only if running an unbalance
        response analysis.
        Default is None.

    Returns
    -------
    subplots : Plotly graph_objects.make_subplots()
        Plotly figure with Amplitude vs Frequency and Phase vs Frequency plots.
    """

    def __init__(
        self, rotor, forced_resp, velc_resp, accl_resp, speed_range, unbalance=None
    ):
        self.rotor = rotor
        self.forced_resp = forced_resp
        self.velc_resp = velc_resp
        self.accl_resp = accl_resp
        self.speed_range = speed_range
        self.unbalance = unbalance

        self.default_units = {
            "[length]": ["m", "forced_resp"],
            "[length] / [time]": ["m/s", "velc_resp"],
            "[length] / [time] ** 2": ["m/s**2", "accl_resp"],
        }

    def data_magnitude(
        self,
        probe,
        frequency_units="rad/s",
        amplitude_units="m",
    ):
        """Return the forced response (magnitude) in DataFrame format.

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        frequency_units : str, optional
            Units for the frequency range.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm pkpk')

        Returns
        -------
        df : pd.DataFrame
            DataFrame storing magnitude data arrays. The columns are set based on the
            probe's tag.
        """
        frequency_range = Q_(self.speed_range, "rad/s").to(frequency_units).m

        unit_type = str(Q_(1, amplitude_units).dimensionality)
        try:
            base_unit = self.default_units[unit_type][0]
            response = getattr(self, self.default_units[unit_type][1])
        except KeyError:
            raise ValueError(
                "Not supported unit. Dimensionality options are '[length]', '[speed]', '[acceleration]'"
            )

        data = {}
        data["frequency"] = frequency_range

        for i, p in enumerate(check_probes(probe)):
            node = p.node
            angle = p.angle
            probe_tag = p.tag or p.get_label(i + 1)
            if p.direction == "axial":
                continue

            amplitude = []
            for speed_idx in range(len(self.speed_range)):
                if node not in self.rotor.link_nodes:
                    ru_e, rv_e = response[:, speed_idx][
                        self.rotor.number_dof * node : self.rotor.number_dof * node + 2
                    ]
                    orbit = Orbit(
                        node=node,
                        node_pos=self.rotor.nodes_pos[node],
                        ru_e=ru_e,
                        rv_e=rv_e,
                    )
                    amp, phase = orbit.calculate_amplitude(angle=angle)

                else:
                    position_in_link = node - len(self.rotor.nodes_pos)
                    start_index = len(self.rotor.nodes_pos) * self.rotor.number_dof + (
                        position_in_link * 3
                    )
                    ru_e, rv_e = response[:, speed_idx][start_index : start_index + 2]

                    orbit = Orbit(
                        node=None,
                        node_pos=None,
                        ru_e=ru_e,
                        rv_e=rv_e,
                    )

                    amp, phase = orbit.calculate_amplitude(angle=angle)

                amplitude.append(amp)
            data[probe_tag] = Q_(amplitude, base_unit).to(amplitude_units).m

        df = pd.DataFrame(data)

        return df

    def data_phase(
        self,
        probe,
        frequency_units="rad/s",
        amplitude_units="m",
        phase_units="rad",
    ):
        """Return the forced response (phase) in DataFrame format.

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        frequency_units : str, optional
            Units for the x axis.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm pkpk')
        phase_units : str, optional
            Units for the x axis.
            Default is "rad"

        Returns
        -------
        df : pd.DataFrame
            DataFrame storing phase data arrays. They columns are set based on the
            probe's tag.
        """
        frequency_range = Q_(self.speed_range, "rad/s").to(frequency_units).m

        unit_type = str(Q_(1, amplitude_units).dimensionality)
        try:
            base_unit = self.default_units[unit_type][0]
            response = getattr(self, self.default_units[unit_type][1])
        except KeyError:
            raise ValueError(
                "Not supported unit. Dimensionality options are '[length]', '[speed]', '[acceleration]'"
            )

        data = {}
        data["frequency"] = frequency_range

        for i, p in enumerate(check_probes(probe)):
            node = p.node
            angle = p.angle
            probe_tag = p.tag or p.get_label(i + 1)
            if p.direction == "axial":
                continue

            phase_values = []
            for speed_idx in range(len(self.speed_range)):
                if node not in self.rotor.link_nodes:
                    ru_e, rv_e = response[:, speed_idx][
                        self.rotor.number_dof * node : self.rotor.number_dof * node + 2
                    ]
                    orbit = Orbit(
                        node=node,
                        node_pos=self.rotor.nodes_pos[node],
                        ru_e=ru_e,
                        rv_e=rv_e,
                    )

                    amp, phase = orbit.calculate_amplitude(angle=angle)

                else:
                    position_in_link = node - len(self.rotor.nodes_pos)
                    start_index = len(self.rotor.nodes_pos) * self.rotor.number_dof + (
                        position_in_link * 3
                    )
                    ru_e, rv_e = response[:, speed_idx][start_index : start_index + 2]

                    orbit = Orbit(
                        node=None,
                        node_pos=None,
                        ru_e=ru_e,
                        rv_e=rv_e,
                    )

                    amp, phase = orbit.calculate_amplitude(angle=angle)

                phase_values.append(phase)

            data[probe_tag] = Q_(phase_values, "rad").to(phase_units).m
        df = pd.DataFrame(data)

        return df

    def plot_magnitude(
        self,
        probe,
        frequency_units="rad/s",
        amplitude_units="m",
        fig=None,
        line_shape="spline",
        **kwargs,
    ):
        """Plot forced response (magnitude) using Plotly.

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        frequency_units : str, optional
            Units for the x axis.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm pkpk')
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        line_shape : str, optional
            Line interpolation style for the Plotly trace (e.g. "linear", "spline").
            Default is "spline".
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        df = self.data_magnitude(probe, frequency_units, amplitude_units)

        if fig is None:
            fig = go.Figure()

        for i, column in enumerate(df.columns[1:]):
            fig.add_trace(
                go.Scatter(
                    x=df["frequency"],
                    y=df[column],
                    mode="lines",
                    line=dict(color=list(tableau_colors)[i], shape=line_shape),
                    name=column,
                    legendgroup=column,
                    showlegend=True,
                    hovertemplate=f"Frequency ({frequency_units}): %{{x:.2f}}<br>Amplitude ({amplitude_units}): %{{y:.2e}}",
                )
            )

        fig.update_xaxes(
            title_text=f"Frequency ({frequency_units})",
            range=[np.min(df["frequency"]), np.max(df["frequency"])],
        )
        fig.update_yaxes(
            title_text=f"Amplitude ({amplitude_units})", exponentformat="power"
        )
        fig.update_layout(**kwargs)

        return fig

    def plot_phase(
        self,
        probe,
        frequency_units="rad/s",
        amplitude_units="m",
        phase_units="rad",
        fig=None,
        **kwargs,
    ):
        """Plot forced response (phase) using Plotly.

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        frequency_units : str, optional
            Units for the x axis.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm pkpk')
        phase_units : str, optional
            Units for the x axis.
            Default is "rad"
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        df = self.data_phase(probe, frequency_units, amplitude_units, phase_units)

        if fig is None:
            fig = go.Figure()

        for i, column in enumerate(df.columns[1:]):
            fig.add_trace(
                go.Scatter(
                    x=df["frequency"],
                    y=df[column],
                    mode="lines",
                    line=dict(color=list(tableau_colors)[i]),
                    name=column,
                    legendgroup=column,
                    showlegend=True,
                    hovertemplate=f"Frequency ({frequency_units}): %{{x:.2f}}<br>Phase ({phase_units}): %{{y:.2e}}",
                )
            )

        fig.update_xaxes(
            title_text=f"Frequency ({frequency_units})",
            range=[np.min(df["frequency"]), np.max(df["frequency"])],
        )
        fig.update_yaxes(title_text=f"Phase ({phase_units})")
        fig.update_layout(**kwargs)

        return fig

    def plot_bode(
        self,
        probe,
        frequency_units="rad/s",
        amplitude_units="m",
        phase_units="rad",
        mag_kwargs=None,
        phase_kwargs=None,
    ):
        """Plot bode of the forced response using Plotly.

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        frequency_units : str, optional
            Units for the x axis.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm pkpk')
        phase_units : str, optional
            Units for the x axis.
            Default is "rad"
        mag_kwargs : optional
            Additional key word arguments can be passed to change the magnitude plot
            layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        phase_kwargs : optional
            Additional key word arguments can be passed to change the phase plot
            layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        bode : Plotly graph_objects.Figure()
            The figure object with the bode plot.
        """

        mag_kwargs = {} if mag_kwargs is None else copy.copy(mag_kwargs)
        phase_kwargs = {} if phase_kwargs is None else copy.copy(phase_kwargs)

        fig0 = self.plot_magnitude(
            probe, frequency_units, amplitude_units, **mag_kwargs
        )
        fig1 = self.plot_phase(
            probe,
            frequency_units,
            amplitude_units,
            phase_units,
            **phase_kwargs,
        )

        bode = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
        )

        for data in fig0["data"]:
            data.showlegend = False
            bode.add_trace(data, row=1, col=1)
        for data in fig1["data"]:
            data.showlegend = False
            bode.add_trace(data, row=2, col=1)

        bode.update_yaxes(fig0.layout.yaxis, row=1, col=1)
        bode.update_xaxes(fig1.layout.xaxis, row=2, col=1)
        bode.update_yaxes(fig1.layout.yaxis, row=2, col=1)

        return bode

    def plot_polar_bode(
        self,
        probe,
        frequency_units="rad/s",
        amplitude_units="m",
        phase_units="rad",
        fig=None,
        **kwargs,
    ):
        """Plot polar forced response using Plotly.

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        frequency_units : str, optional
            Units for the x axis.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm pkpk')
        phase_units : str, optional
            Units for the x axis.
            Default is "rad"
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        df_m = self.data_magnitude(probe, frequency_units, amplitude_units)
        df_p = self.data_phase(probe, frequency_units, amplitude_units, phase_units)

        if fig is None:
            fig = go.Figure()

        if phase_units in ["rad", "radian", "radians"]:
            polar_theta_unit = "radians"
        elif phase_units in ["degree", "degrees", "deg"]:
            polar_theta_unit = "degrees"

        for i, column in enumerate(df_m.columns[1:]):
            fig.add_trace(
                go.Scatterpolar(
                    r=df_m[column],
                    theta=df_p[column],
                    customdata=df_m["frequency"],
                    thetaunit=polar_theta_unit,
                    mode="lines+markers",
                    marker=dict(color=list(tableau_colors)[i]),
                    line=dict(color=list(tableau_colors)[i]),
                    name=column,
                    legendgroup=column,
                    showlegend=True,
                    hovertemplate=f"Amplitude ({amplitude_units}): %{{r:.2e}}<br>Phase: %{{theta:.2f}}<br>Frequency ({frequency_units}): %{{customdata:.2f}}",
                )
            )

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    title=dict(text=f"Amplitude ({amplitude_units})"),
                    exponentformat="power",
                ),
                angularaxis=dict(thetaunit=polar_theta_unit),
            ),
            **kwargs,
        )

        return fig

    def plot(
        self,
        probe,
        frequency_units="rad/s",
        amplitude_units="m",
        phase_units="rad",
        mag_kwargs=None,
        phase_kwargs=None,
        polar_kwargs=None,
        subplot_kwargs=None,
    ):
        """Plot forced response.

        This method returns a subplot with:
            - Frequency vs Amplitude;
            - Frequency vs Phase Angle;
            - Polar plot Amplitude vs Phase Angle;

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        frequency_units : str, optional
            Frequency units.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm pkpk')
        phase_units : str, optional
            Phase units.
            Default is "rad"
        mag_kwargs : optional
            Additional key word arguments can be passed to change the magnitude plot
            layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        phase_kwargs : optional
            Additional key word arguments can be passed to change the phase plot
            layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        polar_kwargs : optional
            Additional key word arguments can be passed to change the polar plot
            layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        subplot_kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...). This kwargs override "mag_kwargs" and
            "phase_kwargs" dictionaries.
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        subplots : Plotly graph_objects.make_subplots()
            Plotly figure with Amplitude vs Frequency and Phase vs Frequency and
            polar Amplitude vs Phase plots.
        """
        polar_kwargs = {} if polar_kwargs is None else copy.copy(polar_kwargs)
        subplot_kwargs = {} if subplot_kwargs is None else copy.copy(subplot_kwargs)

        # fmt: off
        fig0 = self.plot_bode(
            probe, frequency_units, amplitude_units, phase_units, mag_kwargs, phase_kwargs
        )
        fig1 = self.plot_polar_bode(
            probe, frequency_units, amplitude_units, phase_units, **polar_kwargs
        )
        # fmt: on

        subplots = make_subplots(
            rows=2,
            cols=2,
            specs=[[{}, {"type": "polar", "rowspan": 2}], [{}, None]],
            shared_xaxes=True,
            vertical_spacing=0.02,
        )

        for data in fig0["data"]:
            data.showlegend = False
            row = 1
            if "2" in data.yaxis:
                row = 2

            subplots.add_trace(data, row=row, col=1)

        for data in fig1["data"]:
            subplots.add_trace(data, row=1, col=2)

        xaxes_layout = fig0.layout.xaxis2
        xaxes_layout["domain"] = [0, 0.45]

        subplots.update_yaxes(fig0.layout.yaxis, row=1, col=1)
        subplots.update_yaxes(fig0.layout.yaxis2, row=2, col=1)
        subplots.update_xaxes(xaxes_layout, row=2, col=1)
        subplots.update_layout(
            polar=dict(
                radialaxis=fig1.layout.polar.radialaxis,
                angularaxis=fig1.layout.polar.angularaxis,
            ),
            **subplot_kwargs,
        )

        return subplots

    def _calculate_major_axis_per_node(self, node, angle, amplitude_units="m"):
        """Calculate the major axis for a node for each frequency.

        Parameters
        ----------
        node : float
            A node from the rotor model.
        angle : float, str
            The orientation angle of the axis.
            Options are:

            float : angle in rad capture the response in a probe orientation;

            str : "major" to capture the response for the major axis;

            str : "minor" to capture the response for the minor axis.

        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm pkpk')

        Returns
        -------
        major_axis_vector : np.ndarray
            major_axis_vector[0, :] = forward vector
            major_axis_vector[1, :] = backward vector
            major_axis_vector[2, :] = axis angle
            major_axis_vector[3, :] = axis vector response for the input angle
            major_axis_vector[4, :] = phase response for the input angle
        """
        ndof = self.rotor.number_dof
        nodes = self.rotor.nodes
        link_nodes = self.rotor.link_nodes

        unit_type = str(Q_(1, amplitude_units).dimensionality)
        try:
            response = self.__dict__[self.default_units[unit_type][1]]
        except KeyError:
            raise ValueError(
                "Not supported unit. Dimensionality options are '[length]', '[speed]', '[acceleration]'"
            )

        major_axis_vector = np.zeros((5, len(self.speed_range)), dtype=complex)

        fix_dof = (node - nodes[-1] - 1) * ndof // 2 if node in link_nodes else 0
        dofx = ndof * node - fix_dof
        dofy = ndof * node + 1 - fix_dof

        # Relative angle between probes (90°)
        Rel_ang = np.exp(1j * np.pi / 2)

        for i, f in enumerate(self.speed_range):
            # Foward and Backward vectors
            fow = response[dofx, i] / 2 + Rel_ang * response[dofy, i] / 2
            back = (
                np.conj(response[dofx, i]) / 2
                + Rel_ang * np.conj(response[dofy, i]) / 2
            )

            ang_fow = np.angle(fow)
            if ang_fow < 0:
                ang_fow += 2 * np.pi

            ang_back = np.angle(back)
            if ang_back < 0:
                ang_back += 2 * np.pi

            if angle == "major":
                # Major axis angle
                axis_angle = (ang_back - ang_fow) / 2
                if axis_angle > np.pi:
                    axis_angle -= np.pi

            elif angle == "minor":
                # Minor axis angle
                axis_angle = (ang_back - ang_fow + np.pi) / 2
                if axis_angle > np.pi:
                    axis_angle -= np.pi

            else:
                axis_angle = angle

            major_axis_vector[0, i] = fow
            major_axis_vector[1, i] = back
            major_axis_vector[2, i] = axis_angle
            major_axis_vector[3, i] = np.abs(
                fow * np.exp(1j * axis_angle) + back * np.exp(-1j * axis_angle)
            )
            major_axis_vector[4, i] = np.angle(
                fow * np.exp(1j * axis_angle) + back * np.exp(-1j * axis_angle)
            )

        return major_axis_vector

    def _calculate_major_axis_per_speed(self, speed, amplitude_units="m"):
        """Calculate the major axis for each nodal orbit.

        Parameters
        ----------
        speed : float
            The rotor rotation speed. Must be an element from the speed_range argument
            passed to the class (rad/s).
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm pkpk')

        Returns
        -------
        major_axis_vector : np.ndarray
            major_axis_vector[0, :] = forward vector
            major_axis_vector[1, :] = backward vector
            major_axis_vector[2, :] = major axis angle
            major_axis_vector[3, :] = major axis vector for the maximum major axis angle
            major_axis_vector[4, :] = absolute values for major axes vectors
        """
        nodes = self.rotor.nodes
        ndof = self.rotor.number_dof

        major_axis_vector = np.zeros((5, len(nodes)), dtype=complex)
        idx = np.where(np.isclose(self.speed_range, speed, atol=1e-6))[0][0]

        unit_type = str(Q_(1, amplitude_units).dimensionality)
        try:
            response = self.__dict__[self.default_units[unit_type][1]]
        except KeyError:
            raise ValueError(
                "Not supported unit. Dimensionality options are '[length]', '[speed]', '[acceleration]'"
            )

        for i, n in enumerate(nodes):
            dofx = ndof * n
            dofy = ndof * n + 1

            # Relative angle between probes (90°)
            Rel_ang = np.exp(1j * np.pi / 2)

            # Foward and Backward vectors
            fow = response[dofx, idx] / 2 + Rel_ang * response[dofy, idx] / 2
            back = (
                np.conj(response[dofx, idx]) / 2
                + Rel_ang * np.conj(response[dofy, idx]) / 2
            )

            ang_fow = np.angle(fow)
            if ang_fow < 0:
                ang_fow += 2 * np.pi

            ang_back = np.angle(back)
            if ang_back < 0:
                ang_back += 2 * np.pi

            # Major axis angles
            ang_maj_ax = (ang_back - ang_fow) / 2

            # Adjusting points to the same quadrant
            if ang_maj_ax > np.pi:
                ang_maj_ax -= np.pi

            major_axis_vector[0, i] = fow
            major_axis_vector[1, i] = back
            major_axis_vector[2, i] = ang_maj_ax

        max_major_axis_angle = np.max(major_axis_vector[2])

        # fmt: off
        major_axis_vector[3] = (
            major_axis_vector[0] * np.exp(1j * max_major_axis_angle) +
            major_axis_vector[1] * np.exp(-1j * max_major_axis_angle)
        )
        major_axis_vector[4] = np.abs(
            major_axis_vector[0] * np.exp(1j * major_axis_vector[2]) +
            major_axis_vector[1] * np.exp(-1j * major_axis_vector[2])
        )
        # fmt: on

        return major_axis_vector

    def _calculate_bending_moment(self, speed):
        """Calculate the bending moment in X and Y directions.

        This method calculate forces and moments on nodal positions for a deflected
        shape configuration.

        Parameters
        ----------
        speed : float
            The rotor rotation speed. Must be an element from the speed_range argument
            passed to the class (rad/s).

        Returns
        -------
        Mx : array
            Bending Moment on X directon.
        My : array
            Bending Moment on Y directon.
        """
        idx = np.where(np.isclose(self.speed_range, speed, atol=1e-6))[0][0]
        mag = np.abs(self.forced_resp[:, idx])
        phase = np.angle(self.forced_resp[:, idx])
        num_dof = self.rotor.number_dof
        nodes = self.rotor.nodes

        Mx = np.zeros_like(nodes, dtype=np.float64)
        My = np.zeros_like(nodes, dtype=np.float64)
        mag = mag * np.cos(-phase)

        # fmt: off
        for i, el in enumerate(self.rotor.shaft_elements):
            x = (-el.material.E * el.Ie / el.L ** 2) * np.array([
                [-6, +6, -4 * el.L, -2 * el.L],
                [+6, -6, +2 * el.L, +4 * el.L],
            ])
            response_x = np.array([
                [mag[num_dof * el.n_l + 0]],
                [mag[num_dof * el.n_r + 0]],
                [mag[num_dof * el.n_l + int(num_dof / 2) + 1]],
                [mag[num_dof * el.n_r + int(num_dof / 2) + 1]],
            ])

            Mx[[el.n_l, el.n_r]] += (x @ response_x).flatten()

            y = (-el.material.E * el.Ie / el.L ** 2) * np.array([
                [-6, +6, +4 * el.L, +2 * el.L],
                [+6, -6, -2 * el.L, -4 * el.L],
            ])
            response_y = np.array([
                [mag[num_dof * el.n_l + 1]],
                [mag[num_dof * el.n_r + 1]],
                [mag[num_dof * el.n_l + int(num_dof / 2) + 0]],
                [mag[num_dof * el.n_r + int(num_dof / 2) + 0]],
            ])
            My[[el.n_l, el.n_r]] += (y @ response_y).flatten()
        # fmt: on

        return Mx, My

    @check_units
    def plot_deflected_shape_2d(
        self,
        speed,
        amplitude_units="m",
        phase_units="rad",
        rotor_length_units="m",
        fig=None,
        **kwargs,
    ):
        """Plot the 2D deflected shape diagram.

        Parameters
        ----------
        speed : float, pint.Quantity
            The rotor rotation speed. Must be an element from the speed_range argument
            passed to the class.
            Default unit is rad/s.
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm pkpk')
        phase_units : str, optional
            Phase units.
            Default is "rad"
        rotor_length_units : str, optional
            Displacement units.
            Default is 'm'.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the deflected shape
            plot layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        if not any(np.isclose(self.speed_range, speed, atol=1e-6)):
            raise ValueError("No data available for this speed value.")

        unit_type = str(Q_(1, amplitude_units).dimensionality)
        try:
            base_unit = self.default_units[unit_type][0]
        except KeyError:
            raise ValueError(
                "Not supported unit. Dimensionality options are '[length]', '[speed]', '[acceleration]'"
            )

        # get response with the right displacement units and speed
        response = self.__dict__[self.default_units[unit_type][1]]
        idx = np.where(np.isclose(self.speed_range, speed, atol=1e-6))[0][0]
        response = Q_(response[:, idx], base_unit).to(amplitude_units).m

        shape = Shape(
            vector=response,
            nodes=self.rotor.nodes,
            nodes_pos=self.rotor.nodes_pos,
            shaft_elements_length=self.rotor.shaft_elements_length,
            number_dof=self.rotor.number_dof,
        )

        if fig is None:
            fig = go.Figure()
        fig = shape.plot_2d(
            phase_units=phase_units, length_units=rotor_length_units, fig=fig
        )

        # customize hovertemplate
        fig.update_traces(
            selector=dict(name="major"),
            hovertemplate=(
                f"Amplitude ({amplitude_units}): %{{y:.2e}}<br>"
                + f"Phase ({phase_units}): %{{customdata:.2f}}<br>"
                + f"Nodal Position ({rotor_length_units}): %{{x:.2f}}"
            ),
        )
        fig.update_yaxes(
            title_text=f"Major Axis Amplitude ({amplitude_units})",
        )
        fig.update_layout(**kwargs)

        return fig

    def plot_deflected_shape_3d(
        self,
        speed,
        amplitude_units="m",
        phase_units="rad",
        rotor_length_units="m",
        fig=None,
        **kwargs,
    ):
        """Plot the 3D deflected shape diagram.

        Parameters
        ----------
        speed : float
            The rotor rotation speed. Must be an element from the speed_range argument
            passed to the class (rad/s).
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm pkpk')
        phase_units : str, optional
            Phase units.
            Default is "rad"
        rotor_length_units : str, optional
            Rotor Length units.
            Default is 'm'.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the deflected shape
            plot layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        if not any(np.isclose(self.speed_range, speed, atol=1e-6)):
            raise ValueError("No data available for this speed value.")

        unit_type = str(Q_(1, amplitude_units).dimensionality)
        try:
            base_unit = self.default_units[unit_type][0]
        except KeyError:
            raise ValueError(
                "Not supported unit. Dimensionality options are '[length]', '[speed]', '[acceleration]'"
            )

        if not any(np.isclose(self.speed_range, speed, atol=1e-6)):
            raise ValueError("No data available for this speed value.")

        unit_type = str(Q_(1, amplitude_units).dimensionality)
        try:
            base_unit = self.default_units[unit_type][0]
        except KeyError:
            raise ValueError(
                "Not supported unit. Dimensionality options are '[length]', '[speed]', '[acceleration]'"
            )

        # get response with the right displacement units and speed
        response = self.__dict__[self.default_units[unit_type][1]]
        idx = np.where(np.isclose(self.speed_range, speed, atol=1e-6))[0][0]
        response = Q_(response[:, idx], base_unit).to(amplitude_units).m
        unbalance = self.unbalance

        shape = Shape(
            vector=response,
            nodes=self.rotor.nodes,
            nodes_pos=self.rotor.nodes_pos,
            shaft_elements_length=self.rotor.shaft_elements_length,
            number_dof=self.rotor.number_dof,
            center_line_pos=self.rotor.center_line_pos,
        )

        if fig is None:
            fig = go.Figure()

        plot_range = Q_(np.max(shape.major_axis) * 1.5, "m").to(amplitude_units).m
        fig = shape._axes_indicator_3d(fig, rotor_length_units, plot_range)
        fig = shape.plot_3d(
            phase_units=phase_units, length_units=rotor_length_units, fig=fig
        )

        # plot unbalance markers
        if unbalance is not None:
            for i, n, amplitude, phase in zip(
                range(unbalance.shape[1]),
                unbalance[0],
                unbalance[1],
                unbalance[2],
                strict=True,
            ):
                # scale unbalance marker to half the maximum major axis
                n = int(n)
                scaled_amplitude = np.max(shape.major_axis) / 2
                x = scaled_amplitude * np.cos(phase)
                y = scaled_amplitude * np.sin(phase)
                z_pos = Q_(shape.nodes_pos[n], "m").to(rotor_length_units).m
                offset = shape.node_offsets[n]

                fig.add_trace(
                    go.Scatter3d(
                        y=[z_pos, z_pos],
                        x=[0, Q_(x, "m").to(amplitude_units).m],
                        z=[offset, offset + Q_(y, "m").to(amplitude_units).m],
                        mode="lines",
                        line=dict(color=tableau_colors["red"]),
                        legendgroup="Unbalance",
                        hoverinfo="none",
                        showlegend=False,
                    )
                )
                fig.add_trace(
                    go.Scatter3d(
                        y=[z_pos],
                        x=[Q_(x, "m").to(amplitude_units).m],
                        z=[offset + Q_(y, "m").to(amplitude_units).m],
                        mode="markers",
                        marker=dict(color=tableau_colors["red"], symbol="diamond"),
                        name="Unbalance",
                        legendgroup="Unbalance",
                        showlegend=True if i == 0 else False,
                        hovertemplate=(
                            f"Node: {n}<br>"
                            + f"Magnitude: {amplitude:.2e}<br>"
                            + f"Phase: {phase:.2f}"
                        ),
                    )
                )

        # customize hovertemplate
        fig.update_traces(
            selector=dict(name="Major axis"),
            hovertemplate=(
                "Nodal Position: %{x:.2f}<br>"
                + "Major axis: %{customdata[0]:.2e}<br>"
                + "Angle: %{customdata[1]:.2f}"
            ),
        )

        offsets = shape.center_line_offsets
        z_axis = dict(
            title=dict(text=f"Amplitude y ({amplitude_units})"),
            range=[offsets.min() - plot_range, offsets.max() + plot_range],
            nticks=5,
        )
        if len(offsets) > 1:
            ticks = np.array([-plot_range, 0, plot_range])
            z_axis["tickvals"] = (offsets[:, None] + ticks).ravel()
            z_axis["ticktext"] = [f"{t:.1e}" for t in np.tile(ticks, len(offsets))]
            fig.add_annotation(
                text="Note: center lines are spaced for display; the ticks give the amplitude of each.",
                xref="paper",
                yref="paper",
                x=1,
                y=0,
                showarrow=False,
            )

        fig.update_layout(
            scene=dict(
                xaxis=dict(
                    title=dict(text=f"Amplitude x ({amplitude_units})"),
                    range=[plot_range, -plot_range],
                    nticks=5,
                ),
                yaxis=dict(
                    title=dict(text=f"Rotor Length ({rotor_length_units})"),
                    nticks=5,
                ),
                zaxis=z_axis,
            ),
            **kwargs,
        )

        return fig

    def plot_bending_moment(
        self,
        speed,
        moment_units="N*m",
        rotor_length_units="m",
        fig=None,
        **kwargs,
    ):
        """Plot the bending moment diagram.

        Parameters
        ----------
        speed : float
            The rotor rotation speed. Must be an element from the speed_range argument
            passed to the class (rad/s).
        moment_units : str, optional
            Moment units.
            Default is 'N*m'.
        rotor_length_units : str
            Rotor Length units.
            Default is m.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the deflected shape
            plot layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        if not any(np.isclose(self.speed_range, speed, atol=1e-6)):
            raise ValueError("No data available for this speed value.")

        Mx, My = self._calculate_bending_moment(speed=speed)
        Mx = Q_(Mx, "N*m").to(moment_units).m
        My = Q_(My, "N*m").to(moment_units).m
        Mr = np.sqrt(Mx**2 + My**2)

        nodes_pos = Q_(self.rotor.nodes_pos, "m").to(rotor_length_units).m

        if fig is None:
            fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=nodes_pos,
                y=Mx,
                mode="lines",
                name=f"Bending Moment (X dir.) ({moment_units})",
                legendgroup="Mx",
                showlegend=True,
                hovertemplate=f"Nodal Position: %{{x:.2f}}<br>Mx ({moment_units}): %{{y:.2e}}",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=nodes_pos,
                y=My,
                mode="lines",
                name=f"Bending Moment (Y dir.) ({moment_units})",
                legendgroup="My",
                showlegend=True,
                hovertemplate=f"Nodal Position: %{{x:.2f}}<br>My ({moment_units}): %{{y:.2e}}",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=nodes_pos,
                y=Mr,
                mode="lines",
                name=f"Bending Moment (abs) ({moment_units})",
                legendgroup="Mr",
                showlegend=True,
                hovertemplate=f"Nodal Position: %{{x:.2f}}<br>Mr ({moment_units}): %{{y:.2e}}",
            )
        )

        # plot center line
        fig.add_trace(
            go.Scatter(
                x=nodes_pos,
                y=np.zeros_like(nodes_pos),
                mode="lines",
                line=dict(color="black", dash="dashdot"),
                showlegend=False,
                hoverinfo="none",
            )
        )

        fig.update_xaxes(title_text=f"Rotor Length ({rotor_length_units})")
        fig.update_yaxes(title_text=f"Bending Moment ({moment_units})")
        fig.update_layout(
            legend=dict(
                orientation="h",
                xanchor="center",
                yanchor="bottom",
                x=0.5,
                y=-0.3,
                yref="container",
            ),
            **kwargs,
        )

        return fig

    @check_units
    def plot_deflected_shape(
        self,
        speed,
        frequency_units="rad/s",
        amplitude_units="m",
        phase_units="rad",
        rotor_length_units="m",
        moment_units="N*m",
        shape2d_kwargs=None,
        shape3d_kwargs=None,
        bm_kwargs=None,
        subplot_kwargs=None,
    ):
        """Plot deflected shape diagrams.

        This method returns a subplot with:
            - 3D view deflected shape;
            - 2D view deflected shape - Major Axis;
            - Bending Moment Diagram;

        Parameters
        ----------
        speed : float, pint.Quantity
            The rotor rotation speed. Must be an element from the speed_range argument
            passed to the class (rad/s).
        frequency_units : str, optional
            Frequency units.
            Default is "rad/s"
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m/N" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm/N pkpk')
        phase_untis : str, optional
            Phase units.
            Default is "rad".
        rotor_length_units : str, optional
            Rotor length units.
            Default is 'm'.
        moment_units : str
            Moment units.
            Default is 'N*m'
        shape2d_kwargs : optional
            Additional key word arguments can be passed to change the 2D deflected shape
            plot layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        shape3d_kwargs : optional
            Additional key word arguments can be passed to change the 3D deflected shape
            plot layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        bm_kwargs : optional
            Additional key word arguments can be passed to change the bending moment
            diagram plot layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        subplot_kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...). This kwargs override "mag_kwargs" and
            "phase_kwargs" dictionaries.
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        subplots : Plotly graph_objects.make_subplots()
            Plotly figure with Amplitude vs Frequency and Phase vs Frequency and
            polar Amplitude vs Phase plots.
        """
        shape2d_kwargs = {} if shape2d_kwargs is None else copy.copy(shape2d_kwargs)
        shape3d_kwargs = {} if shape3d_kwargs is None else copy.copy(shape3d_kwargs)
        bm_kwargs = {} if bm_kwargs is None else copy.copy(bm_kwargs)
        subplot_kwargs = {} if subplot_kwargs is None else copy.copy(subplot_kwargs)
        speed_str = Q_(speed, "rad/s").to(frequency_units).m

        fig0 = self.plot_deflected_shape_2d(
            speed,
            amplitude_units=amplitude_units,
            phase_units=phase_units,
            rotor_length_units=rotor_length_units,
            **shape2d_kwargs,
        )
        fig1 = self.plot_deflected_shape_3d(
            speed,
            amplitude_units=amplitude_units,
            phase_units=phase_units,
            rotor_length_units=rotor_length_units,
            **shape3d_kwargs,
        )
        fig2 = self.plot_bending_moment(
            speed,
            moment_units=moment_units,
            rotor_length_units=rotor_length_units,
            **bm_kwargs,
        )

        subplots = make_subplots(
            rows=2,
            cols=2,
            specs=[[{}, {"type": "scene", "rowspan": 2}], [{}, None]],
            shared_xaxes=True,
            vertical_spacing=0.02,
        )
        for data in fig0["data"]:
            subplots.add_trace(data, row=1, col=1)
        for data in fig1["data"]:
            subplots.add_trace(data, row=1, col=2)
        for data in fig2["data"]:
            subplots.add_trace(data, row=2, col=1)

        subplots.update_yaxes(fig0.layout.yaxis, row=1, col=1)
        subplots.update_xaxes(fig2.layout.xaxis, row=2, col=1)
        subplots.update_yaxes(fig2.layout.yaxis, row=2, col=1)
        subplots.update_layout(
            height=600,
            scene=dict(
                bgcolor=fig1.layout.scene.bgcolor,
                xaxis=fig1.layout.scene.xaxis,
                yaxis=fig1.layout.scene.yaxis,
                zaxis=fig1.layout.scene.zaxis,
                domain=dict(x=[0.47, 1]),
                aspectmode=fig1.layout.scene.aspectmode,
                aspectratio=fig1.layout.scene.aspectratio,
            ),
            title=dict(
                text=f"Deflected Shape<br>Speed = {speed_str} {frequency_units}",
            ),
            legend=dict(
                orientation="h",
                xanchor="center",
                yanchor="bottom",
                x=0.5,
                y=-0.3,
                yref="container",
            ),
            **subplot_kwargs,
        )

        return subplots


class StaticResults(Results):
    """Class used to store results and provide plots for Static Analysis.

    This class plots free-body diagram, deformed shaft, shearing
    force diagram and bending moment diagram.

    Parameters
    ----------
    deformation : array
        shaft displacement in y direction.
    Vx : array
        shearing force array.
    Bm : array
        bending moment array.
    w_shaft : dataframe
        shaft dataframe
    disk_forces : dict
        Indicates the force exerted by each disk.
    bearing_forces : dict
        Relates the static force at each node due to the bearing reaction forces.
    nodes : list
        list of nodes numbers.
    nodes_pos : list
        list of nodes positions.
    Vx_axis : array
        X axis for displaying shearing force and bending moment.

    Returns
    -------
    fig : Plotly graph_objects.Figure()
        Plotly figure with Static Analysis plots depending on which method
        is called.
    """

    def __init__(
        self,
        deformation,
        Vx,
        Bm,
        w_shaft,
        disk_forces,
        bearing_forces,
        nodes,
        nodes_pos,
        Vx_axis,
    ):
        self.deformation = deformation
        self.Vx = Vx
        self.Bm = Bm
        self.w_shaft = w_shaft
        self.disk_forces = disk_forces
        self.bearing_forces = bearing_forces
        self.nodes = nodes
        self.nodes_pos = nodes_pos
        self.Vx_axis = Vx_axis

    def plot_deformation(
        self, deformation_units="m", rotor_length_units="m", fig=None, **kwargs
    ):
        """Plot the shaft static deformation.

        This method plots:
            deformed shaft

        Parameters
        ----------
        deformation_units : str
            Deformation units.
            Default is 'm'.
        rotor_length_units : str
            Rotor Length units.
            Default is 'm'.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        if fig is None:
            fig = go.Figure()

        shaft_end = self.nodes_pos[-1]
        shaft_end = Q_(shaft_end, "m").to(rotor_length_units).m

        # fig - plot centerline
        fig.add_trace(
            go.Scatter(
                x=[-0.01 * shaft_end, 1.01 * shaft_end],
                y=[0, 0],
                mode="lines",
                line=dict(color="black", dash="dashdot"),
                showlegend=False,
                hoverinfo="none",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=Q_(self.nodes_pos, "m").to(rotor_length_units).m,
                y=Q_(self.deformation, "m").to(deformation_units).m,
                mode="lines",
                line_shape="spline",
                line_smoothing=1.0,
                name=f"Shaft",
                showlegend=True,
                hovertemplate=(
                    f"Rotor Length ({rotor_length_units}): %{{x:.2f}}<br>Displacement ({deformation_units}): %{{y:.2e}}"
                ),
            )
        )

        fig.update_xaxes(title_text=f"Rotor Length ({rotor_length_units})")
        fig.update_yaxes(title_text=f"Deformation ({deformation_units})")
        fig.update_layout(title=dict(text="Static Deformation"), **kwargs)

        return fig

    def plot_free_body_diagram(
        self, force_units="N", rotor_length_units="m", fig=None, **kwargs
    ):
        """Plot the rotor free-body diagram.

        Parameters
        ----------
        force_units : str
            Force units.
            Default is 'N'.
        rotor_length_units : str
            Rotor Length units.
            Default is 'm'.
        subplots : Plotly graph_objects.make_subplots()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. plot_bgcolor="white", ...).
            *See Plotly Python make_subplot Reference for more information.

        Returns
        -------
        subplots : Plotly graph_objects.make_subplots()
            The figure object with the plot.
        """
        col = cols = 1
        row = rows = 1
        if fig is None:
            fig = make_subplots(
                rows=rows,
                cols=cols,
                subplot_titles=["Free-Body Diagram"],
            )

        y_start = 5.0
        nodes_pos = self.nodes_pos
        nodes = self.nodes

        fig.add_trace(
            go.Scatter(
                x=Q_(nodes_pos, "m").to(rotor_length_units).m,
                y=np.zeros(len(nodes_pos)),
                mode="lines",
                line=dict(color="black"),
                hoverinfo="none",
                showlegend=False,
            ),
            row=row,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=Q_(nodes_pos, "m").to(rotor_length_units).m,
                y=[y_start] * len(nodes_pos),
                mode="lines",
                line=dict(color="black"),
                hoverinfo="none",
                showlegend=False,
            ),
            row=row,
            col=col,
        )

        # fig - plot arrows indicating shaft weight distribution
        text = "{:.2f}".format(Q_(self.w_shaft, "N").to(force_units).m)
        ini = nodes_pos[0]
        fin = nodes_pos[-1]
        arrows_list = np.arange(ini, 1.01 * fin, (fin - ini) / 5.0)
        for node in arrows_list:
            fig.add_annotation(
                x=Q_(node, "m").to(rotor_length_units).m,
                y=0,
                axref="x{}".format(1),
                ayref="y{}".format(1),
                showarrow=True,
                arrowhead=2,
                arrowsize=1,
                arrowwidth=5,
                arrowcolor="DimGray",
                ax=Q_(node, "m").to(rotor_length_units).m,
                ay=y_start * 1.08,
                row=row,
                col=col,
            )
        fig.add_annotation(
            x=Q_(nodes_pos[0], "m").to(rotor_length_units).m,
            y=y_start,
            xref="x{}".format(1),
            yref="y{}".format(1),
            xshift=125,
            yshift=20,
            text=f"Shaft weight = {text}{force_units}",
            align="right",
            showarrow=False,
        )

        # plot bearing reaction forces
        for k, v in self.bearing_forces.items():
            _, node = k.split("_")
            node = int(node)
            if node in nodes:
                text = f"{Q_(v, 'N').to(force_units).m:.2f}"
                var = 1 if v < 0 else -1
                fig.add_annotation(
                    x=Q_(nodes_pos[nodes.index(node)], "m").to(rotor_length_units).m,
                    y=0,
                    axref="x{}".format(1),
                    ayref="y{}".format(1),
                    text=f"Fb = {text}{force_units}",
                    textangle=90,
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=5,
                    arrowcolor="DarkSalmon",
                    ax=Q_(nodes_pos[nodes.index(node)], "m").to(rotor_length_units).m,
                    ay=var * 2.5 * y_start,
                    row=row,
                    col=col,
                )

            # plot disk forces
            for k, v in self.disk_forces.items():
                _, node = k.split("_")
                node = int(node)
                if node in nodes:
                    text = f"{-Q_(v, 'N').to(force_units).m:.2f}"
                    fig.add_annotation(
                        x=Q_(nodes_pos[nodes.index(node)], "m")
                        .to(rotor_length_units)
                        .m,
                        y=0,
                        axref="x{}".format(1),
                        ayref="y{}".format(1),
                        text=f"Fd = {text}{force_units}",
                        textangle=270,
                        showarrow=True,
                        arrowhead=2,
                        arrowsize=1,
                        arrowwidth=5,
                        arrowcolor="FireBrick",
                        ax=Q_(nodes_pos[nodes.index(node)], "m")
                        .to(rotor_length_units)
                        .m,
                        ay=2.5 * y_start,
                        row=row,
                        col=col,
                    )

            fig.update_xaxes(
                title_text=f"Rotor Length ({rotor_length_units})", row=row, col=col
            )
            fig.update_yaxes(
                visible=False, gridcolor="lightgray", showline=False, row=row, col=col
            )
            # j += 1

        fig.update_layout(**kwargs)

        return fig

    def plot_shearing_force(
        self, force_units="N", rotor_length_units="m", fig=None, **kwargs
    ):
        """Plot the rotor shearing force diagram.

        This method plots:
            shearing force diagram.

        Parameters
        ----------
        force_units : str
            Force units.
            Default is 'N'.
        rotor_length_units : str
            Rotor Length units.
            Default is 'm'.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        if fig is None:
            fig = go.Figure()

        shaft_end = Q_(self.nodes_pos[-1], "m").to(rotor_length_units).m

        # fig - plot centerline
        fig.add_trace(
            go.Scatter(
                x=[-0.1 * shaft_end, 1.1 * shaft_end],
                y=[0, 0],
                mode="lines",
                line=dict(color="black", dash="dashdot"),
                showlegend=False,
                hoverinfo="none",
            )
        )

        Vx, Vx_axis = self.Vx, self.Vx_axis
        fig.add_trace(
            go.Scatter(
                x=Q_(Vx_axis, "m").to(rotor_length_units).m,
                y=Q_(Vx, "N").to(force_units).m,
                mode="lines",
                name=f"Shaft",
                legendgroup=f"Shaft",
                showlegend=True,
                hovertemplate=(
                    f"Rotor Length ({rotor_length_units}): %{{x:.2f}}<br>Shearing Force ({force_units}): %{{y:.2f}}"
                ),
            )
        )

        fig.update_xaxes(
            title_text=f"Rotor Length ({rotor_length_units})",
            range=[-0.1 * shaft_end, 1.1 * shaft_end],
        )
        fig.update_yaxes(title_text=f"Force ({force_units})")
        fig.update_layout(title=dict(text="Shearing Force Diagram"), **kwargs)

        return fig

    def plot_bending_moment(
        self, moment_units="N*m", rotor_length_units="m", fig=None, **kwargs
    ):
        """Plot the rotor bending moment diagram.

        This method plots:
            bending moment diagram.

        Parameters
        ----------
        moment_units : str, optional
            Moment units.
            Default is 'N*m'.
        rotor_length_units : str
            Rotor Length units.
            Default is 'm'.
        fig : Plotly graph_objects.Figure()
            Plotly figure with the bending moment diagram plot

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            Plotly figure with the bending moment diagram plot
        """
        if fig is None:
            fig = go.Figure()

        shaft_end = Q_(self.nodes_pos[-1], "m").to(rotor_length_units).m

        # fig - plot centerline
        fig.add_trace(
            go.Scatter(
                x=[-0.1 * shaft_end, 1.1 * shaft_end],
                y=[0, 0],
                mode="lines",
                line=dict(color="black", dash="dashdot"),
                showlegend=False,
                hoverinfo="none",
            )
        )

        Bm, nodes_pos = self.Bm, self.Vx_axis
        fig.add_trace(
            go.Scatter(
                x=Q_(nodes_pos, "m").to(rotor_length_units).m,
                y=Q_(Bm, "N*m").to(moment_units).m,
                mode="lines",
                line_shape="spline",
                line_smoothing=1.0,
                name=f"Shaft",
                legendgroup=f"Shaft",
                showlegend=True,
                hovertemplate=(
                    f"Rotor Length ({rotor_length_units}): %{{x:.2f}}<br>Bending Moment ({moment_units}): %{{y:.2f}}"
                ),
            )
        )

        fig.update_xaxes(title_text=f"Rotor Length ({rotor_length_units})")
        fig.update_yaxes(title_text=f"Bending Moment ({moment_units})")
        fig.update_layout(title=dict(text="Bending Moment Diagram"), **kwargs)

        return fig


class SummaryResults(Results):
    """Class used to store results and provide plots rotor summary.

    This class aims to present a summary of the main parameters and attributes
    from a rotor model. The data is presented in a table format.

    Parameters
    ----------
    df_shaft: dataframe
        shaft dataframe
    df_disks: dataframe
        disks dataframe
    df_bearings: dataframe
        bearings dataframe
    brg_forces: list
        list of reaction forces on bearings
    CG: float, list
        Axial position of the rotor center of gravity (m). A list gives one
        value per rotor.
    Ip: float, list
        Rotor polar moment of inertia around the center line (kg.m²). A list
        gives one value per rotor.
    It: float, list
        Rotor transverse moment of inertia around the center of gravity
        (kg.m²). A list gives one value per rotor.
    tag: str, list
        Rotor tag. A list gives one value per rotor.
    nodes: list, optional
        First and last node of each rotor, as a list of (first, last) pairs,
        used when CG, Ip, It and tag are lists. Default is None, which takes
        the whole model as a single rotor.

    Returns
    -------
    fig : Plotly graph_objects.make_subplots()
        The figure object with the tables plot.
    """

    def __init__(
        self,
        df_shaft,
        df_disks,
        df_bearings,
        brg_forces,
        CG,
        Ip,
        It,
        tag,
        nodes=None,
    ):
        self.df_shaft = df_shaft
        self.df_disks = df_disks
        self.df_bearings = df_bearings
        self.brg_forces = brg_forces
        self.CG = CG
        self.Ip = Ip
        self.It = It
        self.tag = tag
        self.nodes = nodes

    def plot(self, length_units="m", mass_units="kg", force_units="N"):
        """Plot the summary table.

        This method plots:
            Table with summary of rotor parameters and attributes

        Parameters
        ----------
        length_units : str, optional
            Length units used for positions, lengths and CG.
            Default is 'm'.
        mass_units : str, optional
            Mass units used for masses.
            Default is 'kg'.
        force_units : str, optional
            Force units used for bearing forces.
            Default is 'N'.

        Returns
        -------
        fig : Plotly graph_objects.make_subplots()
            The figure object with the tables plot.

        Notes
        -----
        No check is made to ensure the provided units form a consistent unit
        system. Inertia is always shown as ``length_units² * mass_units``.
        """
        inertia_units = f"{length_units}**2*{mass_units}"
        inertia_units_dis = f" ({length_units}²*{mass_units})"

        materials = [mat.name for mat in self.df_shaft["material"]]

        shaft_data = {
            "Shaft number": self.df_shaft["shaft_number"],
            "Left station": self.df_shaft["n_l"],
            "Right station": self.df_shaft["n_r"],
            "Elem number": self.df_shaft["_n"],
            f"Beam left loc ({length_units})": pd.Series(
                Q_(self.df_shaft["nodes_pos_l"].to_list(), "m").to(length_units).m
            ).map("{:.3f}".format),
            f"Length ({length_units})": pd.Series(
                Q_(self.df_shaft["L"].to_list(), "m").to(length_units).m
            ).map("{:.3f}".format),
            f"Axial CG Pos ({length_units})": pd.Series(
                Q_(self.df_shaft["axial_cg_pos"].to_list(), "m").to(length_units).m
            ).map("{:.3f}".format),
            f"Beam right loc ({length_units})": pd.Series(
                Q_(self.df_shaft["nodes_pos_r"].to_list(), "m").to(length_units).m
            ).map("{:.3f}".format),
            "Material": materials,
            f"Mass ({mass_units})": pd.Series(
                Q_(self.df_shaft["m"].to_list(), "kg").to(mass_units).m
            ).map("{:.3f}".format),
            f"Inertia{inertia_units_dis}": pd.Series(
                Q_(self.df_shaft["Im"].to_list(), "m**2*kg").to(inertia_units).m
            ).map("{:.3e}".format),
        }

        tags = np.atleast_1d(self.tag)
        nodes = self.nodes
        if nodes is None:
            nodes = [(self.df_shaft["n_l"].iloc[0], self.df_shaft["n_r"].iloc[-1])]

        starts, lengths, masses = [], [], []
        for first, last in nodes:
            shafts = self.df_shaft[
                (self.df_shaft["n_l"] >= first) & (self.df_shaft["n_r"] <= last)
            ]
            disks = self.df_disks[
                (self.df_disks["n"] >= first) & (self.df_disks["n"] <= last)
            ]
            starts.append(shafts["nodes_pos_l"].min())
            lengths.append(shafts["nodes_pos_r"].max() - shafts["nodes_pos_l"].min())
            masses.append(np.sum(shafts["m"]) + np.sum(disks["m"]))

        def fmt(values, units, to_units, spec):
            values = Q_(np.atleast_1d(values).astype(float), units).to(to_units).m
            return [spec.format(v) for v in values]

        rotor_data = {
            "Tag": list(tags),
            "Starting node": [first for first, _ in nodes],
            "Ending node": [last for _, last in nodes],
            f"Starting point ({length_units})": fmt(
                starts, "m", length_units, "{:.3f}"
            ),
            f"Total length ({length_units})": fmt(lengths, "m", length_units, "{:.3f}"),
            f"CG ({length_units})": fmt(self.CG, "m", length_units, "{:.3f}"),
            f"Ip{inertia_units_dis}": fmt(self.Ip, "m**2*kg", inertia_units, "{:.3e}"),
            f"It{inertia_units_dis}": fmt(self.It, "m**2*kg", inertia_units, "{:.3e}"),
            f"Rotor Mass ({mass_units})": fmt(masses, "kg", mass_units, "{:.3f}"),
        }

        disk_data = {
            "Tag": self.df_disks["tag"],
            "Shaft number": self.df_disks["shaft_number"],
            "Node": self.df_disks["n"],
            f"Nodal Position ({length_units})": pd.Series(
                Q_(self.df_disks["nodes_pos_l"].to_list(), "m").to(length_units).m
            ).map("{:.3f}".format),
            f"Mass ({mass_units})": pd.Series(
                Q_(self.df_disks["m"].to_list(), "kg").to(mass_units).m
            ).map("{:.3f}".format),
            f"Ip{inertia_units_dis}": pd.Series(
                Q_(self.df_disks["Ip"].to_list(), "m**2*kg").to(inertia_units).m
            ).map("{:.3e}".format),
        }

        # matched by tag: elements without radial support (thrust bearings,
        # seals) have no static reaction and show "-"
        bearing_forces = [
            "{:.4g}".format(
                float(Q_(float(self.brg_forces[tag]), "N").to(force_units).m)
            )
            if tag in self.brg_forces
            else "-"
            for tag in self.df_bearings["tag"]
        ]
        bearing_data = {
            "Tag": self.df_bearings["tag"],
            "Shaft number": self.df_bearings["shaft_number"],
            "Node": self.df_bearings["n"],
            "N_link": self.df_bearings["n_link"],
            f"Nodal Position ({length_units})": pd.Series(
                Q_(self.df_bearings["nodes_pos_l"].to_list(), "m").to(length_units).m
            ).map("{:.3f}".format),
            f"Bearing force ({force_units})": bearing_forces,
        }

        fig = make_subplots(
            rows=2,
            cols=2,
            specs=[
                [{"type": "table"}, {"type": "table"}],
                [{"type": "table"}, {"type": "table"}],
            ],
            subplot_titles=[
                "Rotor data",
                "Shaft Element data",
                "Disk Element data",
                "Bearing Element data",
            ],
        )
        colors = ["#ffffff", "#c4d9ed"]
        fig.add_trace(
            go.Table(
                header=dict(
                    values=["{}".format(k) for k in rotor_data.keys()],
                    font=dict(size=12, color="white"),
                    line=dict(color="#1f4060", width=1.5),
                    fill=dict(color="#1f4060"),
                    align="center",
                ),
                cells=dict(
                    values=list(rotor_data.values()),
                    font=dict(size=12),
                    line=dict(color="#1f4060"),
                    fill=dict(color="white"),
                    align="center",
                    height=25,
                ),
            ),
            row=1,
            col=1,
        )

        cell_colors = [colors[i % 2] for i in range(len(materials))]
        fig.add_trace(
            go.Table(
                header=dict(
                    values=["{}".format(k) for k in shaft_data.keys()],
                    font=dict(family="Verdana", size=12, color="white"),
                    line=dict(color="#1e4162", width=1.5),
                    fill=dict(color="#1e4162"),
                    align="center",
                ),
                cells=dict(
                    values=list(shaft_data.values()),
                    font=dict(family="Verdana", size=12, color="#12263b"),
                    line=dict(color="#c4d9ed", width=1.5),
                    fill=dict(color=[cell_colors * len(shaft_data)]),
                    align="center",
                    height=25,
                ),
            ),
            row=1,
            col=2,
        )

        cell_colors = [colors[i % 2] for i in range(len(self.df_disks["tag"]))]
        fig.add_trace(
            go.Table(
                header=dict(
                    values=["{}".format(k) for k in disk_data.keys()],
                    font=dict(family="Verdana", size=12, color="white"),
                    line=dict(color="#1e4162", width=1.5),
                    fill=dict(color="#1e4162"),
                    align="center",
                ),
                cells=dict(
                    values=list(disk_data.values()),
                    font=dict(family="Verdana", size=12, color="#12263b"),
                    line=dict(color="#c4d9ed", width=1.5),
                    fill=dict(color=[cell_colors * len(shaft_data)]),
                    align="center",
                    height=25,
                ),
            ),
            row=2,
            col=1,
        )

        cell_colors = [colors[i % 2] for i in range(len(self.df_bearings["tag"]))]
        fig.add_trace(
            go.Table(
                header=dict(
                    values=["{}".format(k) for k in bearing_data.keys()],
                    font=dict(family="Verdana", size=12, color="white"),
                    line=dict(color="#1e4162", width=1.5),
                    fill=dict(color="#1e4162"),
                    align="center",
                ),
                cells=dict(
                    values=list(bearing_data.values()),
                    font=dict(family="Verdana", size=12, color="#12263b"),
                    line=dict(color="#c4d9ed", width=1.5),
                    fill=dict(color=[cell_colors * len(shaft_data)]),
                    align="center",
                    height=25,
                ),
            ),
            row=2,
            col=2,
        )
        return fig


class MeshConvergenceResults(Results):
    """Store and plot the results of a mesh convergence analysis.

    Parameters
    ----------
    rotor : ross.Rotor
        Rotor with the chosen shaft discretization.
    subdivisions : array
        Number of elements each shaft interval of the original rotor is split
        into: ``original_rotor.refine(subdivisions)`` rebuilds ``rotor``.
    wn : array
        Lowest natural frequencies of ``rotor`` (rad/s).
    wn_reference : array
        Natural frequencies of the converged reference discretization (rad/s).
    rtol : float
        Relative tolerance of the natural frequencies.
    elements : array
        Number of shaft elements of each discretization evaluated.
    errors : array
        Maximum relative error of the natural frequencies of each
        discretization evaluated.
    families : list
        Family ("uniform" or "graded") of each discretization evaluated.
    reference_elements : int
        Number of shaft elements of the reference discretization.

    Attributes
    ----------
    error : array
        Relative error of each natural frequency of ``rotor``.
    """

    def __init__(
        self,
        rotor,
        subdivisions,
        wn,
        wn_reference,
        rtol,
        elements,
        errors,
        families,
        reference_elements,
    ):
        self.rotor = rotor
        self.subdivisions = np.asarray(subdivisions, dtype=int)
        self.wn = np.asarray(wn, dtype=float)
        self.wn_reference = np.asarray(wn_reference, dtype=float)
        self.rtol = rtol
        self.elements = np.asarray(elements, dtype=int)
        self.errors = np.asarray(errors, dtype=float)
        self.families = [str(family) for family in families]
        self.reference_elements = int(reference_elements)
        self.error = np.abs(self.wn / self.wn_reference - 1)

    def plot(self, fig=None, **kwargs):
        """Plot the maximum frequency error against the number of shaft elements.

        Parameters
        ----------
        fig : Plotly graph_objects.Figure, optional
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure
            The figure object with the plot.
        """
        if fig is None:
            fig = go.Figure()

        hovertemplate = "Shaft elements: %{x}<br>Maximum error: %{y:.3g} %"
        families = np.array(self.families)
        for family in ("uniform", "graded"):
            mask = (families == family) & (self.errors > 0) & np.isfinite(self.errors)
            order = np.argsort(self.elements[mask])
            if order.size:
                fig.add_trace(
                    go.Scatter(
                        x=self.elements[mask][order],
                        y=100 * self.errors[mask][order],
                        mode="markers",
                        name=family.capitalize(),
                        hovertemplate=hovertemplate,
                    )
                )

        if self.error.max() > 0:
            fig.add_trace(
                go.Scatter(
                    x=[len(self.rotor.shaft_elements)],
                    y=[100 * self.error.max()],
                    mode="markers",
                    marker=dict(symbol="star", size=14),
                    name="Chosen",
                    hovertemplate=hovertemplate,
                )
            )

        fig.add_hline(
            y=100 * self.rtol,
            line_dash="dash",
            annotation_text="Tolerance",
            annotation_position="bottom right",
        )
        fig.update_xaxes(title_text="Number of shaft elements")
        fig.update_yaxes(title_text="Maximum frequency error (%)", type="log")
        fig.update_layout(**kwargs)

        return fig


class TimeResponseResults(Results):
    """Class used to store results and provide plots for Time Response Analysis.

    This class takes the results from time response analysis and creates a
    plots given a force and a time. It's possible to select through a time response for
    a single DoF, an orbit response for a single node or display orbit response for all
    nodes.
    The plot type options are:
        - 1d: plot time response for given probes.
        - 2d: plot orbit of a selected node of a rotor system.
        - 3d: plot orbits for each node on the rotor system in a 3D view.
        - dfft: plot response in frequency domain for given probes.

    plot_1d: input probes.
    plot_2d: input a node.
    plot_3d: no need to input probes or node.
    plot_dfft: input probes.

    Parameters
    ----------
    rotor : Rotor.object
        The Rotor object
    t : array
        Time values for the output.
    yout : array
        System response.
    xout : array
        Time evolution of the state vector.
    speed : float or array_like, optional
        Rotor speed used to calculate the response, in rad/s.

    Returns
    -------
    fig : Plotly graph_objects.Figure()
        The figure object with the plot.
    """

    def __init__(self, rotor, t, yout, xout, speed=None):
        self.t = t
        self.yout = yout
        self.xout = xout
        self.rotor = rotor
        self.speed = speed

    def _get_revolution(self, time, t_initial=None, t_final=None):
        """Return the limits of one shaft revolution.

        The shaft angle is the time integral of the stored speed, so a speed
        that varies along the response (a run-up) is also handled.

        Parameters
        ----------
        time : array
            Time values in seconds.
        t_initial : float, optional
            Start of the revolution in seconds.
        t_final : float, optional
            End of the revolution in seconds. Without ``t_initial`` and
            ``t_final``, the revolution ends at the last time value.

        Returns
        -------
        t_initial, t_final : float
            Limits of the revolution in seconds.
        """
        if self.speed is None:
            raise ValueError(
                "one_revolution=True needs the rotor speed, which these results "
                "do not store. Results from run_time_response store it."
            )

        speed = np.abs(np.asarray(self.speed, dtype=float))
        if speed.ndim == 0:
            speed = np.full(len(time), speed)
        if speed.shape != np.shape(time):
            raise ValueError(
                f"The speed has {speed.size} values, but the response has "
                f"{len(time)} time values."
            )

        angle = cumulative_trapezoid(speed, time, initial=0)
        if t_initial is None:
            t_final = time[-1] if t_final is None else t_final
            start_angle = np.interp(t_final, time, angle) - 2 * np.pi
            if start_angle < 0:
                raise ValueError(
                    "The shaft does not complete one revolution before t_final."
                )
            t_initial = np.interp(start_angle, angle, time)
        else:
            final_angle = np.interp(t_initial, time, angle) + 2 * np.pi
            if final_angle > angle[-1]:
                raise ValueError(
                    "The shaft does not complete one revolution after t_initial."
                )
            t_final = np.interp(final_angle, angle, time)

        return t_initial, t_final

    def _get_window(self, t_initial=None, t_final=None, one_revolution=False):
        """Return copied time-response data cropped to a selected window.

        Parameters
        ----------
        t_initial : float, optional
            Initial time in seconds. With ``one_revolution=True``, the
            revolution starts at this time.
        t_final : float, optional
            Final time in seconds. With ``one_revolution=True``, the
            revolution ends at this time.
        one_revolution : bool, optional
            If True, select one shaft revolution, the last one by default.
            Providing both time values with ``one_revolution=True`` raises a
            ``ValueError``.

        Returns
        -------
        time : array
            Cropped time values.
        yout : array
            Cropped response values.

        Raises
        ------
        ValueError
            If the window holds fewer than ``MIN_WINDOW_SAMPLES`` (10) samples.
        """
        time = np.array(self.t, copy=True)
        yout = np.array(self.yout, copy=True)

        if one_revolution and t_initial is not None and t_final is not None:
            raise ValueError(
                "one_revolution=True cannot be used with both t_initial and "
                "t_final. Choose either one_revolution with a single time "
                "boundary or a regular time window."
            )

        if not one_revolution and (t_initial is None) != (t_final is None):
            raise ValueError("t_initial and t_final must be provided together.")

        if one_revolution:
            t_initial, t_final = self._get_revolution(time, t_initial, t_final)
        elif t_initial is None:
            return time, yout

        if t_initial >= t_final:
            raise ValueError("t_initial must be smaller than t_final.")

        if t_initial < time[0] or t_final > time[-1]:
            raise ValueError(f"Time interval must be within [{time[0]}, {time[-1]}].")

        # Keep the samples that rounding puts a hair outside the limits
        tolerance = 1e-6 * np.min(np.diff(time)) if len(time) > 1 else 0.0
        initial_index = np.searchsorted(time, t_initial - tolerance, side="left")
        final_index = np.searchsorted(time, t_final + tolerance, side="right")

        samples = final_index - initial_index
        if samples < MIN_WINDOW_SAMPLES:
            neighborhood = time[max(initial_index - 1, 0) : final_index + 1]
            step = np.max(np.diff(neighborhood)) if len(neighborhood) > 1 else 0.0
            length = t_final - t_initial
            noun = "sample" if samples == 1 else "samples"
            raise ValueError(
                f"The selected window lasts {length:.4g} s and the time step is "
                f"{step:.4g} s, so it holds {samples} {noun}; at least "
                f"{MIN_WINDOW_SAMPLES} are needed. Use a time step of at most "
                f"{length / (MIN_WINDOW_SAMPLES - 1):.4g} s or a longer window."
            )

        return time[initial_index:final_index], yout[initial_index:final_index, :]

    def _get_plot_data(self, kwargs, time_units="s"):
        """Extract plot window arguments and return the selected response data.

        Plain numbers given as ``t_initial`` or ``t_final`` are read in
        ``time_units``; ``pint.Quantity`` values keep their own units.
        """
        t_initial = kwargs.pop("t_initial", None)
        t_final = kwargs.pop("t_final", None)
        one_revolution = kwargs.pop("one_revolution", False)
        windowed = one_revolution or t_initial is not None or t_final is not None

        if not windowed:
            return self.t, self.yout, windowed

        t_initial, t_final = (
            None
            if value is None
            else (value if hasattr(value, "to") else Q_(value, time_units)).to("s").m
            for value in (t_initial, t_final)
        )
        time, yout = self._get_window(t_initial, t_final, one_revolution)

        return time, yout, windowed

    def data_time_response(
        self,
        probe,
        displacement_units="m",
        time_units="s",
        init_step=0,
        t=None,
        yout=None,
    ):
        """Return the time response given a list of probes in DataFrame format.

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        displacement_units : str, optional
            Displacement units.
            Default is 'm'.
        time_units : str
            Time units.
            Default is 's'.
        init_step : int, optional
            The index of the initial time step from which to extract the response.
            Default is 0.
        t : array, optional
            Time values to use instead of the stored response time values.
        yout : array, optional
            Response values to use instead of the stored response values.

        Returns
        -------
         df : pd.DataFrame
            DataFrame storing the time response measured by probes.
        """
        data = {}

        time = self.t if t is None else t
        response = self.yout if yout is None else yout

        nodes = self.rotor.nodes
        link_nodes = self.rotor.link_nodes
        ndof = self.rotor.number_dof

        for i, p in enumerate(check_probes(probe)):
            probe_direction = "radial"
            node = p.node
            angle = p.angle
            probe_tag = p.tag or p.get_label(i + 1)
            if p.direction == "axial":
                if ndof == 6:
                    probe_direction = p.direction
                else:
                    continue

            data[f"angle[{i}]"] = angle
            data[f"probe_tag[{i}]"] = probe_tag
            data[f"probe_dir[{i}]"] = probe_direction

            fix_dof = (node - nodes[-1] - 1) * ndof // 2 if node in link_nodes else 0

            if probe_direction == "radial":
                dofx = ndof * node - fix_dof
                dofy = ndof * node + 1 - fix_dof

                # fmt: off
                operator = np.array(
                    [[np.cos(angle), np.sin(angle)],
                    [-np.sin(angle), np.cos(angle)]]
                )

                _probe_resp = operator @ np.vstack(
                    (response[init_step:, dofx], response[init_step:, dofy])
                )
                probe_resp = _probe_resp[0, :]
                # fmt: on
            else:
                dofz = ndof * node + 2 - fix_dof
                probe_resp = response[init_step:, dofz]

            probe_resp = Q_(probe_resp, "m").to(displacement_units).m
            data[f"probe_resp[{i}]"] = probe_resp

        data["time"] = Q_(time[init_step:], "s").to(time_units).m
        df = pd.DataFrame(data)

        return df

    def plot_1d(
        self,
        probe,
        displacement_units="m",
        time_units="s",
        fig=None,
        **kwargs,
    ):
        """Plot time response.

        This method plots the time response given a list of probes with their nodes
        and orientations.

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        displacement_units : str, optional
            Displacement units.
            Default is 'm'.
        time_units : str
            Time units.
            Default is 's'.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            ``t_initial`` and ``t_final`` select a time window, as numbers in
            ``time_units`` or as ``pint.Quantity`` values. ``one_revolution=True``
            selects one shaft revolution from the stored speed: the last one, or
            the one starting at ``t_initial`` or ending at ``t_final``. A window
            with fewer than 10 samples raises a ``ValueError``.
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """

        if fig is None:
            fig = go.Figure()

        time, yout, windowed = self._get_plot_data(kwargs, time_units)

        df = self.data_time_response(
            probe,
            displacement_units,
            time_units,
            t=time,
            yout=yout,
        )
        _time = df["time"].values
        for i, p in enumerate(probe):
            try:
                probe_tag = df[f"probe_tag[{i}]"].values[0]
                probe_resp = df[f"probe_resp[{i}]"].values

                fig.add_trace(
                    go.Scatter(
                        x=_time,
                        y=probe_resp,
                        mode="lines",
                        name=probe_tag,
                        legendgroup=probe_tag,
                        showlegend=True,
                        hovertemplate=f"Time ({time_units}): %{{x:.2f}}<br>Amplitude ({displacement_units}): %{{y:.2e}}",
                    )
                )

            except KeyError:
                pass

        fig.update_xaxes(title_text=f"Time ({time_units})")
        if windowed:
            fig.update_xaxes(range=[_time[0], _time[-1]])
        fig.update_yaxes(title_text=f"Amplitude ({displacement_units})")
        fig.update_layout(**kwargs)

        return fig

    def plot_2d(self, node, displacement_units="m", fig=None, **kwargs):
        """Plot orbit response (2D).

        This function will take a rotor object and plot its orbit response using Plotly.

        Parameters
        ----------
        node: int, optional
            Selected node to plot orbit.
        displacement_units : str, optional
            Displacement units.
            Default is 'm'.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            ``t_initial`` and ``t_final`` select a time window, as numbers in
            seconds or as ``pint.Quantity`` values. ``one_revolution=True``
            selects one shaft revolution from the stored speed: the last one, or
            the one starting at ``t_initial`` or ending at ``t_final``. A window
            with fewer than 10 samples raises a ``ValueError``.
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        _, yout, windowed = self._get_plot_data(kwargs)

        nodes = self.rotor.nodes
        link_nodes = self.rotor.link_nodes
        ndof = self.rotor.number_dof

        fix_dof = (node - nodes[-1] - 1) * ndof // 2 if node in link_nodes else 0
        dofx = ndof * node - fix_dof
        dofy = ndof * node + 1 - fix_dof

        if fig is None:
            fig = go.Figure()

        x_response = Q_(yout[:, dofx], "m").to(displacement_units).m
        y_response = Q_(yout[:, dofy], "m").to(displacement_units).m

        fig.add_trace(
            go.Scatter(
                x=x_response,
                y=y_response,
                mode="lines",
                name="Orbit",
                legendgroup="Orbit",
                showlegend=False,
                hovertemplate=(
                    f"X - Amplitude ({displacement_units}): %{{x:.2e}}<br>Y - Amplitude ({displacement_units}): %{{y:.2e}}"
                ),
            )
        )

        if windowed:
            fig.add_trace(
                go.Scatter(
                    x=[x_response[0]],
                    y=[y_response[0]],
                    mode="markers",
                    marker=dict(symbol="circle", size=9, color="black"),
                    name="Initial point",
                    showlegend=True,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[x_response[-1]],
                    y=[y_response[-1]],
                    mode="markers",
                    marker=dict(symbol="x", size=10, color="black"),
                    name="Final point",
                    showlegend=True,
                )
            )

        fig.update_xaxes(title_text=f"Amplitude ({displacement_units}) - X direction")
        fig.update_yaxes(title_text=f"Amplitude ({displacement_units}) - Y direction")
        fig.update_layout(
            title=dict(text="Response for node {}".format(node)), **kwargs
        )

        return fig

    def plot_3d(
        self, displacement_units="m", rotor_length_units="m", fig=None, **kwargs
    ):
        """Plot orbit response (3D).

        This function will take a rotor object and plot its orbit response using Plotly.

        Parameters
        ----------
        displacement_units : str
            Displacement units.
            Default is 'm'.
        rotor_length_units : str
            Rotor Length units.
            Default is 'm'.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. hoverlabel_align="center", ...).
            ``t_initial`` and ``t_final`` select a time window, as numbers in
            seconds or as ``pint.Quantity`` values. ``one_revolution=True``
            selects one shaft revolution from the stored speed: the last one, or
            the one starting at ``t_initial`` or ending at ``t_final``. A window
            with fewer than 10 samples raises a ``ValueError``.
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        time, yout, windowed = self._get_plot_data(kwargs)

        nodes_pos = self.rotor.nodes_pos
        nodes = self.rotor.nodes
        ndof = self.rotor.number_dof

        if fig is None:
            fig = go.Figure()

        for n in nodes:
            x_pos = np.ones(len(time)) * nodes_pos[n]
            x_response = Q_(yout[:, ndof * n], "m").to(displacement_units).m
            y_response = Q_(yout[:, ndof * n + 1], "m").to(displacement_units).m

            fig.add_trace(
                go.Scatter3d(
                    x=Q_(x_pos, "m").to(rotor_length_units).m,
                    y=x_response,
                    z=y_response,
                    mode="lines",
                    line=dict(color=tableau_colors["blue"]),
                    name="Mean",
                    legendgroup="mean",
                    showlegend=False,
                    hovertemplate=(
                        f"Nodal Position ({rotor_length_units}): %{{x:.2f}}<br>X - Amplitude ({displacement_units}): %{{y:.2e}}<br>Y - Amplitude ({displacement_units}): %{{z:.2e}}"
                    ),
                    **kwargs,
                )
            )

            if windowed:
                fig.add_trace(
                    go.Scatter3d(
                        x=[Q_(x_pos[0], "m").to(rotor_length_units).m],
                        y=[x_response[0]],
                        z=[y_response[0]],
                        mode="markers",
                        marker=dict(symbol="circle", size=2, color="black"),
                        name="Initial point",
                        showlegend=False,
                    )
                )
                fig.add_trace(
                    go.Scatter3d(
                        x=[Q_(x_pos[-1], "m").to(rotor_length_units).m],
                        y=[x_response[-1]],
                        z=[y_response[-1]],
                        mode="markers",
                        marker=dict(symbol="x", size=1, color="black"),
                        name="Final point",
                        showlegend=False,
                    )
                )

        # plot center line
        line = np.zeros(len(nodes_pos))

        fig.add_trace(
            go.Scatter3d(
                x=Q_(nodes_pos, "m").to(rotor_length_units).m,
                y=line,
                z=line,
                mode="lines",
                line=dict(color="black", dash="dashdot"),
                showlegend=False,
            )
        )

        fig.update_layout(
            scene=dict(
                xaxis=dict(title=dict(text=f"Rotor Length ({rotor_length_units})")),
                yaxis=dict(title=dict(text=f"Amplitude - X ({displacement_units})")),
                zaxis=dict(title=dict(text=f"Amplitude - Y ({displacement_units})")),
                aspectmode="manual",
                aspectratio=dict(x=2.5, y=1, z=1),
            ),
            **kwargs,
        )

        return fig

    @check_units
    def plot_dfft(
        self,
        probe,
        displacement_units="m",
        frequency_units="Hz",
        frequency_range=None,
        fig=None,
        **kwargs,
    ):
        """Plot response in frequency domain.

        This method plots the frequency domain response using Discrete Fourier
        Transform (dFFT) given a list of probes using Plotly.

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        displacement_units : str, optional
            Displacement units.
            Default is "m".
        frequency_units : str
            Frequency units.
            Default is "Hz".
        frequency_range : tuple, pint.Quantity(tuple), optional
            Tuple with (min, max) values for the frequencies that will be plotted.
            Frequencies that are not within the range are filtered out and are not plotted.
            It is possible to use a pint Quantity (e.g. Q_((2000, 1000), "RPM")).
            Default is None (no filter).
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. xaxis=dict(range=[0, 1000]), yaxis=dict(type="log")).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        if fig is None:
            fig = go.Figure()

        if frequency_range is not None:
            min_freq, max_freq = frequency_range
            frequency_range = Q_(frequency_range, frequency_units).to("Hz").m

        rows, cols = self.yout.shape
        init_step = int(2 * rows / 3)

        data = self.data_time_response(probe, displacement_units, init_step=init_step)
        t = data["time"].values
        dt = t[1] - t[0]

        for i, p in enumerate(probe):
            try:
                probe_tag = data[f"probe_tag[{i}]"].values[0]
                probe_resp = data[f"probe_resp[{i}]"].values

                freq, amp, _ = compute_dfft(probe_resp, dt)
                freq, amp = limit_data_range(freq, amp, frequency_range)

                fig.add_trace(
                    go.Scatter(
                        x=Q_(freq, "Hz").to(frequency_units).m,
                        y=amp,
                        mode="lines",
                        name=probe_tag,
                        legendgroup=probe_tag,
                        showlegend=True,
                        hovertemplate=f"Frequency ({frequency_units}): %{{x:.2f}}<br>Amplitude ({displacement_units}): %{{y:.2e}}",
                    )
                )
            except KeyError:
                pass

        if frequency_range is not None:
            fig.update_xaxes(range=(min_freq, max_freq))

        fig.update_xaxes(title_text=f"Frequency ({frequency_units})")
        fig.update_yaxes(title_text=f"Amplitude ({displacement_units})")
        fig.update_layout(**kwargs)

        return fig


class AmbTimeResponseResults(TimeResponseResults):
    """Class used to store results and provide plots for Active Magnetic Bearings (AMB) Time Response Analysis.

    This class extends TimeResponseResults to provide specific plotting capabilities for AMB systems,
    allowing for the visualization of displacement, current, and force responses obtained from
    time response simulations.

    Parameters
    ----------
    rotor : Rotor.object
        The Rotor object.
    t : array
        Time values for the output.
    yout : array
        System response.
    xout : array
        Time evolution of the state vector.
    speed : float or array_like, optional
        Rotor speed used to calculate the response, in rad/s.
    """

    def __init__(self, rotor, t, yout, xout, speed=None):
        """Initialize the AmbTimeResponseResults instance.

        Parameters
        ----------
        rotor : Rotor.object
            The Rotor object.
        t : array
            Time values for the output.
        yout : array
            System response.
        xout : array
            Time evolution of the state vector.
        speed : float or array_like, optional
            Rotor speed used to calculate the response, in rad/s.
        """
        super().__init__(rotor, t, yout, xout, speed=speed)
        self.x_amb = self.xout[0]
        self.v_amb = self.xout[1]
        self.F_x = self.xout[2]
        self.F_v = self.xout[3]
        self.I = self.xout[4]

    def plot_amb_disps(
        self,
        displacement_units="m",
        time_units="s",
        fig=None,
        axes=0,
        n_points=None,
        **kwargs,
    ):
        """Plot AMB displacement response.

        Parameters
        ----------
        displacement_units : str, optional
            Displacement units. Default is "m".
        time_units : str, optional
            Time units. Default is "s".
        fig : Plotly graph_objects.Figure(), optional
            The figure object with the plot.
        axes : int, optional
            0 for displacement (x, y), 1 for displacement (v, w). Default is 0.
        n_points : int or None, optional
            Maximum number of points of each trace, to keep plots of long
            simulations light to render and save. The curves are reduced with
            ``ross.utils.downsample_figure``, which keeps only original samples
            and preserves peaks and valleys; zooming in does not bring back the
            removed samples. Traces already in ``fig`` are
            reduced too. Default is None, which plots every sample.
        **kwargs : optional
            Additional key word arguments to change the plot layout.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """

        ambs = get_ambs(self.rotor)

        if axes == 0:
            disp = self.x_amb
            label_axis = ["x", "y"]
        else:
            disp = self.v_amb
            label_axis = ["v", "w"]

        if fig is None:
            fig = go.Figure()

        for i, amb in enumerate(ambs):
            # Time axis in desired units
            time = Q_(self.t, "s").to(time_units).m

            # Displacement in desired units
            disp_x = Q_(disp[:, 2 * i], "m").to(displacement_units).m
            disp_y = Q_(disp[:, 2 * i + 1], "m").to(displacement_units).m

            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=disp_x,
                    mode="lines",
                    name=f"{amb.tag} - {label_axis[0]}",
                    hovertemplate=f"Time ({time_units}): %{{x:.2f}}<br>Amplitude ({displacement_units}): %{{y:.2e}}",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=disp_y,
                    mode="lines",
                    name=f"{amb.tag} - {label_axis[1]}",
                    hovertemplate=f"Time ({time_units}): %{{x:.2f}}<br>Amplitude ({displacement_units}): %{{y:.2e}}",
                )
            )

        fig.update_xaxes(title_text=f"Time ({time_units})")
        fig.update_yaxes(title_text=f"Amplitude ({displacement_units})")
        fig.update_layout(title="AMB Displacement Response", **kwargs)

        return downsample_figure(fig, n_points)

    def plot_amb_currents(
        self,
        current_units="A",
        time_units="s",
        fig=None,
        n_points=None,
        **kwargs,
    ):
        """Plot AMB current response.

        Parameters
        ----------
        current_units : str, optional
            Current units. Default is "A".
        time_units : str, optional
            Time units. Default is "s".
        fig : Plotly graph_objects.Figure(), optional
            The figure object with the plot.
        n_points : int or None, optional
            Maximum number of points of each trace, to keep plots of long
            simulations light to render and save. The curves are reduced with
            ``ross.utils.downsample_figure``, which keeps only original samples
            and preserves peaks and valleys; zooming in does not bring back the
            removed samples. Traces already in ``fig`` are
            reduced too. Default is None, which plots every sample.
        **kwargs : optional
            Additional key word arguments to change the plot layout.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        ambs = get_ambs(self.rotor)

        if fig is None:
            fig = go.Figure()

        for i, amb in enumerate(ambs):
            # Time axis in desired units
            time = Q_(self.t, "s").to(time_units).m

            # Current in desired units
            current_x = Q_(self.I[:, 2 * i], "A").to(current_units).m
            current_y = Q_(self.I[:, 2 * i + 1], "A").to(current_units).m

            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=current_x,
                    mode="lines",
                    name=f"{amb.tag} - Current v",
                    hovertemplate=f"Time ({time_units}): %{{x:.2f}}<br>Current ({current_units}): %{{y:.2e}}",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=current_y,
                    mode="lines",
                    name=f"{amb.tag} - Current w",
                    hovertemplate=f"Time ({time_units}): %{{x:.2f}}<br>Current ({current_units}): %{{y:.2e}}",
                )
            )

        fig.update_xaxes(title_text=f"Time ({time_units})")
        fig.update_yaxes(title_text=f"Current ({current_units})")
        fig.update_layout(title="AMB Current Response", **kwargs)

        return downsample_figure(fig, n_points)

    def plot_amb_forces(
        self,
        force_units="N",
        time_units="s",
        fig=None,
        axes=0,
        n_points=None,
        **kwargs,
    ):
        """Plot AMB force response.

        Parameters
        ----------
        force_units : str, optional
            Force units. Default is "N".
        time_units : str, optional
            Time units. Default is "s".
        fig : Plotly graph_objects.Figure(), optional
            The figure object with the plot.
        axes : int, optional
            0 for forces (x, y), 1 for forces (v, w). Default is 0.
        n_points : int or None, optional
            Maximum number of points of each trace, to keep plots of long
            simulations light to render and save. The curves are reduced with
            ``ross.utils.downsample_figure``, which keeps only original samples
            and preserves peaks and valleys; zooming in does not bring back the
            removed samples. Traces already in ``fig`` are
            reduced too. Default is None, which plots every sample.
        **kwargs : optional
            Additional key word arguments to change the plot layout.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        ambs = get_ambs(self.rotor)

        if axes == 0:
            F = self.F_x
            label_axis = ["x", "y"]
        else:
            F = self.F_v
            label_axis = ["v", "w"]

        if fig is None:
            fig = go.Figure()

        for i, amb in enumerate(ambs):
            # Time axis in desired units
            time = Q_(self.t, "s").to(time_units).m

            # Force in desired units
            force_x = Q_(F[:, 2 * i], "N").to(force_units).m
            force_y = Q_(F[:, 2 * i + 1], "N").to(force_units).m

            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=force_x,
                    mode="lines",
                    name=f"{amb.tag} - Force {label_axis[0]}",
                    hovertemplate=f"Time ({time_units}): %{{x:.2f}}<br>Force ({force_units}): %{{y:.2e}}",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=force_y,
                    mode="lines",
                    name=f"{amb.tag} - Force {label_axis[1]}",
                    hovertemplate=f"Time ({time_units}): %{{x:.2f}}<br>Force ({force_units}): %{{y:.2e}}",
                )
            )

        fig.update_xaxes(title_text=f"Time ({time_units})")
        fig.update_yaxes(title_text=f"Force ({force_units})")
        fig.update_layout(title="AMB Force Response", **kwargs)

        return downsample_figure(fig, n_points)


class UCSResults(Results):
    """Class used to store results and provide plots for UCS Analysis.

    Parameters
    ----------
    stiffness_range : tuple, optional
        Tuple with (start, end) for stiffness range.
    stiffness_log : tuple, optional
        Evenly numbers spaced evenly on a log scale to create a better visualization
        (see np.logspace).
    bearing_speed_range : tuple, optional
        The bearing speed range used to calculate the intersection points.
        In some cases bearing coefficients will have to be extrapolated.
        The default is None. In this case the bearing frequency attribute is used.
    wn : array
        Undamped natural frequencies array.
    bearing : ross.BearingElement
        Bearing used in the calculation.
    intersection_points : array
        Points where there is a intersection between undamped natural frequency and
        the bearing stiffness.
    critical_points_modal : list
        List with modal results for each critical (intersection) point.
    """

    def __init__(
        self,
        stiffness_range,
        stiffness_log,
        bearing_speed_range,
        wn,
        bearing,
        intersection_points,
        critical_points_modal,
    ):
        self.stiffness_range = stiffness_range
        self.stiffness_log = stiffness_log
        self.bearing_speed_range = bearing_speed_range
        self.wn = wn
        self.critical_points_modal = critical_points_modal
        self.bearing = bearing
        self.intersection_points = intersection_points

    def plot(
        self,
        fig=None,
        stiffness_units="N/m",
        frequency_units="rad/s",
        **kwargs,
    ):
        """Plot undamped critical speed map.

        This method will plot the undamped critical speed map for a given range
        of stiffness values. If the range is not provided, the bearing
        stiffness at rated speed will be used to create a range.

        Parameters
        ----------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        stiffness_units : str, optional
            Units for the x axis.
            Default is N/m.
        frequency_units : str, optional
            Units for th y axis.
            Default is rad/s
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """

        stiffness_log = self.stiffness_log
        rotor_wn = self.wn
        bearing0 = self.bearing
        intersection_points = copy.copy(self.intersection_points)
        bearing_speed_range = self.bearing_speed_range

        if fig is None:
            fig = go.Figure()

        # convert to desired units
        stiffness_log = Q_(stiffness_log, "N/m").to(stiffness_units).m
        rotor_wn = Q_(rotor_wn, "rad/s").to(frequency_units).m
        intersection_points["x"] = (
            Q_(intersection_points["x"], "N/m").to(stiffness_units).m
        )
        intersection_points["y"] = (
            Q_(intersection_points["y"], "rad/s").to(frequency_units).m
        )
        bearing_kxx_stiffness = (
            Q_(bearing0.kxx_interpolated(bearing_speed_range), "N/m")
            .to(stiffness_units)
            .m
        )
        bearing_kyy_stiffness = (
            Q_(bearing0.kyy_interpolated(bearing_speed_range), "N/m")
            .to(stiffness_units)
            .m
        )
        bearing_frequency = Q_(bearing_speed_range, "rad/s").to(frequency_units).m

        for j in range(rotor_wn.shape[0]):
            fig.add_trace(
                go.Scatter(
                    x=stiffness_log,
                    y=rotor_wn[j],
                    mode="lines",
                    hoverinfo="none",
                    showlegend=False,
                )
            )

        fig.add_trace(
            go.Scatter(
                x=intersection_points["x"],
                y=intersection_points["y"],
                mode="markers",
                marker=dict(symbol="circle-open-dot", color="red", size=8),
                hovertemplate=f"Stiffness ({stiffness_units}): %{{x:.2e}}<br>Frequency ({frequency_units}): %{{y:.2f}}",
                showlegend=False,
                name="",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=bearing_kxx_stiffness,
                y=bearing_frequency,
                mode="lines",
                line=dict(dash="dashdot"),
                hoverinfo="none",
                name="Kxx",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=bearing_kyy_stiffness,
                y=bearing_frequency,
                mode="lines",
                line=dict(dash="dashdot"),
                hoverinfo="none",
                name="Kyy",
            )
        )

        fig.update_xaxes(
            title_text=f"Bearing Stiffness ({stiffness_units})",
            type="log",
            exponentformat="power",
        )
        fig.update_yaxes(
            title_text=f"Critical Speed ({frequency_units})",
            type="log",
            exponentformat="power",
        )
        fig.update_layout(title=dict(text="Undamped Critical Speed Map"), **kwargs)

        return fig

    def plot_mode_2d(
        self,
        critical_mode,
        fig=None,
        frequency_type="wd",
        title=None,
        length_units="m",
        frequency_units="rad/s",
        **kwargs,
    ):
        """Plot (2D view) the mode shape.

        Parameters
        ----------
        critical_mode : int
            The n'th critical mode.
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        frequency_type : str, optional
            "wd" calculates the map for the damped natural frequencies.
            "wn" calculates the map for the undamped natural frequencies.
            Defaults is "wd".
        title : str, optional
            A brief title to the mode shape plot, it will be displayed above other
            relevant data in the plot area. It does not modify the figure layout from
            Plotly.
        length_units : str, optional
            length units.
            Default is 'm'.
        frequency_units : str, optional
            Frequency units that will be used in the plot title.
            Default is rad/s.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        modal_critical = self.critical_points_modal[critical_mode]
        # select nearest forward
        forward_frequencies = modal_critical.wd[
            modal_critical.whirl_direction() == "Forward"
        ]
        idx_forward = (np.abs(forward_frequencies - modal_critical.speed)).argmin()
        forward_frequency = forward_frequencies[idx_forward]
        idx = (np.abs(modal_critical.wd - forward_frequency)).argmin()
        fig = modal_critical.plot_mode_2d(
            idx,
            fig=fig,
            frequency_type=frequency_type,
            title=title,
            length_units=length_units,
            frequency_units=frequency_units,
            **kwargs,
        )

        return fig

    def plot_mode_3d(
        self,
        critical_mode,
        fig=None,
        frequency_type="wd",
        title=None,
        length_units="m",
        frequency_units="rad/s",
        **kwargs,
    ):
        """Plot (3D view) the mode shapes.

        Parameters
        ----------
        critical_mode : int
            The n'th critical mode.
            Default is None
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        frequency_type : str, optional
            "wd" calculates the map for the damped natural frequencies.
            "wn" calculates the map for the undamped natural frequencies.
            Defaults is "wd".
        title : str, optional
            A brief title to the mode shape plot, it will be displayed above other
            relevant data in the plot area. It does not modify the figure layout from
            Plotly.
        length_units : str, optional
            length units.
            Default is 'm'.
        frequency_units : str, optional
            Frequency units that will be used in the plot title.
            Default is rad/s.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        modal_critical = self.critical_points_modal[critical_mode]
        # select nearest forward
        forward_frequencies = modal_critical.wd[
            modal_critical.whirl_direction() == "Forward"
        ]
        idx_forward = (np.abs(forward_frequencies - modal_critical.speed)).argmin()
        forward_frequency = forward_frequencies[idx_forward]
        idx = (np.abs(modal_critical.wd - forward_frequency)).argmin()
        fig = modal_critical.plot_mode_3d(
            idx,
            fig=fig,
            frequency_type=frequency_type,
            title=title,
            length_units=length_units,
            frequency_units=frequency_units,
            **kwargs,
        )

        return fig


class HarmonicBalanceResults(Results):
    """Class used to store results and provide plots for Harmonic Balance Analysis.
    Stores and provides methods for post-processing results from Harmonic Balance
    analysis.

    Parameters
    ----------
    rotor : ross.Rotor
        Rotor object.
    speed : float
        Rotor rotational speed (rad/s).
    t : array
        Time array (s).
    Qt : array
        Complex displacement vector in frequency domain.
    Qo : array
        Static displacement vector.
    dQ : array
        Harmonic displacement coefficients.
    dQ_s : array
        Complex conjugate of harmonic coefficients.
    n_harmonics : int
        Number of harmonics.
    """

    def __init__(self, rotor, speed, t, Qt, Qo, dQ, dQ_s, n_harmonics):
        self.rotor = rotor
        self.speed = speed
        self.t = t
        self.Qt = Qt
        self.Qo = Qo
        self.dQ = dQ
        self.dQ_s = dQ_s
        self.noh = n_harmonics

        self.unbalance = None
        self.forced_response = None
        self.time_response = None

        self.frequency_harmonics = np.array(
            [h * self.speed for h in range(1, self.noh + 1)]
        )

        self.default_units = {
            "[length]": ["m", "forced_resp"],
            "[length] / [time]": ["m/s", "velc_resp"],
            "[length] / [time] ** 2": ["m/s**2", "accl_resp"],
        }

    def data(self, probe, amplitude_units="m", frequency_units="rad/s"):
        """Return the frequency response given a list of probes in DataFrame format.

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        amplitude_units : str, optional
            Units for the response magnitude.
            Default is "m".
        frequency_units : str
            Frequency units.
            Default is "rad/s".

        Returns
        -------
         df : pd.DataFrame
            DataFrame storing the frequency response measured by probes.
        """
        data = {}

        nodes = self.rotor.nodes
        link_nodes = self.rotor.link_nodes
        ndof = self.rotor.number_dof

        for i, p in enumerate(check_probes(probe)):
            node = p.node
            angle = p.angle
            probe_tag = p.tag or p.get_label(i + 1)
            probe_direction = p.direction
            if probe_direction == "axial":
                continue

            data[f"angle[{i}]"] = angle
            data[f"probe_tag[{i}]"] = probe_tag
            data[f"probe_dir[{i}]"] = probe_direction

            fix_dof = (node - nodes[-1] - 1) * ndof // 2 if node in link_nodes else 0
            y = self.Qo[:, np.newaxis] / 2 + self.dQ

            if probe_direction == "radial":
                dofx = ndof * node - fix_dof
                dofy = ndof * node + 1 - fix_dof

                # fmt: off
                operator = np.array(
                    [[np.cos(angle), np.sin(angle)],
                    [-np.sin(angle), np.cos(angle)]]
                )

                _probe_resp = operator @ np.vstack((y[dofx, :], y[dofy, :]))
                probe_resp = _probe_resp[0, :]
                # fmt: on
            else:
                dofz = ndof * node + 2 - fix_dof
                probe_resp = y[dofz, :]

            probe_resp = Q_(np.abs(probe_resp), "m").to(amplitude_units).m
            data[f"probe_resp[{i}]"] = probe_resp

        data["frequency"] = Q_(self.frequency_harmonics, "rad/s").to(frequency_units).m
        df = pd.DataFrame(data)

        return df

    def plot(
        self, probe, amplitude_units="m", frequency_units="Hz", fig=None, **kwargs
    ):
        """Plot frequency response.

        This method plots the frequency response using Plotly.

        Parameters
        ----------
        probe : list
            List with rs.Probe objects.
        amplitude_units : str, optional
            Units for the response magnitude.
            Default is "m".
        frequency_units : str
            Frequency units.
            Default is "Hz".
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """

        if fig is None:
            fig = go.Figure()

        df = self.data(probe, amplitude_units, frequency_units)
        frequency = df["frequency"].values
        for i, p in enumerate(probe):
            probe_tag = df[f"probe_tag[{i}]"].values[0]
            probe_resp = df[f"probe_resp[{i}]"].values

            x = []
            y = []
            marker_size = []
            for j, freq in enumerate(frequency):
                x.extend([freq, freq, None])
                y.extend([0, probe_resp[j], None])
                marker_size.extend([0, 8, 0])

            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines+markers",
                    marker=dict(
                        symbol="circle",
                        size=marker_size,
                        line=dict(width=0),
                        opacity=1.0,
                    ),
                    name=probe_tag,
                    legendgroup=probe_tag,
                    showlegend=True,
                    hovertemplate=f"Frequency ({frequency_units}): %{{x:.2f}}<br>Amplitude ({amplitude_units}): %{{y:.2e}}",
                )
            )

        fig.update_xaxes(title_text=f"Frequency ({frequency_units})")
        fig.update_yaxes(title_text=f"Amplitude ({amplitude_units})")
        fig.update_layout(**kwargs)

        return fig

    def plot_deflected_shape(
        self,
        frequency_units="rad/s",
        amplitude_units="m",
        phase_units="rad",
        rotor_length_units="m",
        moment_units="N*m",
        unbalance=None,
        shape2d_kwargs=None,
        shape3d_kwargs=None,
        bm_kwargs=None,
        subplot_kwargs=None,
    ):
        """Plot deflected shape diagrams.

        This method returns a subplot with:
            - 3D view deflected shape;
            - 2D view deflected shape - Major Axis;
            - Bending Moment Diagram;

        Parameters
        ----------
        harmonic : int
            Harmonic number to plot the deflected shape.
        frequency_units : str, optional
            Frequency units.
            Default is "rad/s".
        amplitude_units : str, optional
            Units for the response magnitude.
            Acceptable units dimensionality are:

            '[length]' - Displays the displacement;

            '[speed]' - Displays the velocity;

            '[acceleration]' - Displays the acceleration.

            Default is "m/N" 0 to peak.
            To use peak to peak use '<unit> pkpk' (e.g. 'm/N pkpk')
        phase_untis : str, optional
            Phase units.
            Default is "rad".
        rotor_length_units : str, optional
            Rotor length units.
            Default is 'm'.
        moment_units : str
            Moment units.
            Default is 'N*m'
        unbalance : array, optional
            Array containing unbalance information in the format:
            `np.array([nodes, magnitudes, phases])`, where:

            - nodes : list of int
                Node or list of nodes where the unbalance is located.

            - magnitudes : list of float
                Unbalance magnitudes (kg·m).

            - phases : list of float
                Unbalance phase angles (rad).
        shape2d_kwargs : optional
            Additional key word arguments can be passed to change the 2D deflected shape
            plot layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        shape3d_kwargs : optional
            Additional key word arguments can be passed to change the 3D deflected shape
            plot layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        bm_kwargs : optional
            Additional key word arguments can be passed to change the bending moment
            diagram plot layout only (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.
        subplot_kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...). This kwargs override "mag_kwargs" and
            "phase_kwargs" dictionaries.
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        subplots : Plotly graph_objects.make_subplots()
            Plotly figure with Amplitude vs Frequency and Phase vs Frequency and
            polar Amplitude vs Phase plots.
        """

        if (self.forced_response is None) or (self.unbalance is None and unbalance):
            forced_resp = self.Qo / 2 + np.sum(self.dQ, axis=1)
            velc_resp = 1j * self.speed * np.sum(self.dQ, axis=1)
            accl_resp = -(self.speed**2) * np.sum(self.dQ, axis=1)

            forced_resp = np.reshape(forced_resp, (-1, 1))
            velc_resp = np.reshape(velc_resp, (-1, 1))
            accl_resp = np.reshape(accl_resp, (-1, 1))

            self.forced_response = ForcedResponseResults(
                self.rotor,
                forced_resp,
                velc_resp,
                accl_resp,
                speed_range=[self.speed],
                unbalance=unbalance,
            )

            self.unbalance = unbalance

        fig = self.forced_response.plot_deflected_shape(
            speed=self.speed,
            frequency_units=frequency_units,
            amplitude_units=amplitude_units,
            phase_units=phase_units,
            rotor_length_units=rotor_length_units,
            moment_units=moment_units,
            shape2d_kwargs=shape2d_kwargs,
            shape3d_kwargs=shape3d_kwargs,
            bm_kwargs=bm_kwargs,
            subplot_kwargs=subplot_kwargs,
        )

        return fig

    def _reconstruct_time_domain(self):
        """
        Reconstruct the time-domain response from frequency-domain results.

        Returns
        -------
        y : ndarray
            Displacement response over time.
        ydot : ndarray
            Velocity response over time.
        y2dot : ndarray
            Acceleration response over time.
        """
        shape = (len(self.Qo), len(self.t))

        sum_y = np.zeros(shape)
        sum_ydot = np.zeros(shape)
        sum_y2dot = np.zeros(shape)

        for i, w in enumerate(self.frequency_harmonics):
            an = np.transpose(np.array([np.real(self.dQ[:, i])]))
            bn = np.transpose(np.array([-np.imag(self.dQ[:, i])]))

            cos = np.array([np.cos(w * self.t)])
            sin = np.array([np.sin(w * self.t)])

            sum_y += np.dot(an, cos) + np.dot(bn, sin)
            sum_ydot += w * (np.dot(bn, cos) - np.dot(an, sin))
            sum_y2dot -= w**2 * (np.dot(an, cos) + np.dot(bn, sin))

        y = self.Qo[:, np.newaxis] / 2 + sum_y
        ydot = sum_ydot
        y2dot = sum_y2dot

        return y, ydot, y2dot

    def get_time_response(self):
        """Get the time response results.

        Returns
        -------
        time_resp : TimeResponseResults
            Time response results object.
        """

        if self.time_response is None:
            y, ydot, y2dot = self._reconstruct_time_domain()
            self.time_response = TimeResponseResults(
                self.rotor,
                self.t,
                y.T,
                [],
                speed=self.speed,
            )

        return self.time_response


class Level1Results(Results):
    """Class used to store results and provide plots for Level 1 Stability Analysis.

    Parameters
    ----------
    stiffness_range : array
        Stiffness array used in the calculation.
    log_dec : array
        Calculated log dec array for each cross coupling.
    """

    def __init__(self, stiffness_range, log_dec):
        self.stiffness_range = stiffness_range
        self.log_dec = log_dec

    def plot(self, fig=None, **kwargs):
        """Plot level 1 stability analysis.

        This method will plot the stability 1 analysis for a
        given stiffness range.

        Parameters
        ----------
        fig : Plotly graph_objects.Figure
            The figure object with the plot.

        kwargs : optional
            Additional key word arguments can be passed to change the plot layout only
            (e.g. width=1000, height=800, ...).
            *See Plotly Python Figure Reference for more information.

        Returns
        -------
        fig : Plotly graph_objects.Figure()
            The figure object with the plot.
        """
        if fig is None:
            fig = go.Figure()

        stiffness = self.stiffness_range
        log_dec = self.log_dec

        fig.add_trace(
            go.Scatter(
                x=stiffness,
                y=log_dec,
                mode="lines",
                line=dict(width=3),
                showlegend=False,
                hovertemplate=("Stiffness: %{x:.2e}<br>" + "Log Dec: %{y:.2f}"),
            )
        )

        fig.update_xaxes(
            title_text="Applied Cross Coupled Stiffness", exponentformat="power"
        )
        fig.update_yaxes(title_text="Log Dec", exponentformat="power")
        fig.update_layout(title=dict(text="Level 1 stability analysis"), **kwargs)

        return fig


class SensitivityResults(Results):
    """Results from the sensitivity analysis for the rotor AMBs.

    This class holds the results of a sensitivity analysis performed to evaluate
    the impact of disturbances on a rotor system with Active Magnetic Bearings
    (AMBs). It stores frequency-domain sensitivity functions and time-domain
    simulation results obtained by applying log chirp disturbances at each AMB.

    The attributes store the computed sensitivities, maximum sensitivity values,
    frequencies at which sensitivities are evaluated, and time-domain signals
    from the sensitivity analysis. This class provides methods to plot and
    analyze these results.

    Parameters
    ----------
    sensitivity_data : dict
        A nested dictionary containing the results of the time-domain simulation.
        The structure is {amb_tag: {axis: {'excitation_signal': array,
        'disturbed_signal': array, 'sensor_signal': array}}}.
        'amb_tag' is the identifier of the active magnetic bearing (AMB),
        and 'axis' can be either 'x' or 'y'. The arrays are time-domain signals
        from the chirp disturbance simulation.
    sensitivity_compute_dofs : dict
        Mapping of AMB tags to their corresponding degrees of freedom (DOFs).
        The keys are the AMB tags, and the values are dictionaries with axes ('x', 'y')
        mapping to the DOF index.
    number_dof : int
        Number of degrees of freedom of the rotor system.

    Attributes
    ----------
    max_abs_sensitivities : dict
        Maximum absolute sensitivity for each AMB and axis (x, y).
    sensitivities : dict
        Complex sensitivity Frequency Response Function (FRF) for each AMB and axis.
    sensitivities_abs : dict
        Absolute value of sensitivity FRF for each AMB and axis.
    sensitivities_phase : dict
        Phase of sensitivity FRF for each AMB and axis.
    sensitivity_compute_dofs : dict
        Mapping of AMB tags to their corresponding DOFs.
    sensitivities_frequencies : numpy.ndarray
        Frequencies (in Hz) at which the sensitivity FRF is computed.
    number_dof : int
        Number of degrees of freedom of the rotor system.
    sensitivity_run_time_results : dict
        Time-domain simulation results.

    Available plotting methods:
        .plot()
        .plot_run_time_results()
    """

    def __init__(self, sensitivity_data, sensitivity_compute_dofs, number_dof, t):
        """Initialize the SensitivityResults instance.

        This constructor processes the time-domain data from sensitivity
        analysis simulations to calculate the frequency-domain sensitivity
        functions and stores the results from both domains.

        Parameters
        ----------
        sensitivity_data : dict
            A nested dictionary containing the time-domain simulation results.
            The structure is {amb_tag: {axis: {'excitation_signal': array,
            'disturbed_signal': array, 'sensor_signal': array}}}.
            'amb_tag' is the identifier for the active magnetic bearing (AMB),
            and 'axis' can be 'x' or 'y'. The arrays are the time-domain signals
            from the impulse disturbance simulation.
        sensitivity_compute_dofs : dict
            Mapping of AMB tags to their corresponding degrees of freedom (DOFs).
            Keys are AMB tags, and values are dictionaries with axes ('x', 'y')
            mapping to the DOF index.
        number_dof : int
            Number of degrees of freedom of the rotor system.
        t : array_like
            Time vector associated with the simulation signals. It is used to
            compute the frequency response function (FRF) from the time-domain data.
        """

        max_abs_sensitivities = {
            amb_tag: {"x": 0, "y": 0} for amb_tag in sensitivity_data.keys()
        }
        sensitivities = {
            amb_tag: {"x": [], "y": []} for amb_tag in sensitivity_data.keys()
        }
        sensitivities_abs = {
            amb_tag: {"x": [], "y": []} for amb_tag in sensitivity_data.keys()
        }
        sensitivities_phase = {
            amb_tag: {"x": [], "y": []} for amb_tag in sensitivity_data.keys()
        }
        sensitivity_run_time_results = {
            amb_tag: {"x": {}, "y": {}} for amb_tag in sensitivity_data.keys()
        }
        frequency_g_s = []

        for amb_tag in sensitivity_data.keys():
            for axis in sensitivity_data[amb_tag].keys():
                # Outputs at t=0 are not computed by Newmark (considered to be 0)
                excitation_signal = np.array(
                    [0] + sensitivity_data[amb_tag][axis]["excitation_signal"],
                    dtype=np.float64,
                )
                disturbed_signal = np.array(
                    [0] + sensitivity_data[amb_tag][axis]["disturbed_signal"],
                    dtype=np.float64,
                )
                sensor_signal = np.array(
                    [0] + sensitivity_data[amb_tag][axis]["sensor_signal"],
                    dtype=np.float64,
                )

                # Sensitivity computation
                frequency_g_s, abs_g_s, phase_g_s, g_s, _ = compute_freq_resp(
                    t, disturbed_signal, excitation_signal
                )

                sensitivities[amb_tag][axis] = g_s
                sensitivities_abs[amb_tag][axis] = abs_g_s
                sensitivities_phase[amb_tag][axis] = phase_g_s
                max_abs_sensitivities[amb_tag][axis] = np.max(abs_g_s)
                sensitivity_run_time_results[amb_tag][axis]["excitation_signal"] = (
                    excitation_signal
                )
                sensitivity_run_time_results[amb_tag][axis]["disturbed_signal"] = (
                    disturbed_signal
                )
                sensitivity_run_time_results[amb_tag][axis]["sensor_signal"] = (
                    sensor_signal
                )
                sensitivity_run_time_results["t"] = t

        self.max_abs_sensitivities = max_abs_sensitivities
        self.sensitivities = sensitivities
        self.sensitivities_abs = sensitivities_abs
        self.sensitivities_phase = sensitivities_phase
        self.sensitivity_compute_dofs = sensitivity_compute_dofs
        self.sensitivities_frequencies = frequency_g_s
        self.number_dof = number_dof
        self.sensitivity_run_time_results = sensitivity_run_time_results

    def plot(
        self,
        frequency_units="rad/s",
        magnitude_scale="decibel",  # 'decibel', 'linear'
        xaxis_type="log",  # 'log', 'linear'
        phase_unit="rad",
        fig=None,
        fig_kwargs=None,
    ):
        """Plots sensitivity analysis results.

        This method generates a plot of the sensitivity analysis results,
        showing the magnitude and phase of the sensitivity associated with
        each Active Magnetic Bearing (AMB) and axis (x and y).

        Parameters
        ----------
        frequency_units : str, optional
            Units for the frequency axis. Options are "rad/s", "Hz", "RPM".
            Default is "rad/s".
        magnitude_scale : str, optional
            Scale for the magnitude plot. Options are "decibel" or "linear".
            Default is "decibel".
        xaxis_type : str, optional
            Type of x-axis scaling. Options are "log" or "linear".
            Default is "log".
        phase_unit : str, optional
            Units for the phase plot. Options are "rad" or "deg".
            Default is "rad".
        fig : plotly.graph_objects.Figure, optional
            Plotly figure object to add the plot to. If None, a new figure
            is created. Default is None.
        fig_kwargs : dict, optional
            Dictionary of keyword arguments to customize the plotly figure.
            See plotly.graph_objects.Figure documentation for more details.
            Default is None.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            Plotly figure object containing the sensitivity plots.

        Examples
        --------
        >>> import ross as rs
        >>> rotor = rs.rotor_example_amb_general_controllers()
        >>> sensitivity_results = rotor.run_amb_sensitivity(
        ...     speed=0,
        ...     t_max=5e-4,
        ...     dt=1e-4,
        ...     disturbance_amplitude=10e-6,
        ...     disturbance_min_frequency=0.001,
        ...     disturbance_max_frequency=150,
        ...     amb_tags=["Magnetic Bearing 0"]) # doctest: +ELLIPSIS
        Running direct method...

        >>> # Generate the sensitivity plot
        >>> fig_sensitivity = sensitivity_results.plot()

        >>> # Customize the plot appearance
        >>> fig_custom = sensitivity_results.plot(
        ...     frequency_units="Hz",
        ...     magnitude_scale="linear",
        ...     xaxis_type="linear",
        ...     phase_unit="deg",
        ...     fig_kwargs={"title": "Custom Sensitivity Plot"}
        ... )
        """
        fig_kwargs = {} if fig_kwargs is None else copy.copy(fig_kwargs)

        # Build sensitivity plots
        fig = make_subplots(rows=2, cols=1) if fig is None else fig
        dof_list = (
            ["x", "y", "α", "β"]
            if self.number_dof == 4
            else ["x", "y", "z", "α", "β", "θ"]
        )

        color_index = 0
        frequency_range = Q_(self.sensitivities_frequencies, "Hz").to(frequency_units).m

        for amb_tag in self.sensitivities.keys():
            for axis in self.sensitivities[amb_tag].keys():
                node_number = (
                    self.sensitivity_compute_dofs[amb_tag][axis] // self.number_dof
                )
                dof_name = dof_list[
                    self.sensitivity_compute_dofs[amb_tag][axis] % self.number_dof
                ]

                mag_sensitivity, phase_sensitivity, scale_string, xaxis_range = (
                    self.get_plot_data(
                        amb_tag,
                        axis,
                        frequency_range,
                        magnitude_scale,
                        phase_unit,
                        xaxis_type,
                    )
                )

                # Magnitude
                fig.add_trace(
                    go.Scatter(
                        x=frequency_range,
                        y=mag_sensitivity,
                        mode="lines",
                        line=dict(color=list(tableau_colors)[color_index]),
                        name=f"{amb_tag} (node: {node_number} | dof: {dof_name})",
                        legendgroup=f"{amb_tag} (node: {node_number} | dof: {dof_name})",
                        showlegend=True,
                        hovertemplate=f"Frequency ({frequency_units}): %{{x:.2f}}<br>Magnitude {scale_string}: %{{y:.2e}}",
                    ),
                    row=1,
                    col=1,
                )

                fig.update_xaxes(
                    title_text=f"Frequency ({frequency_units})",
                    range=xaxis_range,
                    type=xaxis_type,
                    row=1,
                    col=1,
                )
                fig.update_yaxes(
                    title_text=f"Magnitude {scale_string}",
                    row=1,
                    col=1,
                )

                # Phase
                fig.add_trace(
                    go.Scatter(
                        x=frequency_range,
                        y=phase_sensitivity,
                        mode="lines",
                        line=dict(color=list(tableau_colors)[color_index]),
                        name=f"{amb_tag} (node: {node_number} | dof: {dof_name})",
                        legendgroup=f"{amb_tag} (node: {node_number} | dof: {dof_name})",
                        showlegend=False,
                        hovertemplate=f"Frequency ({frequency_units}): %{{x:.2f}}<br>Phase ({phase_unit}): %{{y:.2e}}",
                    ),
                    row=2,
                    col=1,
                )

                fig.update_xaxes(
                    title_text=f"Frequency ({frequency_units})",
                    range=xaxis_range,
                    type=xaxis_type,
                    row=2,
                    col=1,
                )
                fig.update_yaxes(title_text=f"Phase ({phase_unit})", row=2, col=1)
                fig.update_layout(**fig_kwargs)

                color_index += 1

        return fig

    def get_plot_data(
        self, amb_tag, axis, frequency_range, magnitude_scale, phase_unit, xaxis_type
    ):
        """Prepare sensitivity data for plotting based on user preferences.

        This method processes the sensitivity data to be in the correct format
        for plotting, taking into account user-specified preferences for
        magnitude scale, phase unit, and x-axis type. It calculates the
        magnitude sensitivity (in linear or decibel scale) and phase sensitivity
        (in radians or degrees) based on the provided parameters. It also determines
        the appropriate x-axis range based on the chosen axis type (logarithmic or linear).

        This method is intended for internal use by plotting functions and is not
        typically called directly by the user.

        Parameters
        ----------
        amb_tag : str
            Tag of the Active Magnetic Bearing (AMB) for which to retrieve plot data.
        axis : str
            Axis ('x' or 'y') of the AMB for which to retrieve plot data.
        frequency_range : array_like
            Array of frequencies for the x-axis.
        magnitude_scale : str
            Scale for the magnitude plot. Must be either 'decibel' or 'linear'.
        phase_unit : str
            Unit for the phase plot. Must be either 'rad' or 'deg'.
        xaxis_type : str
            Type of x-axis scaling. Must be either 'log' or 'linear'.

        Returns
        -------
        tuple
            A tuple containing the following elements:
            - mag_sensitivity : numpy.ndarray
              Magnitude sensitivity data, scaled according to `magnitude_scale`.
            - phase_sensitivity : numpy.ndarray
              Phase sensitivity data, converted to `phase_unit`.
            - scale_string : str
              String indicating the magnitude scale used (e.g., "(dB)" for decibel).
            - xaxis_range : list
              List of two floats defining the x-axis range based on `xaxis_type`.

        Raises
        ------
        ValueError
            If `magnitude_scale` is not 'decibel' or 'linear'.
        AttributeError
            If `xaxis_type` is not 'log' or 'linear'.

        Examples
        --------
        This is a helper function and is not intended to be called directly.
        Refer to the documentation of the `plot` method for examples of how
        plotting is performed using this method indirectly.
        """
        if xaxis_type == "log":
            xaxis_range = [
                np.log10(np.min(frequency_range)) if np.min(frequency_range) > 0 else 0,
                np.log10(np.max(frequency_range)),
            ]
        elif xaxis_type == "linear":
            xaxis_range = [
                np.min(frequency_range),
                np.max(frequency_range),
            ]
        else:
            raise AttributeError("xaxis_type must be 'log' or 'linear'")
        if magnitude_scale == "decibel":
            mag_sensitivity = 20 * np.log10(self.sensitivities_abs[amb_tag][axis])
            scale_string = "(dB)"
        elif magnitude_scale == "linear":
            mag_sensitivity = self.sensitivities_abs[amb_tag][axis]
            scale_string = ""
        else:
            raise ValueError("magnitude_scale must be 'decibel' or 'linear'")
        phase_sensitivity = (
            Q_(self.sensitivities_phase[amb_tag][axis], "rad").to(phase_unit).m
        )
        return mag_sensitivity, phase_sensitivity, scale_string, xaxis_range

    def plot_time_results(
        self,
        fig=None,
        fig_kwargs=None,
        n_points=None,
    ):
        """Plot time-domain results from sensitivity analysis.

        This method generates a plot of the time-domain signals obtained during
        the sensitivity analysis. It displays the sensor signal, excitation
        signal, and disturbed signal for each Active Magnetic Bearing (AMB)
        and axis (x and y) where sensitivity analysis was performed.

        The signals are plotted in subplots within a single figure, allowing
        for a visual inspection of the system's response in the time domain
        to impulse disturbances at the AMBs.

        Parameters
        ----------
        fig : plotly.graph_objects.Figure, optional
            plotly figure object to add the plot to. If None, a new figure
            is created. Default is None.
        fig_kwargs : dict, optional
            Dictionary of keyword arguments to customize the plotly figure.
            This can include parameters like 'title', 'width', 'height', etc.
            See plotly.graph_objects.Figure documentation for more details.
            Default is None.
        n_points : int or None, optional
            Maximum number of points of each trace, to keep plots of long
            simulations light to render and save. The curves are reduced with
            ``ross.utils.downsample_figure``, which keeps only original samples
            and preserves peaks and valleys; zooming in does not bring back the
            removed samples. The excitation
            signal is plotted only over its visible window (the first 30 time
            steps), so it keeps every sample. Traces already in ``fig`` are
            reduced too. Default is None, which plots every sample.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            Plotly figure object containing the time-domain signal plots
            (sensor signal, excitation signal, and disturbed signal) for each
            AMB and axis.

        Examples
        --------
        >>> import ross as rs
        >>> rotor = rs.rotor_example_amb_general_controllers()
        >>> sensitivity_results = rotor.run_amb_sensitivity(
        ...     speed=0,
        ...     t_max=5e-4,
        ...     dt=1e-4,
        ...     disturbance_amplitude=10e-6,
        ...     disturbance_min_frequency=0.001,
        ...     disturbance_max_frequency=150,
        ...     amb_tags=["Magnetic Bearing 0"]) # doctest: +ELLIPSIS
        Running direct method...

        >>> # Generate the time-domain results plot
        >>> fig_sensitivity = sensitivity_results.plot_time_results()

        >>> # Customize the plot appearance
        >>> fig_custom = sensitivity_results.plot_time_results(
        ...     fig_kwargs={"title": "Time-Domain Signals from Sensitivity Analysis",
        ...                 "height": 800}
        ... )
        """
        fig_kwargs = {} if fig_kwargs is None else copy.copy(fig_kwargs)

        # Build sensitivity plots
        if fig is None:
            fig = make_subplots(rows=2, cols=1)

        dof_list = []
        if self.number_dof == 4:
            dof_list = ["x", "y", "α", "β"]
        elif self.number_dof == 6:
            dof_list = ["x", "y", "z", "α", "β", "θ"]

        color_index = 0
        for amb_tag in self.sensitivities.keys():
            for axis in self.sensitivities[amb_tag].keys():
                # Sensor signal
                sensor_signal = self.sensitivity_run_time_results[amb_tag][axis][
                    "sensor_signal"
                ]
                self.build_plot_time_results(
                    sensor_signal,
                    fig,
                    amb_tag,
                    axis,
                    color_index,
                    dof_list,
                    "Sensor signal",
                    1,
                    True,
                )

                # Excitation signal
                excitation_signal = self.sensitivity_run_time_results[amb_tag][axis][
                    "excitation_signal"
                ]
                self.build_plot_time_results(
                    excitation_signal,
                    fig,
                    amb_tag,
                    axis,
                    color_index,
                    dof_list,
                    "Excitation signal",
                    2,
                    False,
                    30,
                )

                color_index += 1

        fig.update_layout(**fig_kwargs)
        return downsample_figure(fig, n_points)

    def build_plot_time_results(
        self,
        data,
        fig,
        amb_tag,
        axis,
        color_index,
        dof_list,
        y_label,
        row,
        showlegend,
        x_lim_dt=None,
    ):
        """Build and add a trace for time-domain results to a Plotly figure.

        This is a helper function to create and add a scatter plot trace to a
        Plotly figure object. It is specifically designed for plotting time-domain
        results from sensitivity analysis, such as sensor signals, excitation
        signals, and disturbed signals.

        The function takes time-series data, along with metadata like AMB tag,
        axis, and degree of freedom information, to generate a formatted trace
        that is then added to the specified row of the provided Plotly figure.

        Parameters
        ----------
        data : numpy.ndarray
            Time-series data to be plotted. This should be a 1D NumPy array
            representing the signal values over time.
        fig : plotly.graph_objects.Figure
            Plotly figure object to which the trace will be added.
        amb_tag : str
            Tag of the Active Magnetic Bearing (AMB) associated with the data.
            This tag is used in the trace name for identification.
        axis : str
            Axis ('x' or 'y') of the AMB to which the data corresponds.
            Used in the trace name.
        color_index : int
            Index to select a color from the `tableau_colors` color palette
            for the trace line. Ensures consistent coloring across plots.
        dof_list : list of str
            List of degree of freedom names (e.g., ['x', 'y', 'z', 'α', 'β', 'θ']).
            Used to determine the degree of freedom name based on the DOF index.
        y_label : str
            Label for the y-axis of the plot, describing the type of signal
            being plotted (e.g., "Sensor signal", "Excitation signal").
            Used in the y-axis title and hover template.
        row : int
            Row number in the Plotly subplot grid where the trace should be added.
        showlegend : bool
            Boolean indicating whether to display the legend for this trace.
            Typically True for the first trace of a kind and False for subsequent ones
            in the same group.
        x_lim_dt : float, optional
            Define the time limit for the x-axis, that will be equal to x_lim_dt * dt.
            If not provided, the upper limit in x axis will be equals to the max value of t.


        Returns
        -------
        None
            This function modifies the `fig` object in place by adding a trace.
            It does not return any value.

        Examples
        --------
        This is a helper function and is intended to be used internally by the
        `plot_run_time_results` method of a sensitivity results object.
        Refer to the documentation of `plot_run_time_results` for usage examples.
        """
        node_number = self.sensitivity_compute_dofs[amb_tag][axis] // self.number_dof
        dof_name = dof_list[
            self.sensitivity_compute_dofs[amb_tag][axis] % self.number_dof
        ]

        t = self.sensitivity_run_time_results["t"]
        if x_lim_dt is not None:
            # Only the first x_lim_dt time steps are shown, so only they are plotted.
            t, data = t[: x_lim_dt + 1], data[: x_lim_dt + 1]
        fig.add_trace(
            go.Scatter(
                x=t,
                y=data,
                mode="lines",
                line=dict(color=list(tableau_colors)[color_index]),
                name=f"{amb_tag} (node: {node_number} | dof: {dof_name})",
                legendgroup=f"{amb_tag} (node: {node_number} | dof: {dof_name})",
                showlegend=showlegend,
                hovertemplate=f"Time (s): %{{x:.2f}}<br>{y_label} (m): %{{y:.2e}}",
            ),
            row=row,
            col=1,
        )

        x_max_lim = x_lim_dt * (t[1] - t[0]) if x_lim_dt is not None else np.max(t)
        fig.update_xaxes(
            title_text="Time (s)",
            range=[np.min(t), x_max_lim],
            row=row,
            col=1,
        )
        fig.update_yaxes(
            title_text=f"{y_label} (m)",
            row=row,
            col=1,
        )

    @staticmethod
    def _ndarray_to_list(a):
        """
        Convert a NumPy ndarray to a Python list.

        Parameters
        ----------
        a : np.ndarray
            The array to be converted.

        Returns
        -------
        list
            The converted list.
        """
        return np.asarray(a).tolist()

    @staticmethod
    def _list_to_ndarray(lst, dtype=None):
        """
        Convert a Python list to a NumPy ndarray.

        Parameters
        ----------
        lst : list
            The list to be converted.
        dtype : data-type, optional
            Desired data-type for the array.

        Returns
        -------
        np.ndarray
            The resulting NumPy array.
        """
        return np.array(lst, dtype=dtype) if dtype is not None else np.array(lst)

    @staticmethod
    def _complex_array_to_pairs(a: np.ndarray):
        """
        Convert a NumPy array of complex numbers to a list of [real, imag] pairs.

        Parameters
        ----------
        a : np.ndarray
            Array of complex numbers.

        Returns
        -------
        list
            List of [real, imag] pairs.
        """
        a = np.asarray(a, dtype=np.complex128)
        return [[float(z.real), float(z.imag)] for z in a]

    @staticmethod
    def _pairs_to_complex_array(pairs):
        """
        Convert a list of [real, imag] pairs to a NumPy array of complex numbers.

        Parameters
        ----------
        pairs : list
            List of [real, imag] pairs.

        Returns
        -------
        np.ndarray
            Array of complex numbers.
        """
        return np.array([complex(r, i) for r, i in pairs], dtype=np.complex128)

    def save(self, file: Path):
        """
        Save the sensitivity analysis results to a TOML file.

        This method serializes all relevant attributes of the SensitivityResults object,
        including the number of degrees of freedom, sensitivity computation DOFs, maximum
        absolute sensitivities, frequency response data (complex, magnitude, and phase),
        and time-domain results. The data is converted to standard Python types and
        written to the specified file in TOML format, creating parent directories if needed.

        Parameters
        ----------
        file : Path
            The path to the TOML file where the results will be saved.

        Returns
        -------
        None
            The method does not return anything. The results are written to disk.
        """
        file = Path(file)
        file.parent.mkdir(parents=True, exist_ok=True)

        out = {"SensitivityResults": {}}
        payload = out["SensitivityResults"]

        # Numbers of DOFs
        payload["number_dof"] = int(self.number_dof)
        payload["sensitivity_compute_dofs"] = {
            amb_tag: {axis: int(val) for axis, val in axes.items()}
            for amb_tag, axes in self.sensitivity_compute_dofs.items()
        }

        # Maximum absolute values
        payload["max_abs_sensitivities"] = {
            amb_tag: {axis: float(val) for axis, val in axes.items()}
            for amb_tag, axes in self.max_abs_sensitivities.items()
        }

        # Frequencies
        payload["sensitivities_frequencies"] = self._ndarray_to_list(
            self.sensitivities_frequencies
        )

        # Complex FRFs
        payload["sensitivities"] = {
            amb_tag: {
                axis: self._complex_array_to_pairs(vals) for axis, vals in axes.items()
            }
            for amb_tag, axes in self.sensitivities.items()
        }

        # |FRF| and phase
        payload["sensitivities_abs"] = {
            amb_tag: {axis: self._ndarray_to_list(vals) for axis, vals in axes.items()}
            for amb_tag, axes in self.sensitivities_abs.items()
        }
        payload["sensitivities_phase"] = {
            amb_tag: {axis: self._ndarray_to_list(vals) for axis, vals in axes.items()}
            for amb_tag, axes in self.sensitivities_phase.items()
        }

        # Time results
        payload["sensitivity_run_time_results"] = {
            amb_tag: {
                axis: {
                    "excitation_signal": self._ndarray_to_list(
                        time_signal_dict["excitation_signal"]
                    ),
                    "disturbed_signal": self._ndarray_to_list(
                        time_signal_dict["disturbed_signal"]
                    ),
                    "sensor_signal": self._ndarray_to_list(
                        time_signal_dict["sensor_signal"]
                    ),
                }
                for axis, time_signal_dict in axes.items()
            }
            for amb_tag, axes in self.sensitivity_run_time_results.items()
            if amb_tag != "t"
        }

        payload["sensitivity_run_time_results"]["t"] = self._ndarray_to_list(
            self.sensitivity_run_time_results["t"]
        )

        from ross.utils import dump_data

        dump_data(out, file)

    @classmethod
    def load(cls, file: Path):
        """
        Load a SensitivityResults object from a TOML file.

        This method reconstructs a SensitivityResults instance from data stored in a TOML file,
        restoring all relevant attributes such as sensitivities, maximum absolute sensitivities,
        frequency arrays, and time-domain results.

        Parameters
        ----------
        file : Path
            Path to the TOML file containing the serialized SensitivityResults data.

        Returns
        -------
        SensitivityResults
            An instance of SensitivityResults with all data loaded from the file.
        """
        from ross.utils import load_data

        file = Path(file)
        data = load_data(file)
        sr = data["SensitivityResults"]

        amb_tags = list(sr["sensitivities"].keys())
        axes = ["x", "y"]

        # Numbers of DOFs
        number_dof = int(sr["number_dof"])
        sensitivity_compute_dofs = {
            amb_tag: {
                axis: int(sr["sensitivity_compute_dofs"][amb_tag][axis])
                for axis in axes
            }
            for amb_tag in amb_tags
        }

        # Maximum absolute values
        max_abs_sensitivities = {
            amb_tag: {
                axis: float(sr["max_abs_sensitivities"][amb_tag][axis]) for axis in axes
            }
            for amb_tag in amb_tags
        }

        # Frequencies
        sensitivities_frequencies = np.array(
            sr["sensitivities_frequencies"], dtype=float
        )

        # Complex FRFs
        sensitivities = {
            amb_tag: {
                axis: cls._pairs_to_complex_array(sr["sensitivities"][amb_tag][axis])
                for axis in axes
            }
            for amb_tag in amb_tags
        }

        # |FRF| and phase
        sensitivities_abs = {
            amb_tag: {
                axis: np.array(sr["sensitivities_abs"][amb_tag][axis], dtype=float)
                for axis in axes
            }
            for amb_tag in amb_tags
        }

        sensitivities_phase = {
            amb_tag: {
                axis: np.array(sr["sensitivities_phase"][amb_tag][axis], dtype=float)
                for axis in axes
            }
            for amb_tag in amb_tags
        }

        # Time results
        rt = sr["sensitivity_run_time_results"]
        t = np.array(rt["t"], dtype=float)
        sensitivity_run_time_results = {
            amb_tag: {
                axis: {
                    "excitation_signal": np.array(
                        rt[amb_tag][axis]["excitation_signal"], dtype=float
                    ),
                    "disturbed_signal": np.array(
                        rt[amb_tag][axis]["disturbed_signal"], dtype=float
                    ),
                    "sensor_signal": np.array(
                        rt[amb_tag][axis]["sensor_signal"], dtype=float
                    ),
                }
                for axis in axes
            }
            for amb_tag in amb_tags
        }
        sensitivity_run_time_results["t"] = t

        loaded_result = cls.__new__(cls)
        loaded_result.max_abs_sensitivities = max_abs_sensitivities
        loaded_result.sensitivities = sensitivities
        loaded_result.sensitivities_abs = sensitivities_abs
        loaded_result.sensitivities_phase = sensitivities_phase
        loaded_result.sensitivity_compute_dofs = sensitivity_compute_dofs
        loaded_result.sensitivities_frequencies = sensitivities_frequencies
        loaded_result.number_dof = number_dof
        loaded_result.sensitivity_run_time_results = sensitivity_run_time_results

        return loaded_result


class ClearanceResults(Results):
    """Results of the API 617 close-clearance check.

    Produced by :meth:`ross.Rotor.run_clearance_analysis`. Amplitudes are
    stored in metres, peak to peak, and clearances are diametral, in metres.
    The summary table and the plots convert them with ``length_units``.

    Parameters
    ----------
    speed_range : array
        Rotor speeds of the unbalance response (rad/s).
    minimum_allowable_speed : float
        Minimum allowable speed (rad/s).
    maximum_continuous_speed : float
        Maximum continuous speed (rad/s).
    unbalance_node : list
        Nodes where the unbalance was applied.
    unbalance_magnitude : list
        Unbalance magnitudes (kg·m).
    unbalance_phase : list
        Unbalance phases (rad).
    probe_tags : list
        Tag of each vibration probe.
    probe_nodes : list
        Node of each vibration probe.
    probe_angles : list
        Orientation of each vibration probe (rad).
    probe_response : array
        Peak-to-peak amplitude at each probe, shape ``(n_probes, n_speeds)`` (m).
    vibration_limit : float
        Mechanical test vibration limit :math:`A_{vl}`, peak to peak (m).
    max_probe_amplitude : float
        Largest probe amplitude :math:`A_{max}` in the operating speed range,
        peak to peak (m).
    scale_factor : float
        Scale factor :math:`S_{cc}` applied to the close-clearance response.
    clearance_tags : list
        Tag of each close-clearance location.
    clearance_nodes : list
        Node of each close-clearance location.
    clearance_positions : list
        Axial position of each close-clearance location (m).
    diametral_clearance : array
        Minimum diametral clearance at each location (m).
    clearance_response : array
        Scaled major-axis peak-to-peak amplitude at each location, shape
        ``(n_locations, n_speeds)`` (m).
    scale_factor_cap : float, optional
        Upper limit applied to the scale factor. Default is None.
    mode : int, optional
        Forward mode index used to place the unbalance, or None when the
        unbalance was given explicitly. Default is None.
    mode_index : int, optional
        Index of that mode in the modal results. Default is None.
    mode_frequency : float, optional
        Damped natural frequency of that mode (rad/s). Default is None.
    """

    def __init__(
        self,
        speed_range,
        minimum_allowable_speed,
        maximum_continuous_speed,
        unbalance_node,
        unbalance_magnitude,
        unbalance_phase,
        probe_tags,
        probe_nodes,
        probe_angles,
        probe_response,
        vibration_limit,
        max_probe_amplitude,
        scale_factor,
        clearance_tags,
        clearance_nodes,
        clearance_positions,
        diametral_clearance,
        clearance_response,
        scale_factor_cap=None,
        mode=None,
        mode_index=None,
        mode_frequency=None,
    ):
        self.speed_range = np.asarray(speed_range, dtype=float)
        self.minimum_allowable_speed = float(minimum_allowable_speed)
        self.maximum_continuous_speed = float(maximum_continuous_speed)
        self.unbalance_node = [int(n) for n in np.atleast_1d(unbalance_node)]
        self.unbalance_magnitude = [
            float(m) for m in np.atleast_1d(unbalance_magnitude)
        ]
        self.unbalance_phase = [float(p) for p in np.atleast_1d(unbalance_phase)]
        self.probe_tags = [str(tag) for tag in probe_tags]
        self.probe_nodes = [int(n) for n in np.atleast_1d(probe_nodes)]
        self.probe_angles = [float(a) for a in np.atleast_1d(probe_angles)]
        self.probe_response = np.atleast_2d(np.asarray(probe_response, dtype=float))
        self.vibration_limit = float(vibration_limit)
        self.max_probe_amplitude = float(max_probe_amplitude)
        self.scale_factor = float(scale_factor)
        self.clearance_tags = [str(tag) for tag in clearance_tags]
        self.clearance_nodes = [int(n) for n in np.atleast_1d(clearance_nodes)]
        self.clearance_positions = [
            float(p) for p in np.atleast_1d(clearance_positions)
        ]
        self.diametral_clearance = np.asarray(diametral_clearance, dtype=float)
        self.clearance_response = np.atleast_2d(
            np.asarray(clearance_response, dtype=float)
        )
        self.scale_factor_cap = (
            None if scale_factor_cap is None else float(scale_factor_cap)
        )
        self.mode = None if mode is None else int(mode)
        self.mode_index = None if mode_index is None else int(mode_index)
        self.mode_frequency = None if mode_frequency is None else float(mode_frequency)

    @property
    def clearance_limit(self):
        """75 % of the minimum diametral clearance at each location (m)."""
        return 0.75 * self.diametral_clearance

    @property
    def max_clearance_response(self):
        """Largest scaled peak-to-peak amplitude at each location (m)."""
        return self.clearance_response.max(axis=1)

    @property
    def speed_at_max_response(self):
        """Speed at which each location reaches its largest amplitude (rad/s)."""
        return self.speed_range[self.clearance_response.argmax(axis=1)]

    @property
    def passed(self):
        """Whether each location stays below 75 % of the diametral clearance."""
        return self.max_clearance_response < self.clearance_limit

    def _location_labels(self):
        return [
            tag if tag not in ("None", "") else f"Node {node}"
            for tag, node in zip(self.clearance_tags, self.clearance_nodes, strict=True)
        ]

    def data(self, length_units="um", speed_units="RPM"):
        """Return the clearance check for each location in DataFrame format.

        Parameters
        ----------
        length_units : str, optional
            Units for amplitudes (peak to peak) and clearances (diametral).
            Default is "um".
        speed_units : str, optional
            Units for the speed at which the largest amplitude occurs.
            Default is "RPM".

        Returns
        -------
        df : pd.DataFrame
            One row per close-clearance location.
        """
        to_length = lambda value: Q_(value, "m").to(length_units).m
        speed = Q_(self.speed_at_max_response, "rad/s").to(speed_units).m
        limit = self.clearance_limit
        max_response = self.max_clearance_response

        return pd.DataFrame(
            {
                "tag": self._location_labels(),
                "node": self.clearance_nodes,
                "position (m)": self.clearance_positions,
                f"diametral clearance ({length_units})": to_length(
                    self.diametral_clearance
                ),
                f"limit 75% ({length_units})": to_length(limit),
                f"max amplitude pp ({length_units})": to_length(max_response),
                f"speed at max ({speed_units})": speed,
                "% of limit": 100 * max_response / limit,
                "status": np.where(self.passed, "OK", "EXCEEDED"),
            }
        )

    def plot(self, length_units="um", fig=None, **kwargs):
        """Plot the scaled response against the clearance at each location.

        Each location shows the minimum diametral clearance, the 75 % limit and
        the largest scaled peak-to-peak amplitude over the speed range, with the
        amplitude as a percentage of the limit.

        Parameters
        ----------
        length_units : str, optional
            Units for amplitudes (peak to peak) and clearances (diametral).
            Default is "um".
        fig : plotly.graph_objects.Figure, optional
            Figure to add traces to.
        **kwargs : optional
            Additional layout arguments.

        Returns
        -------
        fig : plotly.graph_objects.Figure
        """
        if fig is None:
            fig = go.Figure()

        labels = self._location_labels()
        to_length = lambda value: Q_(value, "m").to(length_units).m
        clearance = to_length(self.diametral_clearance)
        limit = to_length(self.clearance_limit)
        response = to_length(self.max_clearance_response)
        percent_limit = 100 * self.max_clearance_response / self.clearance_limit
        percent_clearance = 100 * self.max_clearance_response / self.diametral_clearance

        fig.add_trace(
            go.Bar(
                x=labels,
                y=clearance,
                name="Min. diametral clearance",
                marker_color=tableau_colors["red"],
                opacity=0.6,
                hovertemplate=f"Clearance: %{{y:.1f}} {length_units}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                x=labels,
                y=limit,
                name="75% of clearance",
                marker_color=tableau_colors["blue"],
                opacity=0.8,
                hovertemplate=f"Limit: %{{y:.1f}} {length_units}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=response,
                mode="lines+markers+text",
                name="Scaled amplitude (pk-pk)",
                text=[
                    f"{pl:.1f}% / {pc:.1f}%"
                    for pl, pc in zip(percent_limit, percent_clearance, strict=True)
                ],
                textposition="top center",
                line={"color": tableau_colors["purple"], "width": 3},
                marker={"size": 8},
                hovertemplate=(
                    f"Amplitude: %{{y:.1f}} {length_units} pk-pk<br>"
                    "%{text} of limit / clearance<extra></extra>"
                ),
            )
        )

        fig.update_layout(
            title=(
                f"Close-clearance check (Scc = {self.scale_factor:.2f}, "
                f"Avl = {to_length(self.vibration_limit):.1f} {length_units} pk-pk, "
                f"Amax = {to_length(self.max_probe_amplitude):.1f} {length_units} pk-pk)"
            ),
            xaxis_title="Close-clearance location",
            yaxis_title=f"Amplitude pk-pk / diametral clearance ({length_units})",
            barmode="overlay",
            hovermode="x unified",
            legend={"orientation": "h", "y": 1.08},
            **kwargs,
        )

        return fig

    def plot_response(
        self,
        length_units="um",
        speed_units="RPM",
        fig=None,
        line_shape="spline",
        **kwargs,
    ):
        """Plot the scaled response at each location against the rotor speed.

        The 75 % clearance limit of each location is drawn as a dashed line in
        the same color, and the operating speed range is shaded.

        Parameters
        ----------
        length_units : str, optional
            Units for amplitudes (peak to peak) and clearances (diametral).
            Default is "um".
        speed_units : str, optional
            Units for the rotor speed. Default is "RPM".
        fig : plotly.graph_objects.Figure, optional
            Figure to add traces to.
        line_shape : str, optional
            Line interpolation style for the Plotly traces (e.g. "linear", "spline").
            Default is "spline".
        **kwargs : optional
            Additional layout arguments.

        Returns
        -------
        fig : plotly.graph_objects.Figure
        """
        if fig is None:
            fig = go.Figure()

        speed = Q_(self.speed_range, "rad/s").to(speed_units).m
        to_length = lambda value: Q_(value, "m").to(length_units).m
        colors = list(tableau_colors.values())

        for i, label in enumerate(self._location_labels()):
            color = colors[i % len(colors)]
            fig.add_trace(
                go.Scatter(
                    x=speed,
                    y=to_length(self.clearance_response[i]),
                    mode="lines",
                    name=label,
                    legendgroup=label,
                    line={"color": color, "shape": line_shape},
                    hovertemplate=(
                        f"{label}<br>Speed: %{{x:.0f}} {speed_units}<br>"
                        f"Amplitude: %{{y:.1f}} {length_units} pk-pk<extra></extra>"
                    ),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[speed[0], speed[-1]],
                    y=[to_length(self.clearance_limit[i])] * 2,
                    mode="lines",
                    name=f"{label} limit",
                    legendgroup=label,
                    showlegend=False,
                    line={"color": color, "dash": "dash"},
                    hovertemplate=(
                        f"{label} limit: %{{y:.1f}} {length_units}<extra></extra>"
                    ),
                )
            )

        self._add_operating_range(fig, speed_units)
        fig.update_layout(
            title=f"Scaled close-clearance response (Scc = {self.scale_factor:.2f})",
            xaxis_title=f"Speed ({speed_units})",
            yaxis_title=f"Amplitude pk-pk ({length_units})",
            **kwargs,
        )

        return fig

    def plot_probe_response(
        self,
        length_units="um",
        speed_units="RPM",
        fig=None,
        line_shape="spline",
        **kwargs,
    ):
        """Plot the unscaled probe response with the vibration limit.

        Reproduces API 617 Figure 4: the peak-to-peak response at each probe,
        the vibration limit :math:`A_{vl}` and the operating speed range over
        which :math:`A_{max}` is taken.

        Parameters
        ----------
        length_units : str, optional
            Units for the amplitudes (peak to peak). Default is "um".
        speed_units : str, optional
            Units for the rotor speed. Default is "RPM".
        fig : plotly.graph_objects.Figure, optional
            Figure to add traces to.
        line_shape : str, optional
            Line interpolation style for the Plotly traces (e.g. "linear", "spline").
            Default is "spline".
        **kwargs : optional
            Additional layout arguments.

        Returns
        -------
        fig : plotly.graph_objects.Figure
        """
        if fig is None:
            fig = go.Figure()

        speed = Q_(self.speed_range, "rad/s").to(speed_units).m
        to_length = lambda value: Q_(value, "m").to(length_units).m

        for tag, response in zip(self.probe_tags, self.probe_response, strict=True):
            fig.add_trace(
                go.Scatter(
                    x=speed,
                    y=to_length(response),
                    mode="lines",
                    name=tag,
                    line={"shape": line_shape},
                    hovertemplate=(
                        f"{tag}<br>Speed: %{{x:.0f}} {speed_units}<br>"
                        f"Amplitude: %{{y:.1f}} {length_units} pk-pk<extra></extra>"
                    ),
                )
            )
        fig.add_trace(
            go.Scatter(
                x=[speed[0], speed[-1]],
                y=[to_length(self.vibration_limit)] * 2,
                mode="lines",
                name="Avl",
                line={"color": tableau_colors["red"], "dash": "dash"},
                hovertemplate=f"Avl: %{{y:.1f}} {length_units} pk-pk<extra></extra>",
            )
        )

        self._add_operating_range(fig, speed_units)
        fig.update_layout(
            title=(
                f"Probe response (Amax = {to_length(self.max_probe_amplitude):.1f} "
                f"{length_units} pk-pk)"
            ),
            xaxis_title=f"Speed ({speed_units})",
            yaxis_title=f"Amplitude pk-pk ({length_units})",
            **kwargs,
        )

        return fig

    def _add_operating_range(self, fig, speed_units):
        minimum = Q_(self.minimum_allowable_speed, "rad/s").to(speed_units).m
        maximum = Q_(self.maximum_continuous_speed, "rad/s").to(speed_units).m
        fig.add_vrect(
            x0=minimum,
            x1=maximum,
            fillcolor=tableau_colors["gray"],
            opacity=0.15,
            line_width=0,
            annotation_text="Nma - Nmc",
            annotation_position="top left",
        )


class AmbNonCollocationResults(Results):
    """Results from a lateral AMB sensor-actuator non-collocation analysis.

    This class stores the modal quantities generated by
    ``Rotor.run_amb_non_collocation`` and provides tools to inspect how the
    relative positions of a magnetic-bearing actuator and a lateral displacement
    sensor affect the modal residue of the selected rotor modes.

    For mode ``r``, actuator node ``x_a`` and candidate sensor node ``x_s``, the
    modal compatibility indicator is based on

    ``R_r(x_s) = phi_r(x_a) * phi_r(x_s)``,

    where ``phi_r`` is the real lateral mode shape projected in the requested
    measurement direction. Positive and negative residues indicate equal and
    opposite modal signs, respectively. Residues close to zero indicate that the
    sensor or actuator is close to a modal node.

    Parameters
    ----------
    speed : float
        Rotor speed used in the modal analysis, in rad/s.
    actuator_node : int
        Node where the analyzed active magnetic bearing applies the control
        force.
    sensor_node : int or None
        Current measurement node associated with the analyzed magnetic bearing.
        If ``None``, the sensor is assumed to be collocated with the actuator.
    sensor_nodes : array_like of int
        Candidate sensor nodes included in the axial sensor-position sweep.
    sensor_positions : array_like of float
        Axial positions, in meters, corresponding to ``sensor_nodes``.
    rotor_nodes : array_like of int
        Complete ordered list of rotor nodes used to describe the mode shapes.
    rotor_positions : array_like of float
        Axial positions, in meters, corresponding to ``rotor_nodes``.
    mode_indices : array_like of int
        Original zero-based ROSS indices of the lateral modes retained in the
        non-collocation analysis.
    natural_frequencies : array_like of float
        Natural frequencies, in hertz, of the retained lateral modes.
    mode_shapes : array_like of float
        Real projected and normalized mode shapes. The expected shape is
        ``(n_modes, n_rotor_nodes)``.
    modal_residues : array_like of float
        Modal residues for every retained mode and candidate sensor node. The
        expected shape is ``(n_modes, n_sensor_nodes)``.
    normalized_residues : array_like of float
        Row-wise normalized modal residues. Each nonzero modal row is scaled by
        its maximum absolute residue, so the values lie in ``[-1, 1]``.
    classifications : array_like of int
        Discrete compatibility classification for each normalized residue:
        ``+1`` for equal modal signs, ``-1`` for opposite modal signs and ``0``
        for values within ``residue_tolerance`` of zero.
    direction_angle : float
        Projection angle, in radians, measured from the global x direction toward
        the global y direction.
    residue_tolerance : float
        Threshold used to classify normalized residues near zero and to flag low
        actuator participation.
    all_actuator_nodes : array_like of int, optional
        Actuator nodes of all magnetic bearings in the rotor. If omitted, only
        ``actuator_node`` is stored.
    all_sensor_nodes : array_like of int or None, optional
        Sensor nodes associated with all magnetic bearings. ``None`` entries are
        interpreted as collocated sensors. If omitted, every sensor is assumed to
        be collocated with its corresponding actuator.
    all_amb_tags : array_like of str, optional
        Labels of all magnetic bearings. Default labels are generated when this
        argument is omitted.
    requested_mode_indices : array_like of int, optional
        Original zero-based mode indices requested by the user before filtering
        non-lateral modes. If omitted, ``mode_indices`` is used.
    excluded_mode_indices : array_like of int, optional
        Zero-based indices of requested modes excluded because they are not
        lateral.
    excluded_mode_types : array_like of str, optional
        ROSS modal classifications corresponding to ``excluded_mode_indices``,
        such as ``"Torsional"`` or ``"Axial"``.
    excluded_natural_frequencies : array_like of float, optional
        Natural frequencies, in hertz, of the excluded non-lateral modes.

    Attributes
    ----------
    requested_mode_indices : numpy.ndarray
        Modes requested before lateral-mode filtering.
    excluded_mode_indices : numpy.ndarray
        Non-lateral modes excluded from the compatibility analysis.
    excluded_mode_types : numpy.ndarray
        Modal type associated with each excluded mode.
    excluded_natural_frequencies : numpy.ndarray
        Natural frequency associated with each excluded mode.

    Notes
    -----
    The arrays ``mode_indices`` and ``excluded_mode_indices`` preserve the
    zero-based indices used internally by ROSS. Plot labels and printed tables use
    one-based mode numbers for readability.

    The terms ``favorable`` and ``potentially unfavorable`` describe only the
    modal-sign relationship between the selected sensor and actuator locations.
    They do not, by themselves, establish closed-loop stability or overall
    controller performance.

    Only lateral modes are represented in the sensor-position compatibility map.
    Excluded axial or torsional modes remain available as metadata.

    Examples
    --------
    Run the analysis using an AMB rotor example:

    >>> import ross as rs
    >>> rotor = rs.rotor_example_amb_general_controllers()
    >>> amb = next(
    ...     bearing
    ...     for bearing in rotor.bearing_elements
    ...     if isinstance(bearing, rs.MagneticBearingElement)
    ... )
    >>> results = rotor.run_amb_non_collocation(
    ...     magnetic_bearing=amb,
    ...     speed=0.0,
    ...     modes=range(8),
    ...     direction="x",
    ... )
    >>> fig = results.plot()

    Return the sensor map and every lateral mode shape as separate figures:

    >>> plots = results.plot_separate()

    See Also
    --------
    Rotor.run_amb_non_collocation
        Generate an ``AmbNonCollocationResults`` object from a rotor model."""

    _COLORS = {
        "favorable": "#4477AA",
        "favorable_soft": "#89A5C1",
        "transition": "#DDDDDD",
        "unfavorable_soft": "#E6A580",
        "unfavorable": "#EE7733",
        "mode_shape": "#332288",
        "sensor": "#AA3377",
        "actuator": "#222222",
        "secondary": "#7D7D7D",
        "warning": "#D39B3A",
    }

    _COMPATIBILITY_COLORSCALE = [
        [0.000, _COLORS["unfavorable"]],
        [0.380, _COLORS["unfavorable_soft"]],
        [0.480, _COLORS["transition"]],
        [0.500, _COLORS["transition"]],
        [0.520, _COLORS["transition"]],
        [0.620, _COLORS["favorable_soft"]],
        [1.000, _COLORS["favorable"]],
    ]

    def __init__(
        self,
        speed,
        actuator_node,
        sensor_node,
        sensor_nodes,
        sensor_positions,
        rotor_nodes,
        rotor_positions,
        mode_indices,
        natural_frequencies,
        mode_shapes,
        modal_residues,
        normalized_residues,
        classifications,
        direction_angle,
        residue_tolerance,
        all_actuator_nodes=None,
        all_sensor_nodes=None,
        all_amb_tags=None,
        requested_mode_indices=None,
        excluded_mode_indices=None,
        excluded_mode_types=None,
        excluded_natural_frequencies=None,
    ):
        self.speed = float(speed)
        self.actuator_node = int(actuator_node)
        self.sensor_node = int(
            self.actuator_node if sensor_node is None else sensor_node
        )

        self.sensor_nodes = np.asarray(sensor_nodes, dtype=int)
        self.sensor_positions = np.asarray(sensor_positions, dtype=float)
        self.rotor_nodes = np.asarray(rotor_nodes, dtype=int)
        self.rotor_positions = np.asarray(rotor_positions, dtype=float)
        self.mode_indices = np.asarray(mode_indices, dtype=int)
        self.natural_frequencies = np.asarray(natural_frequencies, dtype=float)
        self.mode_shapes = np.asarray(mode_shapes, dtype=float)
        self.modal_residues = np.asarray(modal_residues, dtype=float)
        self.normalized_residues = np.asarray(normalized_residues, dtype=float)
        self.classifications = np.asarray(classifications, dtype=int)

        self.direction_angle = float(direction_angle)
        self.residue_tolerance = float(residue_tolerance)

        self.all_actuator_nodes = np.asarray(
            [self.actuator_node] if all_actuator_nodes is None else all_actuator_nodes,
            dtype=int,
        )

        if all_sensor_nodes is None:
            all_sensor_nodes = self.all_actuator_nodes

        self.all_sensor_nodes = np.asarray(
            [
                int(actuator if sensor is None else sensor)
                for actuator, sensor in zip(
                    self.all_actuator_nodes,
                    all_sensor_nodes,
                    strict=True,
                )
            ],
            dtype=int,
        )

        if all_amb_tags is None:
            all_amb_tags = [
                f"Magnetic Bearing {index}"
                for index in range(len(self.all_actuator_nodes))
            ]
        self.all_amb_tags = np.asarray(all_amb_tags, dtype=object)

        self.requested_mode_indices = np.asarray(
            self.mode_indices
            if requested_mode_indices is None
            else requested_mode_indices,
            dtype=int,
        )
        self.excluded_mode_indices = np.asarray(
            [] if excluded_mode_indices is None else excluded_mode_indices,
            dtype=int,
        )
        self.excluded_mode_types = np.asarray(
            [] if excluded_mode_types is None else excluded_mode_types,
            dtype=object,
        )
        self.excluded_natural_frequencies = np.asarray(
            []
            if excluded_natural_frequencies is None
            else excluded_natural_frequencies,
            dtype=float,
        )

    @staticmethod
    def _validate_unit_interval(value, name):
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    def _mode_row(self, mode):
        matches = np.flatnonzero(self.mode_indices == int(mode))
        if matches.size != 1:
            raise ValueError(
                f"Mode {mode} is not available. Available lateral modes: "
                f"{self.mode_indices.tolist()}."
            )
        return int(matches[0])

    def _sensor_column(self, sensor_node):
        matches = np.flatnonzero(self.sensor_nodes == int(sensor_node))
        if matches.size != 1:
            raise ValueError(
                f"Sensor node {sensor_node} was not included in the sensor node sweep."
            )
        return int(matches[0])

    def _node_index(self, node):
        matches = np.flatnonzero(self.rotor_nodes == int(node))
        if matches.size != 1:
            raise ValueError(f"Node {node} is not present exactly once.")
        return int(matches[0])

    def _node_position(self, node):
        return float(self.rotor_positions[self._node_index(node)])

    @staticmethod
    def _classification_text(classification):
        if classification > 0:
            return "Same modal sign"
        if classification < 0:
            return "Opposite modal signs"
        return "Near modal node"

    @property
    def _is_non_collocated(self):
        return self.sensor_node != self.actuator_node

    @property
    def _analyzed_bearing_label(self):
        exact = np.flatnonzero(
            (self.all_actuator_nodes == self.actuator_node)
            & (self.all_sensor_nodes == self.sensor_node)
        )
        if exact.size:
            return str(self.all_amb_tags[int(exact[0])])

        actuator = np.flatnonzero(self.all_actuator_nodes == self.actuator_node)
        if actuator.size:
            return str(self.all_amb_tags[int(actuator[0])])

        return "Analyzed magnetic bearing"

    @property
    def _configuration_label(self):
        return "non-collocated" if self._is_non_collocated else "collocated"

    def _excluded_note(self):
        if not len(self.excluded_mode_indices):
            return ""

        items = ", ".join(
            f"{int(index) + 1} ({mode_type})"
            for index, mode_type in zip(
                self.excluded_mode_indices,
                self.excluded_mode_types,
                strict=True,
            )
        )
        return f"<br><sup>Non-lateral modes excluded: {items}</sup>"

    def _bearing_note(self):
        return (
            "<br><sup>"
            f"Analyzed bearing: {self._analyzed_bearing_label} | "
            f"Actuator node: {self.actuator_node} | "
            f"Sensor node: {self.sensor_node} | "
            f"{self._configuration_label}"
            "</sup>"
        )

    def _map_data(self, number_of_points=400):
        """Return interpolated axial residue data shared by all map plots."""
        order = np.argsort(self.sensor_positions)
        positions = self.sensor_positions[order]
        raw = self.modal_residues[:, order]
        normalized = self.normalized_residues[:, order]

        positions, unique_indices = np.unique(positions, return_index=True)
        raw = raw[:, unique_indices]
        normalized = normalized[:, unique_indices]

        if len(positions) > 1:
            x = np.linspace(
                float(positions[0]),
                float(positions[-1]),
                int(number_of_points),
            )
            raw = np.vstack([np.interp(x, positions, row) for row in raw])
            normalized = np.vstack([np.interp(x, positions, row) for row in normalized])
        else:
            x = positions

        transition_width = max(2.0 * self.residue_tolerance, 0.08)
        transition_map = np.clip(
            normalized / transition_width,
            -1.0,
            1.0,
        )
        return x, raw, normalized, transition_map

    def _actuator_participation(self):
        actuator_index = self._node_index(self.actuator_node)
        amplitudes = self.mode_shapes[:, actuator_index]
        return amplitudes, np.abs(amplitudes) <= self.residue_tolerance

    def _compatibility_legend_traces(self):
        entries = (
            ("Favorable sensor region", self._COLORS["favorable"]),
            ("Sensor near modal node", self._COLORS["transition"]),
            (
                "Potentially unfavorable sensor region",
                self._COLORS["unfavorable"],
            ),
        )
        return [
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=name,
                legendgroup="compatibility_regions",
                marker=dict(symbol="square", size=12, color=color),
                hoverinfo="skip",
            )
            for name, color in entries
        ]

    def modal_residue_table(self, sensor_node=None):
        """Build the modal-residue table for one sensor node.

        Parameters
        ----------
        sensor_node : int or None, optional
            Candidate sensor node used to extract the modal residue. If ``None``, the
            current ``sensor_node`` stored in the results is used.

        Returns
        -------
        pandas.DataFrame
            Table containing the one-based mode number, natural frequency, actuator
            and sensor amplitudes, raw and normalized residues, and the textual modal
            compatibility classification.

        Raises
        ------
        ValueError
            If ``sensor_node`` was not included in the candidate sensor-node sweep or
            is not present exactly once in ``rotor_nodes``."""
        sensor_node = int(self.sensor_node if sensor_node is None else sensor_node)
        sensor_column = self._sensor_column(sensor_node)
        actuator_index = self._node_index(self.actuator_node)
        sensor_index = self._node_index(sensor_node)

        return pd.DataFrame(
            {
                "Mode": self.mode_indices + 1,
                "Frequency (Hz)": self.natural_frequencies,
                "Actuator amplitude": self.mode_shapes[:, actuator_index],
                "Sensor amplitude": self.mode_shapes[:, sensor_index],
                "Modal residue": self.modal_residues[:, sensor_column],
                "Normalized residue": self.normalized_residues[:, sensor_column],
                "Classification": [
                    self._classification_text(value)
                    for value in self.classifications[:, sensor_column]
                ],
            }
        )

    def _add_map_reference_traces(
        self,
        fig,
        row=None,
        col=None,
        show_low_participation_warnings=True,
        actuator_x=None,
        sensor_x=None,
    ):
        """Add analyzed sensor/actuator references and return trace indices."""
        add_kwargs = {} if row is None else {"row": row, "col": col}
        indices = []

        n_modes = len(self.mode_indices)
        lower, upper = 0.5, n_modes + 0.5
        if actuator_x is None:
            actuator_x = self._node_position(self.actuator_node)
        if sensor_x is None:
            sensor_x = self._node_position(self.sensor_node)
        actuator_x = float(actuator_x)
        sensor_x = float(sensor_x)
        label = self._analyzed_bearing_label

        for name, x, color, dash, component in (
            (
                f"{label} — analyzed actuator",
                actuator_x,
                self._COLORS["actuator"],
                "dash",
                "Actuator",
            ),
            (
                f"{label} — current sensor",
                sensor_x,
                self._COLORS["sensor"],
                "dot",
                "Sensor",
            ),
        ):
            node = self.actuator_node if component == "Actuator" else self.sensor_node

            indices.append(len(fig.data))
            fig.add_trace(
                go.Scatter(
                    x=[x, x],
                    y=[lower, upper],
                    mode="lines",
                    name=name,
                    line=dict(color=color, width=2, dash=dash),
                    hovertemplate=(
                        f"{label}<br>{component} node: {node}"
                        f"<br>Axial position: {x:.5f} m<extra></extra>"
                    ),
                ),
                **add_kwargs,
            )

        for x, y, symbol, color, name in (
            (
                actuator_x,
                lower,
                "triangle-up",
                self._COLORS["actuator"],
                f"{label} — actuator marker",
            ),
            (
                sensor_x,
                upper,
                "diamond",
                self._COLORS["sensor"],
                f"{label} — sensor marker",
            ),
        ):
            indices.append(len(fig.data))
            fig.add_trace(
                go.Scatter(
                    x=[x],
                    y=[y],
                    mode="markers",
                    name=name,
                    showlegend=False,
                    cliponaxis=False,
                    marker=dict(symbol=symbol, size=12, color=color),
                    hoverinfo="skip",
                ),
                **add_kwargs,
            )

        amplitudes, low_participation = self._actuator_participation()
        if show_low_participation_warnings and np.any(low_participation):
            rows = np.arange(1, n_modes + 1, dtype=float)[low_participation]
            labels = (self.mode_indices + 1)[low_participation]
            warning_x = 0.5 * (actuator_x + sensor_x)

            indices.append(len(fig.data))
            fig.add_trace(
                go.Scatter(
                    x=np.full(len(rows), warning_x),
                    y=rows,
                    mode="markers",
                    name="Low actuator participation",
                    marker=dict(
                        symbol="diamond",
                        size=9,
                        color="white",
                        line=dict(color=self._COLORS["warning"], width=2),
                    ),
                    customdata=np.column_stack([labels, amplitudes[low_participation]]),
                    hovertemplate=(
                        "Low actuator participation<br>"
                        "Mode: %{customdata[0]:.0f}<br>"
                        "Actuator modal amplitude: %{customdata[1]:+.5f}"
                        "<extra></extra>"
                    ),
                ),
                **add_kwargs,
            )

        return indices

    def _add_map_annotations(
        self,
        fig,
        row=None,
        col=None,
        actuator_x=None,
        sensor_x=None,
    ):
        """Add external analyzed sensor and actuator labels."""
        xref = "x" if row is None or row == 1 else f"x{row}"
        yref = "y" if row is None or row == 1 else f"y{row}"
        n_modes = len(self.mode_indices)
        label = self._analyzed_bearing_label
        actuator_x = (
            self._node_position(self.actuator_node)
            if actuator_x is None
            else float(actuator_x)
        )
        sensor_x = (
            self._node_position(self.sensor_node)
            if sensor_x is None
            else float(sensor_x)
        )

        fig.add_annotation(
            x=sensor_x,
            y=n_modes + 0.5,
            xref=xref,
            yref=yref,
            yshift=36,
            text=f"Current sensor — {label}<br>node {self.sensor_node}",
            showarrow=False,
            xanchor="center",
            yanchor="bottom",
            font=dict(size=11, color=self._COLORS["sensor"]),
        )
        fig.add_annotation(
            x=actuator_x,
            y=0.5,
            xref=xref,
            yref=yref,
            yshift=-36,
            text=f"Analyzed actuator — {label}<br>node {self.actuator_node}",
            showarrow=False,
            xanchor="center",
            yanchor="top",
            font=dict(size=11, color=self._COLORS["actuator"]),
        )

    def plot_sensor_position_map(
        self,
        x_axis="position",
        fig=None,
        show_non_collocation_span=True,
        show_low_participation_warnings=True,
    ):
        """Plot the lateral sensor-position modal compatibility map.

        Each row represents one retained lateral mode. The horizontal axis can show
        candidate sensor nodes or their axial positions. The map uses the normalized
        modal residue to distinguish equal modal signs, opposite modal signs and
        locations near a modal node.

        Parameters
        ----------
        x_axis : {"position", "node"}, optional
            Quantity displayed on the horizontal axis. ``"position"`` uses axial
            position in meters; ``"node"`` uses the candidate sensor-node number.
            Default is ``"position"``.
        fig : plotly.graph_objects.Figure or None, optional
            Existing Plotly figure that receives the traces. A new figure is created
            when ``None``.
        show_non_collocation_span : bool, optional
            If ``True``, highlight the axial interval between the current sensor and
            actuator when the analyzed bearing is non-collocated. Default is ``True``.
        show_low_participation_warnings : bool, optional
            If ``True``, mark modes for which the actuator amplitude is within
            ``residue_tolerance`` of a modal node. Default is ``True``.

        Returns
        -------
        plotly.graph_objects.Figure
            Sensor-position compatibility map.

        Raises
        ------
        TypeError
            If ``x_axis`` is not a string.
        ValueError
            If ``x_axis`` is neither ``"position"`` nor ``"node"``."""
        if not isinstance(x_axis, str):
            raise TypeError("x_axis must be either 'position' or 'node'.")
        x_axis = x_axis.strip().lower()
        if x_axis not in {"position", "node"}:
            raise ValueError("x_axis must be either 'position' or 'node'.")

        if fig is None:
            fig = go.Figure()

        if x_axis == "position":
            x, raw, normalized, transition_map = self._map_data()
            x_title = "Sensor axial position (m)"
            actuator_x = self._node_position(self.actuator_node)
            sensor_x = self._node_position(self.sensor_node)
        else:
            x = self.sensor_nodes.astype(float)
            raw = self.modal_residues
            normalized = self.normalized_residues
            transition_width = max(2.0 * self.residue_tolerance, 0.08)
            transition_map = np.clip(
                normalized / transition_width,
                -1.0,
                1.0,
            )
            x_title = "Sensor node"
            actuator_x = float(self.actuator_node)
            sensor_x = float(self.sensor_node)

        n_modes = len(self.mode_indices)
        mode_rows = np.arange(1, n_modes + 1, dtype=float)
        mode_labels = self.mode_indices + 1
        amplitudes, low_participation = self._actuator_participation()

        classification = np.full(
            normalized.shape,
            "Sensor near modal node",
            dtype=object,
        )
        classification[normalized > self.residue_tolerance] = "Same modal sign"
        classification[normalized < -self.residue_tolerance] = "Opposite modal signs"

        customdata = np.empty(normalized.shape + (7,), dtype=object)
        for row in range(n_modes):
            customdata[row, :, 0] = int(mode_labels[row])
            customdata[row, :, 1] = self.natural_frequencies[row]
            customdata[row, :, 2] = raw[row]
            customdata[row, :, 3] = normalized[row]
            customdata[row, :, 4] = classification[row]
            customdata[row, :, 5] = amplitudes[row]
            customdata[row, :, 6] = (
                "Actuator near modal node"
                if low_participation[row]
                else "Adequate actuator participation"
            )

        x_hover = (
            "Sensor position: %{x:.5f} m<br>"
            if x_axis == "position"
            else "Sensor node: %{x:.0f}<br>"
        )

        fig.add_trace(
            go.Heatmap(
                x=x,
                y=mode_rows,
                z=transition_map,
                zmin=-1.0,
                zmax=1.0,
                zmid=0.0,
                colorscale=self._COMPATIBILITY_COLORSCALE,
                showscale=False,
                customdata=customdata,
                hovertemplate=(
                    "Mode: %{customdata[0]}<br>"
                    "Natural frequency: %{customdata[1]:.3f} Hz<br>"
                    + x_hover
                    + "Modal residue: %{customdata[2]:+.5e}<br>"
                    "Normalized residue: %{customdata[3]:+.5f}<br>"
                    "Classification: %{customdata[4]}<br>"
                    "Actuator amplitude: %{customdata[5]:+.5f}<br>"
                    "Actuator status: %{customdata[6]}"
                    "<extra></extra>"
                ),
            )
        )

        if show_non_collocation_span and self._is_non_collocated:
            fig.add_vrect(
                x0=min(actuator_x, sensor_x),
                x1=max(actuator_x, sensor_x),
                fillcolor=self._rgba(self._COLORS["warning"], 0.10),
                line_width=0,
                layer="above",
            )

        self._add_map_reference_traces(
            fig,
            show_low_participation_warnings=show_low_participation_warnings,
            actuator_x=actuator_x,
            sensor_x=sensor_x,
        )
        for trace in self._compatibility_legend_traces():
            fig.add_trace(trace)
        self._add_map_annotations(
            fig,
            actuator_x=actuator_x,
            sensor_x=sensor_x,
        )

        for boundary in (mode_rows[:-1] + mode_rows[1:]) / 2.0:
            fig.add_hline(
                y=float(boundary),
                line=dict(color="rgba(255,255,255,0.45)", width=0.9),
                layer="above",
            )

        fig.update_layout(
            title=dict(
                text=(
                    f"{self._analyzed_bearing_label} — "
                    f"{self._configuration_label} configuration"
                    "<br><sup>"
                    f"Actuator node {self.actuator_node} | "
                    f"Sensor node {self.sensor_node}"
                    "</sup>"
                    f"{self._excluded_note()}"
                ),
                x=0.5,
                xanchor="center",
            ),
            xaxis=dict(title=x_title, showgrid=False, zeroline=False),
            yaxis=dict(
                title="Mode number",
                tickmode="array",
                tickvals=mode_rows,
                ticktext=[str(int(value)) for value in mode_labels],
                range=[0.5, n_modes + 0.5],
                showgrid=False,
                zeroline=False,
            ),
            hovermode="closest",
            legend=dict(orientation="v", groupclick="togglegroup"),
            margin=dict(l=80, r=300, t=150, b=120),
        )
        return fig

    def _add_amb_pair_to_mode_shape(
        self,
        fig,
        shape,
        actuator_node,
        sensor_node,
        tag,
        analyzed,
    ):
        """Add actuator and sensor references to a mode-shape figure."""
        actuator_index = self._node_index(actuator_node)
        sensor_index = self._node_index(sensor_node)
        actuator_x = self.rotor_positions[actuator_index]
        sensor_x = self.rotor_positions[sensor_index]
        actuator_y = shape[actuator_index]
        sensor_y = shape[sensor_index]

        collocated = int(actuator_node) == int(sensor_node)
        configuration = "Collocated" if collocated else "Non-collocated"
        actuator_color = (
            self._COLORS["actuator"] if analyzed else self._COLORS["secondary"]
        )
        sensor_color = self._COLORS["sensor"] if analyzed else "white"
        sensor_line_color = (
            self._COLORS["sensor"] if analyzed else self._COLORS["secondary"]
        )
        suffix = "analyzed " if analyzed else ""
        legendgroup = f"amb_{tag}_{'selected' if analyzed else 'context'}"
        customdata = [[tag, actuator_node, sensor_node, configuration]]

        fig.add_trace(
            go.Scatter(
                x=[actuator_x],
                y=[actuator_y],
                mode="markers",
                name=f"{tag} — {suffix}actuator",
                legendgroup=legendgroup,
                cliponaxis=False,
                marker=dict(
                    symbol="diamond" if analyzed else "diamond-open",
                    size=15,
                    color=actuator_color,
                    line=dict(color=actuator_color, width=2),
                ),
                customdata=customdata,
                hovertemplate=(
                    "AMB: %{customdata[0]}<br>"
                    "Component: actuator<br>"
                    "Actuator node: %{customdata[1]}<br>"
                    "Sensor node: %{customdata[2]}<br>"
                    "Configuration: %{customdata[3]}<br>"
                    "Axial position: %{x:.5f} m<br>"
                    "Normalized modal amplitude: %{y:+.5f}"
                    "<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[sensor_x],
                y=[sensor_y],
                mode="markers",
                name=f"{tag} — {suffix}sensor",
                legendgroup=legendgroup,
                cliponaxis=False,
                marker=dict(
                    symbol="circle",
                    size=9,
                    color=sensor_color,
                    line=dict(color=sensor_line_color, width=2),
                ),
                customdata=customdata,
                hovertemplate=(
                    "AMB: %{customdata[0]}<br>"
                    "Component: sensor<br>"
                    "Actuator node: %{customdata[1]}<br>"
                    "Sensor node: %{customdata[2]}<br>"
                    "Configuration: %{customdata[3]}<br>"
                    "Axial position: %{x:.5f} m<br>"
                    "Normalized modal amplitude: %{y:+.5f}"
                    "<extra></extra>"
                ),
            )
        )

        if collocated:
            fig.add_vline(
                x=float(actuator_x),
                line=dict(color=actuator_color, width=1.2, dash="dashdot"),
            )
        else:
            fig.add_vline(
                x=float(actuator_x),
                line=dict(color=actuator_color, width=1.2, dash="dash"),
            )
            fig.add_vline(
                x=float(sensor_x),
                line=dict(color=sensor_line_color, width=1.2, dash="dot"),
            )

    def plot_mode_shape(
        self,
        mode,
        sensor_node=None,
        show_compatibility=False,
        background_opacity=0.20,
        fig=None,
    ):
        """Plot one lateral mode shape and the magnetic-bearing locations.

        Compatibility regions can optionally be displayed behind the mode shape.

        Parameters
        ----------
        mode : int
            Original zero-based ROSS modal index. The value must be present in
            ``mode_indices``.
        sensor_node : int or None, optional
            Sensor node highlighted for the analyzed magnetic bearing. If
            ``None``, the current ``sensor_node`` stored in the results is used.
        show_compatibility : bool, optional
            If ``True``, display the axial sensor-compatibility regions behind
            the mode shape. Default is ``False``.
        background_opacity : float, optional
            Opacity of the compatibility regions. Must lie in ``[0, 1]``.
            Used only when ``show_compatibility=True``. Default is ``0.20``.
        fig : plotly.graph_objects.Figure or None, optional
            Existing Plotly figure that receives the traces. A new figure is
            created when ``None``.

        Returns
        -------
        plotly.graph_objects.Figure
            Lateral mode-shape figure with actuator and sensor markers.

        Raises
        ------
        TypeError
            If ``show_compatibility`` is not boolean.
        ValueError
            If ``mode`` is unavailable, ``sensor_node`` was not included in the
            sensor-node sweep, or ``background_opacity`` lies outside ``[0, 1]``.
        """
        if not isinstance(show_compatibility, (bool, np.bool_)):
            raise TypeError("show_compatibility must be a boolean.")

        mode_row = self._mode_row(mode)
        sensor_node = int(self.sensor_node if sensor_node is None else sensor_node)
        sensor_column = self._sensor_column(sensor_node)
        shape = self.mode_shapes[mode_row]

        if fig is None:
            fig = go.Figure()

        if show_compatibility:
            opacity = self._validate_unit_interval(
                background_opacity,
                "background_opacity",
            )
            region_colors = {
                1: self._COLORS["favorable"],
                0: self._COLORS["transition"],
                -1: self._COLORS["unfavorable"],
            }

            for segment in self._mode_compatibility_segments(mode):
                classification = segment["classification"]
                alpha = min(1.0, opacity + 0.08) if classification == 0 else opacity
                fig.add_vrect(
                    x0=segment["x0"],
                    x1=segment["x1"],
                    fillcolor=self._rgba(region_colors[classification], alpha),
                    line_width=0,
                    layer="below",
                )

        fig.add_trace(
            go.Scatter(
                x=self.rotor_positions,
                y=shape,
                mode="lines+markers",
                name="Mode shape",
                legendgroup="mode_shape",
                line=dict(color=self._COLORS["mode_shape"], width=2),
                marker=dict(color=self._COLORS["mode_shape"], size=5),
                customdata=self.rotor_nodes,
                hovertemplate=(
                    "Node: %{customdata}<br>"
                    "Axial position: %{x:.5f} m<br>"
                    "Normalized modal amplitude: %{y:+.5f}"
                    "<extra>Mode shape</extra>"
                ),
            )
        )
        fig.add_hline(y=0.0, line=dict(color="#8A8A8A", width=1))

        analyzed_index = np.flatnonzero(self.all_actuator_nodes == self.actuator_node)
        analyzed_index = int(analyzed_index[0]) if analyzed_index.size else None

        for index, (actuator, sensor, tag) in enumerate(
            zip(
                self.all_actuator_nodes,
                self.all_sensor_nodes,
                self.all_amb_tags,
                strict=True,
            )
        ):
            if index == analyzed_index:
                continue
            self._add_amb_pair_to_mode_shape(
                fig,
                shape,
                actuator,
                sensor,
                str(tag),
                analyzed=False,
            )

        self._add_amb_pair_to_mode_shape(
            fig,
            shape,
            self.actuator_node,
            sensor_node,
            self._analyzed_bearing_label,
            analyzed=True,
        )

        if show_compatibility:
            for trace in self._compatibility_legend_traces():
                fig.add_trace(trace)

        normalized_residue = self.normalized_residues[mode_row, sensor_column]
        classification = self._classification_text(
            self.classifications[mode_row, sensor_column]
        )

        fig.update_layout(
            title=dict(
                text=(
                    f"Mode {int(self.mode_indices[mode_row]) + 1} — "
                    "sensor-actuator modal compatibility"
                    "<br><sup>"
                    f"Frequency: {self.natural_frequencies[mode_row]:.2f} Hz | "
                    f"Normalized residue: {normalized_residue:+.4f} | "
                    f"{classification}"
                    "</sup>"
                ),
                x=0.01,
                xanchor="left",
            ),
            xaxis=dict(title="Axial position (m)", showgrid=True),
            yaxis=dict(title="Normalized modal amplitude", showgrid=True),
            legend=dict(orientation="v", groupclick="togglegroup"),
            hovermode="closest",
            margin=dict(l=80, r=40, t=105, b=75),
        )
        return fig

    @staticmethod
    def _rgba(color, alpha):
        color = color.lstrip("#")
        red, green, blue = (int(color[index : index + 2], 16) for index in (0, 2, 4))
        return f"rgba({red},{green},{blue},{float(alpha):.3f})"

    def _mode_compatibility_segments(self, mode, number_of_points=400):
        """Return continuous axial compatibility regions for one mode."""
        mode_row = self._mode_row(mode)
        x, _, normalized, _ = self._map_data(number_of_points)
        values = normalized[mode_row]

        classes = np.zeros_like(values, dtype=int)
        classes[values > self.residue_tolerance] = 1
        classes[values < -self.residue_tolerance] = -1

        if len(x) == 1:
            boundaries = np.array(
                [self.rotor_positions.min(), self.rotor_positions.max()],
                dtype=float,
            )
        else:
            boundaries = np.empty(len(x) + 1)
            boundaries[1:-1] = 0.5 * (x[:-1] + x[1:])
            boundaries[0] = x[0] - 0.5 * (x[1] - x[0])
            boundaries[-1] = x[-1] + 0.5 * (x[-1] - x[-2])

        segments = []
        start = 0
        for index in range(1, len(classes) + 1):
            end = index == len(classes)
            changed = not end and classes[index] != classes[start]
            if end or changed:
                segments.append(
                    {
                        "x0": float(boundaries[start]),
                        "x1": float(boundaries[index]),
                        "classification": int(classes[start]),
                    }
                )
                start = index
        return segments

    def plot_combined(
        self,
        initial_mode=None,
        mode_shape_background_opacity=0.20,
        unselected_mode_opacity=0.68,
        show_non_collocation_span=True,
        show_low_participation_warnings=True,
    ):
        """Plot the interactive sensor map and lateral mode shapes.

        The initial menu option shows only the complete sensor-position map. Selecting
        a lateral mode dims the other modal rows and displays the corresponding mode
        shape below the map with the same compatibility colors.

        Parameters
        ----------
        initial_mode : int or None, optional
            Original zero-based modal index shown when the figure opens. If ``None``,
            the figure opens in the map-only state. Default is ``None``.
        mode_shape_background_opacity : float, optional
            Opacity of the compatibility colors behind the selected mode shape. Must
            lie in ``[0, 1]``. Default is ``0.20``.
        unselected_mode_opacity : float, optional
            Strength of the translucent overlay applied to unselected modal rows.
            Larger values make those rows more subdued. Must lie in ``[0, 1]``.
            Default is ``0.68``.
        show_non_collocation_span : bool, optional
            If ``True``, highlight the axial interval between the current sensor and
            actuator when they are non-collocated. Default is ``True``.
        show_low_participation_warnings : bool, optional
            If ``True``, mark modes with low actuator participation. Default is
            ``True``.

        Returns
        -------
        plotly.graph_objects.Figure
            Interactive combined map and mode-shape figure.

        Raises
        ------
        ValueError
            If ``initial_mode`` is unavailable or either opacity parameter lies
            outside ``[0, 1]``."""
        background_opacity = self._validate_unit_interval(
            mode_shape_background_opacity,
            "mode_shape_background_opacity",
        )
        dim_opacity = self._validate_unit_interval(
            unselected_mode_opacity,
            "unselected_mode_opacity",
        )
        initial_row = None if initial_mode is None else self._mode_row(initial_mode)

        x, _, normalized, transition_map = self._map_data()
        mode_rows = np.arange(1, len(self.mode_indices) + 1, dtype=float)
        mode_labels = self.mode_indices + 1
        actuator_position = self._node_position(self.actuator_node)
        sensor_position = self._node_position(self.sensor_node)
        actuator_index = self._node_index(self.actuator_node)
        sensor_index = self._node_index(self.sensor_node)

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=False,
            vertical_spacing=0.12,
            row_heights=[0.58, 0.42],
        )

        static_indices = []
        static_indices.append(len(fig.data))
        fig.add_trace(
            go.Heatmap(
                x=x,
                y=mode_rows,
                z=transition_map,
                zmin=-1.0,
                zmax=1.0,
                zmid=0.0,
                colorscale=self._COMPATIBILITY_COLORSCALE,
                showscale=False,
                customdata=np.stack(
                    [
                        np.broadcast_to(mode_labels[:, None], normalized.shape),
                        np.broadcast_to(
                            self.natural_frequencies[:, None],
                            normalized.shape,
                        ),
                        normalized,
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "Mode: %{customdata[0]}<br>"
                    "Natural frequency: %{customdata[1]:.3f} Hz<br>"
                    "Sensor position: %{x:.5f} m<br>"
                    "Normalized residue: %{customdata[2]:+.5f}"
                    "<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

        dimming_indices = []
        mask_color = f"rgba(255,255,255,{dim_opacity:.3f})"
        for selected_row in range(len(self.mode_indices)):
            mask = np.ones_like(transition_map)
            mask[selected_row] = 0.0
            dimming_indices.append(len(fig.data))
            fig.add_trace(
                go.Heatmap(
                    x=x,
                    y=mode_rows,
                    z=mask,
                    zmin=0.0,
                    zmax=1.0,
                    colorscale=[
                        [0.0, "rgba(255,255,255,0.0)"],
                        [0.001, mask_color],
                        [1.0, mask_color],
                    ],
                    showscale=False,
                    hoverinfo="skip",
                    visible=initial_row == selected_row,
                ),
                row=1,
                col=1,
            )

        if show_non_collocation_span and self._is_non_collocated:
            fig.add_shape(
                type="rect",
                xref="x",
                yref="y domain",
                x0=min(actuator_position, sensor_position),
                x1=max(actuator_position, sensor_position),
                y0=0.0,
                y1=1.0,
                fillcolor=self._rgba(self._COLORS["warning"], 0.10),
                line=dict(width=0),
                layer="above",
            )

        static_indices.extend(
            self._add_map_reference_traces(
                fig,
                row=1,
                col=1,
                show_low_participation_warnings=(show_low_participation_warnings),
            )
        )
        for trace in self._compatibility_legend_traces():
            static_indices.append(len(fig.data))
            fig.add_trace(trace, row=1, col=1)

        mode_groups = []
        for row, mode_index in enumerate(self.mode_indices):
            visible = initial_row == row
            shape = self.mode_shapes[row]
            group = []

            group.append(len(fig.data))
            fig.add_trace(
                go.Heatmap(
                    x=x,
                    y=[-1.1, 1.1],
                    z=np.vstack([transition_map[row], transition_map[row]]),
                    zmin=-1.0,
                    zmax=1.0,
                    zmid=0.0,
                    colorscale=self._COMPATIBILITY_COLORSCALE,
                    showscale=False,
                    opacity=background_opacity,
                    hoverinfo="skip",
                    visible=visible,
                ),
                row=2,
                col=1,
            )

            group.append(len(fig.data))
            fig.add_trace(
                go.Scatter(
                    x=self.rotor_positions,
                    y=shape,
                    mode="lines+markers",
                    name="Mode shape",
                    line=dict(color=self._COLORS["mode_shape"], width=2.4),
                    marker=dict(color=self._COLORS["mode_shape"], size=4),
                    hovertemplate=(
                        f"Mode: {int(mode_index) + 1}<br>"
                        "Axial position: %{x:.5f} m<br>"
                        "Normalized amplitude: %{y:+.5f}"
                        "<extra></extra>"
                    ),
                    visible=visible,
                ),
                row=2,
                col=1,
            )

            group.append(len(fig.data))
            fig.add_trace(
                go.Scatter(
                    x=[actuator_position, sensor_position],
                    y=[shape[actuator_index], shape[sensor_index]],
                    mode="markers",
                    name=(
                        f"{self._analyzed_bearing_label} — current sensor-actuator pair"
                    ),
                    showlegend=False,
                    marker=dict(
                        size=[12, 11],
                        symbol=["diamond", "circle"],
                        color=[
                            self._COLORS["actuator"],
                            self._COLORS["sensor"],
                        ],
                        line=dict(width=1),
                    ),
                    customdata=[
                        ["Actuator", self.actuator_node],
                        ["Sensor", self.sensor_node],
                    ],
                    hovertemplate=(
                        f"{self._analyzed_bearing_label}<br>"
                        "%{customdata[0]} node: %{customdata[1]}<br>"
                        "Axial position: %{x:.5f} m<br>"
                        "Modal amplitude: %{y:+.5f}"
                        "<extra></extra>"
                    ),
                    visible=visible,
                ),
                row=2,
                col=1,
            )
            mode_groups.append(group)

        lower_reference_indices = []
        for x_value, color, dash, name in (
            (
                actuator_position,
                self._COLORS["actuator"],
                "dash",
                "Analyzed actuator",
            ),
            (
                sensor_position,
                self._COLORS["sensor"],
                "dot",
                "Current sensor",
            ),
        ):
            lower_reference_indices.append(len(fig.data))
            fig.add_trace(
                go.Scatter(
                    x=[x_value, x_value],
                    y=[-1.1, 1.1],
                    mode="lines",
                    name=name,
                    showlegend=False,
                    line=dict(color=color, width=1.5, dash=dash),
                    hoverinfo="skip",
                    visible=initial_row is not None,
                ),
                row=2,
                col=1,
            )

        for boundary in (mode_rows[:-1] + mode_rows[1:]) / 2.0:
            fig.add_shape(
                type="line",
                xref="x domain",
                yref="y",
                x0=0.0,
                x1=1.0,
                y0=float(boundary),
                y1=float(boundary),
                line=dict(color="rgba(255,255,255,0.45)", width=0.9),
                layer="above",
            )

        def title(selected_row):
            if selected_row is None:
                selected = "<br><sup>No lateral mode selected</sup>"
                heading = "Sensor-position compatibility map"
            else:
                selected = (
                    "<br><sup>"
                    f"Selected mode: {int(self.mode_indices[selected_row]) + 1} | "
                    f"Natural frequency: "
                    f"{self.natural_frequencies[selected_row]:.3f} Hz"
                    "</sup>"
                )
                heading = "Sensor-position compatibility and mode shape"
            return heading + selected + self._bearing_note() + self._excluded_note()

        def visibility(selected_row):
            values = [False] * len(fig.data)
            for index in static_indices:
                values[index] = True
            if selected_row is None:
                return values
            values[dimming_indices[selected_row]] = True
            for index in mode_groups[selected_row] + lower_reference_indices:
                values[index] = True
            return values

        map_only_layout = {
            "title.text": title(None),
            "yaxis.domain": [0.08, 0.92],
            "yaxis2.domain": [0.0, 0.001],
            "yaxis2.visible": False,
            "xaxis.showticklabels": True,
            "xaxis.title.text": "Axial position (m)",
            "xaxis2.visible": False,
        }
        selected_layout = {
            "yaxis.domain": [0.57, 0.91],
            "yaxis2.domain": [0.08, 0.42],
            "yaxis2.visible": True,
            "xaxis.showticklabels": False,
            "xaxis.title.text": None,
            "xaxis2.visible": True,
            "xaxis2.title.text": "Axial position (m)",
        }

        buttons = [
            dict(
                label="Sensor map only",
                method="update",
                args=[{"visible": visibility(None)}, map_only_layout],
            )
        ]
        for row, mode_index in enumerate(self.mode_indices):
            layout = dict(selected_layout)
            layout["title.text"] = title(row)
            buttons.append(
                dict(
                    label=(
                        f"Mode {int(mode_index) + 1} — "
                        f"{self.natural_frequencies[row]:.3f} Hz"
                    ),
                    method="update",
                    args=[{"visible": visibility(row)}, layout],
                )
            )

        initial_visibility = visibility(initial_row)
        for trace, visible in zip(fig.data, initial_visibility, strict=True):
            trace.visible = visible

        map_only = initial_row is None
        x_range = [float(self.rotor_positions.min()), float(self.rotor_positions.max())]
        fig.update_yaxes(
            title_text="Mode number",
            tickmode="array",
            tickvals=mode_rows,
            ticktext=[str(int(value)) for value in mode_labels],
            range=[0.5, len(mode_rows) + 0.5],
            showgrid=False,
            row=1,
            col=1,
        )
        fig.update_yaxes(
            title_text="Normalized modal amplitude",
            range=[-1.1, 1.1],
            zeroline=True,
            row=2,
            col=1,
        )
        fig.update_xaxes(range=x_range, row=1, col=1)
        fig.update_xaxes(range=x_range, row=2, col=1)

        self._add_map_annotations(fig, row=1, col=1)
        fig.add_annotation(
            text="Select lateral mode:",
            x=0.01,
            xref="paper",
            y=1.17,
            yref="paper",
            showarrow=False,
            xanchor="left",
            font=dict(size=12),
        )

        fig.update_layout(
            title=dict(text=title(initial_row), x=0.5, xanchor="center"),
            updatemenus=[
                dict(
                    type="dropdown",
                    buttons=buttons,
                    active=0 if map_only else initial_row + 1,
                    x=0.01,
                    xanchor="left",
                    y=1.12,
                    yanchor="top",
                )
            ],
            height=880,
            hovermode="closest",
            legend=dict(x=1.01, xanchor="left", y=0.52, yanchor="top"),
            margin=dict(l=90, r=320, t=185, b=105),
            yaxis=dict(domain=[0.08, 0.92] if map_only else [0.57, 0.91]),
            yaxis2=dict(
                domain=[0.0, 0.001] if map_only else [0.08, 0.42],
                visible=not map_only,
            ),
            xaxis=dict(
                showticklabels=map_only,
                title=dict(text="Axial position (m)" if map_only else None),
            ),
            xaxis2=dict(
                visible=not map_only,
                title=dict(text="Axial position (m)"),
            ),
        )
        return fig

    def plot_separate(
        self,
        mode_shape_background_opacity=0.20,
    ):
        """Return the sensor map and all lateral mode shapes separately.

        Parameters
        ----------
        mode_shape_background_opacity : float, optional
            Opacity of the compatibility regions behind each mode shape. Must lie
            in ``[0, 1]``. Default is ``0.20``.

        Returns
        -------
        dict
            Dictionary with ``"sensor_map"`` containing one Plotly figure and
            ``"mode_shapes"`` containing a dictionary that maps each original
            zero-based modal index to its Plotly figure.
        """
        return {
            "sensor_map": self.plot_sensor_position_map(),
            "mode_shapes": {
                int(mode): self.plot_mode_shape(
                    int(mode),
                    show_compatibility=True,
                    background_opacity=mode_shape_background_opacity,
                )
                for mode in self.mode_indices
            },
        }

    def plot(
        self,
        combined=True,
        initial_mode=None,
        mode_shape_background_opacity=0.20,
        unselected_mode_opacity=0.68,
        show_non_collocation_span=True,
        show_low_participation_warnings=True,
    ):
        """Return the requested visualization.

        This is the main user-facing plotting method. By default, it returns
        the interactive combined figure. When ``combined=False``, the sensor
        map and all retained lateral mode shapes are generated as separate
        figures, displayed automatically, and also returned in a dictionary.

        Parameters
        ----------
        combined : bool, optional
            If ``True``, return the interactive combined figure. If
            ``False``, generate the separate-figure dictionary produced by
            :meth:`plot_separate`, display all of its figures, and return
            that dictionary. Default is ``True``.
        initial_mode : int or None, optional
            Original zero-based modal index initially displayed in the
            combined figure. If ``None``, the combined figure opens in the
            map-only state. Ignored when ``combined=False``.
        mode_shape_background_opacity : float, optional
            Opacity of the compatibility colors behind the mode shape.
            Must lie in ``[0, 1]``. Default is ``0.20``.
        unselected_mode_opacity : float, optional
            Strength of the translucent overlay applied to unselected modal
            rows in the combined figure. Must lie in ``[0, 1]``.
        show_non_collocation_span : bool, optional
            If ``True``, highlight the current sensor-actuator interval in
            the combined map.
        show_low_participation_warnings : bool, optional
            If ``True``, mark modes with low actuator participation in the
            combined map.

        Returns
        -------
        plotly.graph_objects.Figure or dict
            Interactive combined figure when ``combined=True``; otherwise
            a dictionary containing the separate sensor map and mode-shape
            figures.

        Raises
        ------
        TypeError
            If ``combined`` is not boolean.
        ValueError
            If a requested mode is unavailable or an opacity parameter lies
            outside ``[0, 1]``.
        """
        if not isinstance(combined, (bool, np.bool_)):
            raise TypeError("combined must be a boolean.")

        if combined:
            return self.plot_combined(
                initial_mode=initial_mode,
                mode_shape_background_opacity=(mode_shape_background_opacity),
                unselected_mode_opacity=unselected_mode_opacity,
                show_non_collocation_span=(show_non_collocation_span),
                show_low_participation_warnings=(show_low_participation_warnings),
            )

        figures = self.plot_separate(
            mode_shape_background_opacity=(mode_shape_background_opacity),
        )

        figures["sensor_map"].show()

        for fig in figures["mode_shapes"].values():
            fig.show()

        return figures
