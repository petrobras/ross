"""Results of the validation of the bearing surrogate models."""

import numpy as np
import pandas as pd
from plotly import graph_objects as go
from plotly.subplots import make_subplots

from ross.plotly_theme import tableau_colors
from ross.results import Results

__all__ = ["SurrogateValidationResults"]

METAMODEL_NAMES = {"KGR": "Kriging", "gaussian": "Gaussian"}


class SurrogateValidationResults(Results):
    """Compare the coefficients predicted by surrogates with the bearing solver.

    Create it with :meth:`ross.surrogates.CoefficientSurrogate.compare_with_solver`. Each
    surrogate compared is identified by its metamodel (``"KGR"`` or ``"gaussian"``).

    Parameters
    ----------
    metamodels : list of str
        Metamodel of each surrogate compared.
    coef_names : list of str
        Coefficients compared, e.g. ``["kxx", "cxx"]``.
    input_names : list of str
        Input variables of the surrogates.
    inputs : array_like, shape (n_inputs, n_samples)
        Value of each input variable at the validation samples.
    solver : array_like, shape (n_coefs, n_samples)
        Coefficients computed by the bearing solver. Units: N/m for stiffness
        and N.s/m for damping.
    predictions : array_like, shape (n_metamodels, n_coefs, n_samples)
        Coefficients predicted by each surrogate, in the same units as ``solver``.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.surrogates.surrogate_results import SurrogateValidationResults
    >>> solver = np.array([[1.0e6, 2.0e6, 3.0e6]])
    >>> results = SurrogateValidationResults(
    ...     metamodels=["KGR"],
    ...     coef_names=["kxx"],
    ...     input_names=["radial_clearance"],
    ...     inputs=np.array([[1.0e-4, 1.5e-4, 2.0e-4]]),
    ...     solver=solver,
    ...     predictions=np.array([[[1.01e6, 1.98e6, 3.0e6]]]),
    ... )
    >>> results.metrics()["mape_pct"].round(2).tolist()
    [0.67]
    """

    def __init__(
        self, metamodels, coef_names, input_names, inputs, solver, predictions
    ):
        self.metamodels = list(metamodels)
        self.coef_names = list(coef_names)
        self.input_names = list(input_names)
        self.inputs = np.asarray(inputs, dtype=float)
        self.solver = np.asarray(solver, dtype=float)
        self.predictions = np.asarray(predictions, dtype=float)

    def _select(self, values, available, what):
        """Return the requested names, or all of them when ``values`` is None."""
        if values is None:
            return list(available)
        values = [values] if isinstance(values, str) else list(values)
        unknown = [value for value in values if value not in available]
        if unknown:
            raise ValueError(f"Unknown {what} {unknown}. Available: {list(available)}.")
        return values

    def _percent_error(self, metamodel, coef):
        i, j = self.metamodels.index(metamodel), self.coef_names.index(coef)
        solver = self.solver[j]
        return 100 * (self.predictions[i, j] - solver) / np.abs(solver)

    def metrics(self):
        """Compute the error of each surrogate in each coefficient.

        Returns
        -------
        metrics : pandas.DataFrame
            One row per metamodel and coefficient, with the columns ``rmse`` (same
            unit as the coefficient), ``mape_pct`` (mean absolute percentage
            error), ``max_abs_error`` (same unit as the coefficient) and ``r2``.
        """
        rows = []
        for i, metamodel in enumerate(self.metamodels):
            for j, coef in enumerate(self.coef_names):
                solver, predicted = self.solver[j], self.predictions[i, j]
                error = predicted - solver
                total = np.sum((solver - solver.mean()) ** 2)
                rows.append(
                    {
                        "metamodel": metamodel,
                        "coefficient": coef,
                        "rmse": np.sqrt(np.mean(error**2)),
                        "mape_pct": np.mean(
                            np.abs(self._percent_error(metamodel, coef))
                        ),
                        "max_abs_error": np.max(np.abs(error)),
                        "r2": 1 - np.sum(error**2) / total,
                    }
                )
        return pd.DataFrame(rows).set_index(["metamodel", "coefficient"])

    def _color(self, metamodel):
        colors = list(tableau_colors.values())
        return colors[self.metamodels.index(metamodel) % len(colors)]

    def plot_parity(self, coefficients=None, metamodels=None, fig=None, **kwargs):
        """Plot the predicted coefficients against the solver coefficients.

        A point on the dashed diagonal is a perfect prediction.

        Parameters
        ----------
        coefficients : list of str, optional
            Coefficients to plot. Default is all of them.
        metamodels : list of str, optional
            Metamodels to plot, e.g. ``["KGR"]``. Default is all of them.
        fig : plotly.graph_objects.Figure, optional
            Figure with one subplot per coefficient to draw on. Default is a new one.
        **kwargs : optional
            Keyword arguments passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The figure with the plot.
        """
        coefficients = self._select(coefficients, self.coef_names, "coefficients")
        metamodels = self._select(metamodels, self.metamodels, "metamodels")
        columns = min(3, len(coefficients))
        rows = int(np.ceil(len(coefficients) / columns))

        if fig is None:
            fig = make_subplots(
                rows=rows,
                cols=columns,
                subplot_titles=coefficients,
                horizontal_spacing=0.09,
                vertical_spacing=0.14,
            )

        for k, coef in enumerate(coefficients):
            row, col = k // columns + 1, k % columns + 1
            j = self.coef_names.index(coef)
            solver = self.solver[j]
            limits = [solver.min(), solver.max()]
            fig.add_trace(
                go.Scatter(
                    x=limits,
                    y=limits,
                    mode="lines",
                    line=dict(color=tableau_colors["gray"], dash="dash"),
                    name="Solver",
                    legendgroup="Solver",
                    showlegend=k == 0,
                    hoverinfo="skip",
                ),
                row=row,
                col=col,
            )
            for metamodel in metamodels:
                i = self.metamodels.index(metamodel)
                name = METAMODEL_NAMES.get(metamodel, metamodel)
                fig.add_trace(
                    go.Scatter(
                        x=solver,
                        y=self.predictions[i, j],
                        mode="markers",
                        marker=dict(color=self._color(metamodel), size=5, opacity=0.6),
                        name=name,
                        legendgroup=name,
                        showlegend=k == 0,
                        hovertemplate=(
                            f"{coef} solver = %{{x:.4g}}<br>"
                            f"{coef} {name} = %{{y:.4g}}<extra></extra>"
                        ),
                    ),
                    row=row,
                    col=col,
                )
            fig.update_xaxes(title_text=f"{coef} solver", row=row, col=col)
            fig.update_yaxes(title_text=f"{coef} predicted", row=row, col=col)

        fig.update_layout(**kwargs)
        return fig

    def plot_error_distribution(self, coefficient, metamodels=None, fig=None, **kwargs):
        """Plot the histogram of the percentage error of one coefficient.

        The error is ``100 * (predicted - solver) / abs(solver)``. Each metamodel
        has its own subplot, with the vertical line at zero error.

        Parameters
        ----------
        coefficient : str
            Coefficient to plot, e.g. ``"kxx"``.
        metamodels : list of str, optional
            Metamodels to plot, one subplot each, e.g. ``["KGR"]``. Default is
            all of them.
        fig : plotly.graph_objects.Figure, optional
            Figure with one subplot per metamodel to draw on. Default is a new one.
        **kwargs : optional
            Keyword arguments passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The figure with the plot.
        """
        self._select(coefficient, self.coef_names, "coefficients")
        metamodels = self._select(metamodels, self.metamodels, "metamodels")
        names = [METAMODEL_NAMES.get(metamodel, metamodel) for metamodel in metamodels]

        if fig is None:
            fig = make_subplots(
                rows=1, cols=len(metamodels), subplot_titles=names, shared_yaxes=True
            )

        for k, metamodel in enumerate(metamodels):
            fig.add_trace(
                go.Histogram(
                    x=self._percent_error(metamodel, coefficient),
                    nbinsx=30,
                    marker=dict(color=self._color(metamodel)),
                    name=names[k],
                    showlegend=False,
                    hovertemplate="error = %{x}%<br>samples = %{y}<extra></extra>",
                ),
                row=1,
                col=k + 1,
            )
            fig.add_vline(x=0, line=dict(color="black", width=1), row=1, col=k + 1)
            fig.update_xaxes(
                title_text=f"{coefficient} relative error (%)", row=1, col=k + 1
            )
        fig.update_yaxes(title_text="Validation samples", row=1, col=1)

        fig.update_layout(bargap=0.02, **kwargs)
        return fig

    def plot_error_by_sample(self, coefficient, metamodels=None, fig=None, **kwargs):
        """Plot the percentage error of one coefficient at each validation sample.

        The error is ``100 * (predicted - solver) / abs(solver)``.

        Parameters
        ----------
        coefficient : str
            Coefficient to plot, e.g. ``"kxx"``.
        metamodels : list of str, optional
            Metamodels to plot, e.g. ``["KGR"]``. Default is all of them.
        fig : plotly.graph_objects.Figure, optional
            Figure to draw on. Default is a new one.
        **kwargs : optional
            Keyword arguments passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The figure with the plot.
        """
        self._select(coefficient, self.coef_names, "coefficients")
        metamodels = self._select(metamodels, self.metamodels, "metamodels")

        if fig is None:
            fig = go.Figure()

        for metamodel in metamodels:
            error = self._percent_error(metamodel, coefficient)
            name = METAMODEL_NAMES.get(metamodel, metamodel)
            fig.add_trace(
                go.Scatter(
                    x=np.arange(1, len(error) + 1),
                    y=error,
                    mode="lines+markers",
                    line=dict(color=self._color(metamodel)),
                    name=name,
                    hovertemplate=(
                        f"sample %{{x}}<br>{coefficient} {name} error = "
                        "%{y:.3f}%<extra></extra>"
                    ),
                )
            )

        fig.add_hline(y=0, line=dict(color=tableau_colors["gray"], dash="dash"))
        fig.update_layout(
            xaxis_title="Validation sample",
            yaxis_title=f"{coefficient} relative error (%)",
            **kwargs,
        )
        return fig

    def plot_error_map(self, coefficient, metamodels=None, fig=None, **kwargs):
        """Plot where the percentage error occurs in the space of the inputs.

        Each validation sample is a marker, colored by the percentage error. Only
        surrogates with two input variables have a map.

        Parameters
        ----------
        coefficient : str
            Coefficient to plot, e.g. ``"kxx"``.
        metamodels : list of str, optional
            Metamodels to plot, one subplot each. Default is all of them.
        fig : plotly.graph_objects.Figure, optional
            Figure with one subplot per metamodel to draw on. Default is a new one.
        **kwargs : optional
            Keyword arguments passed to ``fig.update_layout``.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The figure with the plot.
        """
        if len(self.input_names) != 2:
            raise ValueError(
                "plot_error_map needs two input variables, "
                f"the surrogate has {len(self.input_names)}."
            )
        self._select(coefficient, self.coef_names, "coefficients")
        metamodels = self._select(metamodels, self.metamodels, "metamodels")
        names = [METAMODEL_NAMES.get(metamodel, metamodel) for metamodel in metamodels]

        errors = {m: self._percent_error(m, coefficient) for m in metamodels}
        limit = max(np.max(np.abs(error)) for error in errors.values())

        if fig is None:
            fig = make_subplots(
                rows=1, cols=len(metamodels), subplot_titles=names, shared_yaxes=True
            )

        for k, metamodel in enumerate(metamodels):
            fig.add_trace(
                go.Scatter(
                    x=self.inputs[0],
                    y=self.inputs[1],
                    mode="markers",
                    marker=dict(
                        color=errors[metamodel],
                        colorscale="RdBu_r",
                        cmin=-limit,
                        cmax=limit,
                        size=7,
                        showscale=k == len(metamodels) - 1,
                        colorbar=dict(title="Error (%)"),
                    ),
                    name=names[k],
                    showlegend=False,
                    hovertemplate=(
                        f"{self.input_names[0]} = %{{x:.4g}}<br>"
                        f"{self.input_names[1]} = %{{y:.4g}}<br>"
                        "error = %{marker.color:.3f}%<extra></extra>"
                    ),
                ),
                row=1,
                col=k + 1,
            )
            fig.update_xaxes(title_text=self.input_names[0], row=1, col=k + 1)
        fig.update_yaxes(title_text=self.input_names[1], row=1, col=1)

        fig.update_layout(title=f"Error of {coefficient}", **kwargs)
        return fig
