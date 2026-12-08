# -*- coding: utf-8 -*-
"""Stability at one speed: whirl, damped frequency and logarithmic decrement.

Two models side by side: the rotor on its bearings only, and the rotor with
bearings and seals. The difference between the two tables is what the seals do
to the stability. The model without seals is rebuilt from the same elements and
receives the same degree-of-freedom conversion as the one the card asked for.
"""

from copy import deepcopy as copy

import plotly.graph_objects as go
import ross as rs
from plotly.subplots import make_subplots

from ross.interface.domain.conversion import get_converted_param

from .base import Runner, register

COLUMNS = ["Mode", "Whirl", "Frequency [Hz]", "Logarithmic decrement"]

WITHOUT_SEALS = "Rotor + Bearings"
WITH_SEALS = "Rotor + Bearings + Seals"

# The converted rotors keep the 6 DoF elements and report the model they stand
# for in `number_dof` (ross.utils.convert_6dof_to_4dof / _to_torsional).
CONVERTERS = {
    4: rs.utils.convert_6dof_to_4dof,
    1: rs.utils.convert_6dof_to_torsional,
}

ROW_HEIGHT = 26

# The screen's theme repaints the font only (frontend/core/theme.js), so the
# cells are see-through and the lines a grey that reads on both backgrounds.
HEADER_FILL = "rgba(128, 128, 128, 0.25)"
CELL_FILL = "rgba(0, 0, 0, 0)"
LINE = dict(color="rgba(128, 128, 128, 0.5)")


def without_seals(rotor):
    """The same rotor and conversion, with the seals taken out."""
    bare = _bare(rotor)
    convert = CONVERTERS.get(getattr(rotor, "number_dof", 6))
    return convert(bare) if convert else bare


def _bare(rotor):
    """The 6 DoF rotor rebuilt from its elements, without its seals.

    A MultiRotor's element lists hold both halves renumbered into one line, so
    a plain `Rotor` cannot be built from them: each half is rebuilt without its
    seals, and the two are coupled again as the MultiRotor coupled them.
    """
    if isinstance(rotor, rs.MultiRotor):
        return rs.MultiRotor(
            _bare(rotor.rotors["driving"]),
            _bare(rotor.rotors["driven"]),
            coupled_nodes=rotor.coupled_nodes,
            gear_mesh_stiffness=rotor.gear_mesh_stiffness,
            update_mesh_stiffness=rotor.update_mesh_stiffness,
            square_varying_stiffness=rotor.square_varying_stiffness,
            backlash=rotor.backlash,
            mesh_damping_ratio=rotor.mesh_damping_ratio,
            orientation_angle=rotor.orientation_angle,
            position=rotor.position,
            min_w=rotor.min_w,
            max_w=rotor.max_w,
            rated_w=rotor.rated_w,
            tag=rotor.tag,
        )
    bearings = [b for b in rotor.bearing_elements if not isinstance(b, rs.SealElement)]
    bare = rs.Rotor(
        rotor.shaft_elements,
        rotor.disk_elements,
        bearings,
        point_mass_elements=rotor.point_mass_elements,
        min_w=rotor.min_w,
        max_w=rotor.max_w,
        rated_w=rotor.rated_w,
        tag=rotor.tag,
    )
    bare.motor = copy(rotor.motor)
    return bare


def modal_rows(modal):
    """One row per mode: number, whirl, damped frequency in Hz, log decrement."""
    frequencies = rs.Q_(modal.wd, "rad/s").to("Hz").m
    return [
        [index + 1, str(whirl), float(frequency), float(log_dec)]
        for index, (whirl, frequency, log_dec) in enumerate(
            zip(modal.whirl_direction(), frequencies, modal.log_dec, strict=True)
        )
    ]


@register
class StabilityRunner(Runner):
    name = "stability"

    def spec(self, params, rotor):
        return {
            "speed": get_converted_param(params, "speed", 0.0, "rad/s"),
            "num_modes": self.integer(params, "num_modes", 12),
        }

    def compute(self, rotor, spec):
        kwargs = dict(speed=spec["speed"], num_modes=spec["num_modes"])
        return {
            WITHOUT_SEALS: without_seals(rotor).run_modal(**kwargs),
            WITH_SEALS: rotor.run_modal(**kwargs),
        }

    def plot(self, result, params, rotor):
        tables = {title: modal_rows(modal) for title, modal in result.items()}
        longest = max(len(rows) for rows in tables.values())
        fig = make_subplots(
            rows=len(tables),
            cols=1,
            specs=[[{"type": "table"}] for _ in tables],
            subplot_titles=list(tables),
            vertical_spacing=0.08,
        )
        for position, rows in enumerate(tables.values(), start=1):
            columns = list(zip(*rows, strict=True)) if rows else [[] for _ in COLUMNS]
            fig.add_trace(
                go.Table(
                    header=dict(
                        values=COLUMNS,
                        align="center",
                        fill_color=HEADER_FILL,
                        line=LINE,
                    ),
                    cells=dict(
                        values=columns,
                        format=["d", "", ".4f", ".4f"],
                        align="center",
                        height=ROW_HEIGHT,
                        fill_color=CELL_FILL,
                        line=LINE,
                    ),
                ),
                row=position,
                col=1,
            )
        fig.update_layout(height=len(tables) * (longest + 3) * ROW_HEIGHT + 80)
        return fig
