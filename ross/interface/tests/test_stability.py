# -*- coding: utf-8 -*-
"""The stability analysis of the analysis screen (services/analysis/stability.py).

It came over from the Digital Twin extension, whose analysis screen gave way to
the interface's own. The references here are independent of the runner: a
rotor with no seals (where the two tables must coincide) and the rotor rebuilt
by hand without its seals, run directly through `run_modal`."""

import ast

import pytest
import ross as rs
from numpy.testing import assert_allclose

from ross.interface.domain.python_export import build_script
from ross.interface.services.analysis import get_runner
from ross.interface.services.analysis.stability import (
    WITH_SEALS,
    WITHOUT_SEALS,
    modal_rows,
    without_seals,
)

SPEEDS_RPM = [0, 3000, 9000]


@pytest.fixture(scope="module")
def compressor():
    return rs.compressor_example()


def _run(rotor, speed_rpm):
    runner = get_runner("stability")
    speed = str(rs.Q_(speed_rpm, "RPM").to("rad/s").m)
    return runner.compute(rotor, runner.spec({"speed": speed}, rotor))


def _by_hand_without_seals(rotor):
    return rs.Rotor(
        rotor.shaft_elements,
        rotor.disk_elements,
        [b for b in rotor.bearing_elements if not isinstance(b, rs.SealElement)],
        point_mass_elements=rotor.point_mass_elements,
    )


@pytest.mark.parametrize("speed_rpm", SPEEDS_RPM)
def test_the_tables_on_the_4_dof_model_match_a_direct_modal_run(compressor, speed_rpm):
    convert = rs.utils.convert_6dof_to_4dof
    speed = rs.Q_(speed_rpm, "RPM").to("rad/s").m
    result = _run(convert(compressor), speed_rpm)
    references = {
        WITHOUT_SEALS: convert(_by_hand_without_seals(compressor)).run_modal(speed),
        WITH_SEALS: convert(compressor).run_modal(speed),
    }
    for title, reference in references.items():
        rows = modal_rows(result[title])
        assert [row[1] for row in rows] == [str(w) for w in reference.whirl_direction()]
        assert_allclose([row[3] for row in rows], reference.log_dec)
        assert_allclose(
            [row[2] for row in rows], rs.Q_(reference.wd, "rad/s").to("Hz").m
        )


@pytest.mark.parametrize("speed_rpm", SPEEDS_RPM)
def test_without_seals_the_two_tables_coincide(speed_rpm):
    rotor = rs.rotor_example()
    assert not any(isinstance(b, rs.SealElement) for b in rotor.bearing_elements)
    result = _run(rotor, speed_rpm)
    assert_allclose(result[WITHOUT_SEALS].log_dec, result[WITH_SEALS].log_dec)
    assert_allclose(result[WITHOUT_SEALS].wd, result[WITH_SEALS].wd)


@pytest.mark.parametrize("speed_rpm", SPEEDS_RPM)
def test_the_seals_are_taken_out_of_one_table_only(compressor, speed_rpm):
    by_hand = _by_hand_without_seals(compressor)
    speed = rs.Q_(speed_rpm, "RPM").to("rad/s").m
    result = _run(compressor, speed_rpm)
    assert_allclose(result[WITHOUT_SEALS].log_dec, by_hand.run_modal(speed).log_dec)
    assert_allclose(result[WITH_SEALS].log_dec, compressor.run_modal(speed).log_dec)
    assert not (result[WITHOUT_SEALS].log_dec == result[WITH_SEALS].log_dec).all()


@pytest.mark.parametrize(
    "convert, number_dof",
    [(rs.utils.convert_6dof_to_4dof, 4), (rs.utils.convert_6dof_to_torsional, 1)],
)
def test_the_rotor_without_seals_keeps_the_conversion(compressor, convert, number_dof):
    bare = without_seals(convert(compressor))
    assert bare.number_dof == number_dof
    assert bare.M().shape == convert(compressor).M().shape


def test_the_figure_has_one_table_per_model(compressor):
    runner = get_runner("stability")
    result = _run(compressor, 3000)
    figure = runner.plot(result, {}, compressor)
    assert [trace.type for trace in figure.data] == ["table", "table"]
    titles = [annotation.text for annotation in figure.layout.annotations]
    assert titles == [WITHOUT_SEALS, WITH_SEALS]
    assert list(figure.data[1].cells.values[3]) == pytest.approx(
        list(result[WITH_SEALS].log_dec)
    )


def test_the_exported_script_is_valid_python():
    analyses = [{"type": "stability", "params": {"speed": "300", "num_modes": "8"}}]
    script = build_script({}, analyses)
    ast.parse(script)
    assert "run_modal(speed=300" in script
    assert "rs.SealElement" in script
