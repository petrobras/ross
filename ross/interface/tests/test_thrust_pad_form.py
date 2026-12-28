"""The ThrustPad form builds the tilting-pad thrust bearing.

The legacy solver knobs (equilibrium mode, initial inclinations, tolerances)
left the form; the model flags (thermal type, turbulence, carry-over, feed)
came in. A project saved with the old knobs still builds: ROSS accepts them
with a DeprecationWarning for one release.
"""

import warnings

import pytest

from ross.interface.domain.field_catalog import FIELDS
from ross.interface.domain.rotor_builder import build_rotor_from_ui

FORM_DEFAULTS = {
    "pad_inner_radius": "1150",
    "pad_outer_radius": "1725",
    "pad_pivot_radius": "1442.5",
    "pad_arc": "26",
    "pivot_angle": "15",
    "oil_supply_temperature": "40",
    "lubricant": "ISOVG68",
    "n_pads": "12",
    "n_theta": "20",
    "n_radial": "16",
    "speed": "[90]",
    "axial_load": "13.32e6",
    "thermal_type": "adiabatic",
    "turbulence": "true",
    "hot_oil_lambda": "0.8",
    "feed_type": "direct",
    "oil_flow_v": "",
    "pad_thickness": "",
    "tilt_coefficients": "true",
}

RETIRED = {
    "equilibrium_position_mode",
    "radial_inclination_angle",
    "circumferential_inclination_angle",
    "initial_film_thickness",
    "model_type",
    "tolerance_force_moment",
    "residual_force_moment",
}


def _project(thrust):
    return {
        "name": "thrust",
        "uid": "thrust_1",
        "materials": [{"name": "Steel", "rho": "7810", "E": "211e9", "G_s": "81.2e9"}],
        "shafts": [
            {"L": "250", "odl": "50", "idl": "0", "material": "Steel"} for _ in range(3)
        ],
        "bearings": [
            {"element_type": "BASIC", "n": "0", "kxx": "1e8", "cxx": "0"},
            {"element_type": "BASIC", "n": "3", "kxx": "1e8", "cxx": "0"},
            dict(thrust, element_type="ThrustPad", n="1"),
        ],
        "disks": [],
        "gears": [],
        "seals": [],
        "couplings": [],
        "pointmasses": [],
    }


def _thrust_pad(rotor):
    (bearing,) = [b for b in rotor.bearing_elements if type(b).__name__ == "ThrustPad"]
    return bearing


def test_the_form_offers_the_model_flags_and_not_the_retired_knobs():
    names = {field["name"] for field in FIELDS["bearings"]["ThrustPad"]}
    assert not names & RETIRED
    assert {"thermal_type", "turbulence", "hot_oil_lambda", "feed_type"} <= names
    # no frequency field: a bare v2 `frequency` is still the speed table
    assert "frequency" not in names
    # every default of the form is a field of the form
    assert set(FORM_DEFAULTS) <= names


def test_the_form_defaults_build_the_thrust_pad_example():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        rotor = build_rotor_from_ui(_project(FORM_DEFAULTS))
    bearing = _thrust_pad(rotor)
    assert bearing.pad_inner_radius == pytest.approx(1.15)
    assert bearing.oil_supply_temperature == pytest.approx(313.15)
    assert (bearing.n_theta, bearing.n_radial) == (20, 16)
    assert (bearing.geometry.n_theta, bearing.geometry.n_radial) == (21, 17)
    assert bearing.thermal_type == "adiabatic" and bearing.turbulence is True
    assert bool(bearing.results.converged.all())
    # the tilt terms reach the rotor
    assert len(bearing.dof_mapping()) == 5


def test_a_project_saved_with_the_retired_knobs_still_builds():
    old = {
        key: value
        for key, value in FORM_DEFAULTS.items()
        if key
        not in {
            "thermal_type",
            "turbulence",
            "hot_oil_lambda",
            "feed_type",
            "oil_flow_v",
            "pad_thickness",
            "tilt_coefficients",
        }
    }
    old.update(
        equilibrium_position_mode="calculate",
        radial_inclination_angle="-2.75e-04",
        circumferential_inclination_angle="-1.70e-05",
        initial_film_thickness="0.2",
        initial_film_thickness_unit="mm",
    )
    with pytest.warns(DeprecationWarning):
        rotor = build_rotor_from_ui(_project(old))
    bearing = _thrust_pad(rotor)
    assert bool(bearing.results.converged.all())
    assert bearing.equilibrium_type == "match_load"
    assert bearing._initial_guess[0] == pytest.approx(2e-4)


def test_engine_fields_without_a_unit_key_use_the_form_units():
    # a project without ``<name>_unit`` keys (hand-written or imported) gets
    # the units the form shows
    import ross as rs
    from ross.interface.domain.rotor_builder import default_units, extract_kwargs
    from ross.interface.domain.schema import _unit_for
    from ross.interface.domain.units import UNITS_MAPPING

    row = {"pad_inner_radius": "1150", "pad_thickness": "40", "oil_flow_v": "300"}
    kwargs = extract_kwargs(row, {}, "ThrustPad")
    assert float(kwargs["pad_inner_radius"].m) == pytest.approx(1.15)
    assert float(kwargs["pad_thickness"].m) == pytest.approx(0.04)
    assert float(kwargs["oil_flow_v"].m) == pytest.approx(300 / 60000)
    # the builder and the schema agree on every field of every element
    for ross_class in UNITS_MAPPING:
        class_name = ross_class.split(".", 1)[0]
        cls = getattr(rs, class_name)
        units = default_units(ross_class)
        for name in units:
            assert units.get(name) == _unit_for(cls, ross_class, name), (
                ross_class,
                name,
            )
