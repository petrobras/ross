"""ThrustPad: the tilting-pad configuration of FluidFilmThrustBearing.

The legacy finite-volume solver is gone. Its tests were replaced as follows
(SPEC §4.13): ``test_thrust_pad_parameters`` checks the stored SI inputs;
``test_thrust_pad_equilibrium_pos`` (it asserted the initial guesses, TP-2) now
asserts the solved pivot film and tilts (V7); ``test_thrust_pad_coefficients``,
``test_thrust_pad_field_results`` and ``test_thrust_pad_load`` (pinned values of
the old code) are replaced by the V14 band under the legacy assumptions;
``test_cartesian_coords_grow_with_the_spin`` (``len == n_theta + 2`` of the
finite-volume grid) by the same property of ``polar_to_cartesian``.
``test_save_writes_a_speed_coefficient_table`` is kept and extended to tilt
terms and 2-D tables.
"""

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

import ross as rs
from ross.bearings.bearing_results import polar_to_cartesian
from ross.bearings.thrust_pad import ThrustPad, thrust_pad_example
from ross.units import Q_

DATA = Path(__file__).parent / "data"

# the twelve legacy positional arguments, in their order
LEGACY_POSITIONAL = (
    1,  # n
    Q_(1150, "mm"),  # pad_inner_radius
    Q_(1725, "mm"),  # pad_outer_radius
    Q_(1442.5, "mm"),  # pad_pivot_radius
    Q_(26, "deg"),  # pad_arc
    Q_(15, "deg"),  # pivot_angle
    Q_(40, "degC"),  # oil_supply_temperature
    "ISOVG68",  # lubricant
    12,  # n_pads
    20,  # n_theta (elements)
    16,  # n_radial (elements)
    Q_([90], "RPM"),  # speed
)

# V7 (SPEC §6): the example made isoviscous at 40 degC; roll is c_y = -a_s
V7 = {"h_pivot": 133.86e-6, "pitch": -1.2366e-4, "roll": 2.4976e-5}

RETIRED = {
    "tolerance_force_moment": 0.1,
    "residual_force_moment": 50,
    "model_type": "thermo_hydro_dynamic",
}


@pytest.fixture(scope="module")
def thrust_pad():
    return thrust_pad_example()


@pytest.fixture(scope="module")
def thrust_pad_iso():
    return ThrustPad(
        *LEGACY_POSITIONAL, axial_load=13.32e6, thermal_type=None, turbulence=False
    )


def test_thrust_pad_parameters(thrust_pad):
    assert isinstance(thrust_pad, rs.FluidFilmThrustBearing)
    assert thrust_pad.pad_type == "tilting"
    assert_allclose(thrust_pad.pad_inner_radius, 1.15, rtol=1e-12)
    assert_allclose(thrust_pad.pad_outer_radius, 1.725, rtol=1e-12)
    assert_allclose(thrust_pad.pad_pivot_radius, 1.4425, rtol=1e-12)
    assert_allclose(thrust_pad.pivot_radius, 1.4425, rtol=1e-12)
    assert_allclose(thrust_pad.pad_arc, np.deg2rad(26.0), rtol=1e-12)
    assert_allclose(thrust_pad.pivot_angle, np.deg2rad(15.0), rtol=1e-12)
    assert_allclose(thrust_pad.speed[0], 9.42477796, rtol=1e-8)
    # temperatures in K (SI), as at the legacy interface
    assert_allclose(thrust_pad.oil_supply_temperature, 313.15, rtol=1e-12)
    assert_allclose(thrust_pad.lubricant_model.density_at(313.15), 867.0, rtol=1e-12)
    # n_theta / n_radial count mesh elements: one node more each; the stored
    # attributes keep the element counts given
    assert (thrust_pad.n_theta, thrust_pad.n_radial) == (20, 16)
    assert (thrust_pad.geometry.n_theta, thrust_pad.geometry.n_radial) == (21, 17)
    assert thrust_pad.results.fields["theta"].shape[-1] == 21
    # final defaults (SPEC §9.4)
    assert thrust_pad.thermal_type == "adiabatic"
    assert thrust_pad.turbulence is True
    assert thrust_pad.deform_type is None
    assert_allclose(thrust_pad.axial_load, [13.32e6])


def test_thrust_pad_example_solves(thrust_pad):
    res = thrust_pad.results
    assert bool(res.converged.all())
    table = res.operating_table
    # the load is carried (equal pads, aligned collar)
    assert_allclose(table["pad_load_min"][0] * 12, 13.32e6, rtol=1e-7)
    # carry-over heats the inlet above the supply temperature
    assert table["inlet_temperature"][0] > 313.15 + 5.0
    assert table["T_max_film"][0] > table["inlet_temperature"][0]
    assert res.h_min[0] < res.h_pivot[0]
    # kzz, czz and the tilt diagonal reach the rotor; no cross tilt term for
    # point pivots, no axial-tilt term for an aligned collar
    assert thrust_pad.kzz[0] > 0 and thrust_pad.czz[0] > 0
    assert thrust_pad.kaa[0] > 0 and thrust_pad.kbb[0] > 0
    assert len(thrust_pad.dof_mapping()) == 5
    for name in ("kab", "kza", "kaz"):
        assert not hasattr(thrust_pad, name)


def test_thrust_pad_equilibrium_pos(thrust_pad_iso):
    """The solved pivot film and tilts (the legacy test asserted the inputs, TP-2)."""
    res = thrust_pad_iso.results
    assert bool(res.converged[0])
    assert_allclose(res.h_pivot[0], V7["h_pivot"], rtol=5e-3)
    assert_allclose(res.pitch[0], V7["pitch"], rtol=1e-2)
    assert_allclose(res.roll[0], V7["roll"], rtol=2e-2)


def test_thrust_pad_equals_the_engine(thrust_pad_iso):
    """ThrustPad is FluidFilmThrustBearing with the legacy argument order."""
    engine = rs.FluidFilmThrustBearing(
        n=1,
        speed=Q_([90], "RPM"),
        axial_load=13.32e6,
        pad_inner_radius=Q_(1150, "mm"),
        pad_outer_radius=Q_(1725, "mm"),
        pad_arc=Q_(26, "deg"),
        n_pads=12,
        lubricant="ISOVG68",
        oil_supply_temperature=Q_(40, "degC"),
        pivot_radius=Q_(1442.5, "mm"),
        pivot_angle=Q_(15, "deg"),
        n_theta=21,
        n_radial=17,
        thermal_type=None,
        turbulence=False,
    )
    assert_allclose(thrust_pad_iso.kzz, engine.kzz, rtol=1e-12)
    assert_allclose(thrust_pad_iso.czz, engine.czz, rtol=1e-12)
    assert_allclose(thrust_pad_iso.kaa, engine.kaa, rtol=1e-12)
    assert_allclose(thrust_pad_iso.results.pad_c, engine.results.pad_c, rtol=1e-12)


def test_V14_band_under_the_legacy_assumptions():
    """Replaces the pinned values of the legacy code: the mesh-converged legacy
    results (n = 40) within the V14 band (h and T 5 %, frozen kzz 10 %)."""
    legacy = json.loads((DATA / "thrust_pad_legacy.json").read_text())["n40"]
    bearing = ThrustPad(
        *LEGACY_POSITIONAL,
        axial_load=13.32e6,
        thermal_type="adiabatic",
        turbulence=False,
        viscosity_model="exponential",
        hot_oil_lambda=0.0,
    )
    sol = bearing.results.solutions[0]
    assert bool(bearing.results.converged[0])
    K, C = bearing.coefficients(bearing.results.speed[0], frozen_tilt=True)
    assert abs(sol.h_pivot / legacy["h_pivot"] - 1.0) < 0.05
    assert abs(sol.h_min / legacy["h_min"] - 1.0) < 0.05
    assert abs((sol.thermal.T_max - 273.15) / legacy["T_max_degC"] - 1.0) < 0.05
    assert abs(K[0, 0] / legacy["kzz"] - 1.0) < 0.10
    # the load is the input, not an output overwritten by the solver (TP-3)
    assert_allclose(bearing.axial_load, [13.32e6])
    assert_allclose(sol.pad_loads.sum(), 13.32e6, rtol=1e-7)


def test_cartesian_coords_grow_with_the_spin(thrust_pad):
    """Replaces the legacy grid test: on the pad grid of the results, the first
    node sits at the pad leading edge ``psi_k`` and the angle grows along the
    spin (the collar turns x toward y)."""
    res = thrust_pad.results
    radius, theta = res.fields["radius"], res.fields["theta"]
    for k in (0, 1, 5, 11):
        psi_k = res.pad_angles[k]
        X, Y = polar_to_cartesian(radius, theta, psi_k)
        angles = np.unwrap(np.arctan2(Y[0], X[0]))
        assert_allclose(angles[0] % (2 * np.pi), psi_k % (2 * np.pi), atol=1e-12)
        assert_allclose(angles[-1] - angles[0], thrust_pad.pad_arc, rtol=1e-12)
        assert np.all(np.diff(angles) > 0)
        assert len(angles) == thrust_pad.n_theta + 1
        assert_allclose(np.hypot(X[:, 0], Y[:, 0]), radius, rtol=1e-12)


def test_save_writes_a_speed_coefficient_table(thrust_pad, tmp_path):
    from ross.utils import load_data

    file = tmp_path / "thrust.toml"
    thrust_pad.save(file)
    data = load_data(file)
    assert list(data) == [f"BearingElement_{thrust_pad.tag}"]
    section = data[f"BearingElement_{thrust_pad.tag}"]
    assert "speed" in section and "pad_arc" not in section
    assert {"kaa", "kbb", "caa", "cbb"} <= set(section)

    for loader in (rs.BearingElement, ThrustPad):
        loaded = loader.load(file)
        assert type(loaded) is rs.BearingElement
        assert_allclose(loaded.kzz, thrust_pad.kzz)
        assert_allclose(loaded.czz, thrust_pad.czz)
        assert_allclose(loaded.kaa, thrust_pad.kaa)
        assert_allclose(loaded.cbb, thrust_pad.cbb)
        assert_allclose(loaded.speed, thrust_pad.speed)
        assert loaded.dof_mapping() == thrust_pad.dof_mapping()


def test_save_writes_a_speed_frequency_table(tmp_path):
    frequency = Q_([30.0, 90.0, 270.0], "RPM")
    bearing = ThrustPad(
        *LEGACY_POSITIONAL[:9],
        8,
        6,
        Q_([80.0, 100.0], "RPM"),
        axial_load=13.32e6,
        frequency=frequency,
    )
    file = tmp_path / "thrust_2d.json"
    bearing.save(file)
    loaded = rs.BearingElement.load(file)
    assert type(loaded) is rs.BearingElement
    for name in ("kzz", "czz", "kaa", "cbb"):
        table = np.asarray(getattr(bearing, name))
        assert table.shape == (2, 3)
        assert_allclose(np.asarray(getattr(loaded, name)), table, rtol=1e-12)
        # the condensation depends on the whirl frequency
        assert not np.allclose(table[:, 0], table[:, -1])
        stored = getattr(loaded, f"{name}_interpolated")
        assert_allclose(stored.frequency, frequency.to("rad/s").m)


# ---------------------------------------------------------------------------
# compatibility: legacy call forms
# ---------------------------------------------------------------------------


def test_legacy_positional_order():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no deprecation for the kept arguments
        bearing = ThrustPad(*LEGACY_POSITIONAL, axial_load=13.32e6, thermal_type=None)
    assert bearing.n == 1 and bearing.n_pads == 12
    assert_allclose(bearing.pivot_radius, 1.4425)


def test_legacy_13_positional_arguments_raise():
    """The 13th legacy positional (equilibrium_position_mode) would otherwise
    rebind silently: everything after ``speed`` is keyword-only."""
    with pytest.raises(TypeError, match="positional"):
        ThrustPad(*LEGACY_POSITIONAL, "calculate", axial_load=13.32e6)
    with pytest.raises(TypeError, match="positional"):
        rs.FluidFilmThrustBearing(
            0, [9.42], 13.32e6, 1.15, 1.725, 0.4538, 12, "ISOVG68", 313.15, None
        )


def test_legacy_call_warns_and_maps():
    """The legacy example call (with the retired knobs) still runs."""
    with pytest.warns(DeprecationWarning) as record:
        bearing = ThrustPad(
            *LEGACY_POSITIONAL,
            equilibrium_position_mode="calculate",
            axial_load=13.32e6,
            radial_inclination_angle=Q_(-2.75e-04, "rad"),
            circumferential_inclination_angle=Q_(-1.70e-05, "rad"),
            initial_film_thickness=Q_(0.2, "mm"),
            thermal_type=None,
            turbulence=False,
            **RETIRED,
        )
    names = {
        str(w.message).split("'")[1] for w in record if w.category is DeprecationWarning
    }
    assert names == {
        "equilibrium_position_mode",
        "radial_inclination_angle",
        "circumferential_inclination_angle",
        "initial_film_thickness",
        *RETIRED,
    }
    # the warnings point at the caller
    assert all(Path(w.filename).name == "test_thrust_pad.py" for w in record)
    assert bearing.equilibrium_type == "match_load"
    # initial guess only: c_0 = h0, c_x = a_r, c_y = -a_s
    assert_allclose(bearing._initial_guess, (2e-4, -2.75e-4, 1.7e-5))
    # the same equilibrium as without the guess (V7)
    res = bearing.results
    assert_allclose(res.h_pivot[0], V7["h_pivot"], rtol=5e-3)
    assert_allclose(res.pitch[0], V7["pitch"], rtol=1e-2)
    newton = [r for r in res.records(0) if r["name"] == "newton"][0]
    assert newton["residual_history"][0] > 0.0


def test_initial_guess_starts_newton():
    """A guess at the solution starts Newton there (one or two iterations)."""
    reference = ThrustPad(*LEGACY_POSITIONAL, axial_load=13.32e6, thermal_type=None)
    c = reference.results.solutions[0].c
    with pytest.warns(DeprecationWarning):
        guessed = ThrustPad(
            *LEGACY_POSITIONAL,
            axial_load=13.32e6,
            thermal_type=None,
            initial_film_thickness=c[0],
            radial_inclination_angle=c[1],
            circumferential_inclination_angle=-c[2],
        )
    assert guessed.results.operating_table["iterations"][0] <= 2
    assert reference.results.operating_table["iterations"][0] > 2
    assert_allclose(guessed.results.pad_c, reference.results.pad_c, rtol=1e-6)
    # angles without a film thickness: c_0 from the solver's own estimate
    with pytest.warns(DeprecationWarning):
        angles_only = ThrustPad(
            *LEGACY_POSITIONAL,
            axial_load=13.32e6,
            thermal_type=None,
            radial_inclination_angle=c[1],
        )
    assert angles_only._initial_guess == (None, c[1], None)
    assert_allclose(angles_only.results.pad_c, reference.results.pad_c, rtol=1e-6)


def test_a_bad_initial_guess_falls_back_to_the_cold_start():
    # a film that is not positive over the pad: ignored with a warning
    with (
        pytest.warns(DeprecationWarning),
        pytest.warns(UserWarning, match="not positive"),
    ):
        bearing = ThrustPad(
            *LEGACY_POSITIONAL,
            axial_load=13.32e6,
            thermal_type=None,
            initial_film_thickness=1e-6,
            radial_inclination_angle=0.5,
        )
    assert bool(bearing.results.converged[0])
    assert_allclose(bearing.results.h_pivot[0], V7["h_pivot"], rtol=5e-3)
    # an admissible but poor guess (pitch of the wrong sign, a film 30 times
    # too thick): Newton from it, or the cold start after it, finds V7
    with pytest.warns(DeprecationWarning):
        bearing = ThrustPad(
            *LEGACY_POSITIONAL,
            axial_load=13.32e6,
            thermal_type=None,
            initial_film_thickness=4e-3,
            radial_inclination_angle=1e-4,
        )
    assert bool(bearing.results.converged[0])
    assert_allclose(bearing.results.h_pivot[0], V7["h_pivot"], rtol=5e-3)


def test_imposed_mode_maps_to_imposed_position():
    with pytest.warns(DeprecationWarning):
        bearing = ThrustPad(
            *LEGACY_POSITIONAL,
            equilibrium_position_mode="imposed",
            initial_film_thickness=Q_(0.1, "mm"),
            radial_inclination_angle=-1e-4,
            thermal_type=None,
        )
    assert bearing.equilibrium_type == "imposed_position"
    assert_allclose(bearing.film_thickness, [1e-4])
    assert_allclose(bearing.results.h_pivot[0], 1e-4, rtol=1e-10)
    # the guess keeps no film (the imposed film is fixed)
    assert bearing._initial_guess == (None, -1e-4, None)
    # a thinner film carries more than the example load (13.32 MN at 134 um)
    load = bearing.results.operating_table["axial_load"][0]
    assert load > 13.32e6
    with pytest.raises(ValueError, match="initial_film_thickness"):
        with pytest.warns(DeprecationWarning):
            ThrustPad(*LEGACY_POSITIONAL, equilibrium_position_mode="imposed")


def test_invalid_legacy_values_are_rejected():
    with pytest.raises(ValueError, match="equilibrium_position_mode must be one of"):
        with pytest.warns(DeprecationWarning):
            ThrustPad(
                *LEGACY_POSITIONAL, axial_load=1e6, equilibrium_position_mode="bogus"
            )
    with pytest.raises(ValueError, match="model_type"):
        with pytest.warns(DeprecationWarning):
            ThrustPad(*LEGACY_POSITIONAL, axial_load=1e6, model_type="isoviscous")
    with pytest.raises(TypeError, match="not both"):
        with pytest.warns(DeprecationWarning):
            ThrustPad(
                *LEGACY_POSITIONAL,
                axial_load=1e6,
                equilibrium_position_mode="calculate",
                equilibrium_type="match_load",
            )
    with pytest.raises(ValueError, match="FixedPadThrust"):
        ThrustPad(*LEGACY_POSITIONAL, axial_load=1e6, pad_type="fixed")
    with pytest.raises(TypeError, match="pad_pivot_radius"):
        ThrustPad(*LEGACY_POSITIONAL, axial_load=1e6, pivot_radius=1.4)
    with pytest.raises(ValueError, match="n_theta"):
        ThrustPad(*LEGACY_POSITIONAL[:9], 1, 16, LEGACY_POSITIONAL[11], axial_load=1e6)
    with pytest.raises(ValueError, match="axial_load is required"):
        ThrustPad(*LEGACY_POSITIONAL)


def test_namespace_leaks_are_gone():
    """TP-11: ``rs.fmin`` and ``rs.time`` came from star imports without __all__."""
    assert not hasattr(rs, "fmin")
    assert not hasattr(rs, "time")
    import ross.bearings.thrust_pad as module

    assert not hasattr(module, "fmin")


def test_import_ross_stays_free_of_the_thrust_package():
    """``ThrustPad`` is exported lazily, as the other thrust names."""
    code = (
        "import sys, ross; "
        "assert 'ross.bearings.thrust' not in sys.modules; "
        "assert 'ross.bearings.thrust_pad' not in sys.modules; "
        "ross.ThrustPad; ross.thrust_pad_example; "
        "assert 'ross.bearings.thrust' in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_thrust_pad_results_alias(thrust_pad):
    from ross.bearings.bearing_results import ThrustPadResults
    from ross.bearings.thrust.results import ThrustBearingResults

    assert ThrustPadResults is ThrustBearingResults
    assert rs.ThrustPadResults is ThrustBearingResults
    assert isinstance(thrust_pad.results, ThrustPadResults)
    import ross.bearings.bearing_results as br

    assert not hasattr(br, "LegacyThrustPadResults")


def test_rotor_with_a_thrust_pad(thrust_pad):
    """The element enters a rotor with its axial and tilt terms."""
    steel = rs.Material(name="Steel", rho=7810, E=211e9, G_s=81.2e9)
    shaft = [rs.ShaftElement(L=0.25, idl=0, odl=0.05, material=steel) for _ in range(4)]
    disk = rs.DiskElement.from_geometry(
        n=2, material=steel, width=0.07, i_d=0.05, o_d=0.28
    )
    brg0 = rs.BearingElement(n=0, kxx=1e8, cxx=0)
    brg4 = rs.BearingElement(n=4, kxx=1e8, cxx=0)
    rotor = rs.Rotor(shaft, [disk], [brg0, brg4, thrust_pad])
    K = rotor.K(thrust_pad.speed[0])
    dofs = rotor.number_dof
    z1, a1 = dofs * 1 + 2, dofs * 1 + 3
    assert K[z1, z1] >= thrust_pad.kzz[0]
    assert K[a1, a1] >= thrust_pad.kaa[0]


def test_legacy_outputs_warn_and_map_to_the_results(thrust_pad):
    # the 3.0 outputs keep working for one minor release, with a
    # DeprecationWarning naming the replacement
    res = thrust_pad.results
    expected = {
        "pivot_film_thickness": res.h_pivot[-1],
        "min_thickness": res.h_min[-1],
        "max_thickness": np.max(res.fields["film_thickness"][-1][0]),
        "reference_temperature": 313.15,
    }
    for name, value in expected.items():
        with pytest.warns(DeprecationWarning, match=f"ThrustPad.{name} is deprecated"):
            assert_allclose(getattr(thrust_pad, name), value, rtol=1e-12)
    with pytest.warns(DeprecationWarning):
        assert_allclose(thrust_pad.pivot_film_thicknesses, res.h_pivot, rtol=0)
    with pytest.warns(DeprecationWarning):
        assert_allclose(thrust_pad.min_thicknesses, res.h_min, rtol=0)
    with pytest.warns(DeprecationWarning):
        assert_allclose(thrust_pad.speed_range, res.speed, rtol=0)
    with pytest.warns(DeprecationWarning):
        p = thrust_pad.pressure_fields
    assert len(p) == res.speed.size and p[0].shape == res.fields["pressure"][0][0].shape
    with pytest.warns(DeprecationWarning, match="now in K"):
        T = thrust_pad.temperature_field
    assert np.nanmin(T) > 300.0
    with pytest.warns(DeprecationWarning):
        assert thrust_pad.lubricant_properties["liquid_density"] > 0
    with pytest.warns(DeprecationWarning):
        assert thrust_pad.initial_time == res.initial_time
    for name in ("run_thermo_hydro_dynamic", "optimization_history", "rp"):
        with pytest.raises(AttributeError, match="removed with the legacy solver"):
            getattr(thrust_pad, name)
    with pytest.raises(AttributeError):
        thrust_pad.no_such_attribute  # noqa: B018
    # the legacy coefficients() call: kzz, czz at the last speed
    with pytest.warns(DeprecationWarning, match="without a speed"):
        kzz, czz = thrust_pad.coefficients()
    assert_allclose([kzz, czz], [thrust_pad.kzz[-1], thrust_pad.czz[-1]], rtol=1e-12)
    K, _ = thrust_pad.coefficients(res.speed[-1])
    assert K.shape == (3, 3)


def test_legacy_results_constructor_points_to_from_legacy_fields():
    from ross.bearings.bearing_results import ThrustPadResults

    with pytest.raises(TypeError, match="from_legacy_fields"):
        ThrustPadResults(frequency=[1.0], pressure_fields=[], kzz=[1.0])
