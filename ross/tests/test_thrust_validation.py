"""Literature validation of the fluid-film thrust bearing.

Marked ``slow`` (run with ``pytest --runslow``). The literature numbers are in
``ross/tests/data/thrust_validation.json`` (with their sources); the tolerances
are here, next to the assertions.

- V12, case G (Glavatskikh 2001 six-pad bearing as modelled by Heinrichson
  2007, Tables 3.1-3.2), at every model level:

  - V12-iso: isoviscous at the leading-edge temperature
    ``(T_c + T_in)/2 = 50.5 degC`` against the "HD-ISO" column.
  - V12a: adiabatic, leading-edge temperature 50.5 degC on every pad
    (``inlet_temperature``), radial inflow at the 40 degC supply, laminar,
    rigid pads, against the "2D-THD adiabatic" column.
  - V12b: full THD (film energy across the film, pad conduction with
    Ettles-Anderson convection, collar at the measured 61 degC), laminar,
    flooded feed 15 L/min, carry-over 0.8, against the "3D-THD" column: h_min,
    T_max, power loss and the rises of the pad sensors T1-T6 above the supply.
  - V12c: TEHD (pad bending under the film pressure and the pad temperature on
    the default support patch: Heinrichson's Table 3.1 gives no pivot data,
    his plate is clamped at the pivot point), same feed as V12b, with
    Heinrichson's cross-film inlet profile (eq. 2.26,
    ``inlet_profile="parabolic"``), against the "3D-TEHD" column (h_min,
    babbitt temperature, power) and the measurements (h1, h2, T1-T6). The
    variant with the uniform inlet of V12b is recorded.

- V14: the ThrustPad example under the legacy assumptions (adiabatic, inlet =
  supply, no carry-over, exponential viscosity law, frozen pad tilt at the
  synchronous whirl) against the mesh-converged legacy solver
  (``ross/tests/data/thrust_pad_legacy.json``, n = 40).
- V15: turbulence trend on the case G geometry (no source geometry): equal
  results below ``re_laminar``; at ``Re_max`` 900-1170 more power and a film
  within 30 %.
- V17: case W (Wang 2018 bearing, Barbosa 2023 Tables A.1 and A.5, code to
  code), adiabatic, laminar, no carry-over, fresh oil at 30 degC: the load
  convention from the equilibrium film, then the per-pad 3 x 3 stiffness and
  damping in Barbosa's basis ``K_B = T K3 T``, ``T = diag(1, 1, -1)``.
- V18: case Z (Zhang 2014), adiabatic: the condensed ``kzz`` rises and ``czz``
  falls with the whirl frequency (ratio 1 to 6), by a relative amount that
  hardly depends on speed and load.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import ross as rs
from ross.bearings.lubricants import lubricants_dict
from ross.units import Q_

pytestmark = pytest.mark.slow

DATA = Path(__file__).parent / "data"
LIT = json.loads((DATA / "thrust_validation.json").read_text())

CASE_G = LIT["case_G"]
G_TABLE = CASE_G["table_3_2"]
CASE_G_OIL = {k: v for k, v in CASE_G["oil"].items() if k != "grade"}
T_SUPPLY_DEGC = CASE_G["operating"]["supply_temperature_degC"]
# film sensors of Heinrichson Fig. 3.1(a): 28.6 mm from the inner radius (the
# pivot radius), 6 deg from the leading edge (h1) and 5 deg from the trailing
# edge (h2)
_SENSORS = CASE_G["sensors"]
SENSOR_RADIUS = (
    CASE_G["geometry"]["pad_inner_radius"] + _SENSORS["film_radius_from_inner"]
)
SENSOR_H1 = np.deg2rad(_SENSORS["film_h1_deg_from_leading_edge"])
SENSOR_H2 = np.deg2rad(_SENSORS["film_h2_deg_from_leading_edge"])
# pad temperatures 3 mm below the babbitt: T1-T3 5 deg from the leading edge,
# T4-T6 5 deg from the trailing edge, at 9.1, 28.6 and 48.1 mm from the inner
# radius (Heinrichson Fig. 3.1(b))
SENSOR_DEPTH = _SENSORS["temperature_depth"]
SENSOR_RADII = CASE_G["geometry"]["pad_inner_radius"] + np.array(
    _SENSORS["temperature_radii_from_inner"]
)
SENSOR_EDGE = np.deg2rad(_SENSORS["temperature_deg_from_edge"])
PAD_THICKNESS = CASE_G["geometry"]["pad_thickness"]


def case_g_adiabatic(**kwargs):
    args = dict(
        n=0,
        speed=Q_([CASE_G["operating"]["speed_rpm"]], "RPM"),
        axial_load=CASE_G["operating"]["axial_load"],
        pad_inner_radius=Q_(57.15, "mm"),
        pad_outer_radius=Q_(114.3, "mm"),
        pad_arc=Q_(50.0, "deg"),
        n_pads=6,
        lubricant=CASE_G_OIL,
        oil_supply_temperature=Q_(T_SUPPLY_DEGC, "degC"),
        pivot_angle=Q_(30.0, "deg"),
        thermal_type="adiabatic",
        turbulence=False,
        viscosity_model="walther",
    )
    args.update(kwargs)
    return rs.FluidFilmThrustBearing(**args)


def film_at(bearing, radius, theta):
    """Film thickness of pad 0 at ``(radius, theta from the leading edge)``."""
    geo = bearing.geometry
    c = bearing.results.solutions[0].c
    x = radius * np.sin(theta - geo.pivot_angle)
    y = radius * np.cos(theta - geo.pivot_angle) - geo.pivot_radius
    return c[0] + c[1] * x + c[2] * y


def film_on_grid(solution, radius, theta):
    """Film thickness of pad 0 (deflection included), bilinear on the node grid."""
    from scipy.interpolate import RegularGridInterpolator

    f = RegularGridInterpolator(
        (solution.radius, solution.theta), solution.film_thickness[0]
    )
    return float(f([[radius, theta]])[0])


def test_V12_iso_case_g_isothermal():
    """V12-iso: case G isoviscous at the leading-edge temperature (HD-ISO column).

    Heinrichson's isothermal model takes the oil at ``T_le = (T_c + T_in)/2``.
    Observed at 17 x 21: h_min 23.68, h_max 53.28, h1 43.70, h2 26.65 um
    (-0.5, +0.5, +0.2, -2.0 %).
    """
    ref = G_TABLE["HD_ISO_1"]
    T_le = CASE_G["operating"]["leading_edge_temperature_degC"]
    bearing = case_g_adiabatic(
        thermal_type=None, oil_supply_temperature=Q_(T_le, "degC")
    )
    res = bearing.results
    assert bool(res.converged[0])
    sol = res.solutions[0]
    assert abs(sol.h_min / ref["h_min"] - 1.0) < 0.10, sol.h_min
    assert abs(float(np.max(sol.film_thickness)) / ref["h_max"] - 1.0) < 0.10
    h1 = film_at(bearing, SENSOR_RADIUS, SENSOR_H1)
    h2 = film_at(bearing, SENSOR_RADIUS, SENSOR_H2)
    assert abs(h1 / ref["h1"] - 1.0) < 0.15, h1
    assert abs(h2 / ref["h2"] - 1.0) < 0.15, h2
    # the isothermal film is thicker than the adiabatic one (V12a, 19.3 um)
    assert sol.h_min > G_TABLE["2D_THD_1_adiabatic"]["h_min"]


def test_V12a_case_g_adiabatic():
    ref = G_TABLE["2D_THD_1_adiabatic"]
    T_le = CASE_G["operating"]["leading_edge_temperature_degC"]
    bearing = case_g_adiabatic(inlet_temperature=Q_(T_le, "degC"))
    res = bearing.results
    assert bool(res.converged[0])
    sol = res.solutions[0]
    T_max = sol.thermal.T_max - 273.15
    h1 = film_at(bearing, SENSOR_RADIUS, SENSOR_H1)
    h2 = film_at(bearing, SENSOR_RADIUS, SENSOR_H2)
    assert abs(T_max - ref["T_max_degC"]) < 3.0, T_max
    assert abs(sol.h_min / ref["h_min"] - 1.0) < 0.10, sol.h_min
    assert abs(h1 / ref["h1"] - 1.0) < 0.15, h1
    assert abs(h2 / ref["h2"] - 1.0) < 0.15, h2
    # the outer leading corner carries the largest film (h_max 60.2 um in the
    # same column)
    assert abs(float(np.max(sol.film_thickness)) / ref["h_max"] - 1.0) < 0.10
    assert sol.thermal.iterations <= 8


def test_V12a_variant_uniform_inflow_at_50p5():
    """Variant with uniform inflow at 50.5 degC, recorded for comparison.

    Supply at 50.5 degC with no carry-over: the radial inflow is also at
    50.5 degC. Case G has no radial inflow (both radial edges are outflow), so
    the result equals the override set-up.
    """
    T_le = CASE_G["operating"]["leading_edge_temperature_degC"]
    variant = case_g_adiabatic(
        oil_supply_temperature=Q_(T_le, "degC"), hot_oil_lambda=0.0
    )
    override = case_g_adiabatic(inlet_temperature=Q_(T_le, "degC"))
    sv, so = variant.results.solutions[0], override.results.solutions[0]
    assert sv.thermal.pads[0].flows["inner"]["in"] == 0.0
    assert sv.thermal.pads[0].flows["outer"]["in"] == 0.0
    np.testing.assert_allclose(sv.pad_c, so.pad_c, rtol=1e-6)
    np.testing.assert_allclose(sv.thermal.T_max, so.thermal.T_max, atol=0.02)


def _full_feed():
    op = CASE_G["operating"]
    return dict(
        pad_thickness=Q_(PAD_THICKNESS, "m"),
        pad_conductivity=50.0,
        collar_temperature=Q_(op["collar_temperature_degC"], "degC"),
        feed_type="flooded",
        oil_flow_v=Q_(op["oil_flow_L_min"], "L/min"),
        hot_oil_lambda=0.8,
    )


def _sensor_temperatures(bearing):
    """Pad 0 temperatures at T1-T6 (degC)."""
    from ross.bearings.thrust.thermal import pad_conduction

    pad = bearing.results.solutions[0].thermal.pads[0]
    geo = bearing.geometry
    conduction = pad_conduction(geo, PAD_THICKNESS, 50.0)
    radius = np.r_[SENSOR_RADII, SENSOR_RADII]
    theta = np.r_[np.full(3, SENSOR_EDGE), np.full(3, geo.pad_arc - SENSOR_EDGE)]
    return (
        conduction.temperature_at(pad.pad_temperature, radius, theta, SENSOR_DEPTH)
        - 273.15
    )


def test_V12b_case_g_full_thd():
    ref = G_TABLE["3D_THD"]
    bearing = case_g_adiabatic(thermal_type="full", **_full_feed())
    res = bearing.results
    assert bool(res.converged[0])
    sol = res.solutions[0]
    th = sol.thermal
    assert abs(sol.h_min / ref["h_min"] - 1.0) < 0.15, sol.h_min
    assert abs((th.T_max - 273.15) - ref["T_max_degC"]) < 3.0, th.T_max
    assert abs(th.power_loss / ref["power"] - 1.0) < 0.15, th.power_loss
    T = _sensor_temperatures(bearing)
    rise = T - T_SUPPLY_DEGC
    reference = np.array(ref["T_sensors_degC"]) - T_SUPPLY_DEGC
    assert np.all(np.abs(rise / reference - 1.0) < 0.25), rise / reference - 1.0
    # the babbitt is cooler than the hottest film and hotter than the sensors
    assert np.max(T) < th.T_max_pad - 273.15 < th.T_max - 273.15
    # flooded bath: T_supply + P / (rho c_p Q)
    assert (
        abs(th.bath_temperature - (313.15 + th.power_loss / (855.0 * 2090.0 * 2.5e-4)))
        < 1e-6
    )
    assert th.iterations <= 10


def _case_g_tehd(inlet_profile):
    return case_g_adiabatic(
        thermal_type="full",
        deform_type="mechanical_thermal",
        inlet_profile=inlet_profile,
        **_full_feed(),
    )


@pytest.fixture(scope="module")
def case_g_tehd():
    # Heinrichson's leading-edge inflow (thesis eq. 2.26): hot at the collar,
    # colder at the pad, the mixing-cup mean at the carry-over mix
    return _case_g_tehd("parabolic")


def _sensor_rises(bearing):
    return _sensor_temperatures(bearing) - T_SUPPLY_DEGC


def test_V12c_case_g_tehd(case_g_tehd):
    ref = G_TABLE["3D_TEHD"]
    measured_ref = G_TABLE["measured"]
    bearing = case_g_tehd
    res = bearing.results
    assert bool(res.converged[0])
    sol = res.solutions[0]
    th = sol.thermal
    # model columns (3D-TEHD)
    assert abs(sol.h_min / ref["h_min"] - 1.0) < 0.10, sol.h_min
    assert abs((th.T_max_pad - 273.15) - ref["T_max_babbitt_degC"]) < 3.0, th.T_max_pad
    assert abs(th.power_loss / ref["power"] - 1.0) < 0.10, th.power_loss
    # measured films at the sensor positions of Fig. 3.1(a)
    h1 = film_on_grid(sol, SENSOR_RADIUS, SENSOR_H1)
    h2 = film_on_grid(sol, SENSOR_RADIUS, SENSOR_H2)
    assert abs(h1 / measured_ref["h1"] - 1.0) < 0.25, h1
    assert abs(h2 - measured_ref["h2"]) < 0.20 * measured_ref["h2"] + 1.5e-6, h2
    # the deflection crowns the pad: thicker films than the rigid THD point
    # (V12b: h_min 18.56, h_max 42.2 um at the default mesh)
    assert sol.h_min > 18.6e-6 and float(np.max(sol.film_thickness)) > 50e-6
    # T1-T6 rises above the supply within 20 % of the measurements
    # (+2.8, -5.0, +8.6, -4.3, -15.2, -8.1 % at 17 x 21)
    rise = _sensor_rises(bearing)
    measured = np.array(measured_ref["T_sensors_degC"]) - T_SUPPLY_DEGC
    model = np.array(ref["T_sensors_degC"]) - T_SUPPLY_DEGC
    print(
        "V12c rise / measured - 1:",
        np.round(rise / measured - 1.0, 3).tolist(),
        "rise / 3D-TEHD - 1:",
        np.round(rise / model - 1.0, 3).tolist(),
    )
    assert np.all(np.abs(rise / measured - 1.0) < 0.20), rise / measured - 1.0
    # the deflection is the fixed point of the pressure and the pad temperature
    from ross.bearings.thrust.plate import pad_plate
    from ross.bearings.thrust.thermal import pad_conduction

    plate = pad_plate(bearing.geometry, bearing.plate_options)
    delta = plate.deflection(
        pressure=bearing.geometry.mesh.from_grid(sol.pressure[0]),
        pad_temperature=th.pads[0].pad_temperature,
        depth=pad_conduction(bearing.geometry, PAD_THICKNESS, 50.0).depth,
    )
    assert np.max(np.abs(sol.deflection[0] - delta)) < 1e-5 * sol.c[0]
    assert th.iterations <= 12


def test_V12c_variant_uniform_inlet_recorded():
    """V12c with the cross-film-uniform inlet of V12b, recorded for information.

    Same mixing-cup inlet temperature, but the pad side of the leading edge
    sees it instead of Heinrichson's colder pad-side value: the leading-edge
    sensors run about 1.5-2 K warmer, T3 is +27 %.
    """
    ref = G_TABLE["3D_TEHD"]
    bearing = _case_g_tehd("uniform")
    assert bool(bearing.results.converged[0])
    rise = _sensor_rises(bearing)
    measured = np.array(G_TABLE["measured"]["T_sensors_degC"]) - T_SUPPLY_DEGC
    error = rise / measured - 1.0
    assert np.all(np.abs(error[[0, 1, 3, 4, 5]]) < 0.20), error
    assert 0.20 < error[2] < 0.30, error
    # the model columns hold with either inlet profile
    sol = bearing.results.solutions[0]
    assert abs(sol.h_min / ref["h_min"] - 1.0) < 0.10, sol.h_min
    assert abs(sol.thermal.power_loss / ref["power"] - 1.0) < 0.10


def test_V14_thrustpad_example_legacy_assumptions():
    legacy = json.loads((DATA / "thrust_pad_legacy.json").read_text())["n40"]
    bearing = rs.FluidFilmThrustBearing(
        n=0,
        speed=Q_([90.0], "RPM"),
        axial_load=13.32e6,
        pad_inner_radius=Q_(1150, "mm"),
        pad_outer_radius=Q_(1725, "mm"),
        pad_arc=Q_(26, "deg"),
        n_pads=12,
        lubricant="ISOVG68",
        oil_supply_temperature=Q_(40, "degC"),
        pivot_radius=Q_(1442.5, "mm"),
        pivot_angle=Q_(15, "deg"),
        thermal_type="adiabatic",
        turbulence=False,
        viscosity_model="exponential",
        hot_oil_lambda=0.0,
    )
    res = bearing.results
    assert bool(res.converged[0])
    sol = res.solutions[0]
    K, _ = bearing.coefficients(res.speed[0], frozen_tilt=True)
    assert abs(sol.h_pivot / legacy["h_pivot"] - 1.0) < 0.05
    assert abs(sol.h_min / legacy["h_min"] - 1.0) < 0.05
    assert abs((sol.thermal.T_max - 273.15) / legacy["T_max_degC"] - 1.0) < 0.05
    assert abs(K[0, 0] / legacy["kzz"] - 1.0) < 0.10
    # inlet = supply (no carry-over)
    assert sol.thermal.inlet_temperature[0] == pytest.approx(313.15, abs=1e-12)


# --------------------------------------------------------------------- V15


def test_V15_turbulence_trend_case_g():
    """V15: turbulence on and off, case G adiabatic, Re_max about 300 and 900-1170.

    Mikula 1986 (quoted by San Andres 2018) reports laminar films at
    Re = 199-424 and turbulent ones at 908-1166 for a 267 mm bearing. On the
    case G geometry 5500 rpm gives Re_max 293 (every node below
    ``re_laminar = 500``: identical results) and 12000 rpm Re_max 945 laminar /
    1165 turbulent (observed: power x 1.25, h_min +2.1 %, T_max +12.9 K).
    """
    lam_range = LIT["V15"]["Re_laminar_range"]
    turb_range = LIT["V15"]["Re_turbulent_range"]
    out = {}
    for rpm in (5500.0, 12000.0):
        for turbulence in (False, True):
            bearing = case_g_adiabatic(speed=Q_([rpm], "RPM"), turbulence=turbulence)
            assert bool(bearing.results.converged[0])
            out[rpm, turbulence] = bearing
    low_lam, low_turb = out[5500.0, False], out[5500.0, True]
    re_low = float(low_turb.results.operating_table["Re_max"].iloc[0])
    assert lam_range[0] < re_low < lam_range[1], re_low
    s_lam, s_turb = low_lam.results.solutions[0], low_turb.results.solutions[0]
    assert np.array_equal(s_lam.pad_c, s_turb.pad_c)
    assert np.array_equal(s_lam.pad_K3, s_turb.pad_K3)
    assert s_lam.thermal.power_loss == s_turb.thermal.power_loss

    high_lam, high_turb = out[12000.0, False], out[12000.0, True]
    re_high = float(high_turb.results.operating_table["Re_max"].iloc[0])
    assert 900.0 <= re_high <= 1.01 * turb_range[1], re_high
    s_lam, s_turb = high_lam.results.solutions[0], high_turb.results.solutions[0]
    assert s_turb.thermal.power_loss > s_lam.thermal.power_loss
    assert abs(s_turb.h_min / s_lam.h_min - 1.0) < 0.30
    print(
        "V15 power ratio",
        round(s_turb.thermal.power_loss / s_lam.thermal.power_loss, 3),
        "h_min ratio",
        round(s_turb.h_min / s_lam.h_min, 4),
    )


# --------------------------------------------------------------------- V17

CASE_W = LIT["case_W"]
_VG32 = lubricants_dict["ISOVG32"]
# Barbosa's Vogel coefficients are not printed: viscosity from the ROSS ISO VG32
# table points (Walther), the other properties from Barbosa Table 3.1
CASE_W_OIL = {
    "liquid_viscosity1": _VG32["liquid_viscosity1"],
    "temperature1": _VG32["temperature1"],
    "liquid_viscosity2": _VG32["liquid_viscosity2"],
    "temperature2": _VG32["temperature2"],
    "liquid_density": CASE_W["oil"]["liquid_density"],
    "liquid_specific_heat": CASE_W["oil"]["liquid_specific_heat"],
    "liquid_thermal_conductivity": CASE_W["oil"]["liquid_thermal_conductivity"],
}
# Barbosa's (h, alpha_r, alpha_s) = T (c_0, c_x, c_y); (F, M_r, M_s) = T Q
T_BARBOSA = np.diag([1.0, 1.0, -1.0])
W_SPEEDS_RPM = (1000.0, 3000.0)


def case_w(load, speeds_rpm=W_SPEEDS_RPM, **kwargs):
    geo = CASE_W["geometry"]
    args = dict(
        n=0,
        speed=Q_(list(speeds_rpm), "RPM"),
        axial_load=load,
        pad_inner_radius=geo["pad_inner_radius"],
        pad_outer_radius=geo["pad_outer_radius"],
        pad_arc=Q_(geo["pad_arc_deg"], "deg"),
        n_pads=geo["n_pads"],
        lubricant=CASE_W_OIL,
        oil_supply_temperature=Q_(CASE_W["oil"]["bath_temperature_degC"], "degC"),
        pivot_radius=geo["pivot_radius"],
        pivot_angle=Q_(geo["pivot_angle_deg"], "deg"),
        thermal_type="adiabatic",
        turbulence=False,
        hot_oil_lambda=0.0,
        viscosity_model="walther",
    )
    args.update(kwargs)
    return rs.FluidFilmThrustBearing(**args)


@pytest.fixture(scope="module")
def case_w_bearings():
    return {load_kN: case_w(load_kN * 1e3) for load_kN in (10, 20)}


def _barbosa_entries(solution):
    """Our pad-0 state and matrices in Barbosa's order (``case_W.order``)."""
    c = solution.pad_c[0]
    K = T_BARBOSA @ solution.pad_K3[0] @ T_BARBOSA
    C = T_BARBOSA @ solution.pad_C3[0] @ T_BARBOSA
    values = [c[0], c[1], -c[2], *K.ravel(), *C.ravel()]
    return dict(zip(CASE_W["order"], values, strict=True))


def test_V17_case_w_load_convention(case_w_bearings):
    """Barbosa's F_z is the whole-bearing load.

    With F_z / 6 per pad the equilibrium at 20 kN, 3000 rpm reproduces
    h_pivot = 35.28 um (observed 35.64 um, +1.0 %), the tilts, T_max and h_min
    of Barbosa p. 53; reading F_z as the load of each pad gives a film 3.6
    times thinner (9.69 um).
    """
    ref = CASE_W["equilibrium_20kN_3000rpm"]
    bearing = case_w_bearings[20]
    assert bool(bearing.results.converged[1])
    sol = bearing.results.solutions[1]
    ours = _barbosa_entries(sol)
    assert abs(ours["h_pivot"] / ref["h_pivot"] - 1.0) < 0.05, ours["h_pivot"]
    assert abs(ours["alpha_r"] / ref["alpha_r"] - 1.0) < 0.10, ours["alpha_r"]
    assert abs(ours["alpha_s"] / ref["alpha_s"] - 1.0) < 0.10, ours["alpha_s"]
    assert abs((sol.thermal.T_max - 273.15) - ref["T_max_degC"]) < 3.0, (
        sol.thermal.T_max
    )
    assert abs(sol.h_min / ref["h_min"] - 1.0) < 0.10, sol.h_min
    assert abs(sol.p_max / ref["p_max"] - 1.0) < 0.10, sol.p_max
    from ross.bearings.thrust.results import PlausibilityWarning

    # the overloaded reading also runs hot (T_max_film above 500 K)
    with pytest.warns(PlausibilityWarning, match="T_max_film"):
        per_pad = case_w(6 * 20e3, speeds_rpm=(3000.0,))
    h_per_pad = per_pad.results.solutions[0].pad_c[0][0]
    assert h_per_pad / ref["h_pivot"] < 0.5, h_per_pad


@pytest.mark.parametrize("load_kN", [10, 20])
@pytest.mark.parametrize("speed_index", [0, 1])
def test_V17_case_w_pad_coefficients(case_w_bearings, load_kN, speed_index):
    """Per-pad K and D against Barbosa Tables A.1/A.5 (code to code).

    Spec: k_zz, d_zz and the diagonal tilt terms within 25 %, our damping
    symmetric to 1e-10. Observed at 17 x 21: every one of the 21 entries
    (film, tilts, 9 stiffness, 9 damping) within 4.2 % (3.0 % at 33 x 41), so
    all entries are also held to 10 % as a regression bound.
    """
    rpm = W_SPEEDS_RPM[speed_index]
    bearing = case_w_bearings[load_kN]
    assert bool(bearing.results.converged[speed_index])
    sol = bearing.results.solutions[speed_index]
    ref = dict(
        zip(
            CASE_W["order"], CASE_W["tables"][f"{load_kN}kN_{int(rpm)}rpm"], strict=True
        )
    )
    ours = _barbosa_entries(sol)
    deviation = {name: ours[name] / ref[name] - 1.0 for name in ref}
    for name in ("kzz", "dzz", "karar", "kasas", "darar", "dasas"):
        assert abs(deviation[name]) < 0.25, (name, deviation[name])
    assert max(abs(d) for d in deviation.values()) < 0.10, deviation
    C3 = sol.pad_C3[0]
    assert np.max(np.abs(C3 - C3.T)) < 1e-10 * np.max(np.abs(C3))


# --------------------------------------------------------------------- V18

CASE_Z = LIT["case_Z"]
_VG46 = lubricants_dict["ISOVG46"]
CASE_Z_OIL = {
    "liquid_viscosity1": CASE_Z["oil"]["kinematic_viscosity_40degC"]
    * CASE_Z["oil"]["liquid_density"],
    "temperature1": 313.15,
    "liquid_viscosity2": _VG46["liquid_viscosity2"],
    "temperature2": _VG46["temperature2"],
    "liquid_density": CASE_Z["oil"]["liquid_density"],
    "liquid_specific_heat": _VG46["liquid_specific_heat"],
    "liquid_thermal_conductivity": _VG46["liquid_thermal_conductivity"],
}


def case_z(load, rpm):
    geo = CASE_Z["geometry"]
    return rs.FluidFilmThrustBearing(
        n=0,
        speed=Q_([rpm], "RPM"),
        axial_load=load,
        pad_inner_radius=geo["pad_inner_radius"],
        pad_outer_radius=geo["pad_outer_radius"],
        pad_arc=Q_(geo["pad_arc_deg"], "deg"),
        n_pads=geo["n_pads"],
        lubricant=CASE_Z_OIL,
        oil_supply_temperature=Q_(CASE_Z["oil"]["supply_temperature_degC"], "degC"),
        pivot_radius=geo["pivot_radius"],
        pivot_angle=Q_(geo["pivot_angle_deg"], "deg"),
        thermal_type="adiabatic",
        turbulence=False,
        hot_oil_lambda=0.0,
        viscosity_model="walther",
    )


def test_V18_case_z_frequency_trend():
    """Condensed kzz rises and czz falls from w/Omega = 1 to 6 (qualitative).

    Zhang's two computed conditions (32 kN at 100 rpm, 71 kN at 200 rpm) and
    two test conditions (55 kN at 800 rpm, 30 kN at 400 rpm). Observed:
    kzz(6)/kzz(1) = 1.41, czz(6)/czz(1) = 0.83-0.84 at every condition
    (Zhang computed 1.14 / 0.93 in his dimensionless form, measured 1.09 /
    0.91; from 1 to 10 his dimensional values give 1.21 / 0.90 against our
    1.48 / 0.81), and, as Zhang states, the relative change hardly depends
    on speed and load.
    """
    ratios = np.array([1.0, 2.0, 4.0, 6.0, 10.0])
    k_ratio, c_ratio = [], []
    for load, rpm in ((32e3, 100.0), (71e3, 200.0), (55e3, 800.0), (30e3, 400.0)):
        bearing = case_z(load, rpm)
        assert bool(bearing.results.converged[0])
        speed = float(bearing.results.speed[0])
        K, C = bearing.coefficients(speed, frequency=ratios * speed)
        kzz, czz = K[:, 0, 0], C[:, 0, 0]
        assert np.all(np.diff(kzz) > 0.0), kzz
        assert np.all(np.diff(czz) < 0.0), czz
        k_ratio.append(kzz[3] / kzz[0])
        c_ratio.append(czz[3] / czz[0])
    k_ratio, c_ratio = np.array(k_ratio), np.array(c_ratio)
    print(
        "V18 kzz(6)/kzz(1):",
        np.round(k_ratio, 4).tolist(),
        "czz(6)/czz(1):",
        np.round(c_ratio, 4).tolist(),
    )
    assert np.all(k_ratio > 1.0) and np.all(c_ratio < 1.0)
    # the relative change is nearly the same at every speed and load
    assert np.ptp(k_ratio) < 0.05 * np.mean(k_ratio)
    assert np.ptp(c_ratio) < 0.05 * np.mean(c_ratio)
