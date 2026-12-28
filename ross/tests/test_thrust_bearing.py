"""Tests of the fluid-film thrust bearing (``ross.bearings.thrust``).

Isoviscous, laminar, rigid point-pivoted tilting pads: 1-D pivoted slider,
isoviscous ThrustPad example, input validation and iteration caps, units,
coefficient tables and the axial rotor mode; collar kinematics and rotation
signs against the shaft element, all-pads bordered Newton, misalignment,
imposed collar position and load direction; film profiles, fixed pads, line
pivots; lubricant properties, carry-over mixing, flows, power, dissipation,
and the adiabatic, resolved-film and full thermal models with direct and
flooded feed; Rotor and MultiRotor integration.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

import ross as rs
from ross.bearings.film.condense import condense, condense_limit, condense_static
from ross.bearings.film.loops import ConvergenceWarning, Tolerances
from ross.bearings.film.lubricant import Lubricant
from ross.bearings.thrust import equilibrium as eq_module
from ross.bearings.thrust.equilibrium import (
    BorderedJacobian,
    bordered_solve,
    collar_equilibrium,
    pad_equilibrium,
    pitch_fallback,
)
from ross.bearings.thrust.geometry import S_ALPHA, S_BETA, ThrustPadGeometry
from ross.bearings.thrust import solver as solver_module
from ross.bearings.thrust.solver import (
    OperatingConditions,
    ThrustModel,
    ThrustSolver,
)
from ross.units import Q_, check_units

# ---------------------------------------------------------------------------
# reference data
# ---------------------------------------------------------------------------

# 1-D pivoted slider S1 (analytical / high-resolution reference):
# L = 0.10 m, mu = 0.030 Pa s, U = 20 m/s, pivot at 0.6 L, h_pivot = 40 um,
# quantities per metre of width.
SLIDER = {
    "L": 0.10,
    "mu": 0.030,
    "U": 20.0,
    "xp": 0.6,
    "h_pivot": 40e-6,
    "alpha": 0.00041483738121982934,
    "W": 1674372.462068766,
    "K": [
        [126117862669.60844, -4088231885.4954643],
        [-431281897.43551385, 41585200.19614346],
    ],
    "C_zz": 403621403.92105794,
    "C_aa": 69530.8673485383,
    "Ip": 0.021980000000000003,
    "reduced": [
        (0.0, 83718634184.07703, 474513334.6462637),
        (50.0, 84012852659.45523, 474021491.4618258),
        (200.0, 87982403836.8154, 467385617.5924484),
        (1000.0, 114950081875.92384, 422303918.9253812),
        (5000.0, 125527451912.69402, 404621795.5757184),
        (20000.0, 126087979695.24803, 403684764.28579855),
    ],
}

# V7: ThrustPad example made isoviscous (ISO VG68 at 40 degC, 0.0570722 Pa s),
# 121 x 121 uniform reference. The roll is c_y (= -a_s of the legacy ThrustPad
# notation, where a_s = -2.4976e-5).
V7 = {
    "h_pivot": 133.86e-6,
    "pitch": -1.2366e-4,
    "roll": 2.4976e-5,
    "kzz_frozen": 3.0196e11,
    "kzz": 2.162e11,
    "czz": 2.037e10,
}

CASE_G_OIL = {
    "liquid_viscosity1": 0.039,
    "temperature1": 313.15,
    "liquid_viscosity2": 0.0054,
    "temperature2": 373.15,
    "liquid_density": 855.0,
}


def thrustpad_example_iso(**kwargs):
    """ThrustPad example geometry, isoviscous (viscosity at 40 degC)."""
    args = dict(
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
        thermal_type=None,
        turbulence=False,
    )
    args.update(kwargs)
    return rs.FluidFilmThrustBearing(**args)


def case_g(**kwargs):
    """Case G geometry, isoviscous, small mesh."""
    args = dict(
        n=0,
        speed=Q_([1500.0], "RPM"),
        axial_load=52265.0,
        pad_inner_radius=0.05715,
        pad_outer_radius=0.1143,
        pad_arc=np.deg2rad(50.0),
        n_pads=6,
        lubricant=CASE_G_OIL,
        oil_supply_temperature=313.15,
        thermal_type=None,
        turbulence=False,
        n_radial=11,
        n_theta=13,
    )
    args.update(kwargs)
    return rs.FluidFilmThrustBearing(**args)


# ---------------------------------------------------------------------------
# V6: 1-D pivoted slider as a polar strip with natural radial edges
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def slider_solution():
    R, width = 100.0, 0.002
    L, mu, U = SLIDER["L"], SLIDER["mu"], SLIDER["U"]
    # a narrow strip with natural radial edges has (almost) no roll stiffness,
    # so the pad pitches about a radial line, as the 1-D reference
    geo = ThrustPadGeometry(
        R - width / 2,
        R + width / 2,
        L / R,
        1,
        R,
        SLIDER["xp"] * L / R,
        pivot_type="line",
        n_radial=3,
        n_theta=41,
    )
    oil = Lubricant(mu, 313.15, mu, 373.15, 870.0, "exponential")
    op = OperatingConditions(U / R, SLIDER["W"] * width, 313.15)
    model = ThrustModel(
        oil, boundary={"inner": None, "outer": None, "leading": 0.0, "trailing": 0.0}
    )
    sol = ThrustSolver(geo, op, model).solve()
    assert sol.converged
    return sol, width


def test_V6_slider_equilibrium(slider_solution):
    sol, width = slider_solution
    assert_allclose(sol.forces[0] / width, SLIDER["W"], rtol=1e-8)
    assert_allclose(sol.h_pivot, SLIDER["h_pivot"], rtol=5e-3)
    assert_allclose(-sol.pitch, SLIDER["alpha"], rtol=5e-3)
    assert sol.roll == 0.0


def test_V6_slider_fluid_coefficients(slider_solution):
    sol, width = slider_solution
    # reference coordinates (z, alpha): h = h_p + z + alpha (x_p - x), moments
    # opening the leading edge, K = -dF/dq; ours c = (c_0, c_x), c_x = -alpha
    T = np.diag([1.0, -1.0])
    K = T @ sol.K3[:2, :2] @ T / width
    C = T @ sol.C3[:2, :2] @ T / width
    assert_allclose(K, SLIDER["K"], rtol=5e-3)
    assert_allclose([C[0, 0], C[1, 1]], [SLIDER["C_zz"], SLIDER["C_aa"]], rtol=5e-3)
    # flat pad: the Couette and squeeze pressures are proportional, so
    # C_zz = 2 W / (U alpha) and C_za = 0 (up to the strip curvature)
    alpha = -sol.pitch
    assert_allclose(
        sol.C3[0, 0], 2.0 * sol.forces[0] / (SLIDER["U"] * alpha), rtol=5e-3
    )
    ratio = abs(sol.C3[0, 1]) / np.sqrt(sol.C3[0, 0] * sol.C3[1, 1])
    print(f"V6 |C_za| / sqrt(C_zz C_aa) = {ratio:.3e}")
    assert ratio < 1e-5


def test_V6_slider_reduced_axial(slider_solution):
    sol, width = slider_solution
    K5, C5, M5 = sol.pad_matrices()  # on [z, alpha, beta, a]
    M5[3, 3] = SLIDER["Ip"] * width  # pad pitch inertia of the reference
    w = np.array([r[0] for r in SLIDER["reduced"]])
    Kw, Cw = condense(K5, C5, M5, 3, w)
    assert_allclose(Kw[:, 0, 0] / width, [r[1] for r in SLIDER["reduced"]], rtol=5e-3)
    assert_allclose(Cw[:, 0, 0] / width, [r[2] for r in SLIDER["reduced"]], rtol=5e-3)


# ---------------------------------------------------------------------------
# V7: ThrustPad example, isoviscous
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def thrustpad_iso():
    return thrustpad_example_iso()


def test_V7_thrustpad_example_equilibrium(thrustpad_iso):
    res = thrustpad_iso.results
    assert res.converged.all()
    assert_allclose(res.h_pivot[0], V7["h_pivot"], rtol=5e-3)
    assert_allclose(res.pitch[0], V7["pitch"], rtol=1e-2)
    # the roll at the default 17 x 21 graded mesh is 1.5 % off (theta
    # resolution); 1 % holds from 25 x 31 (next test)
    assert_allclose(res.roll[0], V7["roll"], rtol=2e-2)


def test_V7_thrustpad_example_roll_refined():
    bearing = thrustpad_example_iso(n_radial=25, n_theta=31)
    assert_allclose(bearing.results.roll[0], V7["roll"], rtol=1e-2)
    assert_allclose(bearing.results.h_pivot[0], V7["h_pivot"], rtol=5e-3)
    assert_allclose(bearing.results.pitch[0], V7["pitch"], rtol=1e-2)


def test_V7_thrustpad_example_coefficients(thrustpad_iso):
    omega = thrustpad_iso.speed[0]
    Kf, Cf = thrustpad_iso.coefficients(omega, frozen_tilt=True)
    K, C = thrustpad_iso.coefficients(omega)
    assert_allclose(Kf[0, 0], V7["kzz_frozen"], rtol=1e-2)
    assert_allclose(K[0, 0], V7["kzz"], rtol=1e-2)
    assert_allclose(C[0, 0], V7["czz"], rtol=1e-2)
    # the element table holds the synchronous condensed values
    assert_allclose(thrustpad_iso.kzz[0], K[0, 0], rtol=1e-14)
    assert_allclose(thrustpad_iso.czz[0], C[0, 0], rtol=1e-14)


# ---------------------------------------------------------------------------
# equilibrium details
# ---------------------------------------------------------------------------


def test_equilibrium_meets_tolerances_and_coefficients_are_final(thrustpad_iso):
    sol = thrustpad_iso.results.solutions[0]
    geo = thrustpad_iso.geometry
    W_pad = thrustpad_iso.axial_load[0] / geo.n_pads
    assert abs(sol.forces[0] / W_pad - 1.0) < 1e-8
    assert np.all(np.abs(sol.forces[1:]) / (W_pad * geo.pad_length) < 1e-8)
    assert sol.newton_iterations <= 8
    # K3 is the perturbation of the converged state (B18), not of an iterate
    solver = ThrustSolver(geo, sol.operating, thrustpad_iso.model)
    from ross.bearings.film.perturb import perturbation

    rs_sol = solver.problem.solve(geo.film_thickness(sol.c), sol.viscosity)
    pert = perturbation(solver.problem, rs_sol, geo.basis, geo.load_vectors)
    assert_allclose(
        sol.K3, pert.stiffness, rtol=1e-12, atol=1e-12 * np.abs(sol.K3).max()
    )
    assert_allclose(sol.C3, pert.damping, rtol=1e-12, atol=1e-12 * np.abs(sol.C3).max())


def test_minimum_film_is_exact():
    geo = ThrustPadGeometry(0.05, 0.1, np.deg2rad(60.0), 4, n_radial=3, n_theta=3)
    r = np.linspace(geo.inner_radius, geo.outer_radius, 401)
    t = np.linspace(0.0, geo.pad_arc, 2001)
    R, T = np.meshgrid(r, t)
    x = R * np.sin(T - geo.pivot_angle)
    y = R * np.cos(T - geo.pivot_angle) - geo.pivot_radius
    rng = np.random.default_rng(3)
    cases = [
        np.array([1e-4, -5e-4, 2e-4]),
        np.array([1e-4, 0.0, 3e-3]),
    ]  # second: interior
    cases += [np.array([1e-4, *rng.normal(scale=1e-3, size=2)]) for _ in range(20)]
    for c in cases:
        brute = (c[0] + c[1] * x + c[2] * y).min()
        assert geo.minimum_film(c) <= brute + 1e-15
        assert abs(geo.minimum_film(c) - brute) < 1e-9


def test_pitch_fallback_recovers_the_equilibrium_pitch(thrustpad_iso):
    sol = thrustpad_iso.results.solutions[0]
    geo = thrustpad_iso.geometry
    solver = ThrustSolver(geo, sol.operating, thrustpad_iso.model)

    def moment(c):
        p = solver.problem.solve(geo.film_thickness(c), sol.viscosity).p
        return geo.load_vectors[:, 1] @ p

    start = sol.c.copy()
    start[1] *= 0.3
    c, record = pitch_fallback(moment, geo, start)
    assert record.converged and record.name == "pitch_fallback"
    assert_allclose(c[1], sol.c[1], rtol=1e-8)


def test_line_search_failure_runs_the_pitch_fallback(monkeypatch, thrustpad_iso):
    sol = thrustpad_iso.results.solutions[0]
    geo = thrustpad_iso.geometry
    solver = ThrustSolver(geo, sol.operating, thrustpad_iso.model)
    real = eq_module.damped_newton
    calls = []

    def failing_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            res = real(*args, **{**kwargs, "max_iterations": 1})
            res.record.reason = "line_search"
            res.record.converged = False
            return res
        return real(*args, **kwargs)

    monkeypatch.setattr(eq_module, "damped_newton", failing_once)
    W_pad = sol.operating.axial_load / geo.n_pads
    start = solver.initial_guess()
    result = pad_equilibrium(solver.problem, geo, sol.viscosity, W_pad, start)
    names = [r.name for r in result.records]
    assert names[:3] == ["newton", "pitch_fallback", "newton"]
    assert result.fallback_used and result.converged
    assert_allclose(result.c, sol.c, rtol=1e-6)


def test_ambient_pressure_carries_no_load():
    # B14: with every edge at the housing pressure and no cavitation, the
    # gauge pressure above ambient (hence the equilibrium) is unchanged
    base = case_g()
    pa = 2e5
    shifted = case_g(
        housing_pressure=pa,
        inner_pressure=pa,
        groove_pressure=pa,
        cavitation_pressure=pa,
    )
    s0, s1 = base.results.solutions[0], shifted.results.solutions[0]
    assert s0.cavitated_fraction == 0.0
    assert_allclose(s1.c, s0.c, rtol=1e-9)
    assert_allclose(s1.p_max - pa, s0.p_max, rtol=1e-9)


# ---------------------------------------------------------------------------
# input validation and iteration caps
# ---------------------------------------------------------------------------


def test_TP1_isoviscous_speed_list_terminates():
    bearing = thrustpad_example_iso(speed=Q_([60.0, 90.0, 120.0], "RPM"))
    res = bearing.results
    assert res.converged.all()
    assert np.all(res.iterations <= 8)
    # the film grows with speed (isoviscous scaling h ~ sqrt(omega))
    assert np.all(np.diff(res.h_pivot) > 0.0)
    assert_allclose(res.h_pivot[1], V7["h_pivot"], rtol=5e-3)
    assert bearing.kzz_interpolated.kind == "speed"


def test_iteration_cap_warns_and_flags():
    with pytest.warns(ConvergenceWarning):
        bearing = case_g(tolerances=Tolerances(newton_max_iterations=1))
    sol = bearing.results.solutions[0]
    assert not sol.converged
    assert sol.reason == "max_iterations"
    assert sol.newton_iterations == 1
    assert bool(bearing.results.converged[0]) is False


@pytest.mark.parametrize("speed", [[0.0], [-10.0], [100.0, 0.0]])
def test_nonpositive_speed_is_rejected(speed):
    with pytest.raises(ValueError, match="speeds must be positive"):
        case_g(speed=speed)


def test_unsorted_speeds_are_sorted_with_a_warning():
    with pytest.warns(UserWarning, match="ascending"):
        bearing = case_g(speed=[200.0, 100.0], axial_load=[30e3, 50e3])
    assert bearing.speed.tolist() == [100.0, 200.0]
    assert bearing.axial_load.tolist() == [50e3, 30e3]  # loads follow their speeds
    ref = case_g(speed=[100.0], axial_load=50e3)
    assert_allclose(bearing.kzz[0], ref.kzz[0], rtol=1e-8)


def test_load_per_speed_and_load_validation():
    bearing = case_g(speed=[100.0, 150.0], axial_load=[40e3, 50e3])  # TP-4
    assert bearing.results.converged.all()
    assert_allclose(
        [s.forces[0] * 6 for s in bearing.results.solutions], [40e3, 50e3], rtol=1e-8
    )
    with pytest.raises(ValueError, match="one value per speed"):
        case_g(speed=[100.0, 150.0], axial_load=[1e3, 2e3, 3e3])
    with pytest.raises(ValueError, match="positive"):
        case_g(axial_load=-1.0)
    with pytest.raises(ValueError, match="distinct"):
        case_g(speed=[100.0, 100.0])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(pivot_radius=0.05), "pivot_radius"),
        (dict(pivot_radius=0.2), "pivot_radius"),
        (dict(pivot_angle=np.deg2rad(55.0)), "pivot_angle"),
        (dict(pivot_angle=0.0), "pivot_angle"),
        (dict(oil_supply_temperature=40.0), "200 K"),
        (dict(n_pads=8), "do not fit"),
        (dict(pad_inner_radius=0.2), "inner < outer"),
        (dict(cavitation_pressure=1e3), "cavitation_pressure"),
        (dict(load_direction=0), "load_direction"),
        (dict(pad_type="sliding"), r"pad_type must be one of \['tilting', 'fixed'\]"),
        (dict(thermal_type="isothermal"), "thermal_type must be one of"),
        (dict(viscosity_model="vogel"), "viscosity_model must be one of"),
        (dict(feed_type="flooded"), "requires oil_flow_v"),
        (dict(inlet_temperature=[320.0, 330.0]), "one value per pad"),
        (dict(deform_type="mechanical_thermal"), 'requires thermal_type="full"'),
        (dict(collar_temperature="no_heat_flux"), 'requires thermal_type="full"'),
        (dict(pivot_sphere_radius=0.02, pivot_seat_radius=0.01), "pivot_seat_radius"),
        (dict(frequency=[10.0, 5.0]), "strictly increasing"),
    ],
)
def test_invalid_inputs_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        case_g(**kwargs)


def test_n_jobs_is_validated():
    for bad in (0, -2):
        with pytest.raises(ValueError, match="n_jobs"):
            case_g(n_jobs=bad)
    for bad in (1.5, True, "2"):
        with pytest.raises(TypeError, match="n_jobs"):
            case_g(n_jobs=bad)


def test_pint_quantities_give_si_values():
    bearing = case_g(
        speed=Q_([1500.0], "RPM"),
        axial_load=Q_(52.265, "kN"),
        pad_inner_radius=Q_(57.15, "mm"),
        pad_outer_radius=Q_(11.43, "cm"),
        pad_arc=Q_(50.0, "deg"),
        oil_supply_temperature=Q_(40.0, "degC"),
        frequency=Q_([0.0, 750.0, 1500.0], "RPM"),
        first_pad_angle=Q_(10.0, "deg"),
        pivot_radius=Q_(85.725, "mm"),
        pivot_angle=Q_(30.0, "deg"),
        pivot_sphere_radius=Q_(20.0, "mm"),
        pivot_seat_radius=Q_(25.0, "mm"),
        pivot_E=Q_(200.0, "GPa"),
        pivot_patch_radius=Q_(3.0, "mm"),
        pad_thickness=Q_(28.6, "mm"),
        pad_density=Q_(7.8, "g/cm**3"),
        pad_E=Q_(210.0, "GPa"),
        pad_conductivity=Q_(45.0, "W/(m*K)"),
        pad_expansion=Q_(1.2e-5, "1/K"),
        collar_misalignment_angle=Q_([0.0, 0.0], "deg"),
        film_thickness=Q_(50.0, "um"),
        inlet_temperature=Q_(50.5, "degC"),
        oil_flow_v=Q_(15.0, "L/min"),
        collar_temperature=Q_(61.0, "degC"),
        pad_convection=Q_(0.1, "kW/(m**2*K)"),
        housing_pressure=Q_(1.0, "bar"),
        inner_pressure=Q_(0.5, "bar"),
        groove_pressure=Q_(0.5, "bar"),
        cavitation_pressure=Q_(-0.2, "bar"),
    )
    expected = {
        "axial_load": [52265.0],
        "pad_inner_radius": 0.05715,
        "pad_outer_radius": 0.1143,
        "pad_arc": np.deg2rad(50.0),
        "oil_supply_temperature": 313.15,
        "first_pad_angle": np.deg2rad(10.0),
        "pivot_radius": 0.085725,
        "pivot_angle": np.deg2rad(30.0),
        "pivot_sphere_radius": 0.02,
        "pivot_seat_radius": 0.025,
        "pivot_E": 200e9,
        "pivot_patch_radius": 0.003,
        "pad_thickness": 0.0286,
        "pad_density": 7800.0,
        "pad_E": 210e9,
        "pad_conductivity": 45.0,
        "pad_expansion": 1.2e-5,
        "collar_misalignment_angle": (0.0, 0.0),
        "film_thickness": 50e-6,
        "inlet_temperature": 323.65,
        "oil_flow_v": 2.5e-4,
        "collar_temperature": 334.15,
        "pad_convection": 100.0,
        "housing_pressure": 1e5,
        "inner_pressure": 5e4,
        "groove_pressure": 5e4,
        "cavitation_pressure": -2e4,
    }
    for name, value in expected.items():
        assert_allclose(
            np.asarray(getattr(bearing, name), dtype=float),
            value,
            rtol=1e-12,
            err_msg=name,
        )
    assert_allclose(bearing.speed, [1500.0 * np.pi / 30.0], rtol=1e-12)
    assert_allclose(
        bearing.frequency,
        [0.0, 750.0 * np.pi / 30.0, 1500.0 * np.pi / 30.0],
        rtol=1e-12,
    )
    assert bearing.results.converged.all()
    # strings and plain numbers pass through check_units unchanged
    assert bearing.collar_temperature != "averaged_film_temperature"
    plain = case_g(load_direction=-1, collar_temperature="averaged_film_temperature")
    assert plain.load_direction == -1
    assert plain.collar_temperature == "averaged_film_temperature"
    # pivot_stiffness resolves to N/m
    assert case_g(pivot_stiffness=Q_(1.0, "MN/mm")).pivot_stiffness == pytest.approx(
        1e9, rel=1e-12
    )


def test_argument_names_resolve_to_the_intended_units():
    @check_units
    def probe(
        pivot_stiffness=None,
        pivot_sphere_radius=None,
        re_laminar=None,
        hot_oil_lambda=None,
        mesh_grading=None,
    ):
        return (
            pivot_stiffness,
            pivot_sphere_radius,
            re_laminar,
            hot_oil_lambda,
            mesh_grading,
        )

    out = probe(
        pivot_stiffness=Q_(1.0, "kN/mm"),
        pivot_sphere_radius=Q_(1.0, "cm"),
        re_laminar=500.0,
        hot_oil_lambda=0.8,
        mesh_grading=0.5,
    )
    assert_allclose(out, [1e6, 0.01, 500.0, 0.8, 0.5])


# ---------------------------------------------------------------------------
# coefficient tables
# ---------------------------------------------------------------------------


def test_2d_table_matches_the_condensation_and_the_1d_table():
    omega = 1500.0 * np.pi / 30.0
    freq = np.array([0.0, 0.5, 1.0, 2.0, 10.0]) * omega
    b2 = case_g(frequency=freq)
    b1 = case_g()
    assert b2.kzz_interpolated.kind == "grid"
    assert np.shape(b2.kzz) == (1, freq.size)
    K, C = b2.coefficients(omega, frequency=freq)
    assert_allclose(np.asarray(b2.kzz)[0], K[:, 0, 0], rtol=1e-14)
    assert_allclose(np.asarray(b2.czz)[0], C[:, 0, 0], rtol=1e-14)
    # synchronous column of the 2-D table = 1-D table
    assert_allclose(np.asarray(b2.kzz)[0, 2], b1.kzz[0], rtol=1e-12)
    assert_allclose(np.asarray(b2.czz)[0, 2], b1.czz[0], rtol=1e-12)
    # w = 0 by the closed form, and the w -> infinity limit
    sol = b2.results.solutions[0]
    K5, C5, _ = sol.pad_matrices()  # every pad has the same z column of G_k
    K0, C0 = condense_static(K5, C5, 3)
    assert_allclose([K[0, 0, 0], C[0, 0, 0]], [6 * K0[0, 0], 6 * C0[0, 0]], rtol=1e-12)
    Kh, Ch = b2.coefficients(omega, frequency=1e8 * omega)
    Ki, Ci = condense_limit(K5, C5, None, 3)
    assert_allclose([Kh[0, 0], Ch[0, 0]], [6 * Ki[0, 0], 6 * Ci[0, 0]], rtol=1e-6)
    # condensed stiffness rises and damping falls with the whirl (§2.2)
    assert np.all(np.diff(K[:, 0, 0]) > 0.0) and np.all(np.diff(C[:, 0, 0]) < 0.0)


def test_frozen_tilt_is_the_collar_block():
    b = case_g()
    sol = b.results.solutions[0]
    Kf, Cf = b.coefficients(b.speed[0], frozen_tilt=True)
    assert_allclose(Kf[0, 0], 6 * sol.K3[0, 0], rtol=1e-15)
    assert_allclose(Cf[0, 0], 6 * sol.C3[0, 0], rtol=1e-15)
    Kfa, _ = b.coefficients(b.speed[0], frequency=[1.0, 2.0], frozen_tilt=True)
    assert Kfa.shape == (2, 3, 3) and np.all(Kfa == Kf)
    with pytest.raises(ValueError, match="not solved"):
        b.coefficients(1.0)


@pytest.mark.parametrize("k_p", [5e8, 5e7])
def test_frozen_tilt_keeps_a_flexible_pivot_in_series(k_p):
    # freezing the tilts must not drop the pivot spring; each pad is its film
    # (z block) in series with k_p
    b = case_g(pivot_stiffness=k_p, collar_misalignment_angle=(1e-5, 0.0))
    res = b.results
    sol = res.solutions[0]
    w = b.speed[0]
    Kf, Cf = b.coefficients(w, frozen_tilt=True)
    Ks, Cs = sol.coefficients(frozen_tilt=True)
    assert_allclose(Kf, Ks, rtol=1e-12, atol=1e-12 * abs(Ks).max())
    assert_allclose(Cf, Cs, rtol=1e-12, atol=1e-12 * abs(Cs).max())
    # z: sum over pads of (k_f + i w c_f) in series with k_p (a pad's z and
    # pivot coordinates see the same film coefficients a = G^T K3 G)
    z = 0.0
    for k in range(b.n_pads):
        K5, C5, _ = sol.pad_matrices(k)
        film = K5[0, 0] + 1j * w * C5[0, 0]
        z += film * k_p / (film + k_p)
    assert_allclose([Kf[0, 0], Cf[0, 0]], [z.real, z.imag / w], rtol=1e-10)
    # softer than the film alone, and of the order of the full condensation
    assert Kf[0, 0] < sum(sol.pad_matrices(k)[0][0, 0] for k in range(6))
    K, _ = b.coefficients(w)
    assert abs(Kf[0, 0] / K[0, 0] - 1.0) < 0.5
    # over a frequency axis the frozen values now depend on the frequency
    Kfa, _ = b.coefficients(w, frequency=[0.0, w], frozen_tilt=True)
    assert_allclose(Kfa[1], Kf, rtol=1e-12, atol=1e-12 * abs(Kf).max())
    assert Kfa[0, 0, 0] != Kfa[1, 0, 0]


def test_load_direction_keeps_the_axial_coefficients():
    b1, b2 = case_g(), case_g(load_direction=-1)
    assert_allclose(b2.kzz, b1.kzz, rtol=1e-14)
    assert_allclose(b2.czz, b1.czz, rtol=1e-14)


def test_run_operating_point_and_save(tmp_path):
    b = case_g(speed=[100.0, 200.0])
    res = b.run_operating_point(Q_(150.0, "rad/s"), axial_load=Q_(50.0, "kN"))
    sol = res.solutions[0]
    assert sol.converged and sol.speed == 150.0
    assert_allclose(sol.forces[0] * 6, 50e3, rtol=1e-8)
    assert b.results.speed.tolist() == [100.0, 200.0]  # tables unchanged
    file = tmp_path / "thrust.toml"
    b.save(file)
    loaded = rs.BearingElement.load(file)
    assert type(loaded) is rs.BearingElement
    assert_allclose(loaded.kzz, b.kzz, rtol=1e-14)
    assert_allclose(loaded.czz, b.czz, rtol=1e-14)


def test_package_exports():
    assert rs.FluidFilmThrustBearing.__module__ == "ross.bearings.thrust.bearing"
    assert rs.ThrustSolver.__module__ == "ross.bearings.thrust.solver"
    assert callable(rs.thrust_bearing_example)
    # ThrustPad is the tilting-pad configuration of the new element; the
    # legacy module path re-exports it
    assert rs.ThrustPad.__module__ == "ross.bearings.thrust.bearing"
    assert issubclass(rs.ThrustPad, rs.FluidFilmThrustBearing)
    from ross.bearings import thrust, thrust_pad

    assert thrust_pad.ThrustPad is rs.ThrustPad
    assert thrust_pad.thrust_pad_example is rs.thrust_pad_example
    assert thrust_pad.__all__ == ["ThrustPad", "thrust_pad_example"]
    assert sorted(thrust.__all__) == [
        "FixedPadThrust",
        "FluidFilmThrustBearing",
        "ThrustPad",
        "ThrustSolver",
        "fixed_thrust_bearing_example",
        "thrust_bearing_example",
        "thrust_pad_example",
    ]
    assert rs.FixedPadThrust.__module__ == "ross.bearings.thrust.bearing"
    assert callable(rs.fixed_thrust_bearing_example)
    # FilmProfile is importable from the package, not exported to ross
    assert thrust.FilmProfile.__module__ == "ross.bearings.thrust.geometry"
    assert not hasattr(rs, "FilmProfile")


# ---------------------------------------------------------------------------
# rotor: axial mode
# ---------------------------------------------------------------------------


def test_axial_mode_of_a_rigid_rotor():
    """Rigid disk on a short stiff shaft, lateral bearings and the thrust
    bearing at the middle node: the axial natural frequency is
    sqrt(kzz(w) / m_rotor) with kzz condensed at the matched whirl w."""
    omega = 15000.0 * np.pi / 30.0
    freq = np.linspace(0.0, 2.0 * omega, 41)
    thrust = rs.FluidFilmThrustBearing(
        n=1,
        speed=[omega],
        axial_load=5000.0,
        pad_inner_radius=0.05715,
        pad_outer_radius=0.1143,
        pad_arc=np.deg2rad(50.0),
        n_pads=6,
        lubricant=CASE_G_OIL,
        oil_supply_temperature=313.15,
        frequency=freq,
        thermal_type=None,
        turbulence=False,
    )
    steel = rs.Material(name="steel_axial_test", rho=7850.0, E=2.1e11, G_s=8.1e10)
    shaft = [
        rs.ShaftElement(L=0.05, idl=0.0, odl=0.15, material=steel) for _ in range(2)
    ]
    EA_L = steel.E * np.pi * 0.15**2 / 4.0 / 0.05
    kzz_max = np.max(thrust.kzz)
    assert EA_L >= 1e3 * kzz_max
    disk = rs.DiskElement(n=2, m=80.0, Id=1.0, Ip=2.0)
    lateral = [rs.BearingElement(n=k, kxx=1e8, cxx=1e3) for k in (0, 2)]
    rotor = rs.Rotor(shaft, [disk], lateral + [thrust])
    with warnings.catch_warnings():
        # the shaft's own axial modes lie above the tabulated whirl range
        warnings.filterwarnings("ignore", message="Extrapolating", category=UserWarning)
        modal = rotor.run_modal(omega, num_modes=24, sparse=False, matched_whirl=True)
    z_dofs = np.arange(2, rotor.ndof, 6)
    found = 0
    for i in range(len(modal.wn)):
        v = modal.evectors[: rotor.ndof, i]
        if (
            np.linalg.norm(v[z_dofs]) / np.linalg.norm(v) < 0.99
            or modal.wd[i] > freq[-1]
        ):
            continue
        found += 1
        whirl = modal.whirl_frequency[i]
        K, _ = thrust.coefficients(omega, frequency=whirl)
        assert_allclose(modal.wn[i], np.sqrt(K[0, 0] / rotor.m), rtol=1e-2)
        # the condensation matters: frozen tilt would give another frequency
        Kf, _ = thrust.coefficients(omega, frozen_tilt=True)
        assert abs(np.sqrt(Kf[0, 0] / rotor.m) / modal.wn[i] - 1.0) > 1e-2
    assert found == 1


# ---------------------------------------------------------------------------
# M2a: rotation signs, collar kinematics, all pads, misalignment, V9
# ---------------------------------------------------------------------------

# 6-pad test bearing of the numerics study (tt_06): case G geometry, 3000 rpm,
# 2 MPa mean pressure, mu = 0.0396 Pa s
TEST_AREA = 0.5 * (0.1143**2 - 0.05715**2) * np.deg2rad(50.0)
TEST_LOAD = 6 * 2e6 * TEST_AREA
TEST_SPEED = 3000.0 * np.pi / 30.0


def test_bearing(**kwargs):
    """The 6-pad test bearing (tt_06), isoviscous, default 17 x 21 mesh."""
    args = dict(
        n=0,
        speed=[TEST_SPEED],
        axial_load=TEST_LOAD,
        pad_inner_radius=0.05715,
        pad_outer_radius=0.1143,
        pad_arc=np.deg2rad(50.0),
        n_pads=6,
        lubricant=Lubricant(0.0396, 313.15, 0.0396, 373.15, 855.0, "exponential"),
        oil_supply_temperature=313.15,
        thermal_type=None,
        turbulence=False,
    )
    args.update(kwargs)
    return rs.FluidFilmThrustBearing(**args)


test_bearing.__test__ = False  # a factory, not a test


def _relative(A, B):
    return np.max(np.abs(np.asarray(A) - np.asarray(B))) / np.max(np.abs(B))


def test_rotation_sign_constants_from_the_shaft_element():
    """Shaft rotations: alpha = -dy/dz, beta = dx/dz, and the collar face moves
    axially by w = z + s_a alpha Y + s_b beta X with s_a = +1, s_b = -1.

    A cantilever clamped by two close stiff pins (nodes 0 and 1) carries a unit
    moment on alpha_4, then on beta_4. From node 1 to the tip the bending moment
    is constant and the shear force zero, so the deflection is exactly quadratic
    and its slope at the tip follows from the nodal displacements alone
    (independently of the rotation DOFs)."""
    steel = rs.Material(name="steel_sign_test", rho=7850.0, E=2.1e11, G_s=8.1e10)
    shaft = [
        rs.ShaftElement(L=0.1, idl=0.0, odl=0.05, material=steel) for _ in range(4)
    ]
    pins = [rs.BearingElement(n=k, kxx=1e13, kyy=1e13, cxx=0.0) for k in (0, 1)]
    rotor = rs.Rotor(shaft, [], pins)
    nd = rotor.number_dof
    assert nd == 6  # x, y, z, alpha, beta, theta
    K = rotor.K(0)
    lateral = np.array([i for i in range(rotor.ndof) if i % nd in (0, 1, 3, 4)])
    tip = 4
    z = np.array([rotor.nodes_pos[n] for n in range(1, tip + 1)])
    X = 0.08 * np.cos(np.linspace(0.0, 2.0 * np.pi, 13))
    Y = 0.08 * np.sin(np.linspace(0.0, 2.0 * np.pi, 13))
    for dof in (3, 4):
        F = np.zeros(rotor.ndof)
        F[nd * tip + dof] = 1.0  # unit moment on alpha_4 (3) or beta_4 (4)
        u = np.zeros(rotor.ndof)
        u[lateral] = np.linalg.solve(K[np.ix_(lateral, lateral)], F[lateral])
        x = u[[nd * n for n in range(1, tip + 1)]]
        y = u[[nd * n + 1 for n in range(1, tip + 1)]]
        dxdz = np.polyval(np.polyder(np.polyfit(z, x, 2)), z[-1])
        dydz = np.polyval(np.polyder(np.polyfit(z, y, 2)), z[-1])
        alpha, beta = u[nd * tip + 3], u[nd * tip + 4]
        if dof == 3:
            # a positive moment about x turns the tip by alpha > 0 and the
            # +z-pointing shaft toward -y: y_tip < 0
            assert (
                alpha > 0.0 and y[-1] < 0.0 and abs(x[-1]) < 1e-12 * abs(y[-1]) + 1e-30
            )
        else:
            # a positive moment about y turns the tip toward +x: x_tip > 0
            assert (
                beta > 0.0 and x[-1] > 0.0 and abs(y[-1]) < 1e-12 * abs(x[-1]) + 1e-30
            )
        assert_allclose(
            [alpha, beta],
            [-dydz, dxdz],
            rtol=1e-9,
            atol=1e-12 * max(abs(alpha), abs(beta)),
        )
        # rigid collar face normal to the deflected axis (pure bending, no
        # shear): w = -(dx/dz) X - (dy/dz) Y, the same field as the thrust
        # kinematics with the derived constants
        w_shaft = -dxdz * X - dydz * Y
        w_thrust = ThrustPadGeometry.collar_displacement([0.0, alpha, beta], X, Y)
        assert_allclose(
            w_thrust, w_shaft, rtol=0.0, atol=1e-9 * np.max(np.abs(w_shaft))
        )
    assert (S_ALPHA, S_BETA) == (1.0, -1.0)


@pytest.mark.parametrize("load_direction", [1, -1])
@pytest.mark.parametrize("pivot_type", ["point", "line"])
def test_collar_map_matches_the_collar_displacement(load_direction, pivot_type):
    geo = ThrustPadGeometry(
        0.05,
        0.1,
        np.deg2rad(50.0),
        6,
        first_pad_angle=0.4,
        load_direction=load_direction,
        pivot_type=pivot_type,
        n_radial=5,
        n_theta=7,
    )
    rng = np.random.default_rng(7)
    for k in range(geo.n_pads):
        G = geo.collar_map(k)
        assert G.shape == (3, 3 + geo.n_eta)
        assert_allclose(
            geo.pivot_angles[k], 0.4 + 2.0 * np.pi * k / 6 + geo.pivot_angle, rtol=1e-15
        )
        u = rng.normal(size=3) * np.array([1e-6, 1e-4, 1e-4])
        X, Y = geo.global_coordinates(k)
        # nodal film change of the collar motion = -s_f w at the nodes
        dh = -load_direction * geo.collar_displacement(u, X, Y)
        assert_allclose(
            geo.basis @ (G[:, :3] @ u), dh, rtol=0.0, atol=1e-12 * np.abs(dh).max()
        )
        # the pad tilts are the pad slopes
        eta = rng.normal(size=geo.n_eta)
        dc = G[:, 3:] @ eta
        assert dc[0] == 0.0
        assert_allclose(dc[list(geo.tilt_indices)], eta, rtol=1e-15)
    # the first node of pad k sits at the global angle psi_k (inner radius)
    X, Y = geo.global_coordinates(2)
    assert_allclose(
        np.arctan2(Y[0], X[0]) % (2 * np.pi),
        geo.pad_angles[2] % (2 * np.pi),
        rtol=1e-12,
    )


def test_collar_bordered_solve_matches_the_dense_solve():
    rng = np.random.default_rng(1)
    for n_c in (0, 1):
        B = [np.eye(2) * 4.0 + rng.normal(size=(2, 2)) for _ in range(5)]
        U = [rng.normal(size=(n_c, 2)) for _ in B]
        V = [rng.normal(size=(2, n_c)) for _ in B]
        A = np.eye(n_c) * 7.0
        J = BorderedJacobian(A, U, V, B)
        R = rng.normal(size=n_c + 10)
        assert_allclose(bordered_solve(J, R), np.linalg.solve(J.dense(), R), rtol=1e-12)


@pytest.mark.parametrize("factory", [case_g, thrustpad_example_iso])
def test_collar_symmetric_and_all_pads_agree(factory):
    sym = factory()
    allp = factory(symmetric=False)
    assert sym.symmetric and not allp.symmetric
    s1, s2 = sym.results.solutions[0], allp.results.solutions[0]
    assert s1.converged and s2.converged
    assert s1.pads.tolist() == [0] and s2.pads.tolist() == list(range(sym.n_pads))
    for k in range(sym.n_pads):
        c1, f1, K1, C1 = s1.pad_solution(k)
        c2, f2, K2, C2 = s2.pad_solution(k)
        assert_allclose(c2, c1, rtol=1e-9, atol=1e-9 * c1[0] / sym.geometry.pad_length)
        assert _relative(K2, K1) < 1e-9 and _relative(C2, C1) < 1e-9
    assert_allclose(s2.collar_film, s1.collar_film, rtol=1e-9)
    omega = sym.speed[0]
    freq = np.array([0.0, 0.5, 1.0, 10.0]) * omega
    for frozen_tilt in (False, True):
        K1, C1 = sym.coefficients(omega, freq, frozen_tilt=frozen_tilt)
        K2, C2 = allp.coefficients(omega, freq, frozen_tilt=frozen_tilt)
        assert _relative(K2, K1) < 1e-9 and _relative(C2, C1) < 1e-9
    assert_allclose(allp.kzz, sym.kzz, rtol=1e-9)
    # the all-pads solve uses the bordered elimination (one collar unknown)
    assert s2.newton_iterations <= 8


def test_counts_and_nonfinite_inputs_are_rejected():
    # counts are not truncated and an infinite load or film is rejected before
    # any solve
    for kwargs, match in (
        (dict(n_pads=6.7), "n_pads must be a positive integer"),
        (dict(n_pads=0), "n_pads must be a positive integer"),
        (dict(n_radial=9.5), "n_radial must be an integer >= 2"),
        (dict(n_theta=True), "n_theta must be an integer >= 2"),
        (dict(axial_load=np.inf), "axial_load must be positive and finite"),
        (
            dict(equilibrium_type="imposed_position", film_thickness=np.inf),
            "film_thickness must be positive and finite",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            case_g(**kwargs)
    # an integral float is a count
    assert case_g(n_pads=6.0, n_radial=5.0, n_theta=5.0).n_pads == 6
    b = case_g(n_radial=5, n_theta=5)
    with pytest.raises(ValueError, match="axial_load must be positive and finite"):
        b.run_operating_point(b.speed[0], axial_load=np.inf)


def test_collar_symmetric_auto_detection_and_validation():
    assert case_g().symmetric is True
    assert case_g(collar_misalignment_angle=(1e-5, 0.0)).symmetric is False
    assert case_g(symmetric=False).symmetric is False
    with pytest.raises(ValueError, match="symmetric=True needs an aligned collar"):
        case_g(symmetric=True, collar_misalignment_angle=(1e-5, 0.0))
    with pytest.raises(ValueError, match="requires film_thickness"):
        case_g(equilibrium_type="imposed_position")
    with pytest.raises(ValueError, match="film_thickness must be positive"):
        case_g(equilibrium_type="imposed_position", film_thickness=-1e-6)
    with pytest.raises(ValueError, match="collar_misalignment_angle"):
        case_g(collar_misalignment_angle=(1e-5,))
    with pytest.raises(ValueError, match="axial_load is required"):
        case_g(axial_load=None)
    with pytest.raises(ValueError, match="symmetric=True needs an aligned collar"):
        op = OperatingConditions(
            100.0, 1e4, 313.15, collar_misalignment_angle=(1e-5, 0.0)
        )
        ThrustSolver(
            case_g().geometry,
            op,
            ThrustModel(Lubricant.create(CASE_G_OIL), symmetric=True),
        )


@pytest.mark.parametrize("misalignment", [(0.0, 0.0), (2e-5, -1e-5)])
def test_collar_imposed_position_carries_the_matched_load(misalignment):
    matched = test_bearing(collar_misalignment_angle=misalignment)
    sm = matched.results.solutions[0]
    imposed = test_bearing(
        collar_misalignment_angle=misalignment,
        equilibrium_type="imposed_position",
        axial_load=None,
        film_thickness=sm.collar_film,
    )
    si = imposed.results.solutions[0]
    assert si.converged and si.symmetric == sm.symmetric
    assert si.collar_film == sm.collar_film
    assert_allclose(si.pad_loads.sum(), TEST_LOAD, rtol=1e-7)
    assert_allclose(
        si.pad_c,
        sm.pad_c,
        rtol=1e-6,
        atol=1e-6 * sm.h_pivot / matched.geometry.pad_length,
    )
    assert_allclose(imposed.kzz, matched.kzz, rtol=1e-6)
    table = imposed.results.operating_table
    assert table["equilibrium_type"][0] == "imposed_position"
    assert_allclose(table["axial_load"][0], TEST_LOAD, rtol=1e-7)
    # the collar film is the pivot film of an aligned collar (z = -s_f h_c):
    # with a misalignment it is the mean pivot film over the equally spaced pads
    assert_allclose(np.mean(si.pad_c[:, 0]), si.collar_film, rtol=1e-12)
    # a thinner imposed film carries more load
    thinner = test_bearing(
        collar_misalignment_angle=misalignment,
        equilibrium_type="imposed_position",
        axial_load=None,
        film_thickness=0.9 * sm.collar_film,
    )
    assert thinner.results.solutions[0].pad_loads.sum() > 1.1 * TEST_LOAD


def test_collar_first_pad_angle_relabels_the_pads():
    mis = (2e-5, 1e-5)
    b0 = test_bearing(collar_misalignment_angle=mis)
    b1 = test_bearing(collar_misalignment_angle=mis, first_pad_angle=2.0 * np.pi / 6)
    s0, s1 = b0.results.solutions[0], b1.results.solutions[0]
    # pad k of b1 sits where pad k + 1 of b0 sits
    assert_allclose(s1.pad_loads, np.roll(s0.pad_loads, -1), rtol=1e-8)
    K0, C0 = b0.coefficients(TEST_SPEED)
    K1, C1 = b1.coefficients(TEST_SPEED)
    assert _relative(K1, K0) < 1e-8 and _relative(C1, C0) < 1e-8
    # an arbitrary rotation moves the loaded pads
    b2 = test_bearing(collar_misalignment_angle=mis, first_pad_angle=0.3)
    assert _relative(b2.results.solutions[0].pad_loads, s0.pad_loads) > 1e-3


@pytest.fixture(scope="module")
def misaligned():
    return test_bearing(collar_misalignment_angle=(2e-5, 0.0))


def test_misalign_pad_loads_and_kza_sign(misaligned):
    """2e-5 rad about x on the 6-pad test bearing.

    With s_a = +1 a positive alpha moves the collar face at Y > 0 by
    +alpha Y toward +z, onto the pads (s_f = +1 puts them on the +z side), so
    the pads at Y > 0 are squeezed and carry more load. Each free pad
    transmits only its pivot force, so its condensed matrix is
    d_k g_k g_k^T with g_k = -s_f (1, s_a r_p sin(Psi_k), s_b r_p cos(Psi_k)):
    kza = s_a r_p sum_k d_k sin(Psi_k) > 0, the stiffer (squeezed) pads being
    at sin(Psi_k) > 0. (The sign of kza is s_f sign(alpha): s_a enters
    twice.) The film moment on the collar opposes the misalignment."""
    b = misaligned
    sol = b.results.solutions[0]
    assert sol.converged and not sol.symmetric
    loads = sol.pad_loads
    w_pad = TEST_LOAD / 6
    assert np.all((loads > 0.9 * w_pad) & (loads < 1.1 * w_pad))
    assert_allclose(loads.sum(), TEST_LOAD, rtol=1e-8)
    psi = b.geometry.pivot_angles
    squeezed = np.sin(psi) > 0.1
    relieved = np.sin(psi) < -0.1
    assert loads[squeezed].min() > w_pad > loads[relieved].max()
    # zero pivot moments on every pad
    assert np.all(np.abs(sol.pad_forces[:, 1:]) < 1e-8 * w_pad * b.geometry.pad_length)
    K, C = b.coefficients(TEST_SPEED)
    assert K[0, 1] > 1e-4 * K[0, 0] * b.pivot_radius
    assert C[0, 1] > 0.0
    # rank-one pads: K and C stay symmetric on (z, alpha, beta) without pad inertia
    assert _relative(K, K.T) < 1e-10 and _relative(C, C.T) < 1e-10
    # restoring film moment about x (about -122 N m in the numerics study)
    F = sol.collar_forces
    assert_allclose(F[0], -TEST_LOAD, rtol=1e-8)
    assert F[1] < 0.0 and abs(F[2]) < 1e-6 * abs(F[1])
    print(
        f"misaligned 2e-5 rad: pad loads / W_pad {np.round(loads / w_pad, 4).tolist()}, "
        f"kza {K[0, 1]:.4e} N/rad, cza {C[0, 1]:.4e} N s/rad, M_alpha {F[1]:.2f} N m"
    )


def test_misalign_load_direction_mirrors_the_cross_terms():
    """load_direction = -1 at (alpha, beta) has the films of +1 at (-alpha, -beta)
    (identical equations), and for an even pad count a half turn maps that
    bearing onto itself: kza, kzb (and cza, czb) change sign, kzz, kaa, kbb and
    kab do not."""
    mis = (2e-5, 1e-5)
    plus = test_bearing(collar_misalignment_angle=mis)
    minus = test_bearing(collar_misalignment_angle=mis, load_direction=-1)
    flipped = test_bearing(collar_misalignment_angle=(-mis[0], -mis[1]))
    w = TEST_SPEED * np.array([0.0, 1.0, 3.0])
    Kp, Cp = plus.coefficients(TEST_SPEED, w)
    Km, Cm = minus.coefficients(TEST_SPEED, w)
    Kf, Cf = flipped.coefficients(TEST_SPEED, w)
    assert _relative(Km, Kf) < 1e-12 and _relative(Cm, Cf) < 1e-12
    R = np.diag([1.0, -1.0, -1.0])
    assert _relative(Km, R @ Kp @ R) < 1e-6 and _relative(Cm, R @ Cp @ R) < 1e-6
    assert np.all(np.sign(Km[:, 0, 1:]) == -np.sign(Kp[:, 0, 1:]))
    assert np.all(np.abs(Kp[:, 0, 1:]) > 1e-4 * Kp[:, :1, 0] * plus.pivot_radius)
    assert_allclose(minus.kzz, plus.kzz, rtol=1e-6)
    assert_allclose(minus.results.solutions[0].collar_forces[0], TEST_LOAD, rtol=1e-8)


def test_misalign_continuation_after_a_failed_start(monkeypatch):
    real = solver_module.collar_equilibrium
    calls = []

    def failing_first(*args, **kwargs):
        calls.append(np.array(kwargs.get("misalignment", (0.0, 0.0))))
        if len(calls) == 1:
            kwargs["tolerances"] = Tolerances(newton_max_iterations=1)
        return real(*args, **kwargs)

    monkeypatch.setattr(solver_module, "collar_equilibrium", failing_first)
    b = test_bearing(collar_misalignment_angle=(2e-5, 0.0))
    sol = b.results.solutions[0]
    assert sol.converged
    # the failed start, then 4 stages of 1/4, 1/2, 3/4, 1 of the misalignment
    assert len(calls) == 5
    assert_allclose([c[0] for c in calls[1:]], [5e-6, 1e-5, 1.5e-5, 2e-5], rtol=1e-12)
    ref = test_bearing(collar_misalignment_angle=(2e-5, 0.0))
    assert_allclose(sol.pad_c, ref.results.solutions[0].pad_c, rtol=1e-6, atol=1e-12)


def test_collar_3x3_tables_in_the_results():
    omega = TEST_SPEED
    freq = np.array([0.0, 1.0, 2.0]) * omega
    b = test_bearing(
        speed=[0.5 * omega, omega],
        collar_misalignment_angle=(2e-5, 0.0),
        frequency=freq,
    )
    res = b.results
    assert res.coefficient_dofs == ("z", "alpha", "beta")
    assert res.stiffness_table.shape == (2, 3, 3, 3)
    assert res.damping_table.shape == (2, 3, 3, 3)
    for i, w in enumerate(res.speed):
        K, C = b.coefficients(w, freq)
        assert_allclose(res.stiffness_table[i], K, rtol=1e-15)
        assert_allclose(res.damping_table[i], C, rtol=1e-15)
    assert_allclose(np.asarray(b.kzz), res.stiffness_table[:, :, 0, 0], rtol=1e-15)
    assert_allclose(np.asarray(b.czz), res.damping_table[:, :, 0, 0], rtol=1e-15)
    assert res.converged.all()
    # the second speed is warm-started from the first (all-pads mode)
    assert res.iterations[1] <= res.iterations[0]
    sync = test_bearing(speed=[omega], collar_misalignment_angle=(2e-5, 0.0))
    assert sync.results.stiffness_table.shape == (1, 3, 3)
    assert _relative(sync.results.stiffness_table[0], res.stiffness_table[1, 1]) < 1e-6
    table = res.operating_table
    for col in (
        "collar_film",
        "misalignment_alpha",
        "collar_moment_alpha",
        "pad_load_min",
        "pad_load_max",
    ):
        assert col in table.columns
    assert np.all(table["pad_load_min"] < table["pad_load_max"])


# V9: collar coefficient identities on the aligned ThrustPad example and case G


@pytest.fixture(scope="module", params=["thrustpad_example", "case_g"])
def aligned_pair(request):
    if request.param == "thrustpad_example":
        return thrustpad_example_iso(), thrustpad_example_iso
    return case_g(n_radial=17, n_theta=21), lambda **kw: case_g(
        n_radial=17, n_theta=21, **kw
    )


def test_V9a_pad_set_rotation_leaves_the_coefficients_invariant(aligned_pair):
    base, factory = aligned_pair
    n = base.n_pads
    rp = base.pivot_radius
    omega = base.speed[0]
    w = omega * np.array([0.0, 1.0, 10.0])
    K0, C0 = base.coefficients(omega, w)
    for shift, symmetric in (
        (2.0 * np.pi / n, None),
        (2.0 * np.pi / n, False),
        (0.37, None),
    ):
        b = factory(first_pad_angle=shift, symmetric=symmetric)
        K, C = b.coefficients(omega, w)
        assert _relative(K, K0) < 1e-8 and _relative(C, C0) < 1e-8
    for X in (K0, C0):
        assert_allclose(X[:, 1, 1], X[:, 2, 2], rtol=1e-8)
        assert np.all(np.abs(X[:, 0, 1:]) < 1e-8 * np.abs(X[:, 1:2, 1]) / rp)
        assert np.all(np.abs(X[:, 1:, 0]) < 1e-8 * np.abs(X[:, 1:2, 1]) / rp)


def test_V9b_point_pivot_identity(aligned_pair):
    base, _ = aligned_pair
    rp = base.pivot_radius
    omega = base.speed[0]
    w = omega * np.array([0.0, 0.01, 1.0, 10.0, 1e3])
    sol = base.results.solutions[0]
    assert np.all(sol.M_eta == 0.0)
    K, C = base.coefficients(omega, w)
    for X in (K, C):
        tilt = 0.5 * X[:, 0, 0] * rp**2
        assert_allclose(X[:, 1, 1], tilt, rtol=1e-10)
        assert_allclose(X[:, 2, 2], tilt, rtol=1e-10)
        assert np.all(np.abs(X[:, 1, 2]) < 1e-10 * tilt)
        assert np.all(np.abs(X[:, 2, 1]) < 1e-10 * tilt)
    # the frozen-tilt collar block does not obey it (the pads carry moments)
    Kf, _ = base.coefficients(omega, frozen_tilt=True)
    assert abs(Kf[1, 1] / (0.5 * Kf[0, 0] * rp**2) - 1.0) > 1e-3


def test_V9c_line_pivot_and_pad_inertia_ratios_are_recorded():
    """V9(c): no identity for line pivots or pads with inertia; the ratio
    k_aa / (kzz r_p^2 / 2) is recorded and must be positive."""
    oil = Lubricant(0.0396, 313.15, 0.0396, 373.15, 855.0, "exponential")
    op = OperatingConditions(TEST_SPEED, TEST_LOAD, 313.15)
    ratios = {}
    for pivot_type in ("point", "line"):
        geo = ThrustPadGeometry(
            0.05715,
            0.1143,
            np.deg2rad(50.0),
            6,
            pivot_type=pivot_type,
            n_radial=17,
            n_theta=21,
        )
        sol = ThrustSolver(geo, op, ThrustModel(oil)).solve()
        assert sol.converged
        rp = geo.pivot_radius
        if pivot_type == "line":
            K, _ = sol.coefficients(TEST_SPEED)
            ratios["line"] = K[1, 1] / (0.5 * K[0, 0] * rp**2)
        else:
            # pad pitch and roll inertia about the pivot of a 28.6 mm steel
            # pad (tt_06 estimate)
            sol.M_eta[:] = np.diag([5.321e-4, 2.448e-4])
            for r in (1.0, 10.0):
                K, _ = sol.coefficients(r * TEST_SPEED)
                ratios[f"inertia_{r:g}"] = K[1, 1] / (0.5 * K[0, 0] * rp**2)
    print(
        "V9(c) k_aa / (kzz r_p^2 / 2):",
        {k: round(float(v), 6) for k, v in ratios.items()},
    )
    assert all(v > 0.0 for v in ratios.values())
    assert abs(ratios["line"] - 1.0) > 1e-3
    assert abs(ratios["inertia_10"] - 1.0) > 1e-6


# ---------------------------------------------------------------------------
# film profiles, fixed pads, line pivots, V10, V11
# ---------------------------------------------------------------------------

from ross.bearings.film.perturb import perturbation  # noqa: E402
from ross.bearings.film.reynolds import ReynoldsProblem, projected_sor  # noqa: E402
from ross.bearings.thrust.geometry import RAYLEIGH_STEP_FRACTION, FilmProfile  # noqa: E402

TEST_OIL = Lubricant(0.0396, 313.15, 0.0396, 373.15, 855.0, "exponential")
TEST_RI, TEST_RO, TEST_ARC = 0.05715, 0.1143, np.deg2rad(50.0)


def fixed_test_bearing(**kwargs):
    """The 6-pad test geometry with fixed pads (FixedPadThrust), 1 MPa."""
    args = dict(
        n=0,
        speed=[TEST_SPEED],
        axial_load=TEST_LOAD / 2,
        pad_inner_radius=TEST_RI,
        pad_outer_radius=TEST_RO,
        pad_arc=TEST_ARC,
        n_pads=6,
        lubricant=TEST_OIL,
        oil_supply_temperature=313.15,
        thermal_type=None,
        turbulence=False,
    )
    args.update(kwargs)
    return rs.FixedPadThrust(**args)


fixed_test_bearing.__test__ = False


def test_profile_definitions():
    ri, ro, beta = 1.0, 2.0, 0.8
    rm = 1.5
    r = np.array([1.0, 1.5, 2.0, 1.2, 1.7])
    t = np.array([0.0, 0.0, 0.0, 0.3, 0.7])
    # taper-land, depth uniform along the radius (default)
    prof = FilmProfile.taper_land(40e-6, land_fraction=0.25)
    th_t = 0.75 * beta
    expected = np.where(t < th_t, 40e-6 * (1.0 - t / th_t), 0.0)
    assert_allclose(prof.evaluate(r, t, ri, ro, beta), expected, rtol=1e-14, atol=0.0)
    assert prof.forced_lines(ri, ro, beta) == ((), (th_t,))
    # planar taper: depth taper_depth at the leading edge on the mean radius,
    # zero on the junction line, and a plane in pad-local Cartesian coordinates
    plane = FilmProfile.taper_land(40e-6, land_fraction=0.25, radial_taper=True)
    assert_allclose(
        plane.evaluate(np.array([rm]), np.array([0.0]), ri, ro, beta),
        [40e-6],
        rtol=1e-14,
    )
    rr, tt = np.meshgrid(np.linspace(ri, ro, 7), np.linspace(0.0, th_t, 9))
    X, Y = rr * np.cos(tt), rr * np.sin(tt)
    v = plane.evaluate(rr.ravel(), tt.ravel(), ri, ro, beta)
    A = np.column_stack([np.ones(X.size), X.ravel(), Y.ravel()])
    fit = np.linalg.lstsq(A, v, rcond=None)[0]
    assert np.max(np.abs(A @ fit - v)) < 1e-18
    assert np.all(
        plane.evaluate(rr.ravel(), tt.ravel() + th_t * 1.0001, ri, ro, beta) == 0.0
    )
    # step: deep inlet, land (and the step line) at zero; default fraction
    step = FilmProfile.step(20e-6)
    assert step.params["step_fraction"] == RAYLEIGH_STEP_FRACTION
    assert abs(RAYLEIGH_STEP_FRACTION - 0.7213) < 1e-4
    th_s = RAYLEIGH_STEP_FRACTION * beta
    assert_allclose(
        step.evaluate(np.full(3, rm), np.array([0.0, th_s, beta]), ri, ro, beta),
        [20e-6, 0.0, 0.0],
    )
    assert step.piecewise_constant and step.forced_lines(ri, ro, beta) == ((), (th_s,))
    # crown: zero at the centre, depth at the farthest corner
    crown = FilmProfile.crown(10e-6)
    corners = crown.evaluate(
        np.array([ri, ri, ro, ro]), np.array([0.0, beta, 0.0, beta]), ri, ro, beta
    )
    assert_allclose(corners.max(), 10e-6, rtol=1e-14)
    assert crown.evaluate(np.array([rm]), np.array([beta / 2]), ri, ro, beta)[0] == 0.0
    # user callable and create()
    user = FilmProfile.create(lambda r, t: 1e-6 * r * t)
    assert user.kind == "user"
    assert_allclose(user.evaluate(r, t, ri, ro, beta), 1e-6 * r * t)
    assert FilmProfile.create(None) is None and FilmProfile.create("flat") is None
    assert FilmProfile.create(FilmProfile.flat()) is None
    for bad, match in (
        (lambda: FilmProfile.taper_land(-1e-6), "taper_depth"),
        (lambda: FilmProfile.taper_land(1e-5, land_fraction=1.0), "land_fraction"),
        (lambda: FilmProfile.step(1e-5, step_fraction=1.2), "step_fraction"),
        (lambda: FilmProfile.crown(0.0), "crown depth"),
        (lambda: FilmProfile.create("taper_land"), "needs parameters"),
        (lambda: FilmProfile.create("wavy"), "profile must be"),
        (lambda: FilmProfile.user(np.zeros(5)), r"\(n_radial, n_theta\)"),
    ):
        with pytest.raises(ValueError, match=match):
            bad()
    # pint quantities are converted
    assert_allclose(FilmProfile.taper_land(Q_(40.0, "um")).params["taper_depth"], 40e-6)
    assert_allclose(
        FilmProfile.crown(Q_(10.0, "um"), centre_angle=Q_(20.0, "deg")).params[
            "centre_angle"
        ],
        np.deg2rad(20.0),
    )


def test_profile_mesh_lines_and_minimum_film_over_nodes():
    step = FilmProfile.step(30e-6, step_fraction=0.6)
    geo = ThrustPadGeometry(
        TEST_RI,
        TEST_RO,
        TEST_ARC,
        6,
        pad_type="fixed",
        profile=step,
        n_radial=9,
        n_theta=13,
    )
    # the step is a mesh line, and the film is element-constant in the solve
    assert np.min(np.abs(geo.mesh.s2 - 0.6 * TEST_ARC)) < 1e-15
    c = np.array([40e-6, -2e-5, 1e-5])
    h_solve = geo.reynolds_film(c)
    assert h_solve.shape == (geo.mesh.n_elements, 4)
    deep = 0.25 * geo.mesh.s2_nodes[geo.mesh.conn].sum(axis=1) < 0.6 * TEST_ARC
    rigid = geo.mesh.to_gauss(geo.basis @ c, coefficient=True)
    assert_allclose(h_solve[deep], rigid[deep] + 30e-6, rtol=1e-14)
    assert_allclose(h_solve[~deep], rigid[~deep], rtol=1e-14)
    # h_min of a profiled pad: minimum over the nodes (corners included); the
    # step-line nodes take the land value
    h = geo.film_thickness(c)
    assert geo.minimum_film(c) == h.min()
    r_min, t_min = geo.minimum_film_location(c)
    i = int(np.argmin(h))
    assert (r_min, t_min) == (geo.mesh.s1_nodes[i], geo.mesh.s2_nodes[i])
    on_line = np.isclose(geo.mesh.s2_nodes, 0.6 * TEST_ARC)
    assert_allclose(h[on_line], (geo.basis @ c)[on_line], rtol=1e-15)
    # a flat pad keeps the exact analytic minimum (here inside the outer arc)
    flat = ThrustPadGeometry(1.0, 2.0, 0.5, 4, n_radial=3, n_theta=3)
    c = np.array([1e-4, -1e-5, -1e-4])
    r_min, t_min = flat.minimum_film_location(c)
    assert r_min == 2.0 and 0.0 < t_min < 0.5
    assert flat.minimum_film(c) < flat.film_thickness(c).min()
    # taper-land junction is a mesh line; a fixed pad's reference point is the
    # mid radius, mid arc
    taper = ThrustPadGeometry(
        TEST_RI,
        TEST_RO,
        TEST_ARC,
        6,
        pad_type="fixed",
        profile=FilmProfile.taper_land(5e-5, 0.3),
    )
    assert np.min(np.abs(taper.mesh.s2 - 0.7 * TEST_ARC)) < 1e-15
    assert_allclose(
        [taper.pivot_radius, taper.pivot_angle],
        [0.5 * (TEST_RI + TEST_RO), 0.5 * TEST_ARC],
    )
    assert taper.tilt_indices == () and taper.collar_map(0).shape == (3, 3)
    # a nodal user array must match the mesh
    with pytest.raises(ValueError, match="nodal user profile"):
        ThrustPadGeometry(
            TEST_RI,
            TEST_RO,
            TEST_ARC,
            6,
            profile=np.zeros((4, 4)),
            n_radial=5,
            n_theta=7,
        )


def test_V10_rayleigh_step():
    """V10: infinite Rayleigh step, p_max = 6 mu U (h1 - h2) L1 L2 /
    (h1^3 L2 + h2^3 L1), load W' = p_max L / 2 (closed form)."""
    R, width = 100.0, 0.002
    mu, U, L = 0.03, 10.0, 0.05
    h2, h1 = 50e-6, 100e-6
    oil = Lubricant(mu, 313.15, mu, 373.15, 870.0, "exponential")
    natural = {"inner": None, "outer": None, "leading": 0.0, "trailing": 0.0}
    for frac in (RAYLEIGH_STEP_FRACTION, 0.4):
        L1, L2 = frac * L, (1.0 - frac) * L
        p_max = 6.0 * mu * U * (h1 - h2) * L1 * L2 / (h1**3 * L2 + h2**3 * L1)
        W_ref = 0.5 * p_max * L
        geo = ThrustPadGeometry(
            R - width / 2,
            R + width / 2,
            L / R,
            1,
            pad_type="fixed",
            profile=FilmProfile.step(h1 - h2, frac),
            n_radial=3,
            n_theta=41,
        )
        op = OperatingConditions(
            U / R, None, 313.15, equilibrium_type="imposed_position", film_thickness=h2
        )
        sol = ThrustSolver(geo, op, ThrustModel(oil, boundary=natural)).solve()
        assert sol.converged and sol.cavitated_fraction == 0.0
        W = sol.forces[0] / width
        print(
            f"V10 step fraction {frac:.4f}: W' error {W / W_ref - 1:.2e}, p_max error {sol.p_max / p_max - 1:.2e}"
        )
        assert_allclose(W, W_ref, rtol=1e-2)
        assert_allclose(sol.p_max, p_max, rtol=1e-2)
        assert_allclose(sol.h_min, h2, rtol=1e-12)
        # matched load recovers the film
        op = OperatingConditions(U / R, W * width, 313.15)
        sol_w = ThrustSolver(geo, op, ThrustModel(oil, boundary=natural)).solve()
        assert sol_w.converged
        assert_allclose(sol_w.collar_film, h2, rtol=1e-7)
    # the step is the element-constant user profile of the same shape
    frac = 0.4
    geo_user = ThrustPadGeometry(
        R - width / 2,
        R + width / 2,
        L / R,
        1,
        pad_type="fixed",
        n_radial=3,
        n_theta=41,
        profile=FilmProfile.user(
            lambda r, t: np.where(t < frac * L / R * (1 - 1e-12), h1 - h2, 0.0),
            forced_angles=[frac * L / R],
            piecewise_constant=True,
        ),
    )
    sol_user = ThrustSolver(
        geo_user,
        OperatingConditions(
            U / R, None, 313.15, equilibrium_type="imposed_position", film_thickness=h2
        ),
        ThrustModel(oil, boundary=natural),
    ).solve()
    assert_allclose(sol_user.pressure, sol.pressure, rtol=1e-12, atol=1e-12 * sol.p_max)


@pytest.mark.parametrize(
    "d, misalignment", [(60e-6, (0.0, 0.0)), (10e-6, (2e-4, -1e-4))]
)
def test_V11_taper_land_without_land_is_an_inclined_fixed_pad(d, misalignment):
    """V11: the planar taper with land_fraction = 0 is a plane inclined pad:
    depth = k (sin b' (y + r_p) - cos b' x), k = d / (r_m sin beta),
    b' = beta - theta_p, so c_inclined = c + k (sin b' r_p, -cos b', sin b').
    The misaligned case cavitates (shallow taper, large tilt)."""
    taper = FilmProfile.taper_land(d, land_fraction=0.0, radial_taper=True)
    geo = ThrustPadGeometry(
        TEST_RI, TEST_RO, TEST_ARC, 6, pad_type="fixed", profile=taper
    )
    flat = ThrustPadGeometry(TEST_RI, TEST_RO, TEST_ARC, 6, pad_type="fixed")
    assert np.array_equal(geo.mesh.s2, flat.mesh.s2) and np.array_equal(
        geo.mesh.s1, flat.mesh.s1
    )
    op = OperatingConditions(
        TEST_SPEED,
        None,
        313.15,
        collar_misalignment_angle=misalignment,
        equilibrium_type="imposed_position",
        film_thickness=40e-6,
    )
    sol = ThrustSolver(geo, op, ThrustModel(TEST_OIL)).solve()
    assert sol.converged
    if misalignment != (0.0, 0.0):
        assert sol.cavitated_fraction > 0.0  # the comparison covers the active set
    rm = 0.5 * (TEST_RI + TEST_RO)
    k = d / (rm * np.sin(TEST_ARC))
    bp = TEST_ARC - geo.pivot_angle
    shift = k * np.array([np.sin(bp) * geo.pivot_radius, -np.cos(bp), np.sin(bp)])
    problem = ReynoldsProblem(flat.mesh, TEST_SPEED)
    k_scale = np.max(np.abs(sol.pad_K3))
    c_scale = np.max(np.abs(sol.pad_C3))
    for i in range(sol.pads.size):
        c = sol.pad_c[i]
        assert_allclose(
            geo.film_thickness(c), flat.film_thickness(c + shift), rtol=1e-12
        )
        ref = problem.solve(flat.film_thickness(c + shift), 0.0396)
        pert = perturbation(problem, ref, flat.basis, flat.load_vectors)
        p = flat.mesh.from_grid(sol.pressure[i])
        assert np.max(np.abs(p - ref.p)) <= 1e-10 * sol.p_max
        # per entry (fully cavitated pads have K3 = C3 = 0)
        assert_allclose(sol.pad_K3[i], pert.stiffness, rtol=1e-10, atol=1e-14 * k_scale)
        assert_allclose(sol.pad_C3[i], pert.damping, rtol=1e-10, atol=1e-14 * c_scale)


def test_fixed_flat_land_misaligned_cavitates_and_the_lcp_converges():
    """A flat land under a collar misalignment: diverging film over part of
    every pad, so the film cavitates; the active set converges and matches
    projected SOR. The taper-land bearing under the same tilt cavitates less
    (Heshmat and Pinkus 1987)."""
    mis = (1e-4, 0.0)
    b = fixed_test_bearing(
        profile="flat", collar_misalignment_angle=mis, axial_load=TEST_LOAD / 10
    )
    sol = b.results.solutions[0]
    assert sol.converged and not sol.symmetric
    assert_allclose(sol.pad_loads.sum(), TEST_LOAD / 10, rtol=1e-8)
    assert sol.cavitated_fraction > 0.3
    lcp = [r for r in sol.records if r.name == "lcp"]
    assert len(lcp) == 6 and all(r.converged for r in lcp)
    # LCP solution vs projected SOR on a partly cavitated pad (the pads on
    # the opening side of the tilt cavitate entirely and carry nothing)
    geo = b.geometry
    problem = ReynoldsProblem(geo.mesh, TEST_SPEED)
    fresh_all = [problem.solve(geo.reynolds_film(c), 0.0396) for c in sol.pad_c]
    n_cav = np.array([np.count_nonzero(f.cavitated) for f in fresh_all])
    assert np.all(n_cav[sol.pad_loads == 0.0] == np.count_nonzero(~problem.dirichlet))
    partly = [
        k for k in range(6) if 0 < n_cav[k] < np.count_nonzero(~problem.dirichlet)
    ]
    assert partly
    k = max(partly, key=lambda k: sol.pad_loads[k])
    fresh = fresh_all[k]
    p_sor, _ = projected_sor(
        fresh.band, fresh.rhs, problem.dirichlet, problem.dirichlet_values, 0.0
    )
    assert np.max(np.abs(fresh.p - p_sor)) < 1e-10 * np.max(np.abs(p_sor))
    assert_allclose(
        fresh.p, geo.mesh.from_grid(sol.pressure[k]), rtol=0, atol=1e-10 * fresh.p.max()
    )
    # complementarity of the discrete Swift-Stieber condition
    assert np.all(fresh.p >= 0.0)
    scale = np.max(np.abs(fresh.rhs))
    assert np.all(fresh.multiplier[fresh.cavitated] >= -1e-10 * scale)
    # imposed position: the flat land carries load only through the tilt
    imposed = fixed_test_bearing(
        profile="flat",
        collar_misalignment_angle=mis,
        equilibrium_type="imposed_position",
        axial_load=None,
        film_thickness=sol.collar_film,
    )
    assert_allclose(imposed.results.solutions[0].pad_loads, sol.pad_loads, rtol=1e-7)
    taper = fixed_test_bearing(
        taper_depth=50e-6, collar_misalignment_angle=mis, axial_load=TEST_LOAD / 10
    )
    assert taper.results.solutions[0].cavitated_fraction < sol.cavitated_fraction
    # aligned flat lands cannot carry a matched load
    with pytest.raises(ValueError, match="parallel film"):
        fixed_test_bearing(profile="flat")


def test_profile_crowned_tilting_pad_has_an_interior_minimum_film():
    """A crown that dominates the tilt puts h_min at an interior node, not on
    the trailing edge where a flat tilting pad has it. The crowned pad is
    centre-pivoted (the crown gives it a converging-diverging film); a flat
    pad of this geometry has no equilibrium with the pivot at mid-arc (the
    branch ends near 0.56 beta)."""
    flat = test_bearing(axial_load=TEST_LOAD / 2)
    crowned = test_bearing(
        pivot_angle=0.5 * TEST_ARC,
        axial_load=TEST_LOAD / 2,
        profile=FilmProfile.crown(100e-6),
    )
    for b in (flat, crowned):
        assert b.results.converged.all()
    s_flat, s = flat.results.solutions[0], crowned.results.solutions[0]
    assert s_flat.pad_h_min_location[0, 1] in (0.0, TEST_ARC)  # on an edge
    r_min, t_min = s.pad_h_min_location[0]
    print(
        f"crowned pad: h_min {s.h_min * 1e6:.2f} um at r = {r_min * 1e3:.2f} mm, theta = {np.rad2deg(t_min):.2f} deg"
    )
    assert TEST_RI < r_min < TEST_RO and 0.0 < t_min < TEST_ARC
    geo = crowned.geometry
    h = geo.film_thickness(s.c)
    assert s.h_min == h.min()
    # the interior node is below every corner and edge node
    edge = (
        (geo.mesh.i_nodes == 0)
        | (geo.mesh.i_nodes == geo.mesh.n1 - 1)
        | (geo.mesh.j_nodes == 0)
        | (geo.mesh.j_nodes == geo.mesh.n2 - 1)
    )
    assert s.h_min < h[edge].min()
    # the nodal minimum is within 1 % of the minimum over a fine sampling of
    # the same continuous film (crown + rigid plane)
    rr, tt = np.meshgrid(
        np.linspace(TEST_RI, TEST_RO, 201), np.linspace(0.0, TEST_ARC, 201)
    )
    x, y = geo.mesh.local_coordinates(
        rr.ravel(), tt.ravel(), (geo.pivot_radius, geo.pivot_angle)
    )
    fine = (
        s.c[0]
        + s.c[1] * x
        + s.c[2] * y
        + geo.profile.evaluate(rr.ravel(), tt.ravel(), TEST_RI, TEST_RO, TEST_ARC)
    )
    assert s.h_min >= fine.min() and s.h_min < 1.01 * fine.min()


def test_profile_tilting_pad_with_leading_edge_taper_converges():
    taper = FilmProfile.taper_land(30e-6, land_fraction=0.8)
    flat = test_bearing()
    b = test_bearing(profile=taper)
    assert b.results.converged.all()
    assert np.min(np.abs(b.geometry.mesh.s2 - 0.2 * TEST_ARC)) < 1e-15
    s = b.results.solutions[0]
    assert_allclose(s.forces[0] * 6, TEST_LOAD, rtol=1e-8)
    # the pivot moments vanish at the equilibrium
    assert np.all(np.abs(s.forces[1:]) < 1e-8 * s.forces[0] * b.geometry.pad_length)
    # the taper changes the equilibrium
    assert abs(s.pitch / flat.results.pitch[0] - 1.0) > 1e-2
    assert abs(s.h_min / flat.results.h_min[0] - 1.0) > 1e-2
    # all-pads and symmetric modes agree on a profiled pad
    b_all = test_bearing(profile=taper, symmetric=False)
    s_all = b_all.results.solutions[0]
    assert _relative(s_all.pad_c, np.tile(s.c, (6, 1))) < 1e-9
    K, C = b.coefficients(TEST_SPEED)
    K_all, C_all = b_all.coefficients(TEST_SPEED)
    assert _relative(K_all, K) < 1e-9 and _relative(C_all, C) < 1e-9


def test_fixed_taper_land_bearing():
    b = fixed_test_bearing(taper_depth=Q_(50.0, "um"))
    assert b.pad_type == "fixed" and b.taper_depth == pytest.approx(50e-6, rel=1e-12)
    assert b.results.converged.all()
    s = b.results.solutions[0]
    assert s.symmetric and s.pad_c.shape == (1, 3) and s.M_eta.shape == (1, 0, 0)
    # aligned taper-land: c_0 is the land film, which is the minimum film
    assert s.c[1] == 0.0 and s.c[2] == 0.0
    assert_allclose(s.h_min, s.c[0], rtol=1e-14)
    # no pad tilt to condense: the coefficients do not depend on the whirl
    # frequency and equal the frozen values
    w = TEST_SPEED * np.array([0.0, 0.5, 1.0, 10.0])
    K, C = b.coefficients(TEST_SPEED, w)
    assert _relative(K, np.repeat(K[:1], 4, axis=0)) < 1e-12
    assert _relative(C, np.repeat(C[:1], 4, axis=0)) < 1e-12
    Kf, Cf = b.coefficients(TEST_SPEED, frozen_tilt=True)
    assert _relative(K[2], Kf) < 1e-12 and _relative(C[2], Cf) < 1e-12
    assert_allclose(b.kzz, K[2][0, 0], rtol=1e-12)
    # symmetric and all-pads modes, and the imposed position at the solved film
    b_all = fixed_test_bearing(taper_depth=50e-6, symmetric=False)
    assert _relative(b_all.results.solutions[0].pad_c, np.tile(s.c, (6, 1))) < 1e-9
    assert _relative(b_all.coefficients(TEST_SPEED)[0], K[2]) < 1e-9
    imposed = fixed_test_bearing(
        taper_depth=50e-6,
        equilibrium_type="imposed_position",
        axial_load=None,
        film_thickness=s.collar_film,
    )
    assert_allclose(
        imposed.results.solutions[0].pad_loads.sum(), TEST_LOAD / 2, rtol=1e-8
    )
    # misaligned: every pad solved, collar moment restoring, load matched
    mis = fixed_test_bearing(taper_depth=50e-6, collar_misalignment_angle=(2e-5, 0.0))
    sm = mis.results.solutions[0]
    assert sm.converged and not sm.symmetric
    assert_allclose(sm.pad_loads.sum(), TEST_LOAD / 2, rtol=1e-8)
    assert sm.collar_forces[1] < 0.0
    # a faster speed carries the load on a thicker film (warm start)
    two = fixed_test_bearing(taper_depth=50e-6, speed=[TEST_SPEED, 2 * TEST_SPEED])
    assert two.results.converged.all() and two.results.h_min[1] > two.results.h_min[0]


def test_fixed_step_bearing():
    b = fixed_test_bearing(profile="step", step_depth=Q_(20.0, "um"), step_fraction=0.7)
    assert b.results.converged.all()
    geo = b.geometry
    assert np.min(np.abs(geo.mesh.s2 - 0.7 * TEST_ARC)) < 1e-15
    s = b.results.solutions[0]
    # the film field shows the step; the land is the minimum film
    h = s.film_thickness[0]
    j = int(np.argmin(np.abs(geo.mesh.s2 - 0.7 * TEST_ARC)))
    assert_allclose(h[:, :j] - h[:, j : j + 1], 20e-6, rtol=1e-10)
    assert_allclose(s.h_min, s.c[0], rtol=1e-14)
    # the pressure peaks at the step line
    p = s.pressure[0]
    assert np.argmax(p.max(axis=0)) == j
    # default step fraction is the Rayleigh optimum
    b_opt = fixed_test_bearing(profile="step", step_depth=20e-6)
    assert b_opt.profile.params["step_fraction"] == RAYLEIGH_STEP_FRACTION


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        (dict(), ValueError, "requires taper_depth"),
        (dict(profile="step"), ValueError, "requires step_depth"),
        (dict(profile="flat", taper_depth=1e-5), ValueError, "no taper or step"),
        (
            dict(taper_depth=1e-5, step_depth=1e-5),
            ValueError,
            'apply to profile="step"',
        ),
        (
            dict(profile="step", step_depth=1e-5, taper_depth=1e-5),
            ValueError,
            'apply to profile="taper_land"',
        ),
        (
            dict(profile=FilmProfile.crown(1e-5), taper_depth=1e-5),
            ValueError,
            "carries its own",
        ),
        (dict(profile="pocket"), ValueError, "profile must be"),
        (dict(taper_depth=1e-5, land_fraction=1.2), ValueError, "land_fraction"),
        (dict(taper_depth=1e-5, pivot_type="line"), TypeError, "no pivot"),
        (dict(taper_depth=1e-5, pivot_stiffness=1e9), TypeError, "no pivot"),
        (dict(taper_depth=1e-5, pad_type="tilting"), ValueError, "fixed pads"),
    ],
)
def test_fixed_pad_inputs_are_validated(kwargs, error, match):
    with pytest.raises(error, match=match):
        fixed_test_bearing(**kwargs)


def test_fixed_and_line_options_on_the_general_element():
    with pytest.raises(ValueError, match="fixed pads have no pivot"):
        case_g(
            pad_type="fixed", pivot_type="line", profile=FilmProfile.taper_land(5e-5)
        )
    with pytest.raises(ValueError, match="fixed pads have no pivot"):
        case_g(
            pad_type="fixed", pivot_stiffness=1e9, profile=FilmProfile.taper_land(5e-5)
        )
    with pytest.raises(ValueError, match="needs parameters"):
        case_g(profile="taper_land")
    # the general element with pad_type="fixed" equals FixedPadThrust
    taper = FilmProfile.taper_land(50e-6)
    a = test_bearing(pad_type="fixed", profile=taper, axial_load=TEST_LOAD / 2)
    b = fixed_test_bearing(taper_depth=50e-6)
    assert_allclose(a.kzz, b.kzz, rtol=1e-14)
    assert_allclose(a.czz, b.czz, rtol=1e-14)
    # a user callable profile equal to the taper gives the same bearing
    # (the junction is given as a forced mesh line)
    th_t = 0.8 * TEST_ARC
    user = FilmProfile.user(
        lambda r, t: np.where(t < th_t * (1 - 1e-12), 50e-6 * (1.0 - t / th_t), 0.0),
        forced_angles=[th_t],
    )
    c = fixed_test_bearing(profile=user)
    assert_allclose(c.kzz, b.kzz, rtol=1e-12)
    # and so does a nodal array on the mesh
    grid = b.geometry.mesh.to_grid(b.geometry.profile_nodal)
    d = fixed_test_bearing(profile=FilmProfile.user(grid, forced_angles=[th_t]))
    assert_allclose(d.kzz, b.kzz, rtol=1e-12)


def test_fixed_save_and_load(tmp_path):
    b = fixed_test_bearing(taper_depth=50e-6, speed=[TEST_SPEED, 1.5 * TEST_SPEED])
    file = tmp_path / "fixed.toml"
    b.save(file)
    loaded = rs.BearingElement.load(file)
    assert type(loaded) is rs.BearingElement
    assert_allclose(loaded.kzz, b.kzz, rtol=1e-14)
    assert_allclose(loaded.czz, b.czz, rtol=1e-14)


def test_line_pivot_bearing():
    b = test_bearing(pivot_type="line")
    assert b.results.converged.all()
    s = b.results.solutions[0]
    assert s.M_eta.shape == (1, 1, 1)
    # the pad pitches only; aligned, its roll stays zero and the line support
    # carries the roll moment
    assert s.roll == 0.0 and s.pitch < 0.0
    assert abs(s.forces[1]) < 1e-8 * s.forces[0] * b.geometry.pad_length
    assert abs(s.forces[2]) > 1e-3 * s.forces[0] * b.geometry.pad_length
    point = test_bearing()
    assert abs(b.kzz[0] / point.kzz[0] - 1.0) > 1e-2
    # condensed collar terms: no point-pivot identity, positive ratio (V9(c))
    K, C = b.coefficients(TEST_SPEED)
    rp = b.pivot_radius
    ratio = K[1, 1] / (0.5 * K[0, 0] * rp**2)
    print(f"V9(c) line pivot via the element: k_aa / (kzz r_p^2 / 2) = {ratio:.6f}")
    assert ratio > 0.0 and abs(ratio - 1.0) > 1e-3
    # all-pads agrees with symmetric
    b_all = test_bearing(pivot_type="line", symmetric=False)
    assert _relative(b_all.coefficients(TEST_SPEED)[0], K) < 1e-9
    # misaligned: each pad's roll follows the collar, its pitch is free
    mis = test_bearing(pivot_type="line", collar_misalignment_angle=(2e-5, -1e-5))
    sm = mis.results.solutions[0]
    assert sm.converged
    G = mis.geometry.collar_maps()
    base = np.einsum("kij,j->ki", G[:, :, 1:3], np.array([2e-5, -1e-5]))
    assert_allclose(sm.pad_c[:, 2], base[:, 2], rtol=1e-12, atol=1e-20)
    assert np.all(
        np.abs(sm.pad_forces[:, 1]) < 1e-8 * TEST_LOAD / 6 * mis.geometry.pad_length
    )
    assert_allclose(sm.pad_loads.sum(), TEST_LOAD, rtol=1e-8)


@pytest.mark.parametrize("variant", ["line", "fixed"])
def test_V9a_line_and_fixed_pad_sets_are_invariant_under_rotation(variant):
    """V9(a) for all pivot types: rotating the pad set by 2 pi / n (and by an
    arbitrary angle) leaves K, C invariant; k_aa = k_bb; k_za = 0."""
    if variant == "line":
        factory = lambda **kw: test_bearing(pivot_type="line", **kw)  # noqa: E731
    else:
        factory = lambda **kw: fixed_test_bearing(taper_depth=50e-6, **kw)  # noqa: E731
    base = factory()
    w = TEST_SPEED * np.array([0.0, 1.0, 10.0])
    K0, C0 = base.coefficients(TEST_SPEED, w)
    rp = base.pivot_radius
    for shift, symmetric in (
        (2.0 * np.pi / 6, None),
        (2.0 * np.pi / 6, False),
        (0.37, None),
    ):
        b = factory(first_pad_angle=shift, symmetric=symmetric)
        K, C = b.coefficients(TEST_SPEED, w)
        assert _relative(K, K0) < 1e-8 and _relative(C, C0) < 1e-8
    for X in (K0, C0):
        assert_allclose(X[:, 1, 1], X[:, 2, 2], rtol=1e-8)
        assert np.all(np.abs(X[:, 0, 1:]) < 1e-8 * np.abs(X[:, 1:2, 1]) / rp)
        assert np.all(np.abs(X[:, 1:, 0]) < 1e-8 * np.abs(X[:, 1:2, 1]) / rp)


# ---------------------------------------------------------------------------
# tilt coefficients emitted to the rotor
# ---------------------------------------------------------------------------

_COLLAR_NAMES = [["zz", "za", "zb"], ["az", "aa", "ab"], ["bz", "ba", "bb"]]


def _check_emitted(bearing):
    """Every emitted coefficient equals its collar-table entry; every other
    entry is zero to 1e-12 of sqrt(|A_ii A_jj|)."""
    res = bearing.results
    emitted = set(bearing._get_coefficient_list())
    for prefix, table in (("k", res.stiffness_table), ("c", res.damping_table)):
        diagonal = np.max(
            np.abs(np.diagonal(table, axis1=-2, axis2=-1)).reshape(-1, 3), axis=0
        )
        for i in range(3):
            for j in range(3):
                name = prefix + _COLLAR_NAMES[i][j]
                if name in emitted:
                    assert_allclose(
                        np.asarray(getattr(bearing, name)),
                        table[..., i, j],
                        rtol=0,
                        atol=0,
                    )
                else:
                    assert np.max(np.abs(table[..., i, j])) <= 1e-12 * np.sqrt(
                        diagonal[i] * diagonal[j]
                    )
    return emitted


def test_tilt_coefficients_aligned_point_pivots():
    b = case_g(speed=[100.0, 200.0])
    assert b.tilt_coefficients
    emitted = _check_emitted(b)
    lateral = {f"{p}{s}" for p in "kcm" for s in ("xx", "xy", "yx", "yy")}
    assert emitted - lateral == {"kzz", "czz", "mzz", "kaa", "kbb", "caa", "cbb"}
    assert b.dof_mapping() == {"x_0": 0, "y_0": 1, "z_0": 2, "alpha_0": 3, "beta_0": 4}
    assert not b.radial_support
    # V9(b): k_aa = kzz r_p^2 / 2 reaches the element
    rp = b.pivot_radius
    assert_allclose(np.asarray(b.kaa), np.asarray(b.kzz) * rp**2 / 2, rtol=1e-10)
    # the element matrix holds the 3 x 3 collar matrix on (z, alpha, beta)
    for w in b.speed:
        K, C = b.coefficients(w)
        assert_allclose(b.K(w)[2:, 2:], K * (np.abs(K) > 1e-12 * K[1, 1]), rtol=1e-12)
        assert_allclose(b.C(w)[2:, 2:], C * (np.abs(C) > 1e-12 * C[1, 1]), rtol=1e-12)
        assert not np.any(b.K(w)[:2, :])


def test_tilt_coefficients_misaligned_2d_tables():
    omega = TEST_SPEED
    freq = np.array([0.0, 1.0, 2.0]) * omega
    b = test_bearing(
        speed=[0.5 * omega, omega],
        collar_misalignment_angle=(2e-5, 0.0),
        frequency=freq,
    )
    emitted = _check_emitted(b)
    assert {"kza", "kaz", "cza", "caz", "kaa", "kbb", "caa", "cbb"} <= emitted
    assert np.asarray(b.kza).shape == (2, 3)
    # BearingElement puts K[z, alpha] = kza at (z, alpha), as the collar matrix
    for i, w in enumerate(b.speed):
        for j, f in enumerate(freq):
            K = b.results.stiffness_table[i, j]
            C = b.results.damping_table[i, j]
            Kz = b.K(f, w)[2:, 2:]
            Cz = b.C(f, w)[2:, 2:]
            mask_k = np.isin(
                np.array(_COLLAR_NAMES, dtype=object),
                [n[1:] for n in emitted if n[0] == "k"],
            )
            mask_c = np.isin(
                np.array(_COLLAR_NAMES, dtype=object),
                [n[1:] for n in emitted if n[0] == "c"],
            )
            assert_allclose(Kz, np.where(mask_k, K, 0.0), rtol=1e-12, atol=0)
            assert_allclose(Cz, np.where(mask_c, C, 0.0), rtol=1e-12, atol=0)
    # the sign and size of kza (M2a) arrive unchanged: s_f alpha > 0 -> kza > 0
    assert np.all(np.asarray(b.kza) > 0)


def test_tilt_coefficients_off_gives_three_dofs():
    b = case_g(tilt_coefficients=False)
    assert len(b.dof_mapping()) == 3
    assert b._rotational_coefficient_list() == []
    on = case_g()
    assert_allclose(np.asarray(on.kzz), np.asarray(b.kzz), rtol=0)
    assert_allclose(np.asarray(on.czz), np.asarray(b.czz), rtol=0)


@pytest.mark.parametrize("ext", [".toml", ".json"])
def test_tilt_coefficients_save_load(tmp_path, ext):
    b = test_bearing(
        collar_misalignment_angle=(2e-5, -1e-5), frequency=[0.0, TEST_SPEED]
    )
    file = tmp_path / f"thrust{ext}"
    b.save(file)
    loaded = rs.BearingElement.load(file)
    assert type(loaded) is rs.BearingElement
    assert set(loaded._get_coefficient_list()) == set(b._get_coefficient_list())
    assert len(loaded.dof_mapping()) == 5
    for f in (0.0, 0.5 * TEST_SPEED, TEST_SPEED):
        assert_allclose(loaded.K(f, TEST_SPEED), b.K(f, TEST_SPEED), rtol=1e-14)
        assert_allclose(loaded.C(f, TEST_SPEED), b.C(f, TEST_SPEED), rtol=1e-14)


# ---------------------------------------------------------------------------
# lubricant properties, mixing, flows, power, adiabatic thermal model
# ---------------------------------------------------------------------------

from ross.bearings.film import energy as film_energy  # noqa: E402
from ross.bearings.film.loops import anderson_fixed_point  # noqa: E402
from ross.bearings.film.mesh import StructuredMesh  # noqa: E402
from ross.bearings.film.mixing import temp_mixing_carryover  # noqa: E402
from ross.bearings.film.reynolds import ReynoldsProblem, laminar_coefficients  # noqa: E402
from ross.bearings.lubricants import lubricants_dict  # noqa: E402
from ross.bearings.thrust.thermal import ThermalOptions  # noqa: E402

CASE_G_THERMAL_OIL = dict(
    CASE_G_OIL, liquid_specific_heat=2090.0, liquid_thermal_conductivity=0.13
)
RHO_C_G = 855.0 * 2090.0


def case_g_thermal(**kwargs):
    """Case G (Heinrichson 2007 Table 3.1), adiabatic, laminar, default mesh."""
    args = dict(
        n=0,
        speed=Q_([1500.0], "RPM"),
        axial_load=52265.0,
        pad_inner_radius=0.05715,
        pad_outer_radius=0.1143,
        pad_arc=np.deg2rad(50.0),
        n_pads=6,
        lubricant=CASE_G_THERMAL_OIL,
        oil_supply_temperature=313.15,
        pivot_angle=np.deg2rad(30.0),
        thermal_type="adiabatic",
        turbulence=False,
    )
    args.update(kwargs)
    return rs.FluidFilmThrustBearing(**args)


@pytest.fixture(scope="module")
def thermal_g():
    """Case G, adiabatic, direct feed, carry-over 0.8, two speeds."""
    return case_g_thermal(speed=Q_([1500.0, 3000.0], "RPM"))


@pytest.mark.parametrize("name", ["ISOVG32", "ISOVG46", "ISOVG68", "TEST"])
@pytest.mark.parametrize("expansion", [0.0, 7e-4])
def test_thermal_walther_reproduces_the_table_points(name, expansion):
    data = dict(lubricants_dict[name], volumetric_expansion=expansion)
    oil = Lubricant.from_dict(data, "walther")
    for T, mu in (
        (data["temperature1"], data["liquid_viscosity1"]),
        (data["temperature2"], data["liquid_viscosity2"]),
    ):
        assert_allclose(oil.viscosity(T), mu, rtol=1e-10)
    assert oil.specific_heat == data["liquid_specific_heat"]
    assert oil.thermal_conductivity == data["liquid_thermal_conductivity"]


def test_thermal_walther_astm_d341_checks():
    """ISO VG32, exponential vs Walther through the same points (research/report_bearings.md).

    The two-point exponential law over-predicts the ASTM D341 viscosity by
    10.8 / 16.7 / 17.7 / 14.7 % at 50 / 60 / 70 / 80 degC and under-predicts it
    by 33 % at 20 degC.
    """
    walther = Lubricant.from_name("ISOVG32", "walther")
    exponential = Lubricant.from_name("ISOVG32", "exponential")
    for t_c, err in ((50, 10.8), (60, 16.7), (70, 17.7), (80, 14.7), (20, -33.0)):
        T = t_c + 273.15
        got = 100.0 * (exponential.viscosity(T) / walther.viscosity(T) - 1.0)
        assert abs(got - err) < (0.05 if t_c != 20 else 0.5), (t_c, got)
    # ASTM D341 form: log10(log10(nu + 0.7)) is linear in log10(T)
    T = np.linspace(290.0, 400.0, 12)
    nu = walther.viscosity(T) / walther.density * 1e6
    z = np.log10(np.log10(nu + 0.7))
    assert_allclose(np.diff(z) / np.diff(np.log10(T)), -walther.walther_b, rtol=1e-9)


def test_thermal_lubricant_properties():
    oil = Lubricant(
        0.039,
        313.15,
        0.0054,
        373.15,
        855.0,
        specific_heat=2090.0,
        thermal_conductivity=0.13,
        volumetric_expansion=6.4e-4,
        specific_heat_slope=3.6,
    )
    assert_allclose(oil.density_at(333.15), 855.0 * (1 - 6.4e-4 * 20.0), rtol=1e-15)
    assert_allclose(oil.specific_heat_at(333.15), 2090.0 + 72.0, rtol=1e-15)
    assert_allclose(
        oil.volumetric_heat_capacity(333.15),
        oil.density_at(333.15) * oil.specific_heat_at(333.15),
        rtol=1e-15,
    )
    assert oil.thermal_conductivity_at(350.0) == 0.13
    # the table viscosities hold with a temperature-dependent density
    assert_allclose(oil.viscosity([313.15, 373.15]), [0.039, 0.0054], rtol=1e-12)
    # pint quantities
    q = Lubricant(
        0.039,
        313.15,
        0.0054,
        373.15,
        855.0,
        specific_heat=Q_(0.4992, "Btu/(lb*degR)"),
        thermal_conductivity=Q_(0.13, "W/(m*degC)"),
        volumetric_expansion=Q_(6.4e-4, "1/K"),
    )
    assert_allclose(q.specific_heat, 2090.0, rtol=1e-3)
    assert_allclose(q.thermal_conductivity, 0.13, rtol=1e-12)
    # an isoviscous lubricant is exactly isoviscous
    flat = Lubricant(0.03, 313.15, 0.03, 373.15, 860.0)
    assert np.all(flat.viscosity(np.linspace(300.0, 400.0, 7)) == 0.03)
    with pytest.raises(ValueError, match="specific_heat"):
        Lubricant(0.039, 313.15, 0.0054, 373.15, 855.0).specific_heat_at(320.0)
    with pytest.raises(ValueError, match="positive"):
        Lubricant(0.039, 313.15, 0.0054, 373.15, 855.0, specific_heat=-1.0)


def test_thermal_mixing_parity_with_the_journal_engine():
    from ross.bearings.fluid_film.thd import temp_mixing_carryover as journal_mixing

    rng = np.random.default_rng(5)
    for operating_type in ("flooded", "axial_flow", "oil_ring_lubricated", "starved"):
        for _ in range(20):
            n = int(rng.integers(1, 9))
            q_in = rng.uniform(1e-6, 1e-4, n)
            q_c = rng.uniform(0.0, 1.5, n) * q_in[rng.permutation(n)]  # both branches
            t_out = rng.uniform(310.0, 360.0, n)
            t_in = rng.uniform(300.0, 330.0, n)
            ours = temp_mixing_carryover(
                n, operating_type, q_in, q_c, 313.15, t_out, t_in
            )
            theirs = journal_mixing(n, operating_type, q_in, q_c, 313.15, t_out, t_in)
            assert_allclose(ours, theirs, rtol=1e-14, atol=0)


def test_thermal_dissipation_equals_the_isoviscous_closed_form():
    mesh = StructuredMesh.sector(0.05715, 0.1143, np.deg2rad(50.0), 9, 11, grading=0.5)
    r, t = mesh.s1_nodes, mesh.s2_nodes
    mu, omega = 0.025, 157.08
    h = (
        40e-6 - 20e-6 * t / t.max() + 30e-6 * (r - r.min())
    )  # positive, bilinear-exact pieces
    # a pressure linear in (r, theta) is reproduced exactly by the Q4 basis
    a, b, c = 1e5, 2e7, 3e6
    p = a + b * r + c * t
    coef = laminar_coefficients(mesh, h, mu)
    phi = film_energy.dissipation(mesh, coef, p, omega)
    rg = mesh.surface_factor  # Gauss-point radius
    hg = mesh.to_gauss(h)
    U = omega * rg
    closed = mu * U**2 / hg + hg**3 / (12.0 * mu) * (b**2 + (c / rg) ** 2)
    assert_allclose(phi, closed, rtol=1e-12)


def test_thermal_power_equals_the_dissipation_integral():
    """With zero edge and cavitation pressures, int U tau dA = int Phi dA exactly."""
    geo = ThrustPadGeometry(
        0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=17, n_theta=21
    )
    problem = ReynoldsProblem(geo.mesh, 157.08)
    c = np.array([40e-6, -3.5e-4, 1e-4])
    sol = problem.solve(geo.film_thickness(c), 0.02)
    flow = film_energy.film_flow(problem, sol)
    A = geo.mesh.gauss_area
    assert_allclose(
        np.sum(flow.shear_power * A), np.sum(flow.dissipation * A), rtol=1e-12
    )
    # the consistent node flows conserve mass exactly
    assert abs(flow.node_flow.sum()) < 1e-12 * np.abs(flow.node_flow).sum()


def test_thermal_infinite_slider_flow_power_and_temperature():
    """Polar strip (V1 set-up) against 1-D quadrature: flow, friction power, T(x).

    Without side leakage the flow per unit width is ``q = U h*/2`` and the
    adiabatic film obeys ``rho c q dT/dx = Phi(x)``, so ``T(x) = T_in +
    int_0^x Phi / (rho c q)``; both follow from 1-D quadrature of the slider.
    """
    R, width, L, U, mu = 100.0, 0.002, 0.05, 10.0, 0.03
    h1, h2, rho_c = 100e-6, 50e-6, 1.7e6
    mesh = StructuredMesh.sector(R - width / 2, R + width / 2, L / R, 3, 81)
    problem = ReynoldsProblem(mesh, U / R, boundary={"inner": None, "outer": None})
    x = (mesh.s2_nodes - 0.0) * R
    h = h1 + (h2 - h1) * x / L
    sol = problem.solve(h, mu)
    flow = film_energy.film_flow(problem, sol)
    T = film_energy.solve_adiabatic(
        mesh, flow, rho_c, flow.inflow, np.full(mesh.n_nodes, 313.15)
    )
    # 1-D reference
    xs = np.linspace(0.0, L, 200001)
    hs = h1 + (h2 - h1) * xs / L
    from scipy.integrate import cumulative_trapezoid

    h_star = np.trapezoid(hs**-2, xs) / np.trapezoid(hs**-3, xs)
    q = U * h_star / 2.0
    dpdx = 6.0 * mu * U * (hs - h_star) / hs**3
    phi = mu * U**2 / hs + hs**3 / (12.0 * mu) * dpdx**2
    power = np.trapezoid(U * (mu * U / hs + hs / 2.0 * dpdx), xs)
    assert_allclose(power, np.trapezoid(phi, xs), rtol=1e-9)
    T_ref = 313.15 + cumulative_trapezoid(phi, xs, initial=0.0) / (rho_c * q)
    flows = film_energy.edge_flows(mesh, flow.node_flow, T)
    assert_allclose(flows["leading"]["in"] / width, q, rtol=2e-3)
    assert_allclose(flows["trailing"]["out"] / width, q, rtol=2e-3)
    P = np.sum(flow.shear_power * mesh.gauss_area) / width
    assert_allclose(P, power, rtol=2e-3)
    # the temperature along the strip (mid row) against the quadrature
    mid = mesh.i_nodes == 1
    order = np.argsort(x[mid])
    T_fe = T[mid][order]
    assert_allclose(
        T_fe, np.interp(x[mid][order], xs, T_ref), atol=2e-3 * (T_ref[-1] - 313.15)
    )
    assert T_fe[-1] - 313.15 > 1.0  # a real rise is checked


def test_thermal_energy_balance(thermal_g):
    """P = sum(rho c_p Q_out T_out) - sum(rho c_p Q_in T_in) within 0.5 %."""
    for sol in thermal_g.results.solutions:
        th = sol.thermal
        for pad in th.pads:
            out = sum(
                pad.flows[e]["out"] * pad.flows[e]["T_out"]
                for e in pad.flows
                if pad.flows[e]["out"] > 0
            )
            inn = sum(
                pad.flows[e]["in"] * pad.flows[e]["T_in"]
                for e in pad.flows
                if pad.flows[e]["in"] > 0
            )
            assert_allclose(RHO_C_G * (out - inn), pad.power, rtol=5e-3)
            # mass: what enters leaves (no cavitation)
            assert_allclose(
                sum(pad.flows[e]["net"] for e in pad.flows),
                0.0,
                atol=1e-12 * pad.outflow,
            )
    # all pads under a misaligned collar
    mis = case_g_thermal(
        collar_misalignment_angle=(2e-5, -1e-5), n_radial=11, n_theta=13
    )
    for pad in mis.results.solutions[0].thermal.pads:
        out = sum(f["out"] * f["T_out"] for f in pad.flows.values() if f["out"] > 0)
        inn = sum(f["in"] * f["T_in"] for f in pad.flows.values() if f["in"] > 0)
        assert_allclose(RHO_C_G * (out - inn), pad.power, rtol=5e-3)


def test_thermal_isoviscous_lubricant_gives_the_isothermal_result():
    oil = dict(
        CASE_G_THERMAL_OIL, liquid_viscosity2=CASE_G_THERMAL_OIL["liquid_viscosity1"]
    )
    speeds = Q_([1500.0, 2500.0], "RPM")
    adiabatic = case_g_thermal(lubricant=oil, speed=speeds)
    isothermal = case_g_thermal(lubricant=oil, speed=speeds, thermal_type=None)
    ra, ri = adiabatic.results, isothermal.results
    assert_allclose(ra.pad_c, ri.pad_c, rtol=1e-12, atol=0)
    assert_allclose(ra.K3, ri.K3, rtol=1e-12, atol=1e-12 * np.abs(ri.K3).max())
    assert_allclose(ra.C3, ri.C3, rtol=1e-12, atol=1e-12 * np.abs(ri.C3).max())
    for table in ("stiffness_table", "damping_table"):
        a, i = getattr(ra, table), getattr(ri, table)
        assert_allclose(a, i, rtol=0, atol=1e-12 * np.abs(i).max())
    # the temperature still rises (it does not feed back into the viscosity)
    assert np.all(ra.operating["T_max_film"] > 313.15 + 5.0)
    assert_allclose(ra.operating["power_loss"], ri.operating["power_loss"], rtol=1e-12)


def test_thermal_flooded_bath_temperature():
    Q = 15e-3 / 60.0  # 15 L/min
    tol = Tolerances(thermal_atol=1e-9)
    # a 2 bar inner (supply-side) pressure drives fresh oil in through the
    # inner edge near the leading edge, so the radial inflow is exercised
    b = case_g_thermal(
        feed_type="flooded",
        oil_flow_v=Q_(15.0, "L/min"),
        tolerances=tol,
        speed=Q_([1500.0, 2000.0], "RPM"),
        inner_pressure=Q_(2.0, "bar"),
    )
    assert b.oil_flow_v == pytest.approx(Q, rel=1e-12)
    table = b.results.operating_table
    for i, sol in enumerate(b.results.solutions):
        th = sol.thermal
        assert th.record.converged
        rise = th.power_loss / (RHO_C_G * Q)
        assert_allclose(th.bath_temperature, 313.15 + rise, rtol=1e-8)
        assert_allclose(table["bath_temperature"][i] - 313.15, rise, rtol=1e-8)
        # the fresh oil (radial inflow) enters at the bath temperature
        pad = th.pads[0]
        assert pad.other_inflow_nodes.any()
        assert pad.fresh_temperature == th.bath_temperature
        assert pad.flows["inner"]["in"] > 0.0
        assert pad.flows["inner"]["T_in"] == th.bath_temperature
        # and the energy balance closes with it
        out = sum(f["out"] * f["T_out"] for f in pad.flows.values() if f["out"] > 0)
        inn = sum(f["in"] * f["T_in"] for f in pad.flows.values() if f["in"] > 0)
        assert_allclose(RHO_C_G * (out - inn), pad.power, rtol=5e-3)
        # not by construction: the bath rise equals the enthalpy rise of the
        # reported fields and flows (the adiabatic film balance), and the
        # equilibrium viscosity is that of the reported temperatures (the
        # outer fixed point is converged, not only the bath formula)
        enthalpy = th.weight * RHO_C_G * (out - inn)
        assert_allclose(
            RHO_C_G * Q * (th.bath_temperature - 313.15), enthalpy, rtol=5e-3
        )
        oil = Lubricant.create(CASE_G_THERMAL_OIL)
        for k, p in enumerate(th.pads):
            assert_allclose(th.viscosity[k], oil.viscosity(p.temperature), rtol=1e-9)
    direct = case_g_thermal()
    assert (
        b.results.operating["T_max_film"][0]
        > direct.results.operating["T_max_film"][0] + 3.0
    )


def test_thermal_inlet_temperature_sets_every_leading_edge_inflow_node():
    b = case_g_thermal(inlet_temperature=Q_(50.5, "degC"))
    th = b.results.solutions[0].thermal
    pad = th.pads[0]
    lead = film_energy.edge_masks(b.geometry.mesh)["leading"]
    # every leading-edge node takes oil in on this pad, and gets the override
    t_in = th.inlet_temperature[0]
    assert_allclose(t_in, 323.65, rtol=1e-15)
    assert np.array_equal(pad.leading_inflow_nodes, lead)
    assert np.all(pad.temperature[pad.leading_inflow_nodes] == t_in)
    assert b.results.operating["inlet_temperature"][0] == t_in
    # the radial inflow (here driven by a 2 bar inner pressure) brings oil at
    # the supply temperature
    b = case_g_thermal(inlet_temperature=t_in, inner_pressure=2e5)
    th = b.results.solutions[0].thermal
    pad = th.pads[0]
    assert th.record.converged
    assert pad.other_inflow_nodes.any() and pad.flows["inner"]["T_in"] == 313.15
    assert np.all(pad.temperature[pad.leading_inflow_nodes] == t_in)
    # pad-dependent values: every pad is solved and takes its own value
    t_pads = 320.0 + np.arange(6.0)
    per_pad = case_g_thermal(inlet_temperature=t_pads, n_radial=11, n_theta=13)
    assert per_pad.symmetric is False
    sol = per_pad.results.solutions[0]
    assert np.array_equal(sol.pads, np.arange(6))
    for k, pad in enumerate(sol.thermal.pads):
        assert pad.leading_inflow_nodes.sum() > 0
        assert np.all(pad.temperature[pad.leading_inflow_nodes] == t_pads[k])
        assert pad.inlet_temperature == t_pads[k]
    with pytest.raises(ValueError, match="same inlet temperature"):
        case_g_thermal(inlet_temperature=t_pads, symmetric=True)


def test_thermal_loop_iterations_on_case_g():
    """At most 8 outer iterations on case G (direct, V12a override, flooded).

    The misaligned cases (all pads solved) take 7 or 8 iterations: they track
    the margin under the limit.
    """
    for kwargs in (
        {},
        dict(inlet_temperature=323.65),
        dict(feed_type="flooded", oil_flow_v=2.5e-4),
        dict(hot_oil_lambda=0.0),
        dict(collar_misalignment_angle=(3e-5, 1e-5)),
        dict(
            feed_type="flooded",
            oil_flow_v=2.5e-4,
            collar_misalignment_angle=(3e-5, 1e-5),
        ),
        dict(
            feed_type="flooded",
            oil_flow_v=2.5e-4,
            collar_misalignment_angle=(4e-5, 0.0),
        ),
    ):
        th = case_g_thermal(**kwargs).results.solutions[0].thermal
        assert th.record.converged, kwargs
        assert th.iterations <= 8, (kwargs, th.iterations)
        assert th.record.residual_history[-1] < 0.01


def test_thermal_failed_warm_start_retries_from_the_cold_guess():
    """Flooded, misaligned case G: the warm-started equilibrium of the second
    evaluation fails (an ~80 K thermal step lifts pads); the cold retry
    converges and so does the loop (was an uncaught LinAlgError)."""
    b = case_g_thermal(
        feed_type="flooded",
        oil_flow_v=Q_(15.0, "L/min"),
        collar_misalignment_angle=(3e-5, 1e-5),
    )
    sol = b.results.solutions[0]
    th = sol.thermal
    assert sol.converged and th.record.converged
    assert th.extras["equilibrium_retries"] >= 1
    assert th.iterations <= 8
    assert 10e-6 < sol.h_min < 20e-6
    assert np.all(np.isfinite(b.results.stiffness_table))
    assert b.kzz[0] > 0.0


def test_thermal_map_failure_reports_the_last_good_evaluation(monkeypatch):
    """When the equilibrium fails after a good evaluation (warm and cold), the
    point is flagged and reports that good evaluation, not the failed iterate."""
    with pytest.warns(ConvergenceWarning, match="thermal_max_iterations"):
        ref = case_g_thermal(
            tolerances=Tolerances(thermal_max_iterations=1),
            collar_misalignment_angle=(3e-5, 1e-5),
            n_radial=11,
            n_theta=13,
        )
    orig = solver_module.ThrustSolver._equilibrium
    calls = []

    def failing_after_first(self, *args, **kwargs):
        eq = orig(self, *args, **kwargs)
        calls.append(eq)
        if len(calls) > 1:
            eq.converged = False
            eq.reason = "singular_jacobian"
        return eq

    monkeypatch.setattr(solver_module.ThrustSolver, "_equilibrium", failing_after_first)
    # the solve of the point only (no pivot continuation after the failure)
    monkeypatch.setattr(solver_module, "_continuable", lambda geometry, model: False)
    with pytest.warns(ConvergenceWarning, match="thermal_map_failed"):
        b = case_g_thermal(
            collar_misalignment_angle=(3e-5, 1e-5), n_radial=11, n_theta=13
        )
    assert len(calls) == 3  # first evaluation, warm start, cold retry
    sol = b.results.solutions[0]
    th = sol.thermal
    assert not sol.converged and sol.reason == "thermal_map_failed"
    assert th.record.reason == "map_failed" and th.extras["equilibrium_retries"] == 1
    # the reported state is the first evaluation, as with a one-iteration cap
    r = ref.results.solutions[0].thermal
    assert_allclose(th.temperature, r.temperature, rtol=1e-12)
    assert_allclose(th.inlet_temperature, r.inlet_temperature, rtol=1e-12)
    assert_allclose(th.power_loss, r.power_loss, rtol=1e-12)
    assert_allclose(b.results.stiffness_table, ref.results.stiffness_table, rtol=1e-12)


def test_singular_pad_tilt_block_gives_nan_coefficients(monkeypatch):
    """A pad whose tilt block is singular (a lifted pad of a failed point)
    flags NaN coefficients with a warning instead of raising."""
    b = case_g_thermal(collar_misalignment_angle=(3e-5, 1e-5), n_radial=11, n_theta=13)
    r = b.results
    K3, C3 = r.K3[0].copy(), r.C3[0].copy()
    K3[1] = 0.0
    C3[1] = 0.0
    with pytest.warns(ConvergenceWarning, match="singular pad tilt block"):
        K, C = r._condense_matrices(
            K3, C3, r.M_eta[0], r.speed[0], np.array([0.0, 10.0]), False
        )
    assert (
        K.shape == C.shape == (2, 3, 3) and np.all(np.isnan(K)) and np.all(np.isnan(C))
    )

    # the element is still built, with NaN coefficients
    from ross.bearings.thrust import results as results_module

    def singular(*args, **kwargs):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(results_module, "condense", singular)
    with pytest.warns(ConvergenceWarning, match="singular pad tilt block"):
        b = case_g_thermal(
            collar_misalignment_angle=(3e-5, 1e-5), n_radial=11, n_theta=13
        )
    assert np.isnan(b.kzz[0])


def test_thermal_mixing_is_consistent_with_the_reported_flows():
    """Inlet temperatures equal the carry-over mixing of the reported pad outputs."""
    b = case_g_thermal(collar_misalignment_angle=(3e-5, 1e-5), n_radial=11, n_theta=13)
    th = b.results.solutions[0].thermal
    pads = th.pads
    q_in = np.array([p.leading_inflow for p in pads])
    q_c = 0.8 * np.array([p.trailing_outflow for p in pads])
    t_tr = np.array([p.trailing_temperature for p in pads])
    expected = temp_mixing_carryover(6, "flooded", q_in, q_c, 313.15, t_tr, np.zeros(6))
    assert_allclose(th.inlet_temperature, expected, rtol=1e-12)
    assert np.ptp(th.inlet_temperature) > 0.1  # the pads differ under misalignment
    # symmetric mode: the pad feeds itself
    sym = case_g_thermal().results.solutions[0].thermal
    p = sym.pads[0]
    lam = min(0.8 * p.trailing_outflow / p.leading_inflow, 1.0)
    assert_allclose(
        sym.inlet_temperature[0],
        lam * p.trailing_temperature + (1 - lam) * 313.15,
        rtol=1e-12,
    )
    table = b.results.operating_table
    assert_allclose(
        table["carry_over_flow"][0],
        np.sum(np.minimum(np.roll(q_c, 1), q_in)),
        rtol=1e-12,
    )


def test_thermal_symmetric_equals_all_pads():
    sym = case_g_thermal(n_radial=11, n_theta=13)
    full = case_g_thermal(n_radial=11, n_theta=13, symmetric=False)
    s, f = sym.results.solutions[0], full.results.solutions[0]
    for k in range(6):
        assert_allclose(f.pad_c[k], s.pad_c[0], rtol=1e-9)
        assert_allclose(
            f.thermal.pads[k].temperature, s.thermal.pads[0].temperature, atol=1e-6
        )
    assert_allclose(
        full.results.stiffness_table,
        sym.results.stiffness_table,
        rtol=0,
        atol=1e-8 * np.abs(sym.results.stiffness_table).max(),
    )
    for col in ("power_loss", "supply_flow", "carry_over_flow", "T_max_film"):
        assert_allclose(
            full.results.operating[col], sym.results.operating[col], rtol=1e-8
        )


def test_thermal_temperature_rise_does_not_depend_on_speed(thermal_g):
    """Adiabatic laminar film at a fixed load: Delta T ~ mu U / h^2 ~ W, so the
    temperature field is the same at every speed and h grows as sqrt(omega)."""
    r = thermal_g.results
    s1, s2 = r.solutions
    assert_allclose(
        s2.thermal.pads[0].temperature, s1.thermal.pads[0].temperature, atol=0.02
    )
    assert_allclose(s2.h_pivot / s1.h_pivot, np.sqrt(s2.speed / s1.speed), rtol=1e-3)
    # P ~ mu U^2 A / h ~ omega^1.5
    assert_allclose(
        r.operating["power_loss"][1] / r.operating["power_loss"][0],
        (s2.speed / s1.speed) ** 1.5,
        rtol=2e-3,
    )
    # the warm start from the first speed needs fewer thermal iterations
    assert s2.thermal.iterations < s1.thermal.iterations


def test_thermal_results_tables_and_persistence(thermal_g, tmp_path):
    r = thermal_g.results
    table = r.operating_table
    assert r.thermal_type == "adiabatic"
    for i, sol in enumerate(r.solutions):
        th = sol.thermal
        row = table.iloc[i]
        assert row["T_max_film"] == th.T_max
        assert row["power_loss"] == th.power_loss
        assert_allclose(row["power_loss"], 6 * th.pads[0].power, rtol=1e-14)
        assert row["inlet_temperature"] == th.inlet_temperature[0]
        assert row["outlet_temperature"] == th.outlet_temperature
        assert row["bath_temperature"] == 313.15
        assert row["thermal_iterations"] == th.iterations
        assert (
            313.15
            < row["inlet_temperature"]
            < row["outlet_temperature"]
            < row["T_max_film"]
        )
        assert row["collar_temperature"] == th.collar_temperature
        assert row["inlet_temperature"] < row["collar_temperature"] < row["T_max_film"]
        # supply + carry-over = leading-edge inflow + radial inflow, all pads
        p = th.pads[0]
        assert_allclose(
            row["supply_flow"] + row["carry_over_flow"],
            6 * (p.leading_inflow + p.other_inflow),
            rtol=1e-12,
        )
        # Re with the local viscosity, Re_mean at the inlet viscosity
        rho = 855.0
        mu_in = thermal_g.lubricant_model.viscosity(th.inlet_temperature[0])
        assert_allclose(
            row["Re_mean"],
            rho * sol.speed * 0.5 * (0.05715 + 0.1143) * sol.h_pivot / mu_in,
            rtol=1e-12,
        )
        assert_allclose(
            row["Re_max"],
            np.max(
                rho
                * sol.speed
                * sol.radius[None, :, None]
                * sol.film_thickness
                / sol.viscosity_field
            ),
            rtol=1e-12,
        )
        # fields
        assert_allclose(
            r.fields["film_temperature"][i, 0],
            thermal_g.geometry.mesh.to_grid(th.pads[0].temperature),
            rtol=0,
        )
    pads = r.pad_table
    first = pads[(pads["speed"] == r.speed[0]) & (pads["pad"] == 3)].iloc[0]
    p = r.solutions[0].thermal.pads[0]
    assert first["power"] == p.power and first["T_max"] == p.T_max
    assert first["flow_leading"] == p.flows["leading"]["net"] < 0.0
    assert (
        first["flow_trailing"] > 0
        and first["flow_inner"] > 0
        and first["flow_outer"] > 0
    )
    assert first["outlet_temperature"] == p.outlet_temperature
    # save / load keeps the per-pad thermal arrays and the tables
    file = tmp_path / "thermal.json"
    r.save(file, fields=True)
    loaded = rs.ThrustPadResults.load(file)
    for key, values in r.pad_thermal.items():
        assert np.array_equal(loaded.pad_thermal[key], values, equal_nan=True), key
    assert loaded.pad_table.equals(pads)
    assert loaded.operating_table.drop(columns="wall_time").equals(
        table.drop(columns="wall_time")
    )
    assert np.array_equal(
        loaded.fields["film_temperature"], r.fields["film_temperature"]
    )
    fig = loaded.plot_temperature_2d()
    assert_allclose(
        np.asarray(fig.data[0].z, float), r.fields["film_temperature"][0, 0], rtol=0
    )


def test_thermal_nonconvergence_is_flagged():
    tol = Tolerances(thermal_max_iterations=1)
    with pytest.warns(ConvergenceWarning, match="thermal"):
        b = case_g_thermal(tolerances=tol)
    row = b.results.operating_table.iloc[0]
    assert not row["converged"]
    assert row["reason"] == "thermal_max_iterations"
    assert row["thermal_iterations"] == 1


def test_thermal_input_validation():
    with pytest.raises(ValueError, match="hot_oil_lambda"):
        case_g_thermal(hot_oil_lambda=1.5)
    with pytest.raises(ValueError, match="oil_flow_v"):
        case_g_thermal(feed_type="flooded", oil_flow_v=-1.0)
    with pytest.raises(ValueError, match="specific heat"):
        case_g_thermal(lubricant=CASE_G_OIL)
    with pytest.raises(ValueError, match="pad_thickness"):
        case_g_thermal(thermal_type="full")
    with pytest.raises(ValueError, match="collar_temperature"):
        ThermalOptions(collar_temperature=100.0)
    with pytest.raises(ValueError, match="feed_type"):
        ThermalOptions(feed_type="spray")
    assert ThermalOptions(inlet_temperature=[320.0, 321.0]).uniform_inlet is False
    # a fixed collar temperature is reported as given
    b = case_g_thermal(collar_temperature=Q_(61.0, "degC"), n_radial=9, n_theta=11)
    assert_allclose(b.results.operating["collar_temperature"][0], 334.15, rtol=1e-12)


@pytest.mark.parametrize(
    "profile",
    [
        dict(profile="step", step_depth=20e-6),
        dict(profile="taper_land", taper_depth=50e-6),
    ],
)
def test_thermal_fixed_pads_step_and_taper(profile):
    """The energy equation uses the film of the Reynolds solve (element-constant step)."""
    b = rs.FixedPadThrust(
        n=0,
        speed=Q_([3000.0], "RPM"),
        axial_load=20e3,
        pad_inner_radius=0.05715,
        pad_outer_radius=0.1143,
        pad_arc=np.deg2rad(50.0),
        n_pads=6,
        lubricant=CASE_G_THERMAL_OIL,
        oil_supply_temperature=313.15,
        thermal_type="adiabatic",
        turbulence=False,
        **profile,
    )
    sol = b.results.solutions[0]
    assert sol.converged and sol.thermal.iterations <= 8
    pad = sol.thermal.pads[0]
    out = sum(f["out"] * f["T_out"] for f in pad.flows.values() if f["out"] > 0)
    inn = sum(f["in"] * f["T_in"] for f in pad.flows.values() if f["in"] > 0)
    assert_allclose(RHO_C_G * (out - inn), pad.power, rtol=5e-3)
    assert sol.thermal.T_max > 330.0


def test_thermal_isoviscous_model_reports_power_and_flows():
    b = case_g(n_radial=17, n_theta=21)
    sol = b.results.solutions[0]
    th = sol.thermal
    assert th.thermal_type is None and th.iterations == 0
    assert np.all(th.pads[0].temperature == 313.15)
    flow = film_energy.film_flow(
        ReynoldsProblem(b.geometry.mesh, sol.speed),
        ReynoldsProblem(b.geometry.mesh, sol.speed).solve(
            b.geometry.reynolds_film(sol.c), sol.viscosity
        ),
    )
    assert_allclose(
        th.pads[0].power,
        np.sum(flow.dissipation * b.geometry.mesh.gauss_area),
        rtol=1e-12,
    )
    assert_allclose(
        b.results.operating["power_loss"][0], 6 * th.pads[0].power, rtol=1e-14
    )


def test_thermal_anderson_fixed_point():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(6, 6))
    A = 0.9 * A / np.linalg.norm(A, 2)  # contraction factor 0.9
    b = rng.normal(size=6)
    x_star = np.linalg.solve(np.eye(6) - A, b)

    def g(x):
        return A @ x + b, None, True

    picard = anderson_fixed_point(
        g, np.zeros(6), atol=1e-10, depth=0, max_iterations=500
    )
    anderson = anderson_fixed_point(
        g, np.zeros(6), atol=1e-10, depth=3, max_iterations=500
    )
    full = anderson_fixed_point(g, np.zeros(6), atol=1e-10, depth=6, max_iterations=500)
    assert (
        picard.record.converged and anderson.record.converged and full.record.converged
    )
    assert anderson.record.iterations < picard.record.iterations / 1.5
    # depth >= dimension: Anderson on a linear map is GMRES-like
    assert full.record.iterations <= 9
    assert_allclose(anderson.x, x_star, atol=1e-8)
    # cap, warning, map failure
    with pytest.warns(ConvergenceWarning, match="fixed_point"):
        capped = anderson_fixed_point(g, np.zeros(6), atol=1e-14, max_iterations=3)
    assert capped.record.reason == "max_iterations" and capped.record.iterations == 3
    failed = anderson_fixed_point(
        lambda x: (x, None, False), np.zeros(2), atol=1.0, warn=False
    )
    assert failed.record.reason == "map_failed"
    # residuals that grow twice switch the loop to relaxed Picard
    count = [0]

    def growing(x):
        count[0] += 1
        if count[0] <= 3:
            return x + float(count[0]), None, True
        return 0.5 * x, None, True

    res = anderson_fixed_point(
        growing, np.array([0.0]), atol=1e-6, max_iterations=80, warn=False
    )
    assert res.picard and res.record.converged
    assert res.record.residual_history[:3] == [1.0, 2.0, 3.0]


# ---------------------------------------------------------------------------
# M6: turbulence (Reichardt eddy viscosity on per-node cross-film columns).
# The test names contain "turb".
from ross.bearings.film.columns import TurbulentFilm  # noqa: E402
from ross.bearings.film.reynolds import generalized_forces  # noqa: E402

TURB_SPEEDS = Q_([5500.0, 12000.0], "RPM")  # case G, Re_max about 300 and about 950


def _same_results(a, b):
    ra, rb = a.results, b.results
    for name in ("pad_c", "K3", "C3", "stiffness_table", "damping_table"):
        assert np.array_equal(getattr(ra, name), getattr(rb, name)), name
    for key in (
        "power_loss",
        "T_max_film",
        "Re_max",
        "supply_flow",
        "newton_iterations",
    ):
        assert np.array_equal(ra.operating[key], rb.operating[key]), key
    for sa, sb in zip(ra.solutions, rb.solutions, strict=True):
        assert np.array_equal(sa.pressure, sb.pressure)
        for pa, pb in zip(sa.thermal.pads, sb.thermal.pads, strict=True):
            assert np.array_equal(pa.temperature, pb.temperature)


@pytest.mark.parametrize(
    "build",
    [
        lambda **kw: case_g(**kw),
        lambda **kw: case_g_thermal(speed=Q_([1500.0, 3000.0], "RPM"), **kw),
        lambda **kw: case_g_thermal(
            collar_misalignment_angle=(2e-5, -1e-5), n_radial=11, n_theta=13, **kw
        ),
    ],
    ids=["isoviscous", "adiabatic_sweep", "adiabatic_all_pads"],
)
def test_turbulence_laminar_film_equals_turbulence_off(build):
    """Every node below re_laminar: turbulence=True gives the laminar results exactly."""
    lam = build(turbulence=False)
    tur = build(turbulence=True)
    assert np.all(tur.results.operating["Re_max"] < 500.0)
    _same_results(lam, tur)
    for sol in tur.results.solutions:
        assert sol.turbulence.record.converged and sol.turbulence.record.iterations == 1
        assert sol.turbulence.turbulent_fraction == 0.0
        assert any(r.name == "turbulence" for r in sol.records)
    assert all(sol.turbulence is None for sol in lam.results.solutions)


def test_turbulence_node_at_re_laminar_is_laminar():
    """B15 on the element: re_laminar equal to the largest nodal Re keeps the film laminar."""
    from ross.bearings.film.columns import turbulent_film

    speed = Q_([16000.0], "RPM")
    lam = case_g(speed=speed)
    sol = lam.results.solutions[0]
    geo, mu, rho = lam.geometry, sol.viscosity, sol.density
    film = turbulent_film(
        geo.mesh,
        geo.film_thickness(sol.c),
        geo.mesh.from_grid(sol.pressure[0]),
        mu,
        rho,
        sol.speed,
        1e3,
        2e3,
    )
    re_max = float(film.reynolds.max())
    assert 400.0 < re_max < 1000.0
    at = case_g(
        speed=speed, turbulence=True, re_laminar=re_max, re_turbulent=2 * re_max
    )
    _same_results_iso = [
        np.array_equal(getattr(lam.results, n), getattr(at.results, n))
        for n in ("pad_c", "K3", "C3", "stiffness_table", "damping_table")
    ]
    assert all(_same_results_iso)
    below = case_g(
        speed=speed, turbulence=True, re_laminar=0.95 * re_max, re_turbulent=2 * re_max
    )
    assert below.results.solutions[0].turbulence.turbulent_fraction > 0.0
    assert not np.array_equal(below.results.pad_c, lam.results.pad_c)


def test_turbulence_V15_trend_case_g():
    """V15 (qualitative): equal below re_laminar; at Re_max 900-1170 more power, h_min within 30 %."""
    lam = case_g_thermal(speed=TURB_SPEEDS)
    tur = case_g_thermal(speed=TURB_SPEEDS, turbulence=True)
    tl, tt = lam.results.operating_table, tur.results.operating_table
    assert bool(tt["converged"].all())
    # Re_max about 300 at the first speed, in the Mikula 1986 turbulent range at the second
    assert 250.0 < tl["Re_max"][0] < 350.0
    assert 900.0 <= tl["Re_max"][1] <= 1170.0 and 900.0 <= tt["Re_max"][1] <= 1170.0
    # first speed: laminar everywhere, identical
    for name in ("pad_c", "K3", "C3"):
        assert np.array_equal(
            getattr(lam.results, name)[0], getattr(tur.results, name)[0]
        )
    assert tt["power_loss"][0] == tl["power_loss"][0]
    # second speed: turbulent power above laminar, h_min within 30 %
    sol = tur.results.solutions[1]
    assert sol.turbulence.turbulent_fraction > 0.3
    assert tt["power_loss"][1] > 1.1 * tl["power_loss"][1]
    assert abs(tt["h_min"][1] / tl["h_min"][1] - 1.0) < 0.3
    assert tt["T_max_film"][1] > tl["T_max_film"][1]


def test_turbulence_energy_and_power_use_the_turbulent_columns():
    """Energy balance, int U tau = int Phi and the reported power with the turbulent F0, F2."""
    b = case_g_thermal(speed=Q_([12000.0], "RPM"), turbulence=True)
    sol = b.results.solutions[0]
    film = sol.turbulence.films[0]
    assert film.turbulent.mean() > 0.3
    pad = sol.thermal.pads[0]
    out = sum(f["out"] * f["T_out"] for f in pad.flows.values() if f["out"] > 0)
    inn = sum(f["in"] * f["T_in"] for f in pad.flows.values() if f["in"] > 0)
    assert_allclose(RHO_C_G * (out - inn), pad.power, rtol=5e-3)
    # the film state of the reported equilibrium, recomputed with the frozen columns
    geo = b.geometry
    problem = ReynoldsProblem(geo.mesh, sol.speed)
    rs_sol = problem.solve(geo.reynolds_film(sol.c), film)
    assert_allclose(
        geo.mesh.to_grid(rs_sol.p),
        sol.pressure[0],
        rtol=0,
        atol=1e-9 * sol.pressure.max(),
    )
    flow = film_energy.film_flow(problem, rs_sol)
    A = geo.mesh.gauss_area
    P = np.sum(flow.shear_power * A)
    assert_allclose(P, pad.power, rtol=1e-9)
    assert_allclose(P, np.sum(flow.dissipation * A), rtol=1e-12)
    # the turbulent F0 raises the shear power over the laminar film at the same state
    lam = problem.solve(geo.reynolds_film(sol.c), film.viscosity)
    P_lam = np.sum(film_energy.film_flow(problem, lam).shear_power * A)
    assert P > 1.1 * P_lam


def test_turbulence_stiffness_is_the_frozen_eddy_viscosity_jacobian():
    """K3 of a turbulent point = central FD of Q at frozen columns (V4 on the element)."""
    b = case_g_thermal(
        speed=Q_([12000.0], "RPM"), turbulence=True, n_radial=11, n_theta=13
    )
    sol = b.results.solutions[0]
    film = sol.turbulence.films[0]
    geo = b.geometry
    problem = ReynoldsProblem(geo.mesh, sol.speed)
    Phi, S = geo.basis, geo.load_vectors
    c = sol.c
    Kfd = np.zeros((3, 3))
    for j, d in enumerate([c[0] * 1e-5, 1e-8, 1e-8]):
        e = np.zeros(3)
        e[j] = d
        qp = generalized_forces(S, problem.solve(geo.reynolds_film(c + e), film).p)
        qm = generalized_forces(S, problem.solve(geo.reynolds_film(c - e), film).p)
        Kfd[:, j] = -(qp - qm) / (2 * d)
    assert np.all(np.abs(sol.K3 - Kfd) <= 1e-7 * np.abs(Kfd)), np.abs(
        sol.K3 - Kfd
    ) / np.abs(Kfd)
    assert_allclose(sol.C3, sol.C3.T, rtol=1e-12, atol=0)
    # the equilibrium holds with the reported columns: load and zero pivot moments
    Q = generalized_forces(S, problem.solve(geo.reynolds_film(c), film).p)
    assert_allclose(Q[0], 52265.0 / 6, rtol=1e-7)
    assert np.all(np.abs(Q[1:]) < 1e-7 * Q[0] * geo.pad_length)


def test_turbulence_symmetric_and_all_pads_agree():
    kw = dict(speed=Q_([12000.0], "RPM"), turbulence=True, n_radial=11, n_theta=13)
    sym = case_g_thermal(**kw)
    allp = case_g_thermal(symmetric=False, **kw)
    assert not allp.results.symmetric
    assert_allclose(
        allp.results.pad_c[0],
        np.repeat(sym.results.pad_c[0], 6, axis=0),
        rtol=1e-9,
        atol=1e-15,
    )
    for table in ("stiffness_table", "damping_table"):
        a, s = getattr(allp.results, table), getattr(sym.results, table)
        assert_allclose(a, s, rtol=0, atol=1e-9 * np.abs(s).max())
    assert_allclose(
        allp.results.operating["power_loss"],
        sym.results.operating["power_loss"],
        rtol=1e-9,
    )


def test_turbulence_isoviscous_and_misaligned_converge():
    speeds = Q_([14000.0, 16000.0], "RPM")
    for kw in (dict(), dict(collar_misalignment_angle=(3e-5, 1e-5))):
        lam = case_g(speed=speeds, **kw)
        tur = case_g(speed=speeds, turbulence=True, **kw)
        tt, tl = tur.results.operating_table, lam.results.operating_table
        assert bool(tt["converged"].all())
        for sol in tur.results.solutions:
            assert sol.turbulence.record.converged and sol.turbulence.columns_converged
            assert sol.turbulence.turbulent_fraction > 0.0
            assert sol.turbulence.record.iterations <= 10
            assert_allclose(np.sum(sol.pad_loads), 52265.0, rtol=1e-7)
        assert np.all(tt["power_loss"] > tl["power_loss"])
        # the second speed starts from the first one's columns
        assert (
            tur.results.solutions[1].turbulence.record.iterations
            <= tur.results.solutions[0].turbulence.record.iterations + 1
        )


def test_turbulence_loop_cap_warns_and_flags():
    tol = Tolerances(turbulence_max_iterations=1)
    with pytest.warns(ConvergenceWarning, match="turbulence_max_iterations"):
        b = case_g(speed=Q_([16000.0], "RPM"), turbulence=True, tolerances=tol)
    row = b.results.operating_table.iloc[0]
    assert not bool(row["converged"]) and row["reason"] == "turbulence_max_iterations"
    assert np.all(np.isfinite(b.results.stiffness_table))


def test_turbulence_model_inputs():
    oil = Lubricant(0.039, 313.15, 0.0054, 373.15, 855.0)
    with pytest.raises(ValueError, match="turbulence"):
        ThrustModel(oil, turbulence="yes")
    with pytest.raises(ValueError, match="re_laminar"):
        ThrustModel(oil, turbulence=True, re_laminar=1000.0, re_turbulent=500.0)
    with pytest.raises(ValueError, match="re_laminar"):
        case_g(turbulence=True, re_laminar=1000.0, re_turbulent=900.0)
    with pytest.raises(ValueError, match="turbulence"):
        case_g(turbulence="yes")
    with pytest.raises(ValueError, match="turbulence_atol"):
        Tolerances(turbulence_atol=0.0)
    assert TurbulentFilm.laminar(0.02, 4).is_laminar


# ---------------------------------------------------------------------------
# full thermal model (pad conduction, convection, collar)
# ---------------------------------------------------------------------------
from ross.bearings.film.energy import cross_film_points  # noqa: E402
from ross.bearings.film.mesh import StructuredMesh  # noqa: E402
from ross.bearings.thrust import thermal as thermal_module  # noqa: E402
from ross.bearings.thrust.conduction import PAD_FACES, PadConduction  # noqa: E402
from ross.bearings.thrust.thermal import (  # noqa: E402
    back_face_coefficient,
    pad_conduction,
    pad_convection_coefficients,
    radial_face_coefficient,
)

PAD_THICKNESS_G = 0.02858


def case_g_full(**kwargs):
    """Case G, full THD, laminar, V12b feed (flooded 15 L/min, collar 61 degC)."""
    args = dict(
        thermal_type="full",
        pad_thickness=PAD_THICKNESS_G,
        feed_type="flooded",
        oil_flow_v=15e-3 / 60.0,
        collar_temperature=334.15,
        hot_oil_lambda=0.8,
    )
    args.update(kwargs)
    return case_g_thermal(**args)


@pytest.fixture(scope="module")
def full_g():
    return case_g_full()


def _cross_film_weights(eta):
    d = np.diff(eta)
    w = np.zeros(eta.size)
    w[:-1] += 0.5 * d
    w[1:] += 0.5 * d
    return w


@pytest.mark.parametrize("n_layers, grading", [(1, 0.0), (4, 0.0), (8, 0.5)])
def test_full_slab_conduction_matches_the_1d_solution(n_layers, grading):
    # uniform heat into the surface, convection on the back face only (side
    # faces adiabatic): T(depth) is linear, T_back = T_a + q/H,
    # T_top = T_back + q t/k; then a Robin film-side condition in series
    mesh = StructuredMesh.sector(0.05, 0.11, 0.8, 7, 9)
    t, k, H, q, T_a = 0.025, 45.0, 850.0, 3.0e4, 318.15
    pad = PadConduction(mesh, t, k, n_layers=n_layers, grading=grading)
    conv = {"back": (H, "unit")}
    T = pad.solve(pad.surface_load(np.full(mesh.n_nodes, q)), T_a, conv)
    T_back = T_a + q / H
    exact = T_back + q * (t - pad.depth) / k
    assert_allclose(
        T, np.repeat(exact[:, None], mesh.n_nodes, axis=1), rtol=1e-6, atol=0
    )
    assert_allclose(T, np.repeat(exact[:, None], mesh.n_nodes, axis=1), rtol=1e-12)
    # Robin on the surface: heat G (T* - T_top) per area; series resistances
    G, T_star = 2.0e3, 400.0
    area = pad.surface_load(np.ones(mesh.n_nodes))  # lumped surface areas
    T = pad.solve(
        np.zeros(mesh.n_nodes), T_a, conv, robin=G * area, robin_temperature=T_star
    )
    q_r = (T_star - T_a) / (1.0 / G + t / k + 1.0 / H)
    assert_allclose(T[0], T_star - q_r / G, rtol=1e-12)
    assert_allclose(T[-1], T_a + q_r / H, rtol=1e-12)


def test_full_pad_conduction_balance_faces_and_interpolation():
    mesh = StructuredMesh.sector(0.05715, 0.1143, np.deg2rad(50.0), 9, 11)
    pad = PadConduction(mesh, PAD_THICKNESS_G, 50.0, n_layers=6)
    conv = {
        "back": (300.0, "power"),
        "leading": (600.0, "power"),
        "trailing": (600.0, "power"),
        "inner": (800.0, "unit"),
        "outer": (900.0, "unit"),
    }
    rng = np.random.default_rng(3)
    heat = rng.uniform(0.0, 2.0, mesh.n_nodes)
    T = pad.solve(heat, 320.0, conv)
    faces = pad.face_heat(T, 320.0, conv)
    assert set(faces) == set(PAD_FACES)
    assert_allclose(sum(faces.values()), heat.sum(), rtol=1e-10)
    assert all(v > 0.0 for v in faces.values())
    # the r^0.7 law: a uniform excess temperature loses (int r^0.7 r dr dtheta) H
    T1 = np.full_like(T, 321.0)
    back = pad.face_heat(T1, 320.0, {"back": (300.0, "power")})["back"]
    ri, ro, beta = mesh.s1[0], mesh.s1[-1], mesh.s2[-1]
    assert_allclose(back, 300.0 * beta * (ro**2.7 - ri**2.7) / 2.7, rtol=2e-4)
    # trilinear interpolation reproduces nodal values and linear fields
    assert_allclose(
        pad.temperature_at(T, mesh.s1_nodes[5], mesh.s2_nodes[5], pad.depth[2]),
        T[2, 5],
        rtol=1e-14,
    )
    lin = 300.0 + 100.0 * pad.depth[:, None] + 2.0 * mesh.s2_nodes[None, :] + 0 * T
    assert_allclose(
        pad.temperature_at(lin, 0.08, 0.3, 0.0105), 300.0 + 1.05 + 0.6, rtol=1e-14
    )
    with pytest.raises(ValueError, match="positive convection"):
        pad.solve(heat, 320.0, {})
    with pytest.raises(ValueError, match="outside"):
        pad.temperature_at(T, 0.2, 0.3, 0.0)
    # factors are kept while the convection does not change
    n = pad.factorizations
    pad.solve(heat, 330.0, conv)
    assert pad.factorizations == n


def test_full_back_face_coefficient_case_g():
    # Heinrichson 2007 eq. 2.18 in SI: 971 W/m^2K at r = 85.725 mm,
    # mu = 0.020 Pa s, 1500 rpm
    L = (0.05715 + 0.1143) * np.deg2rad(50.0) / 2.0
    H = back_face_coefficient(1500.0 * np.pi / 30.0, 0.085725, 0.020, L)
    assert abs(H / 971.0 - 1.0) < 0.01
    assert_allclose(
        H, 25.5 * (157.0796 * 0.085725) ** 0.7 * 0.02**-0.2 * L**-0.4, rtol=1e-6
    )
    # laminar boundary layer on the radial faces (eq. 2.17)
    Hr = radial_face_coefficient(157.08, 0.1143, 0.8727, 855.0, 0.02, 2090.0, 0.13)
    Re = 855.0 * 157.08 * 0.1143**2 * 0.8727 / 0.02
    Pr = 2090.0 * 0.02 / 0.13
    assert_allclose(
        Hr, 0.332 * 0.13 * Re**0.5 * Pr ** (1 / 3) / (0.1143 * 0.8727), rtol=1e-12
    )
    geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6)
    oil = Lubricant.create(CASE_G_THERMAL_OIL)
    conv = pad_convection_coefficients(geo, 157.08, oil, 320.0)
    assert conv["back"][1] == "power" and conv["inner"][1] == "unit"
    assert_allclose(conv["leading"][0], 2.0 * conv["back"][0], rtol=1e-15)
    assert_allclose(
        conv["back"][0] * 0.085725**0.7,
        back_face_coefficient(157.08, 0.085725, float(oil.viscosity(320.0)), L),
        rtol=1e-12,
    )
    assert pad_convection_coefficients(geo, 157.08, oil, 320.0, 700.0)["outer"] == (
        700.0,
        "unit",
    )


def test_full_global_energy_balance(full_g):
    sol = full_g.results.solutions[0]
    pad = sol.thermal.pads[0]
    film = pad.film
    # the march's own balance: outflow enthalpy + wall heat = its dissipation
    own = pad.convected_heat + pad.heat_to_pad + pad.heat_to_collar
    assert_allclose(own, film.dissipation_power(), rtol=1e-9)
    # spec: dissipation = convected + conducted to the pad + to the collar,
    # 1 %, with the dissipation integral of the Reynolds solution
    assert abs(own / pad.dissipation - 1.0) < 0.01
    # independent of the march's face fluxes: the consistent boundary flows of
    # the Reynolds solution at the mixing-cup temperatures of the edge columns
    node_flow = film_flow_of(full_g, sol)
    convected = film.enthalpy_outflow(node_flow)
    assert (
        abs((convected + pad.heat_to_pad + pad.heat_to_collar) / pad.dissipation - 1.0)
        < 0.01
    )
    # the pad loses to the bath exactly what the film gives it
    conduction = pad_conduction(full_g.geometry, PAD_THICKNESS_G, 50.0)
    faces = conduction.face_heat(
        pad.pad_temperature, pad.ambient_temperature, pad.convection
    )
    assert_allclose(sum(faces.values()), pad.heat_to_pad, rtol=1e-9)
    # interface: film wall temperature = pad surface temperature
    assert np.max(np.abs(film.temperature[:, 0] - pad.pad_temperature[0])) < 0.01
    # flooded bath: T_s + P / (rho c_p Q)
    th = sol.thermal
    assert_allclose(
        th.bath_temperature,
        313.15 + th.power_loss / (RHO_C_G * 15e-3 / 60.0),
        rtol=1e-6,
    )


def film_flow_of(bearing, sol):
    from ross.bearings.film.energy import film_flow

    solver = ThrustSolver(bearing.geometry, sol.operating, bearing.model)
    mu = bearing.geometry.mesh.from_grid(sol.viscosity_field[0])
    eta = cross_film_points(21)
    columns = thermal_module.ColumnFilm.from_viscosity(
        eta, bearing.lubricant_model.viscosity(sol.thermal.pads[0].film.temperature)
    )
    # the equilibrium is at the viscosity of the last thermal iterate, the
    # reported film one evaluation later (thermal_atol = 0.01 K apart)
    assert_allclose(columns.viscosity, mu, rtol=1e-3)
    rsol = solver.problem.solve(bearing.geometry.film_thickness(sol.c), columns)
    return film_flow(solver.problem, rsol).node_flow


def test_full_mesh_refinement_case_g(full_g):
    # T_max changes by less than 0.5 K from 17 x 21 to 25 x 31 (observed 0.01 K)
    fine = case_g_full(n_radial=25, n_theta=31)
    t0 = full_g.results.solutions[0].thermal.T_max
    t1 = fine.results.solutions[0].thermal.T_max
    assert abs(t1 - t0) < 0.5
    assert abs(fine.results.h_min[0] / full_g.results.h_min[0] - 1.0) < 0.01


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(
            feed_type="direct",
            oil_flow_v=None,
            collar_temperature="averaged_film_temperature",
        ),
        dict(collar_temperature="no_heat_flux"),
        dict(
            feed_type="direct",
            oil_flow_v=None,
            collar_temperature="averaged_film_temperature",
            collar_misalignment_angle=(3e-5, 1e-5),
        ),
    ],
    ids=["averaged", "no_heat_flux", "averaged_all_pads"],
)
def test_full_collar_and_inlet_closures(kwargs):
    b = case_g_full(**kwargs)
    sol = b.results.solutions[0]
    th = sol.thermal
    assert sol.converged
    mesh = b.geometry.mesh
    w = mesh.mass_matvec(np.ones(mesh.n_nodes)) / mesh.area
    we = _cross_film_weights(cross_film_points(21))
    if kwargs["collar_temperature"] == "no_heat_flux":
        total = sum(p.heat_to_collar for p in th.pads)
        assert abs(total) < 1e-5 * sum(p.dissipation for p in th.pads)
    else:
        mean = np.mean([w @ (p.film.temperature @ we) for p in th.pads])
        assert abs(th.collar_temperature - mean) < 1e-3
    # carry-over mixing of every pad from its upstream pad (symmetric: itself)
    n_s = len(th.pads)
    for k, p in enumerate(th.pads):
        up = th.pads[(k - 1) % n_s]
        wk = min(0.8 * up.trailing_outflow / p.leading_inflow, 1.0)
        mixed = wk * up.trailing_temperature + (1.0 - wk) * th.fresh_temperature
        assert abs(th.inlet_temperature[k] - mixed) < 1e-3
        # the leading-edge inflow carries the inlet temperature
        lead = p.leading_inflow_nodes
        assert_allclose(
            p.film.temperature[lead][:, 1:-1],
            th.inlet_temperature[k],
            rtol=0,
            atol=1e-9,
        )
        # the collar wall is at the collar temperature
        assert_allclose(p.film.temperature[:, -1], th.collar_temperature, atol=1e-9)
    assert th.T_max_pad < th.T_max


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        # free collar: the pivot at 65 % (at 60 % the rigid pad of case G loses
        # its tilting equilibrium with this profile and a free collar)
        dict(
            collar_temperature="averaged_film_temperature", pivot_angle=np.deg2rad(32.5)
        ),
    ],
    ids=["fixed_collar", "averaged_collar"],
)
def test_full_parabolic_inlet_profile(kwargs):
    """inlet_profile="parabolic" (Heinrichson 2007 eq. 2.26): closures and energy still hold."""
    b = case_g_full(inlet_profile="parabolic", **kwargs)
    sol = b.results.solutions[0]
    th = sol.thermal
    assert sol.converged
    assert b.inlet_profile == "parabolic"
    pad = th.pads[0]
    film = pad.film
    eta = cross_film_points(21)
    # the march's inflow: collar temperature on the collar, colder pad side,
    # T_c - dT (1 - eta^2) with one dT
    t = film.inlet_temperature
    assert_allclose(t[:, -1], th.collar_temperature, rtol=0, atol=1e-9)
    dT = th.collar_temperature - t[0, 0]
    assert_allclose(
        t,
        np.broadcast_to(th.collar_temperature - dT * (1.0 - eta**2), t.shape),
        rtol=0,
        atol=1e-9,
    )
    assert t[0, 0] < th.inlet_temperature[0] < th.collar_temperature
    # carry-over mixing on the mixing-cup inlet temperature
    wk = min(0.8 * pad.trailing_outflow / pad.leading_inflow, 1.0)
    mixed = wk * pad.trailing_temperature + (1.0 - wk) * th.fresh_temperature
    assert abs(th.inlet_temperature[0] - mixed) < 1e-3
    if kwargs:
        mesh = b.geometry.mesh
        w = mesh.mass_matvec(np.ones(mesh.n_nodes)) / mesh.area
        assert (
            abs(
                th.collar_temperature
                - w @ (film.temperature @ _cross_film_weights(eta))
            )
            < 1e-2
        )  # thermal_atol
    # energy: the march's balance and the dissipation of the Reynolds solution
    own = pad.convected_heat + pad.heat_to_pad + pad.heat_to_collar
    assert_allclose(own, film.dissipation_power(), rtol=1e-9)
    assert abs(own / pad.dissipation - 1.0) < 0.01
    # same inlet enthalpy as the uniform inflow: a colder pad side, so a
    # cooler leading-edge pad than with the uniform profile
    uniform = case_g_full(**kwargs).results.solutions[0].thermal.pads[0]
    lead = pad.leading_inflow_nodes
    assert np.mean(pad.pad_temperature[0][lead]) < np.mean(
        uniform.pad_temperature[0][lead]
    )


def test_full_inlet_profile_validation():
    with pytest.raises(ValueError, match="inlet_profile must be one of"):
        case_g_full(inlet_profile="linear")
    with pytest.raises(ValueError, match='needs thermal_type="full"'):
        case_g_thermal(inlet_profile="parabolic")
    with pytest.raises(ValueError, match="inlet_profile must be one of"):
        ThermalOptions(inlet_profile="cubic")


def test_full_fixed_collar_is_the_wall_temperature(full_g):
    th = full_g.results.solutions[0].thermal
    assert th.collar_temperature == 334.15
    assert_allclose(th.pads[0].film.temperature[:, -1], 334.15, atol=1e-12)
    table = full_g.results.operating_table
    assert table["collar_temperature"][0] == 334.15
    assert_allclose(table["T_max_pad"][0], th.T_max_pad, rtol=0)
    assert 300.0 < th.T_max_pad < th.T_max


def test_full_isoviscous_lubricant_reproduces_the_isoviscous_equilibrium():
    # a viscosity independent of temperature makes the column film the
    # laminar film: the mechanical solution equals the isoviscous model's
    oil = dict(CASE_G_THERMAL_OIL, liquid_viscosity2=0.039)
    iso = case_g_thermal(lubricant=oil, thermal_type=None, n_radial=9, n_theta=11)
    full = case_g_full(lubricant=oil, n_radial=9, n_theta=11)
    si, sf = iso.results.solutions[0], full.results.solutions[0]
    assert sf.converged
    assert_allclose(sf.pad_c, si.pad_c, rtol=1e-9)
    assert_allclose(sf.pad_K3, si.pad_K3, rtol=1e-8)
    assert_allclose(sf.pad_C3, si.pad_C3, rtol=1e-8)
    assert_allclose(sf.thermal.power_loss, si.thermal.power_loss, rtol=1e-9)


def test_full_turbulence_on_a_laminar_film_is_identical():
    lam = case_g_full(n_radial=9, n_theta=11)
    turb = case_g_full(n_radial=9, n_theta=11, turbulence=True)
    sl, st = lam.results.solutions[0], turb.results.solutions[0]
    assert st.turbulence.turbulent_fraction == 0.0
    assert np.array_equal(sl.pad_c, st.pad_c)
    assert np.array_equal(sl.pad_K3, st.pad_K3)
    assert np.array_equal(
        sl.thermal.pads[0].film.temperature, st.thermal.pads[0].film.temperature
    )
    assert np.array_equal(
        sl.thermal.pads[0].pad_temperature, st.thermal.pads[0].pad_temperature
    )


def test_full_turbulent_point_converges_and_conserves():
    b = case_g_full(
        speed=Q_([12000.0], "RPM"),
        turbulence=True,
        feed_type="direct",
        oil_flow_v=None,
        n_radial=11,
        n_theta=13,
    )
    sol = b.results.solutions[0]
    pad = sol.thermal.pads[0]
    assert sol.converged
    assert sol.turbulence.turbulent_fraction > 0.5
    own = pad.convected_heat + pad.heat_to_pad + pad.heat_to_collar
    assert abs(own / pad.dissipation - 1.0) < 0.01


def test_full_symmetric_and_all_pads_agree():
    sym = case_g_full(n_radial=9, n_theta=11)
    allp = case_g_full(n_radial=9, n_theta=11, symmetric=False)
    s, a = sym.results.solutions[0], allp.results.solutions[0]
    assert a.converged and not a.symmetric
    assert_allclose(a.pad_c, np.repeat(s.pad_c, 6, axis=0), rtol=1e-5, atol=1e-12)
    assert abs(a.thermal.T_max - s.thermal.T_max) < 0.01
    assert_allclose(a.thermal.power_loss, s.thermal.power_loss, rtol=1e-5)
    K = sym.results.stiffness_table
    assert_allclose(
        allp.results.stiffness_table, K, rtol=1e-4, atol=1e-9 * np.abs(K).max()
    )


def test_full_speed_sweep_warm_start():
    b = case_g_full(speed=Q_([1500.0, 3000.0], "RPM"), n_radial=11, n_theta=13)
    res = b.results
    assert np.all(res.converged)
    it = res.operating["thermal_iterations"]
    assert it[1] <= it[0]
    assert res.operating["T_max_film"][1] > res.operating["T_max_film"][0]


def test_full_forced_non_convergence_warns_and_flags():
    tol = Tolerances(thermal_max_iterations=1)
    with pytest.warns(ConvergenceWarning):
        b = case_g_full(n_radial=9, n_theta=11, tolerances=tol)
    row = b.results.operating_table.iloc[0]
    assert not row["converged"]
    assert row["reason"] == "thermal_max_iterations"
    assert np.isfinite(b.results.stiffness_table).all()


def test_full_input_validation():
    with pytest.raises(ValueError, match="pad_thickness"):
        case_g_thermal(thermal_type="full")
    with pytest.raises(ValueError, match="pad_thickness must be positive"):
        case_g_full(pad_thickness=-0.01)
    with pytest.raises(ValueError, match="pad_convection"):
        case_g_full(pad_convection=0.0)
    with pytest.raises(ValueError, match="thermal conductivity"):
        oil = {
            k: v
            for k, v in CASE_G_THERMAL_OIL.items()
            if k != "liquid_thermal_conductivity"
        }
        case_g_full(lubricant=oil)
    with pytest.raises(ValueError, match="pad_thickness"):
        ThrustModel(Lubricant.create(CASE_G_THERMAL_OIL), thermal_type="full")
    # pint quantities convert
    b = case_g_full(
        n_radial=9,
        n_theta=11,
        pad_thickness=Q_(28.58, "mm"),
        pad_convection=Q_(0.08, "W/(cm**2*K)"),
        pad_conductivity=Q_(50.0, "W/(m*K)"),
    )
    assert_allclose(b.pad_thickness, PAD_THICKNESS_G, rtol=1e-12)
    assert_allclose(b.pad_convection, 800.0, rtol=1e-12)
    th = b.results.solutions[0].thermal
    assert th.pads[0].convection["back"] == (800.0, "unit")


def test_full_results_fields_plots_and_persistence(full_g, tmp_path):
    res = full_g.results
    f = res.fields
    pad = res.solutions[0].thermal.pads[0]
    mesh = full_g.geometry.mesh
    assert f["pad_temperature_depth"].shape == (1, 1, 9, 17, 21)
    assert_allclose(f["pad_depth"][[0, -1]], [0.0, PAD_THICKNESS_G], rtol=1e-14)
    assert np.array_equal(
        f["pad_temperature"][0, 0], mesh.to_grid(pad.pad_temperature[0])
    )
    assert np.array_equal(
        f["pad_temperature_depth"][0, 0, 0], f["pad_temperature"][0, 0]
    )
    assert np.array_equal(
        f["film_temperature_max"][0, 0], mesh.to_grid(pad.film.temperature.max(axis=1))
    )
    assert np.all(f["film_temperature_max"] >= f["film_temperature"])
    assert res.operating_table["T_max_pad"][0] == np.max(f["pad_temperature"])
    row = res.pad_table.iloc[0]
    assert_allclose(row["heat_to_pad"], pad.heat_to_pad, rtol=0)
    fig = res.plot_pad_temperature_3d()
    assert_allclose(np.asarray(fig.data[0].z), f["pad_temperature"][0][0], rtol=0)
    fig = res.plot_temperature_2d(surface="pad")
    assert_allclose(np.asarray(fig.data[0].z), f["pad_temperature"][0][0], rtol=0)
    path = tmp_path / "full.toml"
    res.save(path, fields=True)
    loaded = type(res).load(path)
    for name in (
        "pad_temperature",
        "pad_temperature_depth",
        "pad_depth",
        "film_temperature_max",
    ):
        assert np.array_equal(loaded.fields[name], f[name]), name
    assert loaded.pad_table.equals(res.pad_table)


def test_public_docstrings_carry_no_work_log_labels():
    # internal milestone labels and spec section references do not belong in
    # public docstrings
    import importlib
    import inspect
    import pkgutil
    import re

    import ross.bearings.film as film
    import ross.bearings.thrust as thrust

    label = re.compile(r"\bM(?:1[01]|[1-9])[ab]\b|\(M\d+\)|§|\bspec section\b")
    found = []
    for pkg in (thrust, film):
        for info in pkgutil.iter_modules(pkg.__path__):
            mod = importlib.import_module(f"{pkg.__name__}.{info.name}")
            objects = [mod] + [
                obj
                for _, obj in inspect.getmembers(mod)
                if getattr(obj, "__module__", None) == mod.__name__
            ]
            for obj in list(objects):
                if inspect.isclass(obj):
                    objects += [
                        m for _, m in inspect.getmembers(obj, inspect.isfunction)
                    ]
            for obj in objects:
                doc = inspect.getdoc(obj) or ""
                if label.search(doc):
                    found.append(f"{mod.__name__}:{getattr(obj, '__name__', '')}")
    assert not found, found


def test_full_film_points_is_a_bearing_argument(full_g):
    # the cross-film resolution of the full model is reachable directly on the
    # bearing element
    fine = case_g_full(film_points=41)
    assert fine.film_points == 41 and fine.thermal_options.film_points == 41
    assert full_g.thermal_options.film_points == 21
    s21, s41 = full_g.results.solutions[0], fine.results.solutions[0]
    assert s41.converged
    assert s41.thermal.pads[0].film.temperature.shape[-1] == 41
    assert s21.thermal.pads[0].film.temperature.shape[-1] == 21
    # the integral results hardly move; T_max_film is the sensitive quantity
    assert_allclose(s41.h_min, s21.h_min, rtol=0.01)
    assert_allclose(fine.kzz, full_g.kzz, rtol=0.02)
    with pytest.raises(ValueError, match="film_points must be an integer >= 3"):
        case_g_full(film_points=2.5)


def _offset_pivot_6pad(**kwargs):
    """6 pads of 45 deg, pivot at 0.58 of the arc, case G oil, 5000 rpm."""
    args = dict(
        n=0,
        speed=Q_([5000.0], "RPM"),
        axial_load=None,
        pad_inner_radius=0.080,
        pad_outer_radius=0.150,
        pad_arc=np.deg2rad(45.0),
        n_pads=6,
        lubricant={
            "liquid_viscosity1": 0.039,
            "temperature1": 313.15,
            "liquid_viscosity2": 0.0054,
            "temperature2": 373.15,
            "liquid_density": 855.0,
            "liquid_specific_heat": 2090.0,
            "liquid_thermal_conductivity": 0.13,
        },
        oil_supply_temperature=Q_(45.0, "degC"),
        pivot_angle=0.58 * np.deg2rad(45.0),
        pad_thickness=0.025,
        hot_oil_lambda=0.0,
        turbulence=False,
    )
    args.update(kwargs)
    return rs.FluidFilmThrustBearing(**args)


@pytest.mark.parametrize("film", [40e-6, 60e-6, 80e-6])
def test_imposed_position_thermal_pad_is_not_an_unloaded_solution(film):
    # with a thermal model the imposed-position pad equilibrium must not jump
    # to a fully cavitated, zero-load pad (reversed tilt) reported as converged
    # with K = C = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        b = _offset_pivot_6pad(
            equilibrium_type="imposed_position",
            film_thickness=film,
            thermal_type="adiabatic",
        )
    sol = b.results.solutions[0]
    assert sol.converged and sol.reason == "converged"
    load = b.results.operating_table["axial_load"].iloc[0]
    assert load > 50e3
    assert np.all(sol.pad_c[:, 1] < 0.0)  # a converging film
    assert sol.cavitated_fraction < 0.1
    assert b.kzz[0] > 0.0 and b.czz[0] > 0.0
    assert b.results.plausibility() == [[]]
    # the isoviscous film carries load at the same imposed position
    iso = _offset_pivot_6pad(
        equilibrium_type="imposed_position", film_thickness=film, thermal_type=None
    )
    assert iso.results.solutions[0].pad_c[0, 1] < 0.0


def test_imposed_collar_equilibrium_rejects_an_unloaded_pad():
    # the moment equations of an imposed collar are centre-of-pressure offsets:
    # a fully cavitated pad (zero load) is never a converged equilibrium
    b = _offset_pivot_6pad(
        equilibrium_type="imposed_position", film_thickness=60e-6, thermal_type=None
    )
    sol = b.results.solutions[0]
    geo = b.geometry
    solver = ThrustSolver(geo, sol.operating, b.model)
    # start from the reversed tilt of the spurious branch (diverging film)
    eta = np.tile([4.7e-4, 3.9e-4], (geo.n_pads, 1))
    eq = collar_equilibrium(
        solver.problem, geo, sol.viscosity, 60e-6, eta, tolerances=Tolerances()
    )
    assert np.all(eq.forces[:, 0] == 0.0)  # the trivial root
    assert not eq.converged and eq.reason == "unloaded_pad"


def test_centre_pivot_failure_reports_no_bracket():
    # a flat rigid pad pivoted at mid-arc has no equilibrium; the pitch
    # fallback finds no sign change and that reason (with its hint), not
    # Newton's line_search, is reported
    with pytest.warns(ConvergenceWarning, match="pivot may be too far upstream"):
        b = rs.FluidFilmThrustBearing(
            n=0,
            speed=Q_([3600.0], "RPM"),
            axial_load=80e3,
            pad_inner_radius=Q_(75, "mm"),
            pad_outer_radius=Q_(150, "mm"),
            pad_arc=Q_(36, "deg"),
            n_pads=8,
            lubricant="ISOVG32",
            oil_supply_temperature=Q_(45, "degC"),
            pivot_angle=Q_(18, "deg"),
            thermal_type=None,  # isoviscous: no pivot continuation
            turbulence=True,
        )
    sol = b.results.solutions[0]
    assert not sol.converged and sol.reason == "no_bracket"
    names = [(r.name, r.reason) for r in sol.records]
    assert ("pitch_fallback", "no_bracket") in names


def test_full_thd_turbulent_taper_land_has_no_thermal_limit_cycle():
    # at 12500 rpm the full thermal loop of this small turbulent taper-land
    # bearing must converge without locking into a limit cycle across the
    # re_laminar transition; neighbouring speeds (12350, 12450 rpm) converge too
    from ross.bearings.thrust import FixedPadThrust

    args = dict(
        n=1,
        axial_load=12e3,
        pad_inner_radius=0.04,
        pad_outer_radius=0.075,
        pad_arc=np.deg2rad(50.0),
        n_pads=6,
        lubricant="ISOVG32",
        oil_supply_temperature=323.15,
        profile="taper_land",
        taper_depth=40e-6,
        land_fraction=0.25,
        pad_thickness=0.012,
        thermal_type="full",
        turbulence=True,
    )
    rpm = np.array([12350.0, 12450.0, 12500.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        b = FixedPadThrust(speed=rpm * np.pi / 30.0, **args)
    res = b.results
    assert res.converged.all()
    for sol in res.solutions:
        (thermal,) = [r for r in sol.records if r.name == "thermal"]
        assert thermal.converged and thermal.iterations <= 12
    assert res.operating_table["Re_max"].min() > 500.0  # nodes on both sides
    # a smooth curve across the band
    assert np.all(np.diff(res.h_min) > 0.0)


# ---------------------------------------------------------------------------
# full THD at a low Peclet number
# ---------------------------------------------------------------------------


def _flat_misaligned_full(rpm):
    return rs.FixedPadThrust(
        n=0,
        speed=Q_(rpm, "RPM"),
        axial_load=100.0,
        pad_inner_radius=Q_(60, "mm"),
        pad_outer_radius=Q_(110, "mm"),
        pad_arc=Q_(50, "deg"),
        n_pads=6,
        lubricant="ISOVG32",
        oil_supply_temperature=Q_(45, "degC"),
        n_radial=13,
        n_theta=15,
        pad_thickness=Q_(20, "mm"),
        profile="flat",
        collar_misalignment_angle=(2e-4, 0.0),
        thermal_type="full",
    )


def test_full_thermal_interface_loop_converges_at_low_speed():
    # the deep Anderson interface loop diverged at 300 rpm (residual 1e7 K)
    # and the march raised on a negative inlet temperature, losing the sweep;
    # the shallow damped restart converges
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        b = _flat_misaligned_full([300.0, 600.0])
    op = b.results.operating_table
    assert op["converged"].all()
    assert np.all(op["T_max_film"] > 318.15) and np.all(op["T_max_film"] < 340.0)
    assert np.all(np.diff(op["h_min"]) > 0.0)


def test_full_thermal_diverged_interface_loop_is_flagged_not_raised(monkeypatch):
    # with the restart disabled (depth 1, which diverges here too) the
    # non-physical interface temperatures fail the thermal map: the speed is
    # flagged and the next one still converges (no ValueError)
    from ross.bearings.thrust import thermal as thermal_module

    original = thermal_module.anderson_fixed_point

    def shallow(g, x0, **kwargs):
        if kwargs.get("name") == "interface":
            kwargs = dict(kwargs, depth=1, relaxation=1.0)
        return original(g, x0, **kwargs)

    monkeypatch.setattr(thermal_module, "anderson_fixed_point", shallow)
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        b = _flat_misaligned_full([300.0, 600.0])
    op = b.results.operating_table
    assert op["converged"].tolist() == [False, True]
    assert op["reason"][0].startswith("thermal_")
    assert np.all(np.isfinite(op["T_max_film"]))


# ---------------------------------------------------------------------------
# adiabatic model with the film resolved across its thickness
# ---------------------------------------------------------------------------
def case_g_resolved(**kwargs):
    """Case G, resolved adiabatic film, laminar, carry-over 0.8, coarse mesh."""
    args = dict(thermal_type="adiabatic_resolved", n_radial=17, n_theta=21)
    args.update(kwargs)
    return case_g_thermal(**args)


@pytest.fixture(scope="module")
def resolved_g():
    return case_g_resolved()


def test_resolved_film_energy_balance_and_adiabatic_walls(resolved_g):
    """All the shear power leaves as enthalpy; nothing crosses the walls."""
    sol = resolved_g.results.solutions[0]
    assert sol.converged
    pad = sol.thermal.pads[0]
    assert_allclose([pad.heat_to_pad, pad.heat_to_collar], 0.0, atol=1e-9)
    assert_allclose(sum(pad.film.wall_heat()), 0.0, atol=1e-9)
    assert_allclose(sum(pad.film.edge_enthalpy.values()), pad.power, rtol=3e-3)
    assert_allclose(pad.film.dissipation_power(), pad.power, rtol=3e-3)
    assert np.isnan(pad.T_max_pad)


def test_resolved_film_has_a_profile_and_reports_its_maximum(resolved_g):
    """The field is a real cross-film profile, and T_max_film is its largest value."""
    res = resolved_g.results
    pad = res.solutions[0].thermal.pads[0]
    spread = np.ptp(pad.film.temperature, axis=1)
    assert spread.max() > 1.0
    assert_allclose(pad.temperature, pad.film.mean_temperature)
    assert pad.T_max == pad.film.temperature.max() > pad.temperature.max()
    assert_allclose(res.operating["T_max_film"][0], pad.T_max)
    assert_allclose(
        res.fields["film_temperature_max"][0, 0].max(), pad.T_max, rtol=1e-12
    )
    assert (
        res.fields["film_temperature_max"].shape == res.fields["film_temperature"].shape
    )
    assert "pad_temperature" not in res.fields
    with pytest.raises(NotImplementedError):
        res.plot_pad_temperature_3d()


def test_resolved_film_state_is_a_fixed_point_of_the_public_march(resolved_g):
    """solve_marched on the reported film and pressure returns the reported field."""
    sol = resolved_g.results.solutions[0]
    pad = sol.thermal.pads[0]
    lub = resolved_g.lubricant_model
    T = pad.film.temperature
    h = resolved_g.geometry.reynolds_film(sol.c)
    p = resolved_g.geometry.mesh.from_grid(sol.pressure[0])
    again = film_energy.solve_marched(
        resolved_g.geometry.mesh,
        h,
        p,
        sol.speed,
        lub.viscosity(T),
        lub.volumetric_heat_capacity(T),
        lub.thermal_conductivity_at(T),
        pad.inlet_temperature,
        fresh_temperature=pad.fresh_temperature,
        eta=pad.film.eta,
    )
    assert_allclose(
        again.temperature, T, atol=10 * resolved_g.model.tolerances.thermal_atol
    )


def test_resolved_film_mixing_closure(resolved_g):
    """The inlet is the mix of the carried-over trailing bulk and the fresh oil."""
    th = resolved_g.results.solutions[0].thermal
    pad = th.pads[0]
    q_c = min(0.8 * pad.trailing_outflow, pad.leading_inflow)
    w = q_c / pad.leading_inflow
    assert 0.0 < w <= 1.0
    assert_allclose(
        th.inlet_temperature[0],
        w * pad.film.trailing_bulk_temperature + (1.0 - w) * th.fresh_temperature,
        atol=2 * resolved_g.model.tolerances.thermal_atol,
    )


def test_resolved_film_temperature_independent_viscosity_matches_averaged():
    """With no viscosity-temperature coupling the two adiabatic models share the flow."""
    oil = dict(
        CASE_G_THERMAL_OIL,
        temperature1=273.15,
        liquid_viscosity1=0.02,
        temperature2=373.15,
        liquid_viscosity2=0.02 * (1.0 - 1e-9),
    )
    kw = dict(
        lubricant=oil,
        viscosity_model="exponential",
        n_radial=17,
        n_theta=21,
        inlet_temperature=320.0,
        hot_oil_lambda=0.0,
        oil_supply_temperature=320.0,
    )
    a = case_g_thermal(**kw).results.solutions[0]
    b = case_g_resolved(**kw).results.solutions[0]
    assert a.converged and b.converged
    assert_allclose(b.h_pivot, a.h_pivot, rtol=1e-6)
    assert_allclose(b.pad_K3, a.pad_K3, rtol=1e-5, atol=1e-5 * np.abs(a.pad_K3).max())
    assert_allclose(b.thermal.power_loss, a.thermal.power_loss, rtol=1e-6)


def test_resolved_film_is_thinner_and_stiffer_than_the_film_average():
    """Resolving the film gives a thinner, stiffer, better damped film on case G."""
    a = case_g_thermal(n_radial=17, n_theta=21).results.solutions[0]
    b = case_g_resolved().results.solutions[0]
    assert b.h_pivot < a.h_pivot
    assert b.pad_K3[0, 0, 0] > a.pad_K3[0, 0, 0]
    assert b.pad_C3[0, 0, 0] > a.pad_C3[0, 0, 0]
    # the default model keeps its one-temperature film
    assert a.thermal.pads[0].film is None


def test_resolved_film_flooded_bath_and_symmetry():
    kw = dict(feed_type="flooded", oil_flow_v=15e-3 / 60.0, n_radial=9, n_theta=11)
    one = case_g_resolved(**kw).results.solutions[0]
    all_pads = case_g_resolved(symmetric=False, **kw).results.solutions[0]
    assert one.converged and all_pads.converged and one.symmetric
    assert_allclose(
        one.thermal.bath_temperature,
        313.15 + one.thermal.power_loss / (RHO_C_G * 15e-3 / 60.0),
        atol=1e-2,
    )
    assert_allclose(all_pads.thermal.T_max, one.thermal.T_max, atol=1e-2)
    assert_allclose(all_pads.h_pivot, one.h_pivot, rtol=1e-4)


def test_resolved_film_sweep_warm_start_saves_evaluations():
    cold = case_g_resolved(speed=Q_([3000.0], "RPM"), n_radial=9, n_theta=11)
    sweep = case_g_resolved(speed=Q_([1500.0, 3000.0], "RPM"), n_radial=9, n_theta=11)
    assert all(sweep.results.converged)
    last = sweep.results.solutions[1]
    assert last.thermal.iterations < cold.results.solutions[0].thermal.iterations
    assert_allclose(
        last.thermal.T_max, cold.results.solutions[0].thermal.T_max, atol=1e-2
    )


def test_resolved_film_fixed_pad_turbulent_and_deformed():
    fixed = rs.FixedPadThrust(
        n=0,
        speed=Q_([3000.0], "RPM"),
        axial_load=20e3,
        pad_inner_radius=0.05715,
        pad_outer_radius=0.1143,
        pad_arc=np.deg2rad(50.0),
        n_pads=6,
        lubricant=CASE_G_THERMAL_OIL,
        oil_supply_temperature=313.15,
        thermal_type="adiabatic_resolved",
        turbulence=False,
        profile="taper_land",
        taper_depth=50e-6,
    )
    assert fixed.results.solutions[0].converged
    hot = case_g_resolved(
        speed=Q_([14000.0], "RPM"), turbulence=True, n_radial=9, n_theta=11
    )
    assert hot.results.solutions[0].converged
    assert hot.results.solutions[0].turbulence is not None
    bent = case_g_resolved(deform_type="mechanical", pad_thickness=PAD_THICKNESS_G)
    assert bent.results.solutions[0].converged
    assert np.ptp(bent.results.fields["deformation"]) > 0.0


def test_resolved_film_table_and_persistence(resolved_g, tmp_path):
    r = resolved_g.results
    assert r.thermal_type == "adiabatic_resolved"
    assert np.all(np.isnan(r.pad_table["T_max_pad"]))
    file = tmp_path / "resolved.json"
    r.save(file, fields=True)
    loaded = rs.ThrustPadResults.load(file)
    assert loaded.thermal_type == "adiabatic_resolved"
    assert_allclose(
        loaded.fields["film_temperature_max"], r.fields["film_temperature_max"]
    )
    element = tmp_path / "element.toml"
    resolved_g.save(element)
    back = rs.BearingElement.load(element)
    assert_allclose(back.kzz, resolved_g.kzz)


def test_resolved_film_input_validation():
    with pytest.raises(ValueError, match="thermal conductivity"):
        case_g_resolved(
            lubricant=dict(CASE_G_THERMAL_OIL, liquid_thermal_conductivity=None)
        )
    with pytest.raises(ValueError, match="no_heat_flux"):
        case_g_resolved(collar_temperature="no_heat_flux")
    with pytest.raises(ValueError, match='requires thermal_type="full"'):
        case_g_resolved(deform_type="mechanical_thermal", pad_thickness=PAD_THICKNESS_G)
    with pytest.raises(ValueError, match='needs thermal_type="full"'):
        case_g_resolved(inlet_profile="parabolic")
    with pytest.raises(ValueError, match="thermal_type"):
        case_g_thermal(thermal_type="resolved")


def test_lubricant_errors_are_those_of_the_journal_bearing():
    """One resolver (film.lubricant.lubricant_data) for film, thrust and journal."""
    from ross.bearings.film.lubricant import lubricant_data
    from ross.bearings.fluid_film_bearing import _lubricant_properties
    from ross.bearings.lubricants import lubricants_dict
    from ross.bearings.thrust import FluidFilmThrustBearing

    def message(error_type, call):
        with pytest.raises(error_type) as info:
            call()
        return str(info.value)

    def thrust(lubricant):
        return FluidFilmThrustBearing(
            n=0,
            speed=[100.0],
            axial_load=1e3,
            pad_inner_radius=0.05,
            pad_outer_radius=0.1,
            pad_arc=0.8,
            n_pads=6,
            lubricant=lubricant,
            oil_supply_temperature=313.15,
            thermal_type=None,
        )

    for bad, error_type in (("NOPE", ValueError), (3.0, TypeError)):
        journal = message(error_type, lambda b=bad: _lubricant_properties(b))
        assert message(error_type, lambda b=bad: Lubricant.create(b)) == journal
        assert message(error_type, lambda b=bad: thrust(b)) == journal
        assert message(error_type, lambda b=bad: lubricant_data(b)) == journal
    assert "lubricant must be one of" in message(ValueError, lambda: thrust("NOPE"))
    assert message(ValueError, lambda: thrust({"liquid_viscosity1": 0.02})) == (
        "lubricant is missing properties: ['temperature1', 'liquid_viscosity2', "
        "'temperature2', 'liquid_density']"
    )
    assert message(
        ValueError, lambda: _lubricant_properties({"liquid_viscosity1": 0.02})
    ).startswith("lubricant is missing properties: ['temperature1'")
    assert lubricant_data("ISOVG46") is lubricants_dict["ISOVG46"]


def test_lubricant_datasheet_to_dict_and_viscosity_model_precedence():
    """Datasheet lubricants, to_dict(), and viscosity_model precedence match FluidFilmBearing."""
    oil_ds = Lubricant.from_datasheet(Q_(32.0, "cSt"), Q_(5.4, "cSt"), 870.0)
    b_ds = case_g_thermal(lubricant=oil_ds, n_radial=9, n_theta=11)
    assert b_ds.results.converged.all()
    assert b_ds.viscosity_model == "walther"
    assert b_ds.lubricant_model is oil_ds

    b_default = case_g_thermal(lubricant="ISOVG46", n_radial=9, n_theta=11)
    assert b_default.viscosity_model == "walther"

    oil_exp = Lubricant.from_name("ISOVG46", viscosity_model="exponential")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        b_lub = case_g_thermal(lubricant=oil_exp, n_radial=9, n_theta=11)
        b_dict = case_g_thermal(lubricant=oil_exp.to_dict(), n_radial=9, n_theta=11)
    assert b_lub.viscosity_model == "exponential"
    assert b_dict.viscosity_model == "exponential"
    assert_allclose(b_dict.kzz, b_lub.kzz, rtol=1e-12)
    assert_allclose(b_dict.results.h_min, b_lub.results.h_min, rtol=1e-12)

    with pytest.warns(UserWarning, match="carries its own viscosity law"):
        b_warn_lub = case_g_thermal(
            lubricant=oil_exp, viscosity_model="walther", n_radial=9, n_theta=11
        )
    assert b_warn_lub.viscosity_model == "exponential"
    assert_allclose(b_warn_lub.kzz, b_lub.kzz, rtol=1e-12)

    with pytest.warns(UserWarning, match="carries its own viscosity law"):
        b_warn_dict = case_g_thermal(
            lubricant=oil_exp.to_dict(),
            viscosity_model="walther",
            n_radial=9,
            n_theta=11,
        )
    assert b_warn_dict.viscosity_model == "exponential"
    assert_allclose(b_warn_dict.kzz, b_lub.kzz, rtol=1e-12)


def test_carryover_mixing_is_one_rule_for_journal_and_thrust():
    """film.mixing: the journal function, the weights and the thrust ring solve agree."""
    from ross.bearings.film import mixing
    from ross.bearings.fluid_film import thd
    from ross.bearings.thrust.thermal import mixed_inlet_temperatures

    assert thd.temp_mixing_carryover is mixing.temp_mixing_carryover
    assert mixing.upstream_pads(3).tolist() == [2, 0, 1]
    rng = np.random.default_rng(3)
    lam, t_f = 0.8, 315.0
    for n in (1, 2, 5):
        q_in = rng.uniform(1.0, 2.0, n)
        q_tr = rng.uniform(0.5, 2.6, n)
        q_c = lam * q_tr
        w = mixing.carryover_weights(q_in, q_c)
        assert np.all((w > 0.0) & (w <= 1.0))
        assert_allclose(mixing.carryover_flows(q_in, q_c), w * q_in, rtol=1e-14)
        t_out = rng.uniform(330.0, 360.0, n)
        t_in = mixing.temp_mixing_carryover(
            n, "regular_flooded", q_in, q_c, t_f, t_out, np.zeros(n)
        )
        up = mixing.upstream_pads(n)
        assert_allclose(t_in, w * t_out[up] + (1.0 - w) * t_f, rtol=1e-14)
        assert np.all(
            mixing.temp_mixing_carryover(
                n, "axial_flow", q_in, q_c, t_f, t_out, np.zeros(n)
            )
            == t_f
        )

        class _Response:
            def __init__(self, k):
                self.leading_inflow = q_in[k]
                self.trailing_outflow = q_tr[k]
                self.coefficients = (20.0 + k, 0.7, 0.25)

            def trailing_coefficients(self):
                return self.coefficients

        responses = [_Response(k) for k in range(n)]
        t_ring = mixed_inlet_temperatures(responses, t_f, lam)
        t_trail = np.array(
            [
                a + b * t_ring[k] + c * t_f
                for k, (a, b, c) in enumerate(r.coefficients for r in responses)
            ]
        )
        assert_allclose(
            mixing.temp_mixing_carryover(
                n, "regular_flooded", q_in, q_c, t_f, t_trail, np.zeros(n)
            ),
            t_ring,
            rtol=1e-13,
        )
    assert mixing.carryover_weights([0.0, 1.0], [1.0, 1.0]).tolist() == [0.0, 1.0]


def test_slow_marker_is_registered(request):
    markers = request.config.getini("markers")
    assert any(m.startswith("slow") for m in markers)
    assert request.config.getoption("--runslow") in (True, False)


@pytest.mark.slow
def test_slow_marker_dummy():
    """Skipped unless pytest runs with --runslow."""
    assert True


def _thrust_rotor_tutorial_shaft():
    material = rs.Material(name="Steel_thrust_rotor", rho=7810, E=211e9, G_s=81.2e9)
    shaft = [
        rs.ShaftElement(L=0.25, idl=0, odl=0.05, material=material) for _ in range(4)
    ]
    disk = rs.DiskElement.from_geometry(
        n=2, material=material, width=0.07, i_d=0.05, o_d=0.28
    )
    return shaft, disk


def _thrust_rotor_tutorial_bearings():
    return [
        rs.BearingElement(n=0, kxx=1e8, cxx=0),
        rs.BearingElement(n=4, kxx=1e8, cxx=0),
    ]


def _thrust_rotor_lateral_frequencies(rotor, speed):
    modal = rotor.run_modal(speed, num_modes=24, sparse=False)
    lateral = []
    for i in range(len(modal.wn)):
        v = modal.evectors[: rotor.ndof, i]
        xy = np.r_[v[0::6], v[1::6]]
        if (
            np.linalg.norm(xy) > 0.05 * np.linalg.norm(v)
            and modal.damping_ratio[i] < 0.5
        ):
            lateral.append(modal.wn[i])
    return np.array(lateral)


@pytest.fixture(scope="module")
def thrust_pad_iso():
    """Isoviscous tilting-pad thrust bearing at node 0, with and without tilt terms."""

    def build(**kwargs):
        return rs.FluidFilmThrustBearing(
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
            thermal_type=None,
            turbulence=False,
            **kwargs,
        )

    return {"on": build(), "off": build(tilt_coefficients=False)}


def test_rotor_thrust_bearing_tilt_shifts_lateral_frequency(thrust_pad_iso):
    shaft, disk = _thrust_rotor_tutorial_shaft()
    on, off = thrust_pad_iso["on"], thrust_pad_iso["off"]
    assert {"kaa", "kbb", "caa", "cbb"} <= set(on._rotational_coefficient_list())
    assert len(on.dof_mapping()) == 5 and len(off.dof_mapping()) == 3
    speed = on.speed[0]

    base = _thrust_rotor_lateral_frequencies(
        rs.Rotor(shaft, [disk], _thrust_rotor_tutorial_bearings()), speed
    )
    with_off = _thrust_rotor_lateral_frequencies(
        rs.Rotor(shaft, [disk], [off] + _thrust_rotor_tutorial_bearings()), speed
    )
    with_on = _thrust_rotor_lateral_frequencies(
        rs.Rotor(shaft, [disk], [on] + _thrust_rotor_tutorial_bearings()), speed
    )
    assert_allclose(with_off[:8], base[:8], rtol=1e-9)
    assert with_on[0] / base[0] - 1.0 > 0.05


def test_rotor_thrust_bearing_static_ucs_level1(thrust_pad_iso):
    from numpy.testing import assert_equal

    shaft, disk = _thrust_rotor_tutorial_shaft()
    on, off = thrust_pad_iso["on"], thrust_pad_iso["off"]
    speed = on.speed[0]
    assert not on.radial_support and not off.radial_support
    assert all(b.radial_support for b in _thrust_rotor_tutorial_bearings())

    rotor_0 = rs.Rotor(shaft, [disk], _thrust_rotor_tutorial_bearings(), rated_w=speed)
    rotor_t = rs.Rotor(
        shaft, [disk], [on] + _thrust_rotor_tutorial_bearings(), rated_w=speed
    )
    assert rotor_t.bearing_elements[0] is on

    rotor_0.run_static()
    forces_0 = dict(rotor_0.bearing_forces_nodal)
    rotor_t.run_static()
    forces_t = dict(rotor_t.bearing_forces_nodal)
    assert forces_t == forces_0
    assert_allclose(list(forces_t.values()), [234.9864, 234.9864], rtol=1e-6)

    ucs_0 = rotor_0.run_ucs(num=5)
    ucs_t = rotor_t.run_ucs(num=5)
    assert_equal(ucs_t.wn, ucs_0.wn)
    assert ucs_t.intersection_points == ucs_0.intersection_points
    assert ucs_t.bearing is rotor_t.bearing_elements[1]

    rotor_off = rs.Rotor(
        shaft, [disk], [off] + _thrust_rotor_tutorial_bearings(), rated_w=speed
    )
    level_0 = rotor_0.run_level1(n=2, num=3)
    level_t = rotor_off.run_level1(n=2, num=3)
    assert_equal(level_t.stiffness_range, level_0.stiffness_range)
    assert_allclose(level_t.log_dec, level_0.log_dec, rtol=1e-6)


def test_rotor_level1_and_critical_speeds_skip_overdamped_thrust_roots():
    from ross.rotor_assembly import OSCILLATORY_DAMPING_LIMIT

    speed = 1500.0 * np.pi / 30.0
    mat = rs.Material(name="Steel_t", rho=7810, E=211e9, G_s=81.2e9)
    shaft = [rs.ShaftElement(L=0.25, idl=0, odl=0.08, material=mat) for _ in range(6)]
    disk = rs.DiskElement.from_geometry(
        n=3, material=mat, width=0.07, i_d=0.08, o_d=0.4
    )
    journals = [
        rs.BearingElement(n=j, kxx=1e8, kyy=0.8e8, kxy=2e7, kyx=-2e7, cxx=1e5, cyy=1e5)
        for j in (0, 6)
    ]
    thrust = rs.FluidFilmThrustBearing(
        n=1,
        speed=[speed],
        axial_load=52265.0,
        pad_inner_radius=Q_(57.15, "mm"),
        pad_outer_radius=Q_(114.3, "mm"),
        pad_arc=Q_(50.0, "deg"),
        n_pads=6,
        lubricant=CASE_G_THERMAL_OIL,
        oil_supply_temperature=Q_(40.0, "degC"),
        pivot_angle=Q_(30.0, "deg"),
        thermal_type=None,
        turbulence=False,
        n_radial=9,
        n_theta=11,
    )
    rotor = rs.Rotor(shaft, [disk], journals + [thrust], rated_w=speed)
    modal = rotor.run_modal(speed)
    overdamped = modal.damping_ratio >= OSCILLATORY_DAMPING_LIMIT
    assert overdamped[0] and modal.whirl_direction()[0] != "Backward"

    level = rotor.run_level1(n=2, stiffness_range=(1, 2), num=2)
    cross = rs.BearingElement(n=2, kxx=0, cxx=0, kxy=1.0, kyx=-1.0)
    ref = rs.Rotor(shaft, [disk], journals + [thrust, cross]).run_modal(speed)
    mask = (ref.whirl_direction() != "Backward") & (
        ref.damping_ratio < OSCILLATORY_DAMPING_LIMIT
    )
    assert_allclose(level.log_dec[0], ref.log_dec[mask][0], rtol=1e-9)
    assert level.log_dec[0] < 2.0

    crit = rotor.run_critical_speed(num_modes=8)
    assert crit.wn().size >= 2 and np.all(np.isfinite(crit.wn()))
    assert np.all(crit.damping_ratio < OSCILLATORY_DAMPING_LIMIT)
    assert np.all(crit.wd() > 0.5 * crit.wn())


def test_rotor_critical_speed_with_a_speed_dependent_thrust_table():
    base = rs.rotor_example()
    thrust = rs.FluidFilmThrustBearing(
        n=3,
        speed=Q_([500.0, 1000.0, 1500.0, 2000.0, 3000.0], "RPM"),
        axial_load=52265.0,
        pad_inner_radius=Q_(57.15, "mm"),
        pad_outer_radius=Q_(114.3, "mm"),
        pad_arc=Q_(50.0, "deg"),
        n_pads=6,
        lubricant="ISOVG32",
        oil_supply_temperature=Q_(40.0, "degC"),
        pivot_angle=Q_(30.0, "deg"),
        thermal_type=None,
        turbulence=False,
        n_radial=9,
        n_theta=11,
    )
    rotor = rs.Rotor(
        base.shaft_elements, base.disk_elements, base.bearing_elements + [thrust]
    )
    crit = rotor.run_critical_speed(num_modes=6)
    assert np.all(np.isfinite(crit.wn())) and crit.wn().size == 3
    assert_allclose(crit.wn()[:2], [91.8, 96.3], atol=0.1)
    assert crit.wn()[2] > 400.0


def test_rotor_summary_bearing_forces_follow_their_tags(thrust_pad_iso):
    shaft, disk = _thrust_rotor_tutorial_shaft()
    on = thrust_pad_iso["on"]
    rotor = rs.Rotor(
        shaft, [disk], [on] + _thrust_rotor_tutorial_bearings(), rated_w=on.speed[0]
    )
    fig = rotor.summary().plot()
    table = [t for t in fig.data if t.type == "table"][-1]
    header = list(table.header.values)
    tags = list(table.cells.values[header.index("Tag")])
    col = [h for h in header if h.startswith("Bearing force")][0]
    forces = list(table.cells.values[header.index(col)])
    assert len(forces) == len(tags) == 3
    by_tag = dict(zip(tags, forces, strict=True))
    assert by_tag[on.tag] == "-"
    for tag, force in rotor.bearing_forces_tag.items():
        assert float(by_tag[tag]) == pytest.approx(force, rel=1e-3)


def test_rotor_4dof_conversion_keeps_tilt_terms(thrust_pad_iso):
    from ross.rotor_assembly import convert_6dof_to_4dof

    shaft, disk = _thrust_rotor_tutorial_shaft()
    on = thrust_pad_iso["on"]
    speed = on.speed[0]
    rotor = rs.Rotor(shaft, [disk], [on] + _thrust_rotor_tutorial_bearings())
    base = rs.Rotor(shaft, [disk], _thrust_rotor_tutorial_bearings())
    rotor_4 = convert_6dof_to_4dof(rotor)
    base_4 = convert_6dof_to_4dof(base)
    dK = rotor_4.K(speed) - base_4.K(speed)
    dC = rotor_4.C(speed) - base_4.C(speed)
    assert_allclose(dK[2, 2], on.kaa_interpolated(speed), rtol=1e-12)
    assert_allclose(dK[3, 3], on.kbb_interpolated(speed), rtol=1e-12)
    assert_allclose(dC[2, 2], on.caa_interpolated(speed), rtol=1e-12)
    assert dK.shape == (20, 20)
    dK[2, 2] = dK[3, 3] = 0
    assert np.max(np.abs(dK)) <= 1e-12 * on.kaa_interpolated(speed)


@pytest.mark.parametrize("kind", ["fluid_film", "thrust_pad", "fixed_pad"])
def test_thrust_bearings_in_multi_rotor(kind, tmp_path):
    """FluidFilmThrustBearing, ThrustPad and FixedPadThrust work inside MultiRotor."""
    from ross.multi_rotor.multi_rotor import two_shaft_rotor_example

    base = two_shaft_rotor_example()
    r1, r2 = base.rotors.values()
    speed = Q_([1500.0], "RPM")
    if kind == "fluid_film":
        thrust = rs.FluidFilmThrustBearing(
            n=1,
            speed=speed,
            axial_load=52265.0,
            pad_inner_radius=Q_(57.15, "mm"),
            pad_outer_radius=Q_(114.3, "mm"),
            pad_arc=Q_(50.0, "deg"),
            n_pads=6,
            lubricant=CASE_G_THERMAL_OIL,
            oil_supply_temperature=Q_(40.0, "degC"),
            pivot_angle=Q_(30.0, "deg"),
            thermal_type=None,
            turbulence=False,
            n_radial=9,
            n_theta=11,
            tag="mr_fluid_film_thrust",
        )
    elif kind == "thrust_pad":
        thrust = rs.ThrustPad(
            1,
            Q_(57.15, "mm"),
            Q_(114.3, "mm"),
            Q_(85.725, "mm"),
            Q_(50.0, "deg"),
            Q_(30.0, "deg"),
            Q_(40.0, "degC"),
            CASE_G_THERMAL_OIL,
            6,
            10,
            8,
            speed,
            axial_load=52265.0,
            thermal_type=None,
            turbulence=False,
            tag="mr_thrust_pad",
        )
    else:
        thrust = rs.FixedPadThrust(
            n=1,
            speed=speed,
            axial_load=20e3,
            pad_inner_radius=Q_(57.15, "mm"),
            pad_outer_radius=Q_(114.3, "mm"),
            pad_arc=Q_(50.0, "deg"),
            n_pads=6,
            lubricant=CASE_G_THERMAL_OIL,
            oil_supply_temperature=Q_(40.0, "degC"),
            profile="taper_land",
            taper_depth=50e-6,
            thermal_type=None,
            turbulence=False,
            n_radial=9,
            n_theta=11,
            tag="mr_fixed_thrust",
        )

    r1_with_thrust = rs.Rotor(
        r1.shaft_elements,
        r1.disk_elements,
        list(r1.bearing_elements) + [thrust],
        r1.point_mass_elements,
        rated_w=r1.rated_w,
    )
    mr = rs.MultiRotor(
        r1_with_thrust,
        r2,
        coupled_nodes=base.coupled_nodes,
        gear_mesh_stiffness=base.mesh.stiffness,
    )
    w = float(thrust.speed[0])
    dK = mr.K(w) - base.K(w)
    assert_allclose(dK[6 + 2, 6 + 2], thrust.kzz_interpolated(w), rtol=1e-9)
    assert_allclose(dK[6 + 3, 6 + 3], thrust.kaa_interpolated(w), rtol=1e-9)
    assert_allclose(dK[6 + 4, 6 + 4], thrust.kbb_interpolated(w), rtol=1e-9)

    modal = mr.run_modal(speed=w, num_modes=8)
    assert np.all(np.isfinite(modal.wn))
    crit = mr.run_critical_speed(num_modes=8)
    assert np.all(np.isfinite(crit.wd()))

    base.run_static()
    mr.run_static()
    assert_allclose(
        list(mr.bearing_forces_nodal.values()),
        list(base.bearing_forces_nodal.values()),
        rtol=1e-6,
    )

    file = tmp_path / f"mr_{kind}.toml"
    mr.save(file)
    loaded = rs.MultiRotor.load(file)
    assert_allclose(loaded.K(w), mr.K(w), rtol=1e-12)
    assert_allclose(loaded.C(w), mr.C(w), rtol=1e-12)
