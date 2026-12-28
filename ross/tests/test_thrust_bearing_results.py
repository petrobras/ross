"""Tests of the thrust-bearing results.

ThrustBearingResults: operating and pad tables, fields and plots,
re-condensation of the collar coefficients, persistence, diagnostics, and the
``ThrustPadResults`` alias and ``polar_to_cartesian`` helper of
``ross.bearings.bearing_results``.
"""

import subprocess
import sys
import warnings

import numpy as np
import plotly.graph_objects as go
import pytest
from numpy.testing import assert_allclose

from ross import Q_
from ross.bearing_seal_element import BearingElement
from ross.bearings.bearing_results import polar_to_cartesian
from ross.bearings.film.loops import ConvergenceWarning, Tolerances
from ross.bearings.thrust import FluidFilmThrustBearing, ThrustSolver
from ross.bearings.thrust.results import COEFFICIENT_NAMES, ThrustBearingResults

OIL = {
    "liquid_viscosity1": 0.039,
    "temperature1": 313.15,
    "liquid_viscosity2": 0.0054,
    "temperature2": 373.15,
    "liquid_density": 855.0,
    "liquid_specific_heat": 2090.0,
    "liquid_thermal_conductivity": 0.13,
}
SPEEDS = np.array([150.0, 250.0, 400.0])
LOAD = 30e3


def _bearing(**kwargs):
    args = dict(
        n=0,
        speed=SPEEDS,
        axial_load=LOAD,
        pad_inner_radius=0.05715,
        pad_outer_radius=0.1143,
        pad_arc=np.deg2rad(50.0),
        n_pads=6,
        lubricant=OIL,
        oil_supply_temperature=323.15,
        n_radial=9,
        n_theta=11,
        thermal_type=None,
        turbulence=False,
    )
    args.update(kwargs)
    return FluidFilmThrustBearing(**args)


@pytest.fixture(scope="module")
def bearing():
    return _bearing()


@pytest.fixture(scope="module")
def misaligned():
    return _bearing(collar_misalignment_angle=(2e-5, -1e-5))


def _trace(fig, name):
    found = [t for t in fig.data if t.name == name]
    assert len(found) == 1, f"expected one trace named {name!r}, got {len(found)}"
    return found[0]


def _limit_closed_form(K5, C5):
    """Section 4.5 closed form of the w -> infinity limit without pad mass."""
    K_inf = np.zeros((3, 3))
    C_inf = np.zeros((3, 3))
    for K, C in zip(K5, C5, strict=True):
        Kuu, Kue, Keu, Kee = K[:3, :3], K[:3, 3:], K[3:, :3], K[3:, 3:]
        Cuu, Cue, Ceu, Cee = C[:3, :3], C[:3, 3:], C[3:, :3], C[3:, 3:]
        Cb_inv = np.linalg.inv(Cee)
        K_inf += (
            Kuu
            - Kue @ Cb_inv @ Ceu
            - Cue @ Cb_inv @ Keu
            + Cue @ Cb_inv @ Kee @ Cb_inv @ Ceu
        )
        C_inf += Cuu - Cue @ Cb_inv @ Ceu
    return K_inf, C_inf


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def test_results_class_and_element_attributes(bearing):
    res = bearing.results
    assert isinstance(res, ThrustBearingResults)
    assert bearing._results is res
    assert len(res) == SPEEDS.size
    assert res.solutions is not None and len(res.solutions) == SPEEDS.size
    # plots and summaries are reachable on the element
    assert bearing.plot_pressure_2d.__self__ is res
    assert bearing.show_results.__self__ is res
    with pytest.raises(AttributeError):
        bearing.not_an_attribute  # noqa: B018


def test_operating_table_columns_and_values(bearing):
    res = bearing.results
    table = res.operating_table
    expected = [
        "speed",
        "axial_load",
        "equilibrium_type",
        "collar_film",
        "collar_z",
        "misalignment_alpha",
        "misalignment_beta",
        "collar_moment_alpha",
        "collar_moment_beta",
        "pad_load_min",
        "pad_load_max",
        "symmetric",
        "h_pivot",
        "pivot_deflection",
        "h_min",
        "pitch",
        "roll",
        "pitch_max",
        "roll_max",
        "p_max",
        "T_max_film",
        "T_max_pad",
        "collar_temperature",
        "bath_temperature",
        "inlet_temperature",
        "outlet_temperature",
        "power_loss",
        "supply_flow",
        "carry_over_flow",
        "Re_max",
        "Re_mean",
        "cavitated_fraction",
        "load_film_slope",
        "converged",
        "reason",
        "iterations",
        "thermal_iterations",
        "final_residual",
        "wall_time",
    ]
    assert list(table.columns) == expected
    assert len(table) == SPEEDS.size
    rho, r_m = OIL["liquid_density"], 0.5 * (0.05715 + 0.1143)
    for i, sol in enumerate(res.solutions):
        row = table.iloc[i]
        assert row["speed"] == sol.speed
        assert_allclose(row["axial_load"], np.sum(sol.pad_loads), rtol=1e-14)
        assert_allclose(row["axial_load"], LOAD, rtol=1e-7)
        assert row["equilibrium_type"] == "match_load"
        assert row["collar_film"] == sol.collar_film
        assert row["collar_z"] == -sol.collar_film  # load_direction = +1
        assert row["h_pivot"] == sol.h_pivot
        assert row["h_min"] == sol.h_min
        assert row["pitch"] == sol.pitch and row["roll"] == sol.roll
        assert row["p_max"] == sol.p_max
        assert_allclose(
            row[["collar_moment_alpha", "collar_moment_beta"]].to_numpy(float),
            sol.collar_forces[1:],
            rtol=0,
            atol=1e-9,
        )
        assert row["converged"] == sol.converged and bool(row["converged"])
        assert row["reason"] == sol.reason
        assert row["iterations"] == sol.newton_iterations
        assert row["thermal_iterations"] == 0
        assert row["final_residual"] < 1e-8
        assert row["wall_time"] == sol.wall_time
        assert bool(row["symmetric"])
        # isoviscous film: every temperature is the supply temperature
        for col in (
            "T_max_film",
            "collar_temperature",
            "bath_temperature",
            "inlet_temperature",
            "outlet_temperature",
        ):
            assert row[col] == 323.15
        assert np.isnan(row["T_max_pad"])
        # power and flows come from the film also in the isoviscous model
        assert_allclose(row["power_loss"], sol.thermal.power_loss, rtol=0)
        assert_allclose(row["power_loss"], 6 * sol.thermal.pads[0].power, rtol=1e-14)
        assert row["supply_flow"] > 0.0 and row["carry_over_flow"] > 0.0
        # Reynolds numbers from the stored film
        h = sol.film_thickness
        r = sol.radius[None, :, None]
        assert_allclose(
            row["Re_max"], np.max(rho * sol.speed * r * h / sol.viscosity), rtol=1e-14
        )
        assert_allclose(
            row["Re_mean"],
            rho * sol.speed * r_m * sol.h_pivot / sol.viscosity,
            rtol=1e-14,
        )
    # the film thickens with speed at constant load
    assert np.all(np.diff(table["h_min"]) > 0.0)


def test_pad_table_all_pads_misaligned(misaligned):
    res = misaligned.results
    assert not res.symmetric
    table = res.pad_table
    assert len(table) == SPEEDS.size * 6
    for i, sol in enumerate(res.solutions):
        rows = table[table["speed"] == SPEEDS[i]]
        assert_allclose(rows["load"].to_numpy(), sol.pad_loads, rtol=1e-14)
        assert_allclose(rows["load_share"].mean(), 1.0, rtol=1e-12)
        assert rows["solved"].all()
        for k in range(6):
            c = sol.pad_solution(k)[0]
            row = rows[rows["pad"] == k].iloc[0]
            assert (row["h_pivot"], row["pitch"], row["roll"]) == tuple(c)
            assert row["h_min"] == sol.pad_h_min[k]
            assert (row["h_min_radius"], row["h_min_angle"]) == tuple(
                sol.pad_h_min_location[k]
            )
            assert row["p_max"] == sol.pad_p_max[k]
    op = res.operating_table
    assert np.all(op["pad_load_min"] < op["pad_load_max"])
    # signed largest pitch over the pads
    i = 0
    pitches = res.pad_c[i, :, 1]
    assert op["pitch_max"][i] == pitches[np.argmax(np.abs(pitches))]
    assert_allclose(op["misalignment_alpha"], 2e-5)
    assert_allclose(op["misalignment_beta"], -1e-5)


def test_pad_table_symmetric_copies(bearing):
    table = bearing.results.pad_table
    rows = table[table["speed"] == SPEEDS[0]]
    assert rows["solved"].tolist() == [True] + [False] * 5
    assert_allclose(rows["load"], LOAD / 6, rtol=1e-7)
    assert rows["h_pivot"].nunique() == 1


# ---------------------------------------------------------------------------
# plots: data equal the stored fields
# ---------------------------------------------------------------------------
def test_field_plots_show_the_stored_fields(misaligned):
    res = misaligned.results
    i, k = 1, 4
    sol = res.solutions[i]
    slot = int(np.flatnonzero(sol.pads == k)[0])
    fig = res.plot_pressure_2d(freq_index=i, pad_index=k)
    assert isinstance(fig, go.Figure)
    assert_allclose(np.asarray(fig.data[0].z), sol.pressure[slot], rtol=0, atol=0)
    assert_allclose(np.asarray(fig.data[0].x), np.rad2deg(sol.theta), rtol=1e-15)
    assert_allclose(np.asarray(fig.data[0].y), sol.radius, rtol=0)

    fig = res.plot_film_thickness_2d(freq_index=i, pad_index=k)
    assert_allclose(np.asarray(fig.data[0].z), sol.film_thickness[slot], rtol=0)
    marker = _trace(fig, "h_min")
    assert_allclose(marker.y[0], sol.pad_h_min_location[slot, 0])
    assert_allclose(
        np.deg2rad(marker.x[0]), sol.pad_h_min_location[slot, 1], rtol=1e-14
    )

    fig = res.plot_temperature_2d(freq_index=i, pad_index=k)
    assert_allclose(
        np.asarray(fig.data[0].z), np.full(sol.pressure[slot].shape, 323.15)
    )

    fig = res.plot_pressure_3d(freq_index=i)
    assert len(fig.data) == 6
    for kk in range(6):
        trace = _trace(fig, f"Pad {kk + 1}")
        X, Y = polar_to_cartesian(
            sol.radius, sol.theta, misaligned.geometry.pad_angles[kk]
        )
        assert_allclose(np.asarray(trace.z), sol.pressure[kk], rtol=0)
        assert_allclose(np.asarray(trace.x), X, rtol=0)
        assert_allclose(np.asarray(trace.y), Y, rtol=0)
    fig = res.plot_pressure_3d(freq_index=i, pad_index=k)
    assert len(fig.data) == 1
    assert_allclose(np.asarray(fig.data[0].z), sol.pressure[slot], rtol=0)

    fig = res.plot_film_temperature_3d(freq_index=i)
    assert_allclose(
        np.asarray(fig.data[0].z), res.fields["film_temperature"][i][0], rtol=0
    )

    fig = res.plot_bearing_2d(freq_index=i, quantity="film_thickness")
    trace = _trace(fig, f"Pad {k + 1}")
    assert_allclose(
        np.asarray(trace.marker.color), sol.film_thickness[slot].ravel(), rtol=0
    )


def test_symmetric_field_plots_repeat_the_solved_pad(bearing):
    res = bearing.results
    sol = res.solutions[0]
    fig = res.plot_pressure_3d()
    assert len(fig.data) == 6
    for trace in fig.data:
        assert_allclose(np.asarray(trace.z), sol.pressure[0], rtol=0)
    fig = res.plot_pressure_2d(pad_index=3)
    assert_allclose(np.asarray(fig.data[0].z), sol.pressure[0], rtol=0)
    with pytest.raises(IndexError):
        res.plot_pressure_2d(pad_index=6)


def test_plot_results_runs(bearing):
    figures = bearing.plot_results(freq_index=1)
    assert set(figures) == {
        "pressure_2d",
        "pressure_3d",
        "temperature_2d",
        "film_temperature_3d",
        "film_thickness_2d",
        "bearing_2d",
        "coefficients",
    }
    for fig in figures.values():
        assert isinstance(fig, go.Figure) and len(fig.data) >= 1


def test_pad_temperature_and_deformation_need_their_models(bearing):
    res = bearing.results
    with pytest.raises(NotImplementedError, match="solid pad temperature"):
        res.plot_pad_temperature_3d()
    with pytest.raises(NotImplementedError, match="thermal_type"):
        res.plot_temperature_2d(surface="pad")
    with pytest.raises(NotImplementedError, match="deform_type"):
        res.plot_deformation_2d()
    with pytest.raises(ValueError, match="surface"):
        res.plot_temperature_2d(surface="collar")


def test_pad_temperature_plot_with_a_full_thermal_field(bearing):
    # a result carrying a pad temperature field (as the full model will) plots it
    res = bearing.results
    fields = dict(res.fields)
    fields["pad_temperature"] = res.fields["film_temperature"] + 5.0
    full = _copy(res, fields=fields, thermal_type="full")
    fig = full.plot_pad_temperature_3d(freq_index=2)
    assert len(fig.data) == 6
    assert_allclose(np.asarray(fig.data[0].z), fields["pad_temperature"][2][0], rtol=0)
    fig = full.plot_temperature_2d(freq_index=2, surface="pad")
    assert_allclose(np.asarray(fig.data[0].z), fields["pad_temperature"][2][0], rtol=0)


def _copy(res, **changes):
    import inspect

    names = list(inspect.signature(ThrustBearingResults.__init__).parameters)[1:]
    args = {name: getattr(res, name) for name in names}
    args.update(changes)
    return ThrustBearingResults(**args)


def test_plot_operating(bearing):
    res = bearing.results
    fig = res.plot_operating("h_min", speed_units="RPM")
    assert_allclose(np.asarray(fig.data[0].y), res.h_min, rtol=0)
    assert_allclose(np.asarray(fig.data[0].x), SPEEDS * 30.0 / np.pi, rtol=1e-12)
    with pytest.raises(ValueError):
        res.plot_operating("reason")
    assert len(fig.data) == 1  # every speed converged


def test_plot_operating_marks_failed_points(bearing):
    # a failed row holds the last iterate (e.g. the isoviscous cold start at
    # another load); it is not joined to the converged points but drawn apart
    res = bearing.results
    operating = dict(res.operating)
    operating["converged"] = np.array([True, False, True])
    operating["reason"] = np.array(["converged", "lost_equilibrium", "converged"])
    failed = _copy(res, operating=operating)
    fig = failed.plot_operating("h_min")
    line, crosses = fig.data
    assert_allclose(np.asarray(line.y, dtype=float)[[0, 2]], res.h_min[[0, 2]])
    assert np.isnan(np.asarray(line.y, dtype=float)[1])
    assert_allclose(crosses.x, SPEEDS[[1]])
    assert_allclose(crosses.y, res.h_min[[1]])
    assert "not converged" in crosses.name and crosses.text == ("lost_equilibrium",)
    title = failed.plot_coefficients(freq_index=1).layout.title.text
    assert "NOT CONVERGED (lost_equilibrium)" in title
    assert (
        "NOT CONVERGED" not in failed.plot_coefficients(freq_index=0).layout.title.text
    )


# ---------------------------------------------------------------------------
# coefficients
# ---------------------------------------------------------------------------
def test_coefficient_plot_frozen_and_limit(misaligned):
    res = misaligned.results
    i = 1
    sol = res.solutions[i]
    w = SPEEDS[i] * np.logspace(-2, 2, 41)
    names = ("kzz", "kaa", "kza", "czz", "cbb", "czb")
    fig = res.plot_coefficients(freq_index=i, coefficients=names, frequency=w)
    K5 = [sol.pad_matrices(k)[0] for k in range(6)]
    C5 = [sol.pad_matrices(k)[1] for k in range(6)]
    Kf, Cf = sum(K[:3, :3] for K in K5), sum(C[:3, :3] for C in C5)
    assert np.all(sol.M_eta == 0.0)
    K_inf, C_inf = _limit_closed_form(K5, C5)
    K_w, C_w = sol.coefficients(w)
    idx = {"z": 0, "a": 1, "b": 2}
    for name in names:
        a, b = idx[name[1]], idx[name[2]]
        frozen_ref, limit_ref, cond_ref = (
            (Kf, K_inf, K_w) if name[0] == "k" else (Cf, C_inf, C_w)
        )
        frozen_trace = _trace(fig, f"{name} frozen tilt")
        assert frozen_trace.line.dash == "dash"
        y = np.asarray(frozen_trace.y)
        assert np.all(y == y[0])  # constant over frequency
        assert_allclose(
            y, frozen_ref[a, b], rtol=1e-12, atol=1e-12 * abs(frozen_ref).max()
        )
        limit = _trace(fig, f"{name} w -> inf")
        assert limit.x[0] == w[-1]  # drawn at the end of the axis
        assert_allclose(
            limit.y[0], limit_ref[a, b], rtol=1e-6, atol=1e-9 * abs(limit_ref).max()
        )
        cond = _trace(fig, name)
        assert_allclose(np.asarray(cond.x), w, rtol=0)
        assert_allclose(
            np.asarray(cond.y),
            cond_ref[:, a, b],
            rtol=1e-14,
            atol=1e-14 * abs(cond_ref).max(),
        )
    # the condensation approaches the closed-form limit
    K_far, C_far = res.coefficients(SPEEDS[i], 1e6 * SPEEDS[i])
    assert_allclose(K_far, K_inf, rtol=1e-6, atol=1e-6 * abs(K_inf).max())
    assert_allclose(C_far, C_inf, rtol=1e-6, atol=1e-6 * abs(C_inf).max())


def test_coefficient_plot_units_and_default_axis(bearing):
    res = bearing.results
    fig = res.plot_coefficients(freq_index=0, frequency_units="RPM")
    cond = _trace(fig, "kzz")
    assert_allclose(
        np.asarray(cond.x), SPEEDS[0] * np.logspace(-2, 2, 81) * 30 / np.pi, rtol=1e-12
    )
    assert {t.name for t in fig.data} == {
        "kzz",
        "kzz frozen tilt",
        "kzz w -> inf",
        "czz",
        "czz frozen tilt",
        "czz w -> inf",
    }
    with pytest.raises(ValueError, match="unknown coefficient"):
        res.plot_coefficients(coefficients=("kxx",))
    assert len(COEFFICIENT_NAMES) == 18


def test_coefficients_at_solved_speeds_equal_the_tables(misaligned):
    res = misaligned.results
    for i, w in enumerate(SPEEDS):
        K, C, info = res.coefficients(w, return_info=True)
        assert not info["interpolated"]
        assert np.array_equal(K, res.stiffness_table[i])
        assert np.array_equal(C, res.damping_table[i])
        # and the solver objects
        K_s, C_s = res.solutions[i].coefficients()
        assert_allclose(K, K_s, rtol=1e-14, atol=1e-14 * abs(K_s).max())
        assert_allclose(C, C_s, rtol=1e-14, atol=1e-14 * abs(C_s).max())
        Kf, Cf = res.coefficients(w, frozen_tilt=True)
        Kf_s, Cf_s = res.solutions[i].coefficients(frozen_tilt=True)
        assert_allclose(Kf, Kf_s, rtol=1e-14, atol=1e-14 * abs(Kf_s).max())
    # the element tables are the z entries
    assert_allclose(np.asarray(misaligned.kzz), res.stiffness_table[:, 0, 0], rtol=0)
    # the element delegates
    K_e, _ = misaligned.coefficients(SPEEDS[2], frequency=[0.0, 10.0])
    K_r, _ = res.coefficients(SPEEDS[2], frequency=[0.0, 10.0])
    assert np.array_equal(K_e, K_r)


def test_coefficients_between_speeds_interpolate_and_flag(misaligned):
    from ross.bearings.film.condense import condense

    res = misaligned.results
    w = 0.25 * SPEEDS[1] + 0.75 * SPEEDS[2]
    K, C, info = res.coefficients(w, frequency=[0.0, w, 3.0 * w], return_info=True)
    assert info["interpolated"]
    assert info["speeds"] == (SPEEDS[1], SPEEDS[2])
    assert_allclose(info["weight"], 0.75, rtol=1e-14)
    # condensation of the linearly interpolated film matrices
    K5, C5, M5 = [], [], []
    for k in range(6):
        G = res.collar_maps[k]
        K3 = 0.25 * res.K3[1, k] + 0.75 * res.K3[2, k]
        C3 = 0.25 * res.C3[1, k] + 0.75 * res.C3[2, k]
        K5.append(G.T @ K3 @ G)
        C5.append(G.T @ C3 @ G)
        M5.append(np.zeros_like(K5[-1]))
    K_ref, C_ref = condense(K5, C5, M5, 3, [0.0, w, 3.0 * w])
    assert_allclose(K, K_ref, rtol=1e-12, atol=1e-12 * abs(K_ref).max())
    assert_allclose(C, C_ref, rtol=1e-12, atol=1e-12 * abs(C_ref).max())
    # synchronous by default, between the neighbouring tables
    K_sync, _ = res.coefficients(w)
    lo, hi = sorted([res.stiffness_table[1, 0, 0], res.stiffness_table[2, 0, 0]])
    assert lo < K_sync[0, 0] < hi
    with pytest.raises(ValueError, match="outside the solved range"):
        res.coefficients(0.5 * SPEEDS[0])
    with pytest.raises(ValueError, match="outside the solved range"):
        misaligned.coefficients(2.0 * SPEEDS[-1])


def test_coefficients_snap_to_a_solved_speed_and_accept_pint(misaligned):
    # a rounded solved speed is treated as that solved speed
    res = misaligned.results
    for w in (SPEEDS[0], SPEEDS[-1]):
        for s in (w * (1 + 5e-7), w * (1 - 5e-7)):
            K, C, info = res.coefficients(s, return_info=True)
            assert not info["interpolated"]
            assert info["speeds"] == (w,)
            assert_allclose(K, res.coefficients(w, frequency=s)[0], rtol=1e-12)
    with pytest.raises(ValueError, match="outside the solved range"):
        res.coefficients(SPEEDS[-1] * (1 + 1e-5))
    # pint speeds and frequencies are converted
    w = SPEEDS[1]
    rpm = w * 30.0 / np.pi
    hz = np.array([0.0, 2.0 * w / (2.0 * np.pi)])
    ref = misaligned.coefficients(w, [0.0, 2.0 * w])
    for f in (misaligned.coefficients, res.coefficients):
        K, C = f(Q_(rpm, "RPM"), Q_(hz, "Hz"))
        assert_allclose(K, ref[0], rtol=1e-12)
        assert_allclose(C, ref[1], rtol=1e-12)
        K, _ = f(speed=Q_(w, "rad/s"), frequency=Q_(2.0 * w, "rad/s"))
        assert_allclose(K, ref[0][1], rtol=1e-12)


def test_two_dimensional_tables(tmp_path):
    freq = np.array([0.0, 100.0, 300.0])
    b = _bearing(frequency=freq, speed=SPEEDS[:2])
    res = b.results
    assert res.stiffness_table.shape == (2, 3, 3, 3)
    for i, w in enumerate(SPEEDS[:2]):
        K, C = res.coefficients(w, freq)
        assert np.array_equal(K, res.stiffness_table[i])
        assert np.array_equal(C, res.damping_table[i])
    file = tmp_path / "res2d.json"
    res.save(file)
    loaded = ThrustBearingResults.load(file)
    assert np.array_equal(loaded.frequency, freq)
    assert np.array_equal(loaded.stiffness_table, res.stiffness_table)


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("suffix", [".toml", ".json"])
def test_results_save_load_round_trip(misaligned, tmp_path, suffix):
    res = misaligned.results
    file = tmp_path / f"results{suffix}"
    res.save(file)
    loaded = ThrustBearingResults.load(file)
    assert type(loaded) is ThrustBearingResults
    assert loaded.solutions is None
    for name in (
        "speed",
        "pad_c",
        "pad_forces",
        "pad_h_min",
        "pad_p_max",
        "pad_h_min_location",
        "K3",
        "C3",
        "M_eta",
        "k_p",
        "collar_maps",
        "stiffness_table",
        "damping_table",
        "pads",
        "pad_angles",
    ):
        assert np.array_equal(getattr(loaded, name), getattr(res, name)), name
    assert loaded.symmetric is False and loaded.n_pads == 6
    assert loaded.pad_type == "tilting" and loaded.pivot_type == "point"
    assert loaded.thermal_type is None and loaded.frequency is None
    assert loaded.convergence == res.convergence
    assert loaded.operating_table.equals(res.operating_table)
    assert loaded.pad_table.equals(res.pad_table)
    # re-condensed after the load, at any whirl frequency
    w = np.array([0.0, 50.0, 4000.0])
    for s in (SPEEDS[0], 320.0):
        K, C = loaded.coefficients(s, w)
        K_ref, C_ref = res.coefficients(s, w)
        assert np.array_equal(K, K_ref) and np.array_equal(C, C_ref)
    # fields are not saved by default
    assert loaded.fields is None
    with pytest.raises(ValueError, match="fields=True"):
        loaded.plot_pressure_2d()


def test_results_save_with_fields(bearing, tmp_path):
    res = bearing.results
    file = tmp_path / "fields.toml"
    res.save(file, fields=True)
    loaded = ThrustBearingResults.load(file)
    for name, value in res.fields.items():
        assert np.array_equal(loaded.fields[name], value), name
    fig = loaded.plot_pressure_3d(freq_index=2)
    assert_allclose(np.asarray(fig.data[0].z), res.solutions[2].pressure[0], rtol=0)
    assert loaded.initial_time == res.initial_time


def test_element_save_load_returns_a_bearing_element(misaligned, tmp_path):
    file = tmp_path / "thrust.toml"
    misaligned.save(file)
    loaded = BearingElement.load(file)
    assert type(loaded) is BearingElement
    assert_allclose(np.asarray(loaded.kzz), np.asarray(misaligned.kzz), rtol=1e-15)
    assert_allclose(np.asarray(loaded.czz), np.asarray(misaligned.czz), rtol=1e-15)
    assert_allclose(loaded.speed, SPEEDS)
    w = np.linspace(SPEEDS[0], SPEEDS[-1], 7)
    assert_allclose(
        loaded.kzz_interpolated(speed=w),
        misaligned.kzz_interpolated(speed=w),
        rtol=1e-15,
    )


def test_implausible_converged_points_warn():
    # converged but physically implausible points warn (the converged flag is
    # unchanged); a normal design point does not
    from ross.bearings.thrust.results import PlausibilityWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", PlausibilityWarning)
        assert _bearing(speed=SPEEDS[:1]).results.plausibility() == [[]]
    for load, match in ((3e7, "p_max"), (1.0, "thin-film")):
        with pytest.warns(PlausibilityWarning, match=match):
            b = _bearing(speed=SPEEDS[:1], axial_load=load)
        assert bool(b.results.converged[0])
    with pytest.warns(PlausibilityWarning, match="h_min"):
        _bearing(speed=SPEEDS[:1], axial_load=3e7)
    # temperatures: a near-zero flooded supply flow
    with pytest.warns(PlausibilityWarning, match="above 500 K"):
        _bearing(
            speed=SPEEDS[:1],
            thermal_type="adiabatic",
            feed_type="flooded",
            oil_flow_v=1e-9,
        )


def test_unloaded_points_are_implausible():
    # a zero (or negative) total load or kzz is flagged even when the
    # equations are met
    res = _bearing(speed=SPEEDS[:1]).results
    assert res.plausibility() == [[]]
    pad_forces = res.pad_forces.copy()
    pad_forces[..., 0] = 0.0
    stiffness = res.stiffness_table.copy()
    stiffness[..., 0, 0] = 0.0
    msgs = _copy(res, pad_forces=pad_forces, stiffness_table=stiffness).plausibility()
    assert any("axial_load = 0 N is not positive" in m for m in msgs[0])
    assert any("kzz = 0 N/m is not positive" in m for m in msgs[0])


def test_element_tables_are_held_above_the_last_speed():
    # no linear extrapolation to negative stiffness above the solved speeds;
    # one warning per element
    b = _bearing(collar_misalignment_angle=(2e-5, -1e-5))
    top = SPEEDS[-1]
    K_top, C_top = b.K(top), b.C(top)
    with pytest.warns(UserWarning, match="above the last tabulated speed"):
        K_hi = b.K(20.0 * top)
    assert_allclose(K_hi, K_top, rtol=1e-14)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_allclose(b.C(20.0 * top), C_top, rtol=1e-14)
        # inside the range and below it the BearingElement interpolation holds
        w = 0.5 * (SPEEDS[0] + SPEEDS[1])
        assert_allclose(b.K(w)[2, 2], b.kzz_interpolated(w), rtol=1e-14)
        assert_allclose(b.K(0.5 * SPEEDS[0])[2, 2], b.kzz_interpolated(0.5 * SPEEDS[0]))
    assert b.K(0.5 * SPEEDS[0])[2, 2] > b.K(SPEEDS[0])[2, 2]


def _bearing_with_failed_middle_speed(monkeypatch, **kwargs):
    """The 3-speed bearing with its middle speed flagged as failed (and its
    coefficients replaced by a bogus negative stiffness)."""
    from ross.bearings.thrust import bearing as bearing_module

    original = ThrustBearingResults.from_solutions

    def failing_middle(*args, **kw):
        res = original(*args, **kw)
        operating = dict(res.operating)
        operating["converged"] = np.array([True, False, True])
        operating["reason"] = np.array(["converged", "lost_equilibrium", "converged"])
        out = _copy(res, operating=operating)
        out.stiffness_table[1] *= -2.0
        return out

    monkeypatch.setattr(
        bearing_module.ThrustBearingResults, "from_solutions", failing_middle
    )
    with pytest.warns(ConvergenceWarning, match="left out of the element"):
        return _bearing(**kwargs)


def test_element_tables_leave_out_failed_speeds(monkeypatch, tmp_path):
    # a failed solve is not a coefficient; the element tables (and so the
    # rotor, and the saved file) interpolate between the converged speeds only,
    # and the failed point stays in results
    # stays in results
    b = _bearing_with_failed_middle_speed(
        monkeypatch, collar_misalignment_angle=(2e-5, -1e-5)
    )
    res = b.results
    assert_allclose(b.speed, SPEEDS[[0, 2]])
    assert res.speed.size == 3 and not res.converged[1]
    assert res.stiffness_table[1, 0, 0] < 0.0
    assert_allclose(b.kzz, res.stiffness_table[[0, 2], 0, 0], rtol=1e-15)
    assert_allclose(b.czz, res.damping_table[[0, 2], 0, 0], rtol=1e-15)
    # at the failed speed the element interpolates the converged neighbours
    kzz_mid = b.K(SPEEDS[1])[2, 2]
    lo, hi = sorted(res.stiffness_table[[0, 2], 0, 0])
    assert lo <= kzz_mid <= hi
    # live and saved/reloaded elements answer the same, the failed speed too
    file = tmp_path / "thrust.toml"
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        b.save(file)
    loaded = BearingElement.load(file)
    assert_allclose(loaded.speed, SPEEDS[[0, 2]])
    for w in (SPEEDS[0], SPEEDS[1], 0.5 * (SPEEDS[1] + SPEEDS[2]), SPEEDS[2]):
        assert_allclose(loaded.K(w), b.K(w), rtol=1e-14)
        assert_allclose(loaded.C(w), b.C(w), rtol=1e-14)
    for name in ("kzz", "czz", "kaa", "kza", "cbz"):
        assert_allclose(
            np.asarray(getattr(loaded, name)),
            np.asarray(getattr(b, name)),
            rtol=1e-15,
        )


def test_coefficients_leave_out_failed_speeds(monkeypatch, capsys):
    # coefficients() and the comparison table use the converged speeds only,
    # like the element tables; a failed speed is neither returned as a solved
    # point nor an interpolation node
    from ross.bearings.thrust import bearing as bearing_module

    original = ThrustBearingResults.from_solutions

    def failing_middle(*args, **kw):
        res = original(*args, **kw)
        operating = dict(res.operating)
        operating["converged"] = np.array([True, False, True])
        operating["reason"] = np.array(["converged", "lost_equilibrium", "converged"])
        out = _copy(res, operating=operating)
        # a bogus last iterate (film matrices and tables)
        for name in ("K3", "C3", "stiffness_table", "damping_table"):
            getattr(out, name)[1] *= -2.0
        return out

    monkeypatch.setattr(
        bearing_module.ThrustBearingResults, "from_solutions", failing_middle
    )
    with pytest.warns(ConvergenceWarning, match="left out of the element"):
        b = _bearing(collar_misalignment_angle=(2e-5, -1e-5))
    res = b.results
    # a converged speed: equal to the element tables, no warning
    for w in SPEEDS[[0, 2]]:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            K, C, info = res.coefficients(w, return_info=True)
        assert not info["interpolated"] and info["failed_speed"] is None
        assert info["converged"]
        assert_allclose(K[0, 0], b.K(w)[2, 2], rtol=1e-12)
        assert_allclose(C[0, 0], b.C(w)[2, 2], rtol=1e-12)
        assert_allclose(b.coefficients(w)[0], K, rtol=1e-15)
    # the failed speed: interpolated between the converged neighbours, warned
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        K, C, info = res.coefficients(SPEEDS[1], return_info=True)
    assert info["interpolated"] and info["failed_speed"] == SPEEDS[1]
    assert info["speeds"] == (SPEEDS[0], SPEEDS[2])
    assert K[0, 0] > 0.0 and C[0, 0] > 0.0  # not the bogus last iterate
    assert_allclose(K[0, 0], b.K(SPEEDS[1])[2, 2], rtol=0.15)
    assert_allclose(C[0, 0], b.C(SPEEDS[1])[2, 2], rtol=0.15)
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        assert_allclose(b.coefficients(SPEEDS[1])[0], K, rtol=1e-15)
    # between a converged and the failed speed: no node at the failed speed
    for w in (200.0, 325.0):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            K, C, info = res.coefficients(w, return_info=True)
        assert info["speeds"] == (SPEEDS[0], SPEEDS[2])
        assert_allclose(K[0, 0], b.K(w)[2, 2], rtol=0.15)
    # the comparison table marks the failed row and lists converged values
    res.show_coefficients_comparison()
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if "RPM" not in line and "|" in line]
    failed = [line for line in rows if "not converged" in line]
    assert len(failed) == 1 and f"{SPEEDS[1] * 30 / np.pi:.1f}" in failed[0]


def test_element_without_converged_speed_warns_and_is_not_saved(tmp_path):
    with pytest.warns(ConvergenceWarning, match="no speed converged") as record:
        b = _bearing(speed=SPEEDS[:2], tolerances=Tolerances(newton_max_iterations=1))
    # the per-speed warnings are still there
    assert sum("thrust equilibrium at" in str(w.message) for w in record) == 2
    # the last iterates stay inspectable through the element
    assert_allclose(b.speed, SPEEDS[:2])
    with pytest.raises(ValueError, match="no speed converged"):
        b.save(tmp_path / "none.toml")


def test_hold_above_survives_save_and_load(tmp_path):
    # the hold above the last solved speed is a saved BearingElement option, so
    # a reloaded element (and a reloaded rotor) does not extrapolate to
    # negative kzz, czz
    import ross as rs

    b = _bearing(collar_misalignment_angle=(2e-5, -1e-5), tag="thrust")
    file = tmp_path / "thrust.toml"
    b.save(file)
    loaded = BearingElement.load(file)
    assert type(loaded) is BearingElement
    assert loaded.speed_extrapolation == "hold_above"
    top = SPEEDS[-1]
    with pytest.warns(UserWarning, match="above the last tabulated speed"):
        K_hi = loaded.K(20.0 * top)
    assert_allclose(K_hi, b.K(top), rtol=1e-14)
    assert_allclose(loaded.C(20.0 * top), b.C(top), rtol=1e-14)
    assert K_hi[2, 2] > 0.0
    # json too
    file_json = tmp_path / "thrust.json"
    b.save(file_json)
    assert BearingElement.load(file_json).speed_extrapolation == "hold_above"
    # through a rotor file
    r0 = rs.rotor_example()
    rotor = rs.Rotor(
        r0.shaft_elements,
        r0.disk_elements,
        r0.bearing_elements + [BearingElement.load(file)],
    )
    rotor_file = tmp_path / "rotor.toml"
    rotor.save(rotor_file)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reloaded = rs.Rotor.load(rotor_file)
    thrust = [e for e in reloaded.bearing_elements if e.tag == "thrust"][0]
    assert thrust.__dict__.get("speed_extrapolation") == "hold_above"
    assert_allclose(thrust.K(20.0 * top), b.K(top), rtol=1e-14)


def test_speed_extrapolation_option_of_bearing_element(tmp_path):
    kw = dict(n=0, kxx=[1e6, 2e6, 3e6], cxx=[10.0, 20.0, 30.0], speed=[1.0, 2.0, 3.0])
    linear = BearingElement(**kw)
    hold = BearingElement(**kw, speed_extrapolation="hold_above")
    # a plain element is unchanged and saves no new key
    assert "speed_extrapolation" not in linear.__dict__
    linear.save(tmp_path / "linear.toml")
    assert "speed_extrapolation" not in (tmp_path / "linear.toml").read_text()
    assert_allclose(linear.K(5.0)[0, 0], 5e6)
    with pytest.warns(UserWarning, match="hold_above"):
        assert_allclose(hold.K(5.0)[0, 0], 3e6)
    # below the table and inside it the two agree
    for w in (0.5, 1.5, 2.5):
        assert_allclose(hold.K(w), linear.K(w))
        assert_allclose(hold.C(w), linear.C(w))
    hold.save(tmp_path / "hold.toml")
    again = BearingElement.load(tmp_path / "hold.toml")
    assert again.speed_extrapolation == "hold_above" and again == hold
    with pytest.raises(ValueError, match="speed_extrapolation"):
        BearingElement(**kw, speed_extrapolation="hold")
    # every evaluation path holds, as K() does, and the option participates in
    # equality
    assert linear != hold and hold != linear
    assert BearingElement(**kw) == linear
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert_allclose(hold._evaluate_coefficient("kxx", speed=5.0), 3e6)
        assert_allclose(hold._evaluate_coefficient("cxx", speed=[2.0, 5.0]), [20, 30])
        table = hold.format_table(speed=[3.0, 5.0], coefficients=["kxx", "cxx"])
    rows = table.rows
    assert_allclose([float(r[1]) for r in rows], [3e6, 3e6])
    assert_allclose([float(r[2]) for r in rows], [30.0, 30.0])
    assert_allclose(linear._evaluate_coefficient("kxx", speed=5.0), 5e6)


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------
def test_forced_non_convergence_warns_and_flags(monkeypatch):
    calls = []
    original = ThrustSolver.solve

    def recording(self, previous=None, initial=None):
        calls.append(previous)
        return original(self, previous=previous, initial=initial)

    monkeypatch.setattr(ThrustSolver, "solve", recording)
    with pytest.warns(ConvergenceWarning, match="did not converge") as record:
        b = _bearing(speed=SPEEDS[:2], tolerances=Tolerances(newton_max_iterations=1))
    # one warning per failed speed, plus one that no speed converged
    assert sum(issubclass(w.category, ConvergenceWarning) for w in record) == 3
    assert sum("thrust equilibrium at" in str(w.message) for w in record) == 2
    res = b.results
    table = res.operating_table
    assert not table["converged"].any()
    assert (table["reason"] == "max_iterations").all()
    assert (table["iterations"] == 1).all()
    assert (table["final_residual"] > 1e-8).all()
    # a failed speed never warm-starts the next one (TP-6)
    assert calls == [None, None]
    newton = [r for r in res.records(0) if r["name"] == "newton"]
    assert newton and not newton[-1]["converged"]
    assert newton[-1]["reason"] == "max_iterations"
    # and a later warn reports every failed speed again
    with pytest.warns(ConvergenceWarning) as again:
        res.warn_failures()
    assert len(again) == 2


def test_converged_sweep_warm_starts_and_does_not_warn(monkeypatch):
    calls = []
    original = ThrustSolver.solve

    def recording(self, previous=None, initial=None):
        calls.append(previous)
        return original(self, previous=previous, initial=initial)

    monkeypatch.setattr(ThrustSolver, "solve", recording)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        b = _bearing()
    assert calls[0] is None and calls[1] is b.results.solutions[0]
    assert calls[2] is b.results.solutions[1]


def test_no_bracket_reason_is_explained():
    res = _copy_failed("no_bracket")
    with pytest.warns(ConvergenceWarning, match="pivot may be too far upstream"):
        res.warn_failures()


def _copy_failed(reason):
    b = _bearing(speed=SPEEDS[:1])
    res = b.results
    operating = dict(res.operating)
    operating["converged"] = np.array([False])
    operating["reason"] = np.array([reason])
    return _copy(res, operating=operating)


def test_show_methods_print(bearing, misaligned, capsys):
    bearing.show_results()
    out = capsys.readouterr().out
    assert "THRUST BEARING RESULTS" in out and "h_min" in out
    misaligned.show_coefficients_comparison()
    out = capsys.readouterr().out
    assert "Speed [RPM]" in out and "kaa [N*m/rad]" in out and "cza [N*s/rad]" in out
    bearing.show_convergence()
    out = capsys.readouterr().out
    assert "newton" in out and "lcp" in out
    bearing.show_execution_time()
    assert "Execution time" in capsys.readouterr().out


def _printed_columns(out):
    import re

    header = [line for line in out.splitlines() if "Speed [RPM]" in line][0]
    return [re.sub(r" \[.*", "", c.strip()) for c in header.strip("|").split("|")][1:]


def test_coefficients_comparison_prints_what_the_element_carries(
    bearing, misaligned, capsys
):
    # the columns are the emitted coefficients
    def carried(b):
        return sorted(
            n
            for n in b._get_coefficient_list()
            if n[0] in "kc"
            and n[1:] in {"zz", "za", "zb", "az", "aa", "ab", "bz", "ba", "bb"}
        )

    for b in (bearing, misaligned):
        b.show_coefficients_comparison()
        cols = _printed_columns(capsys.readouterr().out)
        assert sorted(cols) == carried(b)
    assert {"kbb", "kab", "kzb"} <= set(_printed_columns_of(misaligned, capsys))
    # aligned collar: no round-off kza column
    assert "kza" not in _printed_columns_of(bearing, capsys)
    no_tilt = _bearing(tilt_coefficients=False, speed=SPEEDS[:1])
    assert no_tilt.results.tilt_coefficients is False
    assert _printed_columns_of(no_tilt, capsys) == ["kzz", "czz"]


def _printed_columns_of(b, capsys):
    b.show_coefficients_comparison()
    return _printed_columns(capsys.readouterr().out)


def test_run_operating_point_returns_results(bearing):
    res = bearing.run_operating_point(Q_(300.0, "rad/s"), frequency=[0.0, 300.0])
    assert isinstance(res, ThrustBearingResults)
    assert res.speed.tolist() == [300.0]
    assert res.stiffness_table.shape == (1, 2, 3, 3)
    assert bool(res.converged[0])
    assert bearing.results.speed.tolist() == SPEEDS.tolist()  # tables unchanged


# ---------------------------------------------------------------------------
# helper, alias, legacy constructor
# ---------------------------------------------------------------------------
def test_polar_to_cartesian_follows_the_spin():
    r = np.array([0.05, 0.08, 0.1])
    theta = np.linspace(0.0, np.deg2rad(50.0), 7)
    for psi in (0.0, 1.3, -2.0, 5.5):
        X, Y = polar_to_cartesian(r, theta, psi)
        assert X.shape == Y.shape == (3, 7)
        angle = np.unwrap(np.arctan2(Y, X), axis=1)
        # first node at psi (the leading edge), angle grows along the spin
        assert_allclose(
            np.mod(angle[:, 0] - psi + np.pi, 2 * np.pi) - np.pi, 0.0, atol=1e-14
        )
        assert np.all(np.diff(angle, axis=1) > 0.0)
        assert_allclose(np.hypot(X, Y), np.repeat(r[:, None], 7, axis=1), rtol=1e-14)


def test_thrust_pad_results_alias_resolves_after_import_ross():
    code = (
        "import ross\n"
        "from ross.bearings.thrust.results import ThrustBearingResults\n"
        "assert ross.bearings.bearing_results.ThrustPadResults is ThrustBearingResults\n"
        "assert ross.ThrustPadResults is ThrustBearingResults\n"
        "from ross.bearings.bearing_results import ThrustPadResults\n"
        "assert ThrustPadResults is ThrustBearingResults\n"
        "print('RESULT ok')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr
    assert "RESULT ok" in out.stdout.splitlines(), out.stdout
    import ross.bearings.bearing_results as br

    with pytest.raises(AttributeError):
        br.NotAResultsClass  # noqa: B018


def test_from_legacy_fields():
    n_r, n_t = 3, 5
    p = np.arange((n_r + 2) * (n_t + 2), dtype=float).reshape(n_r + 2, n_t + 2)
    res = ThrustBearingResults.from_legacy_fields(
        frequency=[10.0],
        pressure_fields=[p],
        temperature_fields=[p / 100],
        max_thicknesses=[1e-3],
        min_thicknesses=[5e-5],
        pivot_film_thicknesses=[8e-5],
        equilibrium_position_mode="calculate",
        axial_load=1e6,
        kzz=[1e11],
        czz=[1e9],
        n_radial=n_r,
        n_theta=n_t,
        pad_outer_radius=1.725,
        pad_inner_radius=1.15,
        d_radius=0.2,
        d_theta=0.2,
        pad_arc=0.4538,
        optimization_history={},
    )
    # legacy radial index runs from the outer radius: flipped to ascending r
    assert_allclose(
        res.fields["radius"], [1.15, 1.15 + 0.575 / 6, 1.4375, 1.725 - 0.575 / 6, 1.725]
    )
    assert_allclose(res.fields["theta"][[0, -1]], [0.0, 0.4538])
    assert np.array_equal(res.pressure_fields[0][0], p[::-1])
    assert_allclose(res.temperature_fields[0][0], p[::-1] / 100 + 273.15)
    assert res.stiffness_table[0, 0, 0] == 1e11 and res.damping_table[0, 0, 0] == 1e9
    assert res.h_min[0] == 5e-5 and res.h_pivot[0] == 8e-5
    assert res.operating_table["axial_load"][0] == 1e6
    with pytest.raises(ValueError, match="legacy"):
        res.coefficients(10.0)


def test_fixed_pad_results(tmp_path):
    from ross.bearings.thrust import fixed_thrust_bearing_example

    b = fixed_thrust_bearing_example()
    res = b.results
    assert res.pad_type == "fixed" and res.M_eta.shape[-1] == 0
    fig = res.plot_coefficients()
    cond, froz = _trace(fig, "kzz"), _trace(fig, "kzz frozen tilt")
    assert_allclose(np.asarray(cond.y), np.asarray(froz.y), rtol=1e-12)
    file = tmp_path / "fixed.toml"
    res.save(file)
    loaded = ThrustBearingResults.load(file)
    assert loaded.M_eta.shape == res.M_eta.shape
    K, C = loaded.coefficients(res.speed[0])
    assert np.array_equal(K, res.stiffness_table[0])
