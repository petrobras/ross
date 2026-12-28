"""Speed sweeps and performance of the thrust bearing.

Process parallelism over speeds (``n_jobs``), the deterministic factorisation
counter and the per-point budget of SPEC section 7, warm against cold sweeps,
reuse of the cavitated set and of the Anderson secant history across speeds,
the Anderson step safeguard of the thermal loop, the single-thread BLAS
context, the squeeze solves at the converged state only, and the lazy export
of the thrust package from ``ross``.
"""

import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose

import ross as rs
from ross.bearings.film import Tolerances
from ross.bearings.film import loops
from ross.bearings.film.loops import (
    FACTORIZATION_KINDS,
    FactorizationCounter,
    anderson_fixed_point,
    blas_single_thread,
    count_factorization,
)
from ross.bearings.film.perturb import perturbation
from ross.bearings.thrust import solver as solver_module
from ross.bearings.thrust.solver import (
    OperatingConditions,
    ThrustSolver,
    _n_workers,
    solve_sweep,
)

CASE_G_OIL = {
    "liquid_viscosity1": 0.039,
    "temperature1": 313.15,
    "liquid_viscosity2": 0.0054,
    "temperature2": 373.15,
    "liquid_density": 855.0,
    "liquid_specific_heat": 2090.0,
    "liquid_thermal_conductivity": 0.13,
}
RPM = np.pi / 30.0
FLOODED = dict(feed_type="flooded", oil_flow_v=2.5e-4)


def case_g(speed_rpm=(1500.0,), **kwargs):
    """Case G (Glavatskikh 2001 / Heinrichson 2007 Table 3.1), laminar, supply 40 degC."""
    options = dict(
        n=0,
        speed=np.atleast_1d(np.asarray(speed_rpm, dtype=float)) * RPM,
        axial_load=52265.0,
        pad_inner_radius=0.05715,
        pad_outer_radius=0.1143,
        pad_arc=np.deg2rad(50.0),
        n_pads=6,
        lubricant=CASE_G_OIL,
        oil_supply_temperature=313.15,
        pivot_angle=np.deg2rad(30.0),
        thermal_type=None,
        turbulence=False,
    )
    options.update(kwargs)
    return rs.FluidFilmThrustBearing(**options)


def _relative(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# ---------------------------------------------------------------------------
# n_jobs: process pool over speed chunks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        # all pads (misaligned), isoviscous; Newton driven to its floor
        dict(
            collar_misalignment_angle=(2e-5, 1e-5),
            tolerances=Tolerances(newton_rtol=1e-12),
        ),
        # adiabatic, flooded feed (temperatures change with the speed)
        dict(
            thermal_type="adiabatic",
            tolerances=Tolerances(newton_rtol=1e-12, thermal_atol=1e-9),
            **FLOODED,
        ),
    ],
    ids=["isoviscous_misaligned", "adiabatic_flooded"],
)
def test_sweep_results_independent_of_n_jobs(kwargs):
    # n_jobs=3 splits the 6 speeds into 3 chunks; the first speed of each chunk
    # starts cold, so the results agree with the serial sweep to the loop
    # tolerances, here tightened so that the comparison holds to 1e-10
    speeds = np.linspace(1000.0, 3000.0, 6)
    common = dict(
        n_radial=11, n_theta=13, frequency=np.array([0.0, 50.0, 157.0, 1e3]), **kwargs
    )
    serial = case_g(speeds, **common).results
    parallel = case_g(speeds, n_jobs=3, **common).results
    assert serial.converged.all() and parallel.converged.all()
    for name in ("stiffness_table", "damping_table", "pad_c", "K3", "C3"):
        assert _relative(getattr(parallel, name), getattr(serial, name)) < 1e-10, name
    assert_allclose(parallel.speed, serial.speed, rtol=0, atol=0)
    # the counters travel back from the workers: a cold chunk start costs more
    # than the warm-started point it replaces
    fs = [s.factorizations["reynolds"] for s in serial.solutions]
    fp = [s.factorizations["reynolds"] for s in parallel.solutions]
    assert fp[0] == fs[0] and fp[2] > fs[2] and fp[4] > fs[4]


def test_unpicklable_profile_runs_serially_with_a_warning():
    # a lambda film profile cannot reach a worker process; the sweep runs
    # serially instead of raising PicklingError
    def crown(r, theta):
        return 2e-6 * (theta / np.deg2rad(50.0) - 0.5) ** 2 + 0.0 * r

    kwargs = dict(n_radial=9, n_theta=11)
    serial = case_g((1000.0, 2000.0), profile=crown, **kwargs).results
    with pytest.warns(UserWarning, match="runs serially"):
        b = case_g(
            (1000.0, 2000.0),
            profile=lambda r, theta: crown(r, theta),
            n_jobs=2,
            **kwargs,
        )
    assert b.results.converged.all()
    assert_allclose(b.results.stiffness_table, serial.stiffness_table, rtol=1e-12)


def test_n_workers():
    assert _n_workers(1, 10) == 1
    assert _n_workers(4, 10) == 4
    assert _n_workers(8, 3) == 3  # never more workers than points
    assert _n_workers(-1, 1000) >= 1
    with pytest.raises(ValueError, match="n_jobs"):
        _n_workers(0, 3)
    with pytest.raises(TypeError, match="n_jobs"):
        _n_workers(2.0, 3)


def test_solve_sweep_single_point_and_empty():
    bearing = case_g(n_radial=9, n_theta=11)
    op = bearing._operating(bearing.results.speed[0], bearing.axial_load[0])
    assert solve_sweep(bearing.geometry, bearing.model, []) == []
    # one point never starts a pool, whatever n_jobs
    (sol,) = solve_sweep(bearing.geometry, bearing.model, [op], n_jobs=4)
    assert sol.converged
    assert_allclose(sol.pad_c, bearing.results.solutions[0].pad_c, rtol=1e-12)


# ---------------------------------------------------------------------------
# factorisation counter and budget (SPEC section 7)
# ---------------------------------------------------------------------------
def test_factorization_counter():
    with FactorizationCounter() as outer:
        count_factorization("reynolds", 3)
        with FactorizationCounter() as inner:
            count_factorization("energy")
        count_factorization("dense")
    assert inner.counts["energy"] == 1 and inner.total == 1
    assert outer.counts == {
        **dict.fromkeys(FACTORIZATION_KINDS, 0),
        "reynolds": 3,
        "energy": 1,
        "dense": 1,
    }
    rec = outer.record()
    assert rec.name == "factorizations" and rec.iterations == 5 and rec.converged
    assert rec.reason == "reynolds=3 energy=1 dense=1"


def test_factorization_counts_are_recorded_and_deterministic():
    a = case_g(thermal_type="adiabatic").results.solutions[0]
    b = case_g(thermal_type="adiabatic").results.solutions[0]
    assert a.factorizations == b.factorizations
    rec = [r for r in a.records if r.name == "factorizations"]
    assert len(rec) == 1 and rec[0].iterations == sum(a.factorizations.values())
    # one Reynolds factorisation per active-set iteration (no cavitation: one
    # per Newton evaluation) and one energy factorisation per thermal evaluation
    assert a.factorizations["energy"] == a.thermal.iterations
    lcp = [r for r in a.records if r.name == "lcp"]
    assert a.factorizations["reynolds"] >= len(lcp) > 0
    assert a.factorizations["march"] == a.factorizations["dense"] == 0


def test_factorization_budget_of_an_adiabatic_point():
    # SPEC section 7: at most 40 factorisations per adiabatic point (Reynolds
    # banded Cholesky + energy LU), case G at the default mesh; also every
    # point of a 10-speed flooded sweep, whose warm-started points cost less
    sol = case_g(thermal_type="adiabatic").results.solutions[0]
    point = sol.factorizations["reynolds"] + sol.factorizations["energy"]
    assert sol.converged and point <= 40
    sweep = case_g(
        np.linspace(1000.0, 3000.0, 10), thermal_type="adiabatic", **FLOODED
    ).results
    counts = [
        s.factorizations["reynolds"] + s.factorizations["energy"]
        for s in sweep.solutions
    ]
    assert sweep.converged.all()
    assert max(counts) <= 40
    assert max(counts[1:]) < counts[0]
    # isoviscous: the speed predictor is exact for a laminar isoviscous film
    # (h scales with sqrt(mu omega / W)), so a warm point needs one Reynolds solve
    iso = case_g(np.linspace(1000.0, 3000.0, 4)).results
    assert [s.factorizations["reynolds"] for s in iso.solutions][1:] == [1, 1, 1]


# ---------------------------------------------------------------------------
# warm against cold
# ---------------------------------------------------------------------------
def test_warm_and_cold_sweeps_agree():
    speeds = np.linspace(1000.0, 3000.0, 4)
    kwargs = dict(thermal_type="adiabatic", n_radial=11, n_theta=13, **FLOODED)
    sweep = case_g(speeds, **kwargs).results
    tol = Tolerances().thermal_atol
    for i, w in enumerate(speeds):
        cold = case_g([w], **kwargs).results
        assert cold.converged[0] and sweep.converged[i]
        # both are fixed points to 0.01 K (thermal_atol): the temperature
        # fields agree to that tolerance, the films and coefficients to the
        # viscosity change it implies (about 2.5 % per K for this oil)
        dT = np.max(
            np.abs(
                sweep.fields["film_temperature"][i] - cold.fields["film_temperature"][0]
            )
        )
        assert dT < tol
        assert_allclose(sweep.pad_c[i][:, 0], cold.pad_c[0][:, 0], rtol=2.5e-2 * tol)
        assert (
            _relative(sweep.stiffness_table[i], cold.stiffness_table[0]) < 2.5e-2 * tol
        )
        assert _relative(sweep.damping_table[i], cold.damping_table[0]) < 2.5e-2 * tol
    # isoviscous: the same discrete solution to the Newton tolerance
    warm = case_g(speeds).results
    for i, w in enumerate(speeds):
        cold = case_g([w]).results
        assert _relative(warm.stiffness_table[i], cold.stiffness_table[0]) < 1e-9


def test_cold_point_stays_on_the_sweep_branch():
    # flooded feed, misaligned collar, 1400 rpm: without the Anderson step
    # safeguard the cold thermal loop extrapolated to a 435 K residual and
    # converged on another fixed point (pad 0 at 5 % of the mean load, T_max
    # 102.1 degC against 89.7 degC on the warm-started sweep)
    kwargs = dict(
        thermal_type="adiabatic", collar_misalignment_angle=(2e-5, 1e-5), **FLOODED
    )
    cold = case_g([1400.0], **kwargs).results
    sweep = case_g([1000.0, 1400.0], **kwargs).results
    assert cold.converged[0] and sweep.converged.all()
    assert (
        abs(cold.operating["T_max_film"][0] - sweep.operating["T_max_film"][1]) < 0.05
    )
    loads = cold.solutions[0].pad_loads / (52265.0 / 6)
    assert loads.min() > 0.8
    unlimited = case_g(
        [1400.0], tolerances=Tolerances(anderson_step_limit=None), **kwargs
    ).results
    # Without the step safeguard the first Anderson extrapolation overshoots to
    # a ~435 K residual (landing on the separatrix to a spurious ~102 degC
    # fixed point, where 1e-12 platform round-off flips basins); the safeguard
    # keeps every iterate below 200 K and on the physical sweep branch.
    cold_hist = cold.solutions[0].thermal.record.residual_history
    unlim_hist = unlimited.solutions[0].thermal.record.residual_history
    assert max(cold_hist) < 200.0
    assert unlim_hist[2] > 300.0 and unlim_hist[2] > 2.5 * cold_hist[2]


# ---------------------------------------------------------------------------
# reuse across speeds
# ---------------------------------------------------------------------------
def test_cavitated_set_is_reused_across_speeds(monkeypatch):
    # misaligned flat lands cavitate (about 70 % of the nodes): the cavitated
    # set of the previous speed starts the active set, which saves active-set
    # factorisations and does not change the solution
    def build():
        return rs.FixedPadThrust(
            n=0,
            speed=np.linspace(150.0, 300.0, 4),
            axial_load=20e3,
            pad_inner_radius=0.05715,
            pad_outer_radius=0.1143,
            pad_arc=np.deg2rad(50.0),
            n_pads=6,
            lubricant=CASE_G_OIL,
            oil_supply_temperature=313.15,
            profile="flat",
            collar_misalignment_angle=(1e-4, 0.0),
            thermal_type=None,
            turbulence=False,
            n_radial=11,
            n_theta=13,
        ).results

    warm = build()
    sol = warm.solutions[1]
    assert sol.cavitated.shape == (6, 11 * 13) and sol.cavitated.any()
    assert sol.cavitated_fraction > 0.5
    monkeypatch.setattr(
        solver_module.ThrustSolver, "_cavitated_start", lambda self, *a: None
    )
    cold_sets = build()
    assert_allclose(warm.stiffness_table, cold_sets.stiffness_table, rtol=1e-12)
    n_warm = [s.factorizations["reynolds"] for s in warm.solutions]
    n_cold = [s.factorizations["reynolds"] for s in cold_sets.solutions]
    assert n_warm[0] == n_cold[0]
    assert all(a < b for a, b in zip(n_warm[1:], n_cold[1:], strict=True))


def test_anderson_history_is_reused_across_speeds():
    sweep = case_g(
        np.linspace(1000.0, 3000.0, 4), thermal_type="adiabatic", **FLOODED
    ).results
    # the secant columns of each point's thermal loop are kept with its state
    # and start the loop of the next speed (x: nodal temperatures, inlet and
    # bath temperatures of the solved pad)
    n = sweep.solutions[0].thermal.pads[0].temperature.size
    for sol in sweep.solutions:
        dF, dG = sol.thermal.extras["anderson_history"]
        assert dF.shape == dG.shape and dF.shape[0] == n + 2 and 1 <= dF.shape[1] <= 3


def test_anderson_prior_and_step_limit():
    # linear contraction x = A x + b; a neighbouring map (b shifted) gives the
    # secant columns that make the first step an Anderson step
    rng = np.random.default_rng(3)
    Q = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    A = Q @ np.diag([-0.8, -0.6, 0.5, 0.3, 0.1, -0.2]) @ Q.T
    b0, b1 = rng.standard_normal(6), rng.standard_normal(6)

    def g(b):
        return lambda x: (A @ x + b, None, True)

    first = anderson_fixed_point(g(b0), np.zeros(6), atol=1e-12, depth=6)
    assert first.record.converged and first.history is not None
    x_star = np.linalg.solve(np.eye(6) - A, b1)
    cold = anderson_fixed_point(g(b1), first.x, atol=1e-12, depth=6)
    warm = anderson_fixed_point(
        g(b1), first.x, atol=1e-12, depth=6, prior=first.history
    )
    assert_allclose(warm.x, x_star, atol=1e-11)
    assert warm.record.iterations < cold.record.iterations
    # an unusable prior (wrong size) is ignored
    other = anderson_fixed_point(
        g(b1), first.x, atol=1e-12, depth=6, prior=(np.ones((3, 2)), np.ones((3, 2)))
    )
    assert other.record.iterations == cold.record.iterations
    # the step limit: the mixed iterate stays within step_limit residuals of g(x)
    steps = []

    def g_watch(x):
        gx = A @ x + b1
        steps.append((x.copy(), gx.copy()))
        return gx, None, True

    limited = anderson_fixed_point(
        g_watch, np.zeros(6), atol=1e-12, depth=6, step_limit=0.25
    )
    assert limited.record.converged
    for (x0, gx0), (x1, _) in zip(steps[:-1], steps[1:], strict=True):
        assert (
            np.max(np.abs(x1 - gx0)) <= 0.25 * np.max(np.abs(gx0 - x0)) + 1e-14
        )  # + rounding of x
    with pytest.raises(ValueError, match="anderson_step_limit"):
        Tolerances(anderson_step_limit=0.0)


# ---------------------------------------------------------------------------
# BLAS context, perturbation, lazy exports
# ---------------------------------------------------------------------------
def test_blas_single_thread_caches_the_library_scan(monkeypatch):
    threadpoolctl = pytest.importorskip("threadpoolctl")
    with blas_single_thread():
        controller = loops._CONTROLLER
        assert all(
            i["num_threads"] == 1
            for i in threadpoolctl.threadpool_info()
            if i["user_api"] == "blas"
        )
    with blas_single_thread():
        assert loops._CONTROLLER is controller
    # every public solve runs single-threaded, also ThrustSolver.solve alone
    seen = []
    real = solver_module.isothermal_state

    def spy(*args, **kwargs):
        seen.append(
            [
                i["num_threads"]
                for i in threadpoolctl.threadpool_info()
                if i["user_api"] == "blas"
            ]
        )
        return real(*args, **kwargs)

    monkeypatch.setattr(solver_module, "isothermal_state", spy)
    bearing = case_g(n_radial=9, n_theta=11)
    op = OperatingConditions(
        speed=157.08, axial_load=52265.0, oil_supply_temperature=313.15
    )
    with threadpoolctl.threadpool_limits(limits=2):
        ThrustSolver(bearing.geometry, op, bearing.model).solve()
    assert seen and all(n == 1 for n in seen[-1])


def test_newton_iterates_skip_the_squeeze_solves():
    bearing = case_g(n_radial=9, n_theta=11)
    solver = ThrustSolver(
        bearing.geometry, bearing._operating(157.08, 52265.0), bearing.model
    )
    sol = solver.solve()
    geo = bearing.geometry
    reynolds = solver.problem.solve(geo.reynolds_film(sol.pad_c[0]), solver.viscosity)
    full = perturbation(solver.problem, reynolds, geo.basis, geo.load_vectors)
    light = perturbation(
        solver.problem, reynolds, geo.basis, geo.load_vectors, damping=False
    )
    assert light.damping is None and light.dp_damping is None
    assert_allclose(light.stiffness, full.stiffness, rtol=0, atol=0)
    # the reported point carries the damping of its converged state
    assert_allclose(sol.pad_C3[0], full.damping, rtol=1e-6)
    assert_allclose(sol.pad_C3[0], sol.pad_C3[0].T, rtol=1e-12)


def test_thrust_exports_are_lazy():
    from ross.bearings import thrust

    assert sorted(rs._LAZY_EXPORTS["ross.bearings.thrust"]) == sorted(thrust.__all__)
    for name in thrust.__all__:
        assert getattr(rs, name) is getattr(thrust, name)
        assert name in dir(rs)
    assert rs.ThrustPadResults is rs.bearings.bearing_results.ThrustPadResults
    with pytest.raises(AttributeError):
        rs.NoSuchThrustBearing  # noqa: B018
    code = (
        "import sys, ross\n"
        "assert 'ross.bearings.thrust' not in sys.modules\n"
        "assert 'ross.bearings.film' not in sys.modules\n"
        "from ross import FluidFilmThrustBearing\n"
        "assert 'ross.bearings.thrust' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_star_import_exports_the_thrust_names():
    # ``from ross import *`` exports ThrustPad, thrust_pad_example and
    # ThrustPadResults
    ns = {}
    exec("from ross import *", ns)
    for name in rs._LAZY_NAMES:
        assert name in ns
    assert ns["ThrustPad"] is rs.ThrustPad
    for name in ("BearingElement", "FluidFilmBearing", "Rotor", "Q_"):
        assert name in ns


def test_warm_deflection_skips_the_ramp():
    # TEHD sweep: a point that starts from the deflection of the previous
    # speed needs no under-relaxation ramp (only the cold start is ramped)
    from ross.bearings.thrust.plate import DEFLECTION_RAMP

    kwargs = dict(
        deform_type="mechanical", pad_thickness=0.02858, n_radial=11, n_theta=13
    )
    speeds = [1500.0, 2000.0]
    sweep = case_g(speeds, **kwargs)
    cold = case_g(speeds[1:], **kwargs).results.solutions[0]
    warm = sweep.results.solutions[1]
    solver = ThrustSolver(
        sweep.geometry, sweep._operating(speeds[1] * RPM, 52265.0), sweep.model
    )
    assert solver.deflection_ramp(None) == DEFLECTION_RAMP
    assert solver.deflection_ramp(sweep.results.solutions[0]) is None
    iterations = [
        [r for r in s.records if r.name == "deformation"][0].iterations
        for s in (warm, cold)
    ]
    assert warm.converged and cold.converged
    assert iterations[0] < iterations[1]
    # both are fixed points to deformation_rtol (1e-6) of the pivot film
    assert np.max(np.abs(warm.deflection - cold.deflection)) < 1e-5 * cold.h_pivot
    assert_allclose(warm.pad_c[0][0], cold.pad_c[0][0], rtol=1e-5)
