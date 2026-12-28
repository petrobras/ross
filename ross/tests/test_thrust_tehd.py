"""Tests of flexible pivots, pad inertia and TEHD coupling of the thrust bearing.

Pivots (``ross.bearings.thrust.pivot``): the Hertz law and its tangent, the
conformal seat, a stiff pivot against the rigid one, the series spring at
``w = 0``, the all-pads equilibrium with per-pad pivot equations. Pad inertia:
the mass matrix about the contact point against a numerical volume integral
and the centroidal tensor with the parallel-axis terms, the high-frequency
limit ``K_uu - C_ue M_eta^-1 C_eu`` and V9 with inertia. Deformation
(``deform_type``): the fixed point of the pad deflection in the isoviscous,
adiabatic and full models, the TEHD coefficients (``tehd_coefficients``)
against finite differences of the deformable equilibrium and the complex
frequency response, the Hertz default support patch and mesh convergence
re-check with it.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import ross as rs
from ross.bearings.film.condense import condense_limit
from ross.bearings.film.perturb import film_operator, perturbation
from ross.bearings.film.reynolds import generalized_forces
from ross.bearings.thrust.geometry import FilmProfile, ThrustPadGeometry
from ross.bearings.thrust.pivot import (
    HertzPivot,
    LinearPivot,
    effective_modulus,
    effective_radius,
    pad_inertia,
    pad_mass_matrix,
    pivot_law,
)
from ross.bearings.thrust.plate import (
    DEFLECTION_RAMP,
    DeflectionCoupling,
    PlateOptions,
    hertz_contact_radius,
    pad_plate,
)
from ross.bearings.thrust.results import ThrustBearingResults
from ross.bearings.thrust.solver import OperatingConditions, ThrustModel, ThrustSolver
from ross.bearings.thrust.thermal import pad_conduction

CASE_G_OIL = {
    "liquid_viscosity1": 0.039,
    "temperature1": 313.15,
    "liquid_viscosity2": 0.0054,
    "temperature2": 373.15,
    "liquid_density": 855.0,
    "liquid_specific_heat": 2090.0,
    "liquid_thermal_conductivity": 0.13,
}
RI, RO, ARC = 0.05715, 0.1143, np.deg2rad(50.0)
T_PAD = 0.02858
E_STEEL, NU_STEEL = 206.8e9, 0.3
SPEED = 157.08
LOAD = 52265.0


def case_g(**kwargs):
    """Case G geometry, isoviscous at 40 degC, small mesh."""
    args = dict(
        n=0,
        speed=[SPEED],
        axial_load=LOAD,
        pad_inner_radius=RI,
        pad_outer_radius=RO,
        pad_arc=ARC,
        n_pads=6,
        lubricant=CASE_G_OIL,
        oil_supply_temperature=313.15,
        pivot_angle=np.deg2rad(30.0),
        thermal_type=None,
        turbulence=False,
        n_radial=11,
        n_theta=13,
    )
    args.update(kwargs)
    return rs.FluidFilmThrustBearing(**args)


def _relative(A, B):
    return float(np.max(np.abs(A - B)) / np.max(np.abs(B)))


# ---------------------------------------------------------------------------
# pivot laws
# ---------------------------------------------------------------------------


def test_pivot_hertz_deflection_and_tangent_against_fd():
    law = HertzPivot(0.02, None, 200e9, 0.29, E_STEEL, NU_STEEL)
    E_star = 1.0 / ((1 - 0.29**2) / 200e9 + (1 - NU_STEEL**2) / E_STEEL)
    for F in (10.0, 8711.0, 2.5e5):
        d = float(law.deflection(F))
        # closed form and its inverse
        assert d == pytest.approx(
            (9.0 * F**2 / (16.0 * 0.02 * E_star**2)) ** (1 / 3), rel=1e-14
        )
        assert float(law.force(d)) == pytest.approx(F, rel=1e-12)
        # tangent 1.5 F / delta and against a central difference of F(delta)
        k = float(law.stiffness(d))
        assert k == pytest.approx(1.5 * F / d, rel=1e-12)
        h = 1e-4 * d
        fd = (float(law.force(d + h)) - float(law.force(d - h))) / (2.0 * h)
        assert fd == pytest.approx(k, rel=1e-8)
        # and of the deflection law: d delta / dF = 1 / k
        hF = 1e-4 * F
        fdd = (float(law.deflection(F + hF)) - float(law.deflection(F - hF))) / (
            2.0 * hF
        )
        assert fdd == pytest.approx(1.0 / k, rel=1e-8)
        assert law.stiffness_at_force(F) == pytest.approx(k, rel=1e-12)
        # contact radius a = sqrt(R_eff delta)
        assert law.contact_radius(F) == pytest.approx(np.sqrt(0.02 * d), rel=1e-12)
    # no tension: zero force and tangent when the pad lifts off
    assert float(law.force(-1e-6)) == 0.0 and float(law.stiffness(-1e-6)) == 0.0


def test_pivot_conformal_seat_effective_radius():
    assert effective_radius(0.02) == 0.02
    assert effective_radius(0.02, 0.025) == pytest.approx(
        0.02 * 0.025 / 0.005, rel=1e-14
    )
    assert effective_modulus(E_STEEL, NU_STEEL, E_STEEL, NU_STEEL) == pytest.approx(
        E_STEEL / (2.0 * (1.0 - NU_STEEL**2)), rel=1e-14
    )
    flat = HertzPivot(0.02, None, E_STEEL, NU_STEEL, E_STEEL, NU_STEEL)
    seat = HertzPivot(0.02, 0.025, E_STEEL, NU_STEEL, E_STEEL, NU_STEEL)
    assert seat.effective_radius == pytest.approx(0.1, rel=1e-14)
    # a conformal seat is stiffer: delta ~ R_eff^(-1/3)
    ratio = float(seat.deflection(8711.0) / flat.deflection(8711.0))
    assert ratio == pytest.approx((0.02 / 0.1) ** (1 / 3), rel=1e-12)
    for args, match in (
        ((0.0,), "pivot_sphere_radius"),
        ((0.02, 0.02), "pivot_seat_radius"),
        ((0.02, 0.01), "pivot_seat_radius"),
    ):
        with pytest.raises(ValueError, match=match):
            effective_radius(*args)
    with pytest.raises(ValueError, match="moduli"):
        effective_modulus(0.0, 0.3, E_STEEL, 0.3)
    # element defaults: pivot material = pad material
    law = pivot_law(
        "hertz",
        sphere_radius=0.02,
        seat_radius=0.025,
        pad_modulus=2e11,
        pad_poisson=0.25,
    )
    assert law.effective_modulus == pytest.approx(1e11 / (1 - 0.25**2), rel=1e-14)
    assert isinstance(pivot_law(5e8), LinearPivot) and pivot_law(None) is None


@pytest.fixture(scope="module")
def rigid_case_g():
    return case_g()


def test_pivot_stiff_pivot_equals_the_rigid_pivot_with_the_series_correction(
    rigid_case_g,
):
    rigid = rigid_case_g
    n, kp = 6, 1e15
    stiff = case_g(pivot_stiffness=kp)
    K_r, C_r = rigid.coefficients(SPEED, 0.0)
    K_s, C_s = stiff.coefficients(SPEED, 0.0)
    kzz = K_r[0, 0]
    # rigid x (1 - kzz / (n k_p)) to 1e-8 (axial, w = 0)
    assert K_s[0, 0] == pytest.approx(kzz * (1.0 - kzz / (n * kp)), rel=1e-8)
    # damping of the series spring at w = 0: C (n k_p / (kzz + n k_p))^2
    assert C_s[0, 0] == pytest.approx(
        C_r[0, 0] * (n * kp / (kzz + n * kp)) ** 2, rel=1e-8
    )
    # the same film: a symmetric pivot only moves the collar
    sr, ss = rigid.results.solutions[0], stiff.results.solutions[0]
    assert_allclose(ss.pad_c, sr.pad_c, rtol=1e-12)
    assert ss.pivot_deflection[0] == pytest.approx(LOAD / n / kp, rel=1e-8)
    assert ss.collar_film == pytest.approx(sr.collar_film - LOAD / n / kp, rel=1e-12)
    assert np.all(ss.k_p == kp) and np.all(np.isinf(sr.k_p))
    # point pivots, no pad mass: the V9(b) identity holds with the pivot DOF too
    w = SPEED * np.array([0.0, 1.0, 10.0])
    K, C = stiff.coefficients(SPEED, w)
    rp = stiff.pivot_radius
    for X in (K, C):
        assert_allclose(X[:, 1, 1], 0.5 * X[:, 0, 0] * rp**2, rtol=1e-10)
        assert_allclose(X[:, 2, 2], 0.5 * X[:, 0, 0] * rp**2, rtol=1e-10)


@pytest.mark.parametrize("factor", [1.0, 0.25, 4.0])
def test_pivot_series_spring_at_zero_frequency(rigid_case_g, factor):
    rigid = rigid_case_g
    K_r, C_r = rigid.coefficients(SPEED, 0.0)
    kzz = K_r[0, 0]
    kp = factor * kzz / 6.0
    soft = case_g(pivot_stiffness=kp)
    K, _ = soft.coefficients(SPEED, 0.0)
    # 1/k = 1/kzz_film + 1/(n k_p) at w = 0
    assert K[0, 0] == pytest.approx(1.0 / (1.0 / kzz + 1.0 / (6.0 * kp)), rel=1e-8)
    # at any whirl frequency the dynamic stiffness is the series of the
    # condensed film and the pivots (no pad mass)
    for w in (0.5 * SPEED, SPEED, 10.0 * SPEED):
        Kf, Cf = rigid.coefficients(SPEED, w)
        Kw, Cw = soft.coefficients(SPEED, w)
        D = 1.0 / (1.0 / (Kf[0, 0] + 1j * w * Cf[0, 0]) + 1.0 / (6.0 * kp))
        assert Kw[0, 0] == pytest.approx(D.real, rel=1e-8)
        assert Cw[0, 0] == pytest.approx(D.imag / w, rel=1e-8)


def test_pivot_flexible_all_pads_and_misalignment():
    kp = 1e9
    sym = case_g(pivot_stiffness=kp)
    full = case_g(pivot_stiffness=kp, symmetric=False)
    s1, s2 = sym.results.solutions[0], full.results.solutions[0]
    assert s1.symmetric and not s2.symmetric
    assert_allclose(s2.pad_c, np.repeat(s1.pad_c, 6, axis=0), rtol=1e-7)
    assert_allclose(s2.pivot_deflection, s1.pivot_deflection[0], rtol=1e-7)
    assert s2.collar_film == pytest.approx(s1.collar_film, rel=1e-7)
    w = SPEED * np.array([0.0, 1.0, 3.0])
    assert (
        _relative(full.coefficients(SPEED, w)[0], sym.coefficients(SPEED, w)[0]) < 1e-7
    )
    assert (
        _relative(full.coefficients(SPEED, w)[1], sym.coefficients(SPEED, w)[1]) < 1e-7
    )
    # Hertz pivots under a misaligned collar: every pad satisfies its own
    # nonlinear pivot equation, and k_p is the tangent at its compression
    hertz = case_g(
        pivot_stiffness="hertz",
        pivot_sphere_radius=0.02,
        collar_misalignment_angle=(2e-5, -1e-5),
    )
    s = hertz.results.solutions[0]
    assert s.converged and not s.symmetric
    law = hertz.pivot
    loads = s.pad_forces[:, 0]
    assert loads.sum() == pytest.approx(LOAD, rel=1e-8)
    assert np.ptp(loads) > 0.05 * LOAD / 6  # the misalignment loads the pads unequally
    assert_allclose(law.force(s.pivot_deflection), loads, rtol=1e-7)
    assert_allclose(s.k_p, 1.5 * loads / s.pivot_deflection, rtol=1e-7)
    # the pad film is the collar film plus the pivot compression (and the collar tilt)
    base = np.einsum(
        "kij,j->ki", hertz.geometry.collar_maps()[:, :, 1:3], [2e-5, -1e-5]
    )
    assert_allclose(
        s.pad_c[:, 0], s.collar_film + s.pivot_deflection + base[:, 0], rtol=1e-12
    )
    # Newton converges in a few iterations
    assert s.newton_iterations <= 10


def test_pivot_imposed_position_with_a_linear_pivot():
    kp = 2e9
    matched = case_g(pivot_stiffness=kp)
    s = matched.results.solutions[0]
    imposed = case_g(
        pivot_stiffness=kp,
        equilibrium_type="imposed_position",
        film_thickness=s.collar_film,
        axial_load=None,
    )
    si = imposed.results.solutions[0]
    assert si.converged
    assert si.pad_forces[0, 0] * 6 == pytest.approx(LOAD, rel=1e-6)
    assert si.pivot_deflection[0] == pytest.approx(si.pad_forces[0, 0] / kp, rel=1e-8)
    assert_allclose(si.pad_c, s.pad_c, rtol=1e-6)


@pytest.mark.parametrize("misalignment", [(0.0, 0.0), (1e-4, -5e-5)])
def test_pivot_imposed_position_round_trip_flexible_and_misaligned(
    misalignment, tmp_path
):
    # with a flexible pivot the imposed film is the collar position; the cold
    # start adds the pivot compression (a zero start would close the films of a
    # misaligned collar)
    kp = 2.5e8  # compression ~35 um > collar film ~8 um
    kw = dict(pivot_stiffness=kp, collar_misalignment_angle=misalignment)
    matched = case_g(**kw)
    s = matched.results.solutions[0]
    assert s.converged
    imposed = case_g(
        equilibrium_type="imposed_position",
        film_thickness=s.collar_film,
        axial_load=None,
        **kw,
    )
    si = imposed.results.solutions[0]
    assert si.converged
    assert np.sum(si.pad_forces[:, 0]) * 6 / len(si.pads) == pytest.approx(
        LOAD, rel=1e-6
    )
    assert_allclose(si.pivot_deflection, s.pivot_deflection, rtol=1e-6)
    assert_allclose(si.pad_c, s.pad_c, rtol=1e-6, atol=1e-6 * abs(s.pad_c).max())
    # fresh-physics3-05: the compression is reported per pad and per speed
    # (collar film + compression = pivot film, aligned) and kept by save/load
    res = imposed.results
    pads = res.pad_table
    expected = [si.pivot_deflection[res._slot(k)] for k in range(6)]
    assert_allclose(pads["pivot_deflection"], expected, rtol=1e-14)
    assert_allclose(pads["pivot_stiffness"], kp)
    assert np.all(si.pivot_deflection > s.collar_film)
    op = res.operating_table
    assert_allclose(op["pivot_deflection"], np.mean(si.pivot_deflection), rtol=1e-14)
    if not any(misalignment):
        assert_allclose(
            op["h_pivot"], op["collar_film"] + op["pivot_deflection"], rtol=1e-12
        )
    file = tmp_path / "imposed.toml"
    res.save(file)
    loaded = ThrustBearingResults.load(file)
    assert loaded.pad_table.equals(pads)
    assert loaded.operating_table["pivot_deflection"].equals(op["pivot_deflection"])


def test_pivot_imposed_sweep_keeps_the_collar_film():
    # the warm start of the next speed must not mistake the scaled pivot film
    # (compression included) for the imposed collar film
    b = case_g(
        speed=[SPEED, 1.2 * SPEED],
        pivot_stiffness=2.5e8,
        collar_misalignment_angle=(1e-4, -5e-5),
        equilibrium_type="imposed_position",
        film_thickness=10e-6,
        axial_load=None,
    )
    op = b.results.operating_table
    assert op["converged"].all()
    assert_allclose(op["collar_film"], 10e-6, rtol=1e-14)
    assert np.all(op["pivot_deflection"] > 0.0)
    # the second speed carries more load (thicker oil wedge at a fixed position)
    assert op["axial_load"][1] > op["axial_load"][0]
    # rigid pivots are unchanged by the flexible start
    rigid = case_g(
        speed=[SPEED, 1.2 * SPEED],
        equilibrium_type="imposed_position",
        film_thickness=30e-6,
        axial_load=None,
    )
    assert_allclose(rigid.results.operating_table["pivot_deflection"], 0.0)
    assert np.all(np.isinf(rigid.results.pad_table["pivot_stiffness"]))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(pivot_stiffness="hertz"), "pivot_sphere_radius"),
        (dict(pivot_stiffness="hertz", pivot_sphere_radius=0.0), "pivot_sphere_radius"),
        (
            dict(pivot_stiffness="hertz", pivot_sphere_radius=0.02, pivot_type="line"),
            "point contact",
        ),
        (
            dict(
                pivot_stiffness="hertz",
                pivot_sphere_radius=0.02,
                equilibrium_type="imposed_position",
                film_thickness=40e-6,
            ),
            "positive load",
        ),
        (dict(pivot_stiffness=1e9, pivot_E=-1.0), "pivot_E"),
        (dict(pivot_stiffness=1e9, pivot_poisson=0.7), "pivot_poisson"),
        (dict(pivot_stiffness=-1e9), "pivot_stiffness must be positive"),
        (dict(pad_density=-1.0), "pad_density"),
    ],
)
def test_pivot_inputs_are_validated(kwargs, match):
    with pytest.raises(ValueError, match=match):
        case_g(**kwargs)


def test_pivot_solver_level_validation():
    from ross.bearings.film.lubricant import Lubricant

    oil = Lubricant.create(CASE_G_OIL, "walther")
    rigid_geo = ThrustPadGeometry(RI, RO, ARC, 6, n_radial=7, n_theta=9)
    flex_geo = ThrustPadGeometry(
        RI, RO, ARC, 6, n_radial=7, n_theta=9, pivot_flexible=True
    )
    op = OperatingConditions(SPEED, LOAD, 313.15)
    with pytest.raises(ValueError, match="flexible pivot needs both"):
        ThrustSolver(flex_geo, op, ThrustModel(oil))
    with pytest.raises(ValueError, match="flexible pivot needs both"):
        ThrustSolver(rigid_geo, op, ThrustModel(oil, pivot=LinearPivot(1e9)))
    with pytest.raises(ValueError, match="pad_inertia must be"):
        ThrustSolver(rigid_geo, op, ThrustModel(oil, pad_inertia=np.eye(3)))
    with pytest.raises(ValueError, match="fixed pads have no pivot"):
        ThrustPadGeometry(RI, RO, ARC, 6, pad_type="fixed", pivot_flexible=True)
    assert flex_geo.eta_indices == (0, 1, 2) and flex_geo.n_eta == 3
    line = ThrustPadGeometry(
        RI, RO, ARC, 6, pivot_type="line", pivot_flexible=True, n_radial=5, n_theta=7
    )
    assert line.eta_indices == (0, 1)
    # the pivot column of the collar map moves the pivot film
    assert_allclose(flex_geo.collar_map(2)[:, 3], [1.0, 0.0, 0.0])
    assert_allclose(flex_geo.collar_map(2)[:, 4:], rigid_geo.collar_map(2)[:, 3:])


# ---------------------------------------------------------------------------
# pad inertia
# ---------------------------------------------------------------------------


def _numerical_pad_mass(geo, t, rho, n=24):
    """Gauss-Legendre volume integral in (r, theta, zeta)."""
    x_g, w_g = np.polynomial.legendre.leggauss(n)

    def nodes(a, b):
        return 0.5 * (b - a) * x_g + 0.5 * (a + b), 0.5 * (b - a) * w_g

    r, wr = nodes(geo.inner_radius, geo.outer_radius)
    th, wt = nodes(0.0, geo.pad_arc)
    z, wz = nodes(0.0, t)
    R, TH, Z = np.meshgrid(r, th, z, indexing="ij")
    W = (wr[:, None, None] * wt[None, :, None] * wz[None, None, :]) * R
    x = R * np.sin(TH - geo.pivot_angle)
    y = R * np.cos(TH - geo.pivot_angle) - geo.pivot_radius
    f = [np.ones_like(x), x, y]
    M = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            M[i, j] = np.sum(W * f[i] * f[j])
    M[1, 1] += np.sum(W * Z**2)
    M[2, 2] += np.sum(W * Z**2)
    return rho * M


@pytest.mark.parametrize("pivot", [(0.6, 0.5), (0.5, 0.35), (0.75, 0.8)])
def test_pivot_pad_mass_matrix_against_a_volume_integral(pivot):
    f_theta, f_r = pivot
    geo = ThrustPadGeometry(
        RI,
        RO,
        ARC,
        6,
        pivot_angle=f_theta * ARC,
        pivot_radius=RI + f_r * (RO - RI),
        n_radial=5,
        n_theta=7,
    )
    M = pad_mass_matrix(geo, T_PAD, 7850.0)
    Mn = _numerical_pad_mass(geo, T_PAD, 7850.0)
    assert np.max(np.abs(M - Mn)) < 1e-10 * np.max(np.abs(M))
    assert_allclose(M, M.T, rtol=0, atol=0)
    assert np.all(np.linalg.eigvalsh(M) > 0.0)
    # centroidal tensor plus the parallel-axis terms (B16)
    m = M[0, 0]
    assert m == pytest.approx(7850.0 * T_PAD * 0.5 * (RO**2 - RI**2) * ARC, rel=1e-14)
    xc, yc, zc = M[0, 1] / m, M[0, 2] / m, 0.5 * T_PAD
    Jxx_c = M[1, 1] - m * (xc**2 + zc**2)  # int (x - xc)^2 + (zeta - zc)^2 dm
    Jyy_c = M[2, 2] - m * (yc**2 + zc**2)
    Jxy_c = M[1, 2] - m * xc * yc
    # the centroidal moments by a direct integral about the centroid
    x_g, w_g = np.polynomial.legendre.leggauss(24)
    r = 0.5 * (RO - RI) * x_g + 0.5 * (RO + RI)
    wr = 0.5 * (RO - RI) * w_g
    th = 0.5 * ARC * x_g + 0.5 * ARC
    wt = 0.5 * ARC * w_g
    Rg, TH = np.meshgrid(r, th, indexing="ij")
    W = wr[:, None] * wt[None, :] * Rg * 7850.0 * T_PAD
    x = Rg * np.sin(TH - geo.pivot_angle) - xc
    y = Rg * np.cos(TH - geo.pivot_angle) - geo.pivot_radius - yc
    Izz_c = m * T_PAD**2 / 12.0  # int (zeta - t/2)^2 dm
    assert Jxx_c == pytest.approx(np.sum(W * x**2) + Izz_c, rel=1e-10)
    assert Jyy_c == pytest.approx(np.sum(W * y**2) + Izz_c, rel=1e-10)
    assert Jxy_c == pytest.approx(np.sum(W * x * y), rel=1e-8, abs=1e-12 * Jxx_c)
    # the slices of the pad coordinates
    assert_allclose(pad_inertia(geo, T_PAD, 7850.0), M[1:, 1:], rtol=0, atol=0)
    flex = ThrustPadGeometry(
        RI,
        RO,
        ARC,
        6,
        pivot_flexible=True,
        n_radial=5,
        n_theta=7,
        pivot_angle=geo.pivot_angle,
        pivot_radius=geo.pivot_radius,
    )
    assert_allclose(pad_inertia(flex, T_PAD, 7850.0), M, rtol=0, atol=0)
    line = ThrustPadGeometry(
        RI,
        RO,
        ARC,
        6,
        pivot_type="line",
        n_radial=5,
        n_theta=7,
        pivot_angle=geo.pivot_angle,
        pivot_radius=geo.pivot_radius,
    )
    assert_allclose(pad_inertia(line, T_PAD, 7850.0), M[1:2, 1:2], rtol=0, atol=0)


@pytest.mark.parametrize("pivot_stiffness", [None, 1e9])
def test_pivot_pad_inertia_high_frequency_limit(pivot_stiffness):
    b = case_g(pad_thickness=T_PAD, pivot_stiffness=pivot_stiffness)
    s = b.results.solutions[0]
    n_e = 3 if pivot_stiffness else 2
    assert s.M_eta.shape == (1, n_e, n_e)
    assert_allclose(s.M_eta[0], pad_inertia(b.geometry, T_PAD, 7850.0), rtol=0, atol=0)
    K5, C5, M5 = s._all_matrices()
    Ki, Ci = condense_limit(K5, C5, M5, 3)
    # closed-form high-frequency limit with pad inertia
    Kc = sum(
        K[:3, :3] - C[:3, 3:] @ np.linalg.solve(M[3:, 3:], C[3:, :3])
        for K, C, M in zip(K5, C5, M5, strict=True)
    )
    Cc = sum(C[:3, :3] for C in C5)
    assert _relative(Ki, Kc) < 1e-12 and _relative(Ci, Cc) < 1e-12
    # the condensation tends to it (Re D - K_inf = O(w^-2); with a flexible
    # pivot the pad axial mode C_ee / M_ee is about 3e6 rad/s)
    Kw, Cw = b.coefficients(SPEED, 1e10)
    assert _relative(Kw, Ki) < 1e-6
    assert _relative(Cw, Ci) < 1e-6
    # the results re-condense the same (k_p and M_eta stored)
    Kr, Cr = b.results.coefficient_limits(SPEED)
    assert _relative(Kr, Ki) < 1e-12 and _relative(Cr, Ci) < 1e-12


def test_pivot_V9_checks_with_pad_inertia():
    """V9 with pad inertia: (a) invariance, k_aa = k_bb, k_za = 0 hold; (b) does
    not; (c) the ratio k_aa / (kzz r_p^2 / 2) is recorded and positive."""
    w = SPEED * np.array([0.0, 1.0, 10.0])
    ratios = {}
    for label, kw in (("rigid", {}), ("flexible", dict(pivot_stiffness=1e9))):
        base = case_g(pad_thickness=T_PAD, **kw)
        rp = base.pivot_radius
        K0, C0 = base.coefficients(SPEED, w)
        for shift, symmetric in ((2.0 * np.pi / 6, None), (0.37, False)):
            b = case_g(
                pad_thickness=T_PAD, first_pad_angle=shift, symmetric=symmetric, **kw
            )
            K, C = b.coefficients(SPEED, w)
            assert _relative(K, K0) < 1e-7 and _relative(C, C0) < 1e-7
        for X in (K0, C0):
            assert_allclose(X[:, 1, 1], X[:, 2, 2], rtol=1e-8)
            assert np.all(np.abs(X[:, 0, 1:]) < 1e-8 * np.abs(X[:, 1:2, 1]) / rp)
        ratios[label] = K0[:, 1, 1] / (0.5 * K0[:, 0, 0] * rp**2)
    print(
        "V9(c) with pad inertia, k_aa / (kzz r_p^2/2) at w/Omega = 0, 1, 10:",
        {k: np.round(v, 6).tolist() for k, v in ratios.items()},
    )
    for v in ratios.values():
        assert np.all(v > 0.0)
        assert abs(v[0] - 1.0) < 1e-10  # no inertia force at w = 0
        assert abs(v[-1] - 1.0) > 1e-6  # the inertia breaks the identity


def test_pivot_results_save_load_and_interpolation(tmp_path):
    b = case_g(
        speed=[150.0, 200.0],
        pivot_stiffness="hertz",
        pivot_sphere_radius=0.02,
        pad_thickness=T_PAD,
        frequency=[0.0, 100.0, 300.0],
    )
    res = b.results
    assert np.all(np.isfinite(res.k_p)) and res.M_eta.shape == (2, 1, 3, 3)
    file = tmp_path / "res.toml"
    res.save(file)
    loaded = ThrustBearingResults.load(file)
    for name in ("k_p", "M_eta", "K3", "C3", "collar_maps", "stiffness_table"):
        assert np.array_equal(getattr(loaded, name), getattr(res, name)), name
    K, C = loaded.coefficients(150.0, [0.0, 250.0])
    K0, C0 = res.coefficients(150.0, [0.0, 250.0])
    assert np.array_equal(K, K0) and np.array_equal(C, C0)
    # between speeds k_p is interpolated with the film matrices
    K, _, info = res.coefficients(175.0, 0.0, return_info=True)
    assert info["interpolated"]
    kp_mid = 0.5 * (res.k_p[0, 0] + res.k_p[1, 0])
    K3 = 0.5 * (res.K3[0] + res.K3[1])
    C3 = 0.5 * (res.C3[0] + res.C3[1])
    Km, _ = res._condense_matrices(
        K3, C3, res.M_eta[0], 175.0, 0.0, False, np.array([kp_mid])
    )
    assert_allclose(K, Km, rtol=1e-12)


# ---------------------------------------------------------------------------
# deformation: film coupling
# ---------------------------------------------------------------------------


def test_deform_film_methods_take_the_deflection():
    geo = ThrustPadGeometry(RI, RO, ARC, 6, n_radial=7, n_theta=9)
    rng = np.random.default_rng(3)
    d = 1e-6 * rng.random(geo.mesh.n_nodes)
    c = np.array([40e-6, -2e-4, 5e-5])
    assert_allclose(
        geo.film_thickness(c, d), geo.film_thickness(c) + d, rtol=0, atol=1e-20
    )
    assert geo.minimum_film(c, d) == pytest.approx(
        np.min(geo.film_thickness(c, d)), rel=1e-15
    )
    r, t = geo.minimum_film_location(c, d)
    i = int(np.argmin(geo.film_thickness(c, d)))
    assert (r, t) == (geo.mesh.s1_nodes[i], geo.mesh.s2_nodes[i])
    with pytest.raises(ValueError, match="node order"):
        geo.film_thickness(c, d[:-1])
    # a rigid plane in the deflection is a change of the film coefficients
    plane = geo.basis @ np.array([1e-6, 3e-5, -2e-5])
    assert_allclose(
        geo.film_thickness(c, plane),
        geo.film_thickness(c + [1e-6, 3e-5, -2e-5]),
        atol=1e-20,
    )
    # step profile: element-constant step, the deflection interpolated with the rigid film
    step = ThrustPadGeometry(
        RI,
        RO,
        ARC,
        6,
        pad_type="fixed",
        profile=FilmProfile.step(20e-6, 0.7),
        n_radial=7,
        n_theta=9,
    )
    dd = 1e-6 * rng.random(step.mesh.n_nodes)
    expected = (
        step.mesh.to_gauss(step.basis @ c + dd, coefficient=True)
        + step.profile_elements
    )
    assert_allclose(step.reynolds_film(c, dd), expected, rtol=0, atol=1e-20)


@pytest.fixture(scope="module")
def deformed():
    return case_g(deform_type="mechanical", pad_thickness=T_PAD)


def test_deform_isoviscous_fixed_point(deformed, rigid_case_g):
    b = deformed
    s = b.results.solutions[0]
    assert s.converged
    rec = [r for r in s.records if r.name == "deformation"][0]
    assert rec.converged and rec.iterations <= 10
    plate = pad_plate(b.geometry, b.plate_options)
    p = b.geometry.mesh.from_grid(s.pressure[0])
    delta = plate.deflection(pressure=p)
    # the reported deflection is the fixed point: delta = C_p (p - p_ref)
    h_ref = rigid_case_g.results.solutions[0].c[0]
    assert np.max(np.abs(s.deflection[0] - delta)) < 1e-5 * h_ref
    # the equilibrium carries the load with the deflection in the film
    assert s.pad_forces[0, 0] * 6 == pytest.approx(LOAD, rel=1e-8)
    assert np.all(np.abs(s.pad_forces[0, 1:]) < 1e-7 * LOAD / 6 * b.geometry.pad_length)
    h = b.geometry.film_thickness(s.c, s.deflection[0])
    assert_allclose(s.film_thickness[0], b.geometry.mesh.to_grid(h), rtol=0, atol=0)
    assert s.h_min == pytest.approx(np.min(h), rel=1e-15)
    # the pad crowns: corners move away from the collar, the film gets thicker there
    corners = b.geometry.mesh.to_grid(s.deflection[0])[[0, 0, -1, -1], [0, -1, -1, 0]]
    assert np.all(corners > 0.5e-6)
    r0 = rigid_case_g.results.solutions[0]
    assert s.h_min > r0.h_min
    # results: the deformation field and its plot
    field = b.results.fields["deformation"][0, 0]
    assert_allclose(field, b.geometry.mesh.to_grid(s.deflection[0]), rtol=0, atol=0)
    fig = b.plot_deformation_2d()
    assert np.array_equal(np.asarray(fig.data[0].z, dtype=float), field)


def test_deform_ramp_and_coupling_entries():
    geo = ThrustPadGeometry(RI, RO, ARC, 6, n_radial=7, n_theta=9)
    dc = DeflectionCoupling(geo, PlateOptions(T_PAD), 2, 40e-6, 0.01, 1e-6)
    d = [np.full(geo.mesh.n_nodes, 1e-6), np.full(geo.mesh.n_nodes, -2e-6)]
    x = dc.pack(d)
    assert x.size == dc.size == 2 * geo.mesh.n_nodes
    assert_allclose(np.concatenate(dc.unpack(x)), np.concatenate(d), rtol=1e-15)
    # |delta change| < rtol h_ref <=> |change of x| / scale < atol
    assert dc.entry_scale * 0.01 == pytest.approx(1e-6 * 40e-6 * dc.factor, rel=1e-14)
    mask = dc.ramp_mask(5)
    assert mask.size == 5 + dc.size and not mask[:5].any() and mask[5:].all()
    assert DEFLECTION_RAMP == (0.25, 0.5, 1.0)


def test_deform_anderson_ramp_relaxes_only_the_masked_entries():
    from ross.bearings.film.loops import anderson_fixed_point

    seen = []

    def g(x):
        seen.append(x.copy())
        return np.array([1.0, 2.0]), None, True

    res = anderson_fixed_point(
        g, [0.0, 0.0], atol=1e-12, ramp=(0.25, 0.5, 1.0), ramp_mask=[False, True]
    )
    assert res.record.converged
    assert_allclose(seen[1], [1.0, 0.5])  # first step: 0.25 of the change
    assert_allclose(seen[2], [1.0, 1.25])  # second: 0.5
    assert_allclose(res.x, [1.0, 2.0])


def test_deform_symmetric_equals_all_pads(deformed):
    full = case_g(deform_type="mechanical", pad_thickness=T_PAD, symmetric=False)
    s1, s2 = deformed.results.solutions[0], full.results.solutions[0]
    assert s2.deflection.shape == (6, deformed.geometry.mesh.n_nodes)
    assert_allclose(s2.pad_c, np.repeat(s1.pad_c, 6, axis=0), rtol=1e-6)
    assert np.max(np.abs(s2.deflection - s1.deflection[0])) < 1e-6 * np.max(
        np.abs(s1.deflection)
    )
    w = SPEED * np.array([0.0, 1.0])
    assert (
        _relative(full.coefficients(SPEED, w)[0], deformed.coefficients(SPEED, w)[0])
        < 1e-6
    )


def test_deform_misaligned_collar_each_pad_bends_under_its_own_pressure():
    b = case_g(
        deform_type="mechanical",
        pad_thickness=T_PAD,
        collar_misalignment_angle=(2e-5, 0.0),
        pivot_stiffness=1e9,
    )
    s = b.results.solutions[0]
    assert s.converged and not s.symmetric
    plate = pad_plate(b.geometry, b.plate_options)
    mesh = b.geometry.mesh
    peaks = []
    for k in range(6):
        delta = plate.deflection(pressure=mesh.from_grid(s.pressure[k]))
        assert np.max(np.abs(s.deflection[k] - delta)) < 1e-5 * s.collar_film
        peaks.append(np.max(delta))
    # the more loaded pads bend more
    loads = s.pad_forces[:, 0]
    assert np.argmax(peaks) == np.argmax(loads)
    assert_allclose(b.pivot.force(s.pivot_deflection), loads, rtol=1e-7)


def test_deform_warm_start_across_speeds():
    b = case_g(speed=[150.0, 180.0], deform_type="mechanical", pad_thickness=T_PAD)
    recs = [
        [r for r in s.records if r.name == "deformation"][0]
        for s in b.results.solutions
    ]
    assert all(r.converged for r in recs)
    # the second speed starts from the first deflection
    assert recs[1].iterations < recs[0].iterations


def test_deform_turbulence_on_a_laminar_film_is_identical(deformed):
    turb = case_g(deform_type="mechanical", pad_thickness=T_PAD, turbulence=True)
    a, b = deformed.results.solutions[0], turb.results.solutions[0]
    assert np.array_equal(a.pad_c, b.pad_c)
    assert np.array_equal(a.deflection, b.deflection)


# ---------------------------------------------------------------------------
# TEHD coefficients
# ---------------------------------------------------------------------------


def test_deform_film_operator_gives_the_stiffness_right_hand_sides():
    geo = ThrustPadGeometry(
        RI, RO, ARC, 6, n_radial=9, n_theta=11, profile=FilmProfile.crown(80e-6)
    )
    from ross.bearings.film.reynolds import ReynoldsProblem

    problem = ReynoldsProblem(geo.mesh, SPEED)
    sol = problem.solve(geo.film_thickness([30e-6, -1e-4, 0.0]), 0.03)
    assert np.any(sol.cavitated)  # a crowned pad cavitates: fixed rows are zero
    L = film_operator(problem, sol)
    pert = perturbation(problem, sol, geo.basis, geo.load_vectors)
    dp = sol.factor.solve(L @ geo.basis)
    dp[sol.fixed] = 0.0
    assert_allclose(dp, pert.dp_stiffness, rtol=1e-11, atol=1e-11 * np.max(np.abs(dp)))
    assert np.all(L[sol.fixed] == 0.0)
    # a zero compliance gives the rigid perturbation
    zero = perturbation(
        problem,
        sol,
        geo.basis,
        geo.load_vectors,
        compliance=np.zeros((geo.mesh.n_nodes,) * 2),
    )
    assert_allclose(zero.stiffness, pert.stiffness, rtol=1e-12)
    assert_allclose(zero.damping, pert.damping, rtol=1e-12)
    with pytest.raises(ValueError, match="compliance must be"):
        perturbation(problem, sol, geo.basis, compliance=np.zeros((3, 3)))


@pytest.fixture(scope="module")
def tehd():
    return case_g(deform_type="mechanical", pad_thickness=T_PAD, tehd_coefficients=True)


def test_deform_tehd_coefficients_against_finite_differences(tehd):
    b = tehd
    s = b.results.solutions[0]
    geo = b.geometry
    solver = ThrustSolver(geo, b._operating(SPEED, LOAD), b.model)
    problem = solver.problem
    Cp = pad_plate(geo, b.plate_options).compliance_pressure

    def forces(c, d0):
        # deformable film at fixed film coefficients: deflection fixed point
        d = d0.copy()
        for _ in range(200):
            sol = problem.solve(geo.reynolds_film(c, d), solver.viscosity)
            new = Cp @ sol.p
            if np.max(np.abs(new - d)) < 1e-17:
                break
            d = new
        return generalized_forces(geo.load_vectors, sol.p), d, sol

    c = s.pad_c[0]
    _, d, sol0 = forces(c, s.deflection[0])
    K = np.empty((3, 3))
    steps = np.array([c[0], 1e-4, 1e-4]) * 1e-4
    for j in range(3):
        e = np.zeros(3)
        e[j] = steps[j]
        K[:, j] = -(forces(c + e, d)[0] - forces(c - e, d)[0]) / (2.0 * steps[j])
    pt = perturbation(problem, sol0, geo.basis, geo.load_vectors, compliance=Cp)
    scale = np.sqrt(np.abs(np.outer(np.diag(K), np.diag(K))))
    assert np.max(np.abs(pt.stiffness - K) / scale) < 1e-6
    # the stored K3 is the TEHD one; it differs from the rigid perturbation
    assert np.max(np.abs(s.pad_K3[0] - pt.stiffness) / scale) < 1e-5
    rigid = perturbation(problem, sol0, geo.basis, geo.load_vectors)
    assert abs(rigid.stiffness[0, 0] / pt.stiffness[0, 0] - 1.0) > 0.02


def test_deform_tehd_damping_is_the_first_order_frequency_response(tehd):
    """``(A - (L - i w M) C_p) dp = (L - i w M) Phi`` expanded to first order in ``w``."""
    b = tehd
    s = b.results.solutions[0]
    geo = b.geometry
    mesh = geo.mesh
    solver = ThrustSolver(geo, b._operating(SPEED, LOAD), b.model)
    problem = solver.problem
    Cp = pad_plate(geo, b.plate_options).compliance_pressure
    sol = problem.solve(
        geo.reynolds_film(s.pad_c[0], s.deflection[0]), solver.viscosity
    )
    pt = perturbation(problem, sol, geo.basis, geo.load_vectors, compliance=Cp)
    n = mesh.n_nodes
    A = np.linalg.inv(sol.factor.solve(np.eye(n)))
    L = film_operator(problem, sol)
    M = mesh.mass_matvec(np.eye(n))
    M[sol.fixed] = 0.0
    for w in (1e-3, 1e-2):
        Z = L - 1j * w * M
        dp = np.linalg.solve(A - Z @ Cp, Z @ geo.basis)
        dp[sol.fixed] = 0.0
        D = -geo.load_vectors.T @ dp
        assert _relative(D.real, pt.stiffness) < 1e-8
        assert _relative(D.imag / w, pt.damping) < 1e-8
    # the deflection makes the film softer and C3 no longer exactly symmetric
    rigid = perturbation(problem, sol, geo.basis, geo.load_vectors)
    assert pt.stiffness[0, 0] < rigid.stiffness[0, 0]
    assert _relative(pt.damping, pt.damping.T) > 1e-6


def test_deform_tehd_coefficients_reach_the_element(tehd, deformed):
    # same equilibrium, different film matrices
    s_t, s_d = tehd.results.solutions[0], deformed.results.solutions[0]
    assert np.array_equal(s_t.pad_c, s_d.pad_c)
    K_t, _ = tehd.coefficients(SPEED)
    K_d, _ = deformed.coefficients(SPEED)
    assert abs(K_t[0, 0] / K_d[0, 0] - 1.0) > 1e-3
    assert tehd.kzz_interpolated(SPEED) == pytest.approx(K_t[0, 0], rel=1e-12)
    with pytest.raises(ValueError, match="requires a deform_type"):
        case_g(tehd_coefficients=True)


# ---------------------------------------------------------------------------
# deformation in the thermal models, Hertz patch
# ---------------------------------------------------------------------------


def test_deform_adiabatic_point():
    b = case_g(deform_type="mechanical", pad_thickness=T_PAD, thermal_type="adiabatic")
    s = b.results.solutions[0]
    assert s.converged
    assert s.thermal.iterations <= 10
    plate = pad_plate(b.geometry, b.plate_options)
    delta = plate.deflection(pressure=b.geometry.mesh.from_grid(s.pressure[0]))
    assert np.max(np.abs(s.deflection[0] - delta)) < 1e-5 * s.c[0]
    rigid = case_g(pad_thickness=T_PAD, thermal_type="adiabatic").results.solutions[0]
    assert s.h_min > rigid.h_min


@pytest.mark.parametrize("deform_type", ["mechanical", "mechanical_thermal"])
def test_deform_full_thermal_point(deform_type):
    b = case_g(
        deform_type=deform_type,
        pad_thickness=T_PAD,
        thermal_type="full",
        collar_temperature=334.15,
        feed_type="flooded",
        oil_flow_v=2.5e-4,
    )
    s = b.results.solutions[0]
    assert s.converged
    th = s.thermal
    assert th.iterations <= 12
    plate = pad_plate(b.geometry, b.plate_options)
    p = b.geometry.mesh.from_grid(s.pressure[0])
    if deform_type == "mechanical":
        delta = plate.deflection(pressure=p)
    else:
        cond = pad_conduction(b.geometry, T_PAD, 50.0)
        delta = plate.deflection(
            pressure=p, pad_temperature=th.pads[0].pad_temperature, depth=cond.depth
        )
    assert np.max(np.abs(s.deflection[0] - delta)) < 1e-5 * s.c[0]
    # the march sees the deflected film
    assert_allclose(
        th.pads[0].film.flow.thickness,
        b.geometry.film_thickness(s.c, s.deflection[0]),
        rtol=1e-14,
    )


def test_deform_hertz_default_patch_radius():
    b = case_g(
        deform_type="mechanical",
        pad_thickness=T_PAD,
        pivot_stiffness="hertz",
        pivot_sphere_radius=0.05,
        pivot_seat_radius=0.06,
    )
    law = b.pivot
    a = hertz_contact_radius(LOAD / 6, law.effective_radius, law.effective_modulus)
    assert b.plate_options.patch_radius == pytest.approx(a, rel=1e-14)
    assert pad_plate(b.geometry, b.plate_options).patch_radius == pytest.approx(
        a, rel=1e-14
    )
    # an explicit radius wins
    c = case_g(
        deform_type="mechanical",
        pad_thickness=T_PAD,
        pivot_stiffness="hertz",
        pivot_sphere_radius=0.05,
        pivot_patch_radius=4e-3,
    )
    assert c.plate_options.patch_radius == 4e-3
    assert b.results.solutions[0].converged


def _shape_corners(geo, d):
    """Corner values of a deflection less its whole-pad least-squares plane."""
    M = geo.mesh.mass_matvec(np.eye(geo.mesh.n_nodes))
    R = geo.basis
    s = d - R @ np.linalg.solve(R.T @ M @ R, R.T @ M @ d)
    return geo.mesh.to_grid(s)[[0, 0, -1, -1], [0, -1, -1, 0]]


def test_deform_corner_convergence_with_the_hertz_patch():
    """Mesh convergence check with the Hertz support patch.

    With a Hertz contact radius below the film-mesh element size (1.05 mm here
    against 3.6 x 4.5 mm elements at 17 x 21) the corner deflection measured
    from the patch plane is not mesh-converged (the patch slope is the local
    slope of a nearly point-supported Mindlin plate). That plane is absorbed
    exactly by the pad tilts, so the film does not depend on it: the corner
    deflections less the whole-pad plane, the coupled film at the corners and
    h_min converge.
    """
    out = {}
    for n in ((17, 21), (25, 31), (33, 41)):
        b = case_g(
            deform_type="mechanical",
            pad_thickness=T_PAD,
            pivot_stiffness="hertz",
            pivot_sphere_radius=0.02,
            oil_supply_temperature=323.15,
            n_radial=n[0],
            n_theta=n[1],
        )
        s = b.results.solutions[0]
        assert s.converged
        out[n] = (
            s.h_min,
            _shape_corners(b.geometry, s.deflection[0]),
            s.film_thickness[0][[0, 0, -1, -1], [0, -1, -1, 0]],
            b.plate_options.patch_radius,
        )
    assert out[(17, 21)][3] == pytest.approx(1.0477e-3, rel=1e-3)
    h_min = out[(33, 41)][0]
    shape_17 = np.max(np.abs(out[(17, 21)][1] - out[(33, 41)][1]))
    shape_25 = np.max(np.abs(out[(25, 31)][1] - out[(33, 41)][1]))
    film_17 = np.max(np.abs(out[(17, 21)][2] - out[(33, 41)][2]))
    film_25 = np.max(np.abs(out[(25, 31)][2] - out[(33, 41)][2]))
    # convergence criterion on the part of the deflection that enters the film
    assert shape_17 < 0.01 * h_min and shape_25 < shape_17
    assert film_17 < 0.01 * h_min and film_25 < film_17
    assert abs(out[(17, 21)][0] / h_min - 1.0) < 1e-3


def test_pivot_line_pivot_flexible_series_and_inertia():
    rigid = case_g(pivot_type="line")
    K0, _ = rigid.coefficients(SPEED, 0.0)
    kp = K0[0, 0] / 6.0
    flex = case_g(pivot_type="line", pivot_stiffness=kp, pad_thickness=T_PAD)
    s = flex.results.solutions[0]
    assert s.converged
    # (z_p, a) inertia for a flexible line pivot
    M = pad_mass_matrix(flex.geometry, T_PAD, 7850.0)
    assert_allclose(s.M_eta[0], M[:2, :2], rtol=0, atol=0)
    K, _ = flex.coefficients(SPEED, 0.0)
    assert K[0, 0] == pytest.approx(0.5 * K0[0, 0], rel=1e-8)


def test_deform_fixed_pads_on_the_winkler_foundation():
    b = rs.FixedPadThrust(
        n=0,
        speed=[314.16],
        axial_load=50e3,
        pad_inner_radius=RI,
        pad_outer_radius=RO,
        pad_arc=ARC,
        n_pads=6,
        lubricant=CASE_G_OIL,
        oil_supply_temperature=313.15,
        taper_depth=50e-6,
        deform_type="mechanical",
        pad_thickness=T_PAD,
        tehd_coefficients=True,
        n_radial=11,
        n_theta=13,
    )
    s = b.results.solutions[0]
    assert s.converged and s.M_eta.shape == (1, 0, 0)
    # the foundation hardly lets the pad bend (about p t / (1e3 E))
    assert 0.0 < np.max(np.abs(s.deflection)) < 1e-3 * s.h_min
    rigid = rs.FixedPadThrust(
        n=0,
        speed=[314.16],
        axial_load=50e3,
        pad_inner_radius=RI,
        pad_outer_radius=RO,
        pad_arc=ARC,
        n_pads=6,
        lubricant=CASE_G_OIL,
        oil_supply_temperature=313.15,
        taper_depth=50e-6,
        n_radial=11,
        n_theta=13,
    )
    assert b.coefficients(314.16)[0][0, 0] == pytest.approx(
        rigid.coefficients(314.16)[0][0, 0], rel=1e-3
    )


def test_deform_closed_start_film_is_lifted_not_raised():
    # a TEHD iterate deflection that closes the film of the start lifts the pad
    # (c_0 is free) instead of raising out of the solve
    from ross.bearings.film.reynolds import ReynoldsProblem
    from ross.bearings.thrust.equilibrium import pad_equilibrium, slider_initial_guess
    from ross.bearings.thrust.geometry import ThrustPadGeometry

    geo = ThrustPadGeometry(RI, RO, ARC, 6, n_radial=9, n_theta=11)
    problem = ReynoldsProblem(geo.mesh, SPEED)
    c0 = slider_initial_guess(geo, 0.0254, SPEED, LOAD / 6)
    rigid = pad_equilibrium(problem, geo, 0.0254, LOAD / 6, c0)
    # a deflection toward the collar of three times the film at the start
    bump = -3.0 * c0[0] * np.ones(geo.mesh.n_nodes)
    eq = pad_equilibrium(problem, geo, 0.0254, LOAD / 6, c0, deflection=bump)
    assert eq.converged
    # a uniform deflection only moves the pad: same film, same forces
    assert_allclose(eq.c[0] - 3.0 * c0[0], rigid.c[0], rtol=1e-6)
    assert_allclose(eq.forces, rigid.forces, rtol=1e-6, atol=1e-6 * LOAD)
    # a user start without deflection still raises
    with pytest.raises(ValueError, match="not positive"):
        pad_equilibrium(problem, geo, 0.0254, LOAD / 6, -c0)


def test_deform_thin_tehd_pad_fails_softly():
    # the thin pad of the review (2 mm): converged=False with a reason, no
    # exception; each speed is a point of its own
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b = case_g(
            deform_type="mechanical_thermal",
            pad_thickness=0.002,
            thermal_type="full",
            n_radial=17,
            n_theta=21,
        )
    assert not bool(b.results.converged[0])
    assert b.results.operating["reason"][0].startswith("thermal_")
    assert any("did not converge" in str(w.message) for w in caught)


def _six_pad(pivot_fraction, **kwargs):
    """6 pads of 45 deg, radii 80 / 150 mm, 40 kN at 3000 rpm, supply 45 degC."""
    arc = np.deg2rad(45.0)
    args = dict(
        n=0,
        speed=[3000.0 * np.pi / 30.0],
        axial_load=40e3,
        pad_inner_radius=0.080,
        pad_outer_radius=0.150,
        pad_arc=arc,
        n_pads=6,
        lubricant=dict(
            CASE_G_OIL, liquid_specific_heat=2090.0, liquid_thermal_conductivity=0.13
        ),
        oil_supply_temperature=318.15,
        pivot_angle=pivot_fraction * arc,
        turbulence=False,
        n_radial=11,
        n_theta=13,
    )
    args.update(kwargs)
    return rs.FluidFilmThrustBearing(**args)


def test_centre_pivot_tehd_converges_by_pivot_continuation():
    # a flat centre-pivot pad has no isoviscous rigid equilibrium (the cold
    # start of every model), but its TEHD equilibrium exists; the API reaches
    # it by continuation in the pivot position
    import warnings

    from ross.bearings.film.loops import ConvergenceWarning
    from ross.bearings.thrust.solver import pivot_continuation

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iso = _six_pad(0.5, thermal_type=None)
    assert not bool(iso.results.converged[0])
    b = _six_pad(
        0.5,
        thermal_type="full",
        pad_thickness=0.025,
        deform_type="mechanical_thermal",
    )
    sol = b.results.solutions[0]
    assert sol.converged and sol.h_min > 10e-6
    assert sol.thermal.T_max > 330.0
    (record,) = [r for r in sol.records if r.name == "pivot_continuation"]
    assert record.converged and record.residual_history[0] == 0.6
    assert record.residual_history[-1] == pytest.approx(0.5)
    # the solution is that of the requested geometry: a warm restart there
    # stays on it
    again = ThrustSolver(b.geometry, b._operating(b.speed[0], 40e3), b.model).solve(
        previous=sol
    )
    assert again.converged
    assert_allclose(again.pad_c, sol.pad_c, rtol=1e-4, atol=1e-9)
    # past the end of a branch the point fails with a distinct reason
    with pytest.warns(ConvergenceWarning, match="was not reached from the cold start"):
        rigid = _six_pad(0.5, thermal_type="adiabatic")
    assert rigid.results.operating["reason"][0] == "lost_equilibrium"
    geo, op, model = rigid.geometry, rigid._operating(rigid.speed[0], 40e3), rigid.model
    cont, rec = pivot_continuation(geo, op, model)
    assert cont is None and rec.reason == "lost_equilibrium"
    assert 0.5 < rec.residual_history[-1] < 0.6


def test_full_thd_band_at_pivot_058_is_reported_or_reached():
    # rigid full THD, pivot 0.58, no carry-over, turbulent: at 4500 rpm the
    # tilting equilibrium is lost (a fold of the branch where pivot
    # continuation stalls) and reported as such; at 7500 rpm a cold start
    # misses an existing solution that pivot continuation reaches
    from ross.bearings.film.loops import ConvergenceWarning

    kwargs = dict(
        thermal_type="full", pad_thickness=0.025, hot_oil_lambda=0.0, turbulence=True
    )
    with pytest.warns(ConvergenceWarning, match="lost_equilibrium"):
        lost = _six_pad(0.58, speed=[4500.0 * np.pi / 30.0], **kwargs)
    assert lost.results.operating["reason"][0] == "lost_equilibrium"
    reached = _six_pad(0.58, speed=[7500.0 * np.pi / 30.0], **kwargs)
    sol = reached.results.solutions[0]
    assert sol.converged and sol.h_min > 50e-6
    assert any(r.name == "pivot_continuation" and r.converged for r in sol.records)


def _large_centre_pivot_tehd():
    from ross.units import Q_

    return dict(
        n=0,
        axial_load=80e3,
        pad_inner_radius=Q_(75, "mm"),
        pad_outer_radius=Q_(150, "mm"),
        pad_arc=Q_(36, "deg"),
        n_pads=8,
        lubricant="ISOVG32",
        oil_supply_temperature=Q_(45, "degC"),
        pivot_angle=Q_(18, "deg"),
        pad_thickness=Q_(25, "mm"),
        feed_type="flooded",
        oil_flow_v=1.5e-3,
        turbulence=True,
        thermal_type="full",
        deform_type="mechanical_thermal",
        n_radial=11,
        n_theta=13,
    )


def test_failed_first_speed_is_retried_from_the_converged_speed_above(monkeypatch):
    # a failed first speed is never warm-started by the forward sweep; a warm
    # start from the converged speed above it reaches its equilibrium. The
    # cold failure is injected here by disabling pivot continuation.
    import warnings

    from ross.bearings.film.loops import ConvergenceRecord, ConvergenceWarning
    from ross.bearings.thrust import FluidFilmThrustBearing
    from ross.bearings.thrust import solver as solver_module
    from ross.bearings.thrust.solver import ThrustSolver
    from ross.units import Q_

    common = _large_centre_pivot_tehd()
    reference = FluidFilmThrustBearing(speed=Q_([1800.0], "RPM"), **common)
    assert reference.results.converged.tolist() == [True]

    continuation = solver_module.pivot_continuation

    def no_continuation(geometry, operating, model):
        if operating.speed > 190.0:  # 2000 rpm: the real continuation
            return continuation(geometry, operating, model)
        # 1800 rpm: stalled on the way from 0.6 to the requested 0.5 of the arc
        return None, ConvergenceRecord(
            "pivot_continuation", 2, [0.6, 0.55, 0.52], False, "lost_equilibrium"
        )

    monkeypatch.setattr(solver_module, "pivot_continuation", no_continuation)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        b = FluidFilmThrustBearing(speed=Q_([1800.0, 2000.0], "RPM"), **common)
    res = b.results
    assert res.converged.tolist() == [True, True]
    (retry,) = [r for r in res.solutions[0].records if r.name == "backward_retry"]
    assert retry.converged and retry.residual_history == [1.0]
    assert_allclose(b.speed, res.speed)
    # the retried point is a fixed point: restarted from itself it converges
    # at once, below the tolerance
    sol = res.solutions[0]
    again = ThrustSolver(b.geometry, sol.operating, b.model).solve(previous=sol)
    (thermal,) = [r for r in again.records if r.name == "thermal"]
    assert again.converged and thermal.iterations <= 2
    assert thermal.residual_history[0] < b.model.tolerances.thermal_atol
    # and it is the cold solution
    assert_allclose(res.h_min[0], reference.results.h_min[0], rtol=1e-4)
    assert_allclose(b.kzz[0], reference.kzz[0], rtol=1e-3)
    # solved alone, the point is not reached and the hint says so
    with pytest.warns(ConvergenceWarning, match="not reached from the cold start"):
        alone = FluidFilmThrustBearing(speed=Q_([1800.0], "RPM"), **common)
    assert alone.results.operating["reason"][0] == "lost_equilibrium"
    assert alone.speed.size == 1  # no converged speed: the failed rows are kept
    # the retried point is close to its converged neighbour (no branch jump)
    assert 0.9 < res.h_pivot[0] / res.h_pivot[1] < 1.0


def test_tehd_converged_points_restart_from_themselves():
    # fix-audit3-05: with the thermal bending, the interface loop is solved
    # to 1e-3 thermal_atol, so every converged point of a sweep is a fixed
    # point of a fresh restart (the first residual is below the tolerance)
    from ross.bearings.thrust import FluidFilmThrustBearing
    from ross.bearings.thrust.solver import ThrustSolver
    from ross.units import Q_

    b = FluidFilmThrustBearing(
        speed=Q_([1800.0, 2000.0], "RPM"), **_large_centre_pivot_tehd()
    )
    assert b.results.converged.all()
    atol = b.model.tolerances.thermal_atol
    for sol in b.results.solutions:
        again = ThrustSolver(b.geometry, sol.operating, b.model).solve(previous=sol)
        (thermal,) = [r for r in again.records if r.name == "thermal"]
        assert again.converged and thermal.iterations == 1
        assert thermal.residual_history[0] < 0.5 * atol


def _offset_pivot_full(**kwargs):
    # 6-pad, 45 deg pads, pivot at 0.58 of the arc, full THD, no hot-oil
    # carry-over
    from ross.bearings.thrust import FluidFilmThrustBearing
    from ross.units import Q_

    args = dict(
        n=0,
        speed=Q_([5000.0], "RPM"),
        pad_inner_radius=0.080,
        pad_outer_radius=0.150,
        pad_arc=np.deg2rad(45.0),
        n_pads=6,
        lubricant=CASE_G_OIL,
        oil_supply_temperature=Q_(45.0, "degC"),
        pivot_angle=0.58 * np.deg2rad(45.0),
        turbulence=False,
        thermal_type="full",
        pad_thickness=0.025,
        hot_oil_lambda=0.0,
    )
    args.update(kwargs)
    return FluidFilmThrustBearing(**args)


@pytest.fixture(scope="module")
def offset_pivot_match():
    return _offset_pivot_full(axial_load=150e3)


def test_imposed_full_thd_round_trip_takes_the_falling_load_branch(
    offset_pivot_match,
):
    # the cold imposed solve at the matched film converged on a second,
    # rising-load equilibrium (56 kN instead of 150 kN); the load-film slope
    # finds it and the film continuation from a thicker film replaces it
    sm = offset_pivot_match.results.solutions[0]
    b = _offset_pivot_full(
        equilibrium_type="imposed_position",
        film_thickness=sm.collar_film,
        axial_load=None,
    )
    s = b.results.solutions[0]
    assert s.converged
    assert np.sum(s.pad_loads) == pytest.approx(150e3, rel=1e-3)
    assert s.load_film_slope < 0.0
    (rec,) = [r for r in s.records if r.name == "branch_continuation"]
    assert rec.converged and rec.residual_history[-1] == pytest.approx(sm.collar_film)
    assert b.results.plausibility() == [[]]
    assert b.results.operating_table["load_film_slope"][0] == s.load_film_slope
    # isoviscous imposed points are not checked
    iso = _offset_pivot_full(
        thermal_type=None,
        equilibrium_type="imposed_position",
        film_thickness=sm.collar_film,
        axial_load=None,
    )
    assert np.isnan(iso.results.operating_table["load_film_slope"][0])


def test_imposed_full_thd_rising_load_branch_is_flagged(
    offset_pivot_match, monkeypatch
):
    # without the film continuation the rising-load equilibrium is kept,
    # with a positive slope and a plausibility warning
    from ross.bearings.thrust import solver as solver_module
    from ross.bearings.thrust.results import PlausibilityWarning

    monkeypatch.setattr(solver_module, "BRANCH_CONTINUATION_FACTORS", ())
    sm = offset_pivot_match.results.solutions[0]
    with pytest.warns(PlausibilityWarning, match="load_film_slope"):
        b = _offset_pivot_full(
            equilibrium_type="imposed_position",
            film_thickness=sm.collar_film,
            axial_load=None,
        )
    s = b.results.solutions[0]
    assert s.converged and s.load_film_slope > 0.0
    assert np.sum(s.pad_loads) < 0.5 * 150e3
    assert "load_film_slope" in b.results.plausibility()[0][0]
