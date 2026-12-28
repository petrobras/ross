"""Tests of the pad plate model of the thrust bearing (``ross.bearings.thrust.plate``).

V16 (constant-curvature patch test, simply supported plate against the Navier
series, free plate bowing under a linear through-thickness temperature), the
support patch (exact area, rigid-motion removal, reaction), the convergence of
the corner deflections under the case G pressure field, the thermal compliance
and the input validation of ``deform_type``.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import ross as rs
from ross.bearings.film.lubricant import Lubricant
from ross.bearings.film.mesh import StructuredMesh
from ross.bearings.thrust.geometry import ThrustPadGeometry
from ross.bearings.thrust.plate import (
    SUPPORT_STIFFNESS_FACTOR,
    MindlinPlate,
    PadPlate,
    PlateOptions,
    check_patch_radius,
    default_patch_radius,
    hertz_contact_radius,
    pad_plate,
    thermal_depth_weights,
)
from ross.bearings.thrust.solver import OperatingConditions, ThrustModel, ThrustSolver
from ross.bearings.thrust.thermal import pad_conduction

CASE_G_OIL = {
    "liquid_viscosity1": 0.039,
    "temperature1": 313.15,
    "liquid_viscosity2": 0.0054,
    "temperature2": 373.15,
    "liquid_density": 855.0,
}
RI, RO, ARC = 0.05715, 0.1143, np.deg2rad(50.0)
T_PAD = 0.02858  # case G pad thickness (Heinrichson 2007, Table 3.1)
E_STEEL, NU_STEEL, ALPHA_STEEL = 206.8e9, 0.3, 1.17e-5


def case_g_geometry(n_radial=17, n_theta=21, **kwargs):
    return ThrustPadGeometry(
        RI, RO, ARC, 6, n_radial=n_radial, n_theta=n_theta, **kwargs
    )


def corners(geo, field):
    """Inner-leading, inner-trailing, outer-trailing, outer-leading values."""
    return geo.mesh.to_grid(field)[[0, 0, -1, -1], [0, -1, -1, 0]]


def boundary_nodes(mesh):
    e = mesh.edges
    return np.flatnonzero(e["inner"] | e["outer"] | e["leading"] | e["trailing"])


# ---------------------------------------------------------------------------
# V16: patch test, Navier, free thermal bowing
# ---------------------------------------------------------------------------


def test_V16_constant_curvature_patch_test():
    # graded sector: trapezoidal elements of different sizes
    mesh = StructuredMesh.sector(0.05, 0.1, np.deg2rad(50.0), 6, 7, grading=0.5)
    plate = MindlinPlate(mesh, (0.075, 0.4), 0.01, E_STEEL, NU_STEEL)
    x, y = plate.x, plate.y
    k1, k2, k12 = 2.0, -1.0, 0.5
    # Kirchhoff state (zero shear) with constant curvatures, plus a rigid motion
    w = -(k1 * x**2 + k2 * y**2 + k12 * x * y) / 2.0 + 1e-3 + 0.01 * x - 0.02 * y
    bx = k1 * x + 0.5 * k12 * y - 0.01
    by = k2 * y + 0.5 * k12 * x + 0.02
    exact = np.zeros(plate.n_dofs)
    exact[0::3], exact[1::3], exact[2::3] = w, bx, by
    bnd = boundary_nodes(mesh)
    fixed = np.concatenate([3 * bnd, 3 * bnd + 1, 3 * bnd + 2])
    sol = plate.solve(np.zeros(plate.n_dofs), fixed=fixed, fixed_values=exact[fixed])
    u = np.zeros(plate.n_dofs)
    u[0::3], u[1::3], u[2::3] = sol
    assert np.max(np.abs(u - exact)) < 1e-10 * np.max(np.abs(exact))


def test_V16_rigid_modes_and_no_spurious_mode():
    mesh = StructuredMesh.sector(0.05, 0.1, np.deg2rad(50.0), 5, 6, grading=0.5)
    plate = MindlinPlate(mesh, (0.075, 0.4), 0.02, E_STEEL, NU_STEEL)
    K = plate.stiffness.toarray()
    for a, b, c in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        u = np.zeros(plate.n_dofs)
        u[0::3] = a + b * plate.x + c * plate.y
        u[1::3], u[2::3] = -b, -c
        assert np.max(np.abs(K @ u)) < 1e-10 * np.max(np.abs(K)) * np.max(np.abs(u))
    ev = np.linalg.eigvalsh(K)
    assert np.count_nonzero(ev < 1e-9 * ev.max()) == 3
    # the one-point shear integration (selective reduced) has a fourth
    # zero-energy mode, which the small pivot patch does not suppress
    reduced = MindlinPlate(mesh, (0.075, 0.4), 0.02, E_STEEL, NU_STEEL, shear="reduced")
    ev = np.linalg.eigvalsh(reduced.stiffness.toarray())
    assert np.count_nonzero(ev < 1e-9 * ev.max()) == 4


@pytest.mark.parametrize("hard", [True, False])
def test_V16_simply_supported_plate_against_navier(hard):
    # a sector at a large radius is a rectangle a x b to 1e-3
    R, a, b, t = 100.0, 0.1, 0.12, 0.002
    arc = a / (R + 0.5 * b)
    mesh = StructuredMesh.sector(R, R + b, arc, 17, 21, grading=0.5)
    plate = MindlinPlate(mesh, (R + 0.5 * b, 0.5 * arc), t, E_STEEL, NU_STEEL)
    e = mesh.edges
    x_edges = np.flatnonzero(e["leading"] | e["trailing"])
    y_edges = np.flatnonzero(e["inner"] | e["outer"])
    fixed = [3 * np.union1d(x_edges, y_edges)]
    if hard:  # rotation about the edge normal held (Kirchhoff simple support)
        fixed += [3 * x_edges + 2, 3 * y_edges + 1]
    q = 1e4
    w = plate.solve(
        plate.pressure_load(np.full(mesh.n_nodes, q)),
        fixed=np.unique(np.concatenate(fixed)),
    )[0]
    m = np.arange(1, 400, 2)
    M, N = np.meshgrid(m, m, indexing="ij")
    series = np.sum(
        np.sin(M * np.pi / 2)
        * np.sin(N * np.pi / 2)
        / (M * N * (M**2 / a**2 + N**2 / b**2) ** 2)
    )
    navier = 16.0 * q / (np.pi**6 * plate.bending_rigidity) * series
    centre = int(np.argmin(plate.x**2 + plate.y**2))
    assert abs(plate.x[centre]) < 0.03 * a and abs(plate.y[centre]) < 0.03 * b
    # the grid line nearest the centre: the deflection is flat there to 0.1 %
    assert w[centre] == pytest.approx(navier, rel=0.02)


def test_V16_free_plate_bows_with_curvature_alpha_dT_over_t():
    geo = case_g_geometry()
    plate = MindlinPlate(
        geo.mesh, (geo.pivot_radius, geo.pivot_angle), T_PAD, E_STEEL, NU_STEEL
    )
    dT = 10.0
    depth = np.linspace(0.0, T_PAD, 9)
    T = (
        320.0 + dT * (0.5 - depth / T_PAD)[:, None] * np.ones(plate.n_nodes)[None]
    )  # film side hotter
    moment = (
        E_STEEL
        * ALPHA_STEEL
        / (1.0 - NU_STEEL)
        * (thermal_depth_weights(depth, T_PAD) @ T)
    )
    assert_allclose(
        moment,
        -E_STEEL * ALPHA_STEEL * dT * T_PAD**2 / (12.0 * (1.0 - NU_STEEL)),
        rtol=1e-12,
    )
    # three point supports: statically determinate, so the plate bows freely
    idx = geo.mesh.node_index
    nodes = np.array([idx[0, 0], idx[0, -1], idx[-1, 0]])
    w = plate.solve(plate.moment_operator() @ moment, fixed=3 * nodes)[0]
    A = np.column_stack(
        [
            np.ones(plate.n_nodes),
            plate.x,
            plate.y,
            plate.x**2,
            plate.y**2,
            plate.x * plate.y,
        ]
    )
    coef, *_ = np.linalg.lstsq(A, w, rcond=None)
    kappa = ALPHA_STEEL * dT / T_PAD
    # w = kappa (x^2 + y^2) / 2: the edges move away from the collar (crowning)
    assert 2.0 * coef[3] == pytest.approx(kappa, rel=0.01)
    assert 2.0 * coef[4] == pytest.approx(kappa, rel=0.01)
    assert abs(coef[5]) < 1e-6 * kappa
    assert np.max(np.abs(A @ coef - w)) < 1e-8 * np.max(np.abs(w))
    # on the pivot patch (rigid motion removed) the far field bows the same way
    pad = PadPlate(geo, PlateOptions(thickness=T_PAD))
    delta = pad.deflection(pad_temperature=T, depth=depth)
    coef, *_ = np.linalg.lstsq(A, delta, rcond=None)
    assert 2.0 * coef[3] == pytest.approx(kappa, rel=0.01)
    assert 2.0 * coef[4] == pytest.approx(kappa, rel=0.01)
    assert np.all(corners(geo, delta) > 0.0)


# ---------------------------------------------------------------------------
# support patch, rigid-motion removal, reaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_radial, n_theta", [(9, 11), (17, 21), (25, 31), (33, 41)])
@pytest.mark.parametrize("grading", [0.0, 0.5])
def test_patch_area_is_exact_on_every_mesh(n_radial, n_theta, grading):
    geo = case_g_geometry(n_radial, n_theta, mesh_grading=grading)
    plate = MindlinPlate(
        geo.mesh, (geo.pivot_radius, geo.pivot_angle), T_PAD, E_STEEL, NU_STEEL
    )
    R = np.column_stack([np.ones(plate.n_nodes), plate.x, plate.y])
    for a in (0.002, default_patch_radius(geo), 0.0123):
        Ms = plate.region_mass("disk", (0.0, 0.0), a)
        moments = R.T @ (Ms @ R)
        assert moments[0, 0] == pytest.approx(np.pi * a**2, rel=1e-9)
        # second moments of the disk (x and y are exact in the isoparametric map)
        assert moments[1, 1] == pytest.approx(np.pi * a**4 / 4.0, rel=1e-8)
        assert moments[2, 2] == pytest.approx(np.pi * a**4 / 4.0, rel=1e-8)


@pytest.mark.parametrize("pivot_type", ["point", "line"])
def test_rigid_motion_removal_leaves_zero_mean_and_rotation_over_the_support(
    pivot_type,
):
    geo = case_g_geometry(pivot_type=pivot_type)
    pad = PadPlate(geo, PlateOptions(thickness=T_PAD))
    rng = np.random.default_rng(3)
    p = 5e6 * rng.random(geo.mesh.n_nodes)
    delta = pad.deflection(pressure=p)
    scale = np.max(np.abs(delta))
    m0, mx, my = pad.support_moments(delta)
    a = pad.patch_radius
    assert abs(m0) < 1e-12 * scale * pad.support_area
    assert abs(mx) < 1e-12 * scale * pad.support_area * a
    assert abs(my) < 1e-12 * scale * pad.support_area * a
    # the projection is idempotent and leaves a pure bending field unchanged
    assert_allclose(pad.remove_rigid_motion(delta), delta, rtol=0, atol=1e-12 * scale)
    plane = 1e-6 + 2e-5 * pad.plate.x - 3e-5 * pad.plate.y
    assert np.max(np.abs(pad.remove_rigid_motion(plane))) < 1e-12 * np.max(
        np.abs(plane)
    )
    if pivot_type == "line":
        # the strip |x| <= a along the pivot line
        assert pad.support_area == pytest.approx(2.0 * a * (RO - RI), rel=2e-3)


def test_support_reaction_balances_the_film_load():
    geo = case_g_geometry()
    pad = PadPlate(geo, PlateOptions(thickness=T_PAD))
    p = np.full(geo.mesh.n_nodes, 2e6)
    load = pad.plate.pressure_load(p)
    spring = pad.support_stiffness * pad.support_mass
    w = pad.plate.solve(load, support=spring)[0]
    assert np.sum(spring @ w) == pytest.approx(np.sum(load), rel=1e-10)
    # the film load S^T p of the generalised forces
    assert np.sum(load) == pytest.approx(geo.load_vectors[:, 0] @ p, rel=1e-12)
    assert pad.support_stiffness == pytest.approx(
        SUPPORT_STIFFNESS_FACTOR * E_STEEL / T_PAD
    )


# ---------------------------------------------------------------------------
# convergence under the case G pressure field
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def case_g_deflections():
    oil = Lubricant.create(CASE_G_OIL, "walther")
    op = OperatingConditions(
        speed=1500.0 * np.pi / 30.0, axial_load=52265.0, oil_supply_temperature=323.15
    )
    out = {}
    for n in ((17, 21), (25, 31), (33, 41)):
        geo = case_g_geometry(*n)
        sol = ThrustSolver(geo, op, ThrustModel(oil)).solve()
        assert sol.converged
        p = geo.mesh.from_grid(sol.pressure[0])
        pad = PadPlate(geo, PlateOptions(thickness=T_PAD))
        out[n] = (geo, sol, pad, pad.deflection(pressure=p))
    return out


def test_fixed_pad_on_a_winkler_foundation_hardly_bends(case_g_deflections):
    # a non-uniform load (the case G film pressure): a uniform one gives a
    # uniform p / k_s that the rigid-plane projection removes exactly
    tilting_geo, _, tilting, tilting_delta = case_g_deflections[(17, 21)]
    p = tilting_geo.mesh.from_grid(case_g_deflections[(17, 21)][1].pressure[0])
    geo = case_g_geometry(pad_type="fixed")
    fixed = PadPlate(geo, PlateOptions(thickness=T_PAD))
    assert fixed.support == "winkler" and fixed.patch_radius is None
    assert fixed.support_area == pytest.approx(geo.mesh.area, rel=1e-3)
    delta = fixed.deflection(pressure=p)
    # the fixed pad deflects about 2e-4 of the tilting pad
    assert np.max(np.abs(delta)) < 5e-4 * np.max(tilting_delta)
    # of order p t / (1e3 E): the foundation compression p / k_s less its
    # plane, smoothed by the plate within 10 % (observed 5 %)
    winkler = fixed.remove_rigid_motion(p / fixed.support_stiffness)
    assert np.max(np.abs(winkler)) > 0.5 * np.max(p) / fixed.support_stiffness
    assert_allclose(delta, winkler, rtol=0, atol=0.1 * np.max(np.abs(winkler)))
    # a uniform pressure leaves nothing after the projection
    assert (
        np.max(np.abs(fixed.deflection(pressure=np.full(geo.mesh.n_nodes, 5e6))))
        < 1e-12
    )


def test_deflection_rejects_grid_shaped_inputs(case_g_deflections):
    # an (n1, n2) grid flattened in C order is not the node order: reject it
    geo, sol, pad, delta = case_g_deflections[(17, 21)]
    with pytest.raises(ValueError, match="from_grid"):
        pad.deflection(pressure=sol.pressure[0])
    with pytest.raises(ValueError, match="from_grid"):
        pad.deflection(initial=np.zeros((geo.mesh.n1, geo.mesh.n2)))
    with pytest.raises(ValueError, match=r"\(n_layers|temperature must be"):
        pad.thermal_moment(np.zeros((2, geo.mesh.n1, geo.mesh.n2)), [0.0, T_PAD])
    assert_allclose(pad.deflection(pressure=geo.mesh.from_grid(sol.pressure[0])), delta)
    assert_allclose(pad.deflection(initial=1e-6), np.full(geo.mesh.n_nodes, 1e-6))


def test_corner_deflections_converge_under_the_case_g_pressure(case_g_deflections):
    c = {n: corners(v[0], v[3]) for n, v in case_g_deflections.items()}
    # the unsupported corners move away from the collar, by about 1 to 2.5 um
    for n in c:
        assert np.all(c[n] > 0.5e-6) and np.all(c[n] < 4e-6)
    change_17 = np.abs(c[(17, 21)] / c[(33, 41)] - 1.0)
    change_25 = np.abs(c[(25, 31)] / c[(33, 41)] - 1.0)
    # The largest corner change 17 x 21 -> 33 x 41 is below 1 % of h_min and
    # decreases with refinement; 8 % is a recorded bound on the deflection
    # itself (observed 0.5 to 7.3 %, first-order convergence at the patch rim).
    # Per corner the convergence is not monotone: at the inner-trailing corner
    # 25 -> 33 (-2.3 %) exceeds 17 -> 33 (-1.1 %). Most of the gap is the plate
    # discretisation on the film mesh, and the remainder depends on the
    # transfer operator.
    assert np.max(change_17) < 0.08
    assert np.max(change_25) < 0.6 * np.max(change_17)
    # proposed criterion: the deflection change is below 1 % of the minimum film
    h_min = case_g_deflections[(33, 41)][1].h_min
    assert np.max(np.abs(c[(17, 21)] - c[(33, 41)])) < 0.01 * h_min


# ---------------------------------------------------------------------------
# thermal compliance
# ---------------------------------------------------------------------------


def test_thermal_compliance_on_the_conduction_layers():
    geo = case_g_geometry()
    conduction = pad_conduction(geo, T_PAD, 50.0)
    pad = PadPlate(geo, PlateOptions(thickness=T_PAD))
    rng = np.random.default_rng(7)
    T = 330.0 + 5.0 * rng.random((conduction.n_layers + 1, geo.mesh.n_nodes))
    CT = pad.thermal_compliance(conduction.depth)
    assert CT.shape == (geo.mesh.n_nodes, (conduction.n_layers + 1) * geo.mesh.n_nodes)
    direct = pad.deflection(pad_temperature=T, depth=conduction.depth)
    # (the 330 K mean cancels in the depth weights: round-off of 330 K against 5 K)
    assert_allclose(CT @ T.ravel(), direct, rtol=0, atol=1e-9 * np.max(np.abs(direct)))
    # a uniform temperature (any reference) gives no bending
    assert np.max(np.abs(CT @ np.full(T.size, 400.0))) < 1e-15
    assert_allclose(
        CT @ (T.ravel() - 313.15), direct, rtol=0, atol=1e-9 * np.max(np.abs(direct))
    )
    # superposition with the pressure and an initial crown
    p = np.full(geo.mesh.n_nodes, 1e6)
    crown = 1e-6 * np.ones(geo.mesh.n_nodes)
    total = pad.deflection(
        pressure=p + 1e5,
        pad_temperature=T,
        depth=conduction.depth,
        reference_pressure=1e5,
        initial=crown,
    )
    assert_allclose(
        total, pad.deflection(pressure=p) + direct + crown, rtol=0, atol=1e-18
    )


def test_thermal_depth_weights_are_exact_for_piecewise_linear_temperatures():
    depth = np.array([0.0, 0.1, 0.35, 0.7, 1.0])
    w = thermal_depth_weights(depth, 1.0)
    assert abs(w.sum()) < 1e-15
    # T = 1 - z: int (1 - z)(z - 1/2) dz = -1/12
    assert w @ (1.0 - depth) == pytest.approx(-1.0 / 12.0, rel=1e-13)
    with pytest.raises(ValueError, match="from 0 to the thickness"):
        thermal_depth_weights([0.0, 0.5], 1.0)


# ---------------------------------------------------------------------------
# helpers, options and the deform_type inputs
# ---------------------------------------------------------------------------


def test_patch_radius_helpers_and_cache():
    geo = case_g_geometry()
    assert default_patch_radius(geo) == pytest.approx(0.1 * (RO - RI))
    assert default_patch_radius(geo, contact_radius=1.5e-3) == 1.5e-3
    # Hertz: a = (3 F R / (4 E*))^(1/3)
    assert hertz_contact_radius(1e4, 0.02, 113.6e9) == pytest.approx(
        (3e4 * 0.02 / (4 * 113.6e9)) ** (1 / 3)
    )
    with pytest.raises(ValueError, match="does not fit"):
        check_patch_radius(geo, 0.03)
    with pytest.raises(ValueError, match="does not fit"):
        check_patch_radius(case_g_geometry(pivot_type="line"), 0.03)
    options = PlateOptions(thickness=T_PAD)
    assert pad_plate(geo, options) is pad_plate(geo, PlateOptions(thickness=T_PAD))
    assert pad_plate(geo, options) is not pad_plate(geo, PlateOptions(thickness=0.03))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(thickness=0.0), "pad_thickness"),
        (dict(thickness=0.02, elastic_modulus=-1.0), "pad_E"),
        (dict(thickness=0.02, poisson=0.5), "pad_poisson"),
        (dict(thickness=0.02, expansion=-1e-6), "pad_expansion"),
        (dict(thickness=0.02, patch_radius=0.0), "pivot_patch_radius"),
        (dict(thickness=0.02, shear="full"), "shear"),
    ],
)
def test_plate_options_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        PlateOptions(**kwargs)


def case_g_element(**kwargs):
    args = dict(
        n=0,
        speed=[157.08],
        axial_load=52265.0,
        pad_inner_radius=RI,
        pad_outer_radius=RO,
        pad_arc=ARC,
        n_pads=6,
        lubricant=CASE_G_OIL,
        oil_supply_temperature=313.15,
        thermal_type=None,
        turbulence=False,
        n_radial=9,
        n_theta=11,
    )
    args.update(kwargs)
    return rs.FluidFilmThrustBearing(**args)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (
            dict(
                deform_type="mechanical_thermal",
                thermal_type="adiabatic",
                pad_thickness=T_PAD,
                lubricant={**CASE_G_OIL, "liquid_specific_heat": 2090.0},
            ),
            'requires thermal_type="full"',
        ),
        (
            dict(deform_type="mechanical_thermal", pad_thickness=T_PAD),
            'requires thermal_type="full"',
        ),
        (dict(deform_type="mechanical"), "requires pad_thickness"),
        (
            dict(deform_type="elastic", pad_thickness=T_PAD),
            "deform_type must be one of",
        ),
        (
            dict(deform_type="mechanical", pad_thickness=T_PAD, pad_poisson=0.6),
            "pad_poisson",
        ),
        (dict(deform_type="mechanical", pad_thickness=T_PAD, pad_E=0.0), "pad_E"),
        (
            dict(
                deform_type="mechanical", pad_thickness=T_PAD, pivot_patch_radius=0.05
            ),
            "does not fit",
        ),
        (dict(pivot_patch_radius=-1.0), "pivot_patch_radius"),
    ],
)
def test_deform_type_inputs_are_validated(kwargs, match):
    with pytest.raises(ValueError, match=match):
        case_g_element(**kwargs)


def test_deform_type_model_inputs_are_validated():
    oil = Lubricant.create(CASE_G_OIL, "walther")
    with pytest.raises(ValueError, match='requires thermal_type="full"'):
        ThrustModel(
            oil, deform_type="mechanical_thermal", plate=PlateOptions(thickness=T_PAD)
        )
    with pytest.raises(ValueError, match="plate options"):
        ThrustModel(oil, deform_type="mechanical")
    with pytest.raises(TypeError, match="PlateOptions"):
        ThrustModel(oil, plate={"thickness": T_PAD})
    with pytest.raises(ValueError, match="needs a deform_type"):
        ThrustModel(oil, tehd_coefficients=True)
    # the deflection is coupled into the film (no NotImplementedError)
    model = ThrustModel(
        oil, deform_type="mechanical", plate=PlateOptions(thickness=T_PAD)
    )
    assert model.deform_type == "mechanical"
    bearing = case_g_element(deform_type="mechanical", pad_thickness=T_PAD)
    assert bool(bearing.results.converged.all())


def test_thermal_growth_of_the_pad_thickness():
    # the film surface moves toward the collar by alpha int_0^t T dz, less the
    # rigid motion the pad takes up
    from ross.bearings.thrust.plate import thickness_depth_weights

    for pad_type in ("tilting", "fixed"):
        geo = case_g_geometry(n_radial=9, n_theta=11, pad_type=pad_type)
        conduction = pad_conduction(geo, T_PAD, 50.0)
        z = conduction.depth
        pad = PadPlate(geo, PlateOptions(thickness=T_PAD))
        x, y = pad.plate.x, pad.plate.y
        bending_free = np.ones((z.size, 1))  # uniform in depth: no bending
        # 1) a temperature linear in x and y, uniform in depth
        T = 330.0 + bending_free * (40.0 * x + 25.0 * y)[None, :]
        growth = pad.thermal_growth(T, z)
        raw = -ALPHA_STEEL * T_PAD * (40.0 * x + 25.0 * y)
        if pad_type == "tilting":
            # a plane: the tilting pad takes it up
            assert np.max(np.abs(growth)) < 1e-12 * np.max(np.abs(raw))
        else:
            # the fixed pad keeps the plane, less its mean over the pad
            m = np.asarray(pad.support_mass.sum(axis=0)).ravel()
            assert_allclose(growth, raw - (m @ raw) / m.sum(), atol=1e-12 * T_PAD)
        # 2) a curved field: the full deflection is bending plus growth, and
        # the growth equals -alpha P int T dz
        T = 330.0 + np.outer(1.0 - z / T_PAD, 20.0 * (x / 0.03) ** 2)
        v = thickness_depth_weights(z)
        assert_allclose(v.sum(), T_PAD, rtol=1e-14)
        expected = -ALPHA_STEEL * (pad.growth_projection @ (v @ T))
        assert_allclose(pad.thermal_growth(T, z), expected, rtol=1e-14)
        assert np.max(np.abs(expected)) > 1e-7
        bending = pad.compliance_moment @ pad.thermal_moment(T, z)
        assert_allclose(
            pad.deflection(pad_temperature=T, depth=z), bending + expected, rtol=1e-12
        )
        # and the linear operator agrees
        CT = pad.thermal_compliance(z)
        assert_allclose(
            CT @ T.ravel(), bending + expected, atol=1e-9 * np.ptp(expected)
        )
        # the option turns it off
        off = PadPlate(geo, PlateOptions(thickness=T_PAD, thermal_growth=False))
        assert not np.any(off.thermal_growth(T, z))
        assert_allclose(off.deflection(pad_temperature=T, depth=z), bending, rtol=1e-12)


def test_fixed_pad_tehd_is_no_longer_the_full_thd_point():
    # with the growth, a Winkler-supported fixed pad deforms thermally
    b = rs.FixedPadThrust(
        n=0,
        speed=[314.16],
        axial_load=40e3,
        pad_inner_radius=RI,
        pad_outer_radius=RO,
        pad_arc=ARC,
        n_pads=6,
        lubricant=dict(
            CASE_G_OIL, liquid_specific_heat=2090.0, liquid_thermal_conductivity=0.13
        ),
        oil_supply_temperature=313.15,
        taper_depth=50e-6,
        thermal_type="full",
        pad_thickness=0.025,
        turbulence=False,
        n_radial=9,
        n_theta=11,
    )
    tehd = rs.FixedPadThrust(
        **{
            k: getattr(b, k)
            for k in ("n", "pad_inner_radius", "pad_outer_radius", "pad_arc", "n_pads")
        },
        speed=[314.16],
        axial_load=40e3,
        lubricant=b.lubricant,
        oil_supply_temperature=313.15,
        taper_depth=50e-6,
        thermal_type="full",
        pad_thickness=0.025,
        turbulence=False,
        n_radial=9,
        n_theta=11,
        deform_type="mechanical_thermal",
    )
    s_full, s_tehd = b.results.solutions[0], tehd.results.solutions[0]
    assert s_full.converged and s_tehd.converged
    assert np.ptp(s_tehd.deflection[0]) > 1e-6
    assert s_tehd.h_min < s_full.h_min
    assert abs(float(tehd.kzz[0]) / float(b.kzz[0]) - 1.0) > 0.005
