import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from ross.seals.holepattern_seal import HolePatternSeal
from ross.units import Q_

import ccp

# Detect REFPROP availability using ccp
# ccp is always available as a dependency, but REFPROP is optional
# Check if REFPROP version is available (not "n/a")
REFPROP_AVAILABLE = "REFPROP : n/a" not in ccp.__version__full


# Common test parameters
COMMON_PARAMS = {
    "n": 0,
    "speed": Q_([5000], "RPM"),
    "axial_length": 0.0254,
    "shaft_diameter": 0.1502,
    "radial_clearance": 0.0004,
    "relative_roughness": 0.00198,
    "cell_length": 0.001,
    "cell_width": 0.001,
    "cell_depth": 0.00229,
    "inlet_pressure": 1830000.0,
    "outlet_pressure": 823500.0,
    "inlet_temperature": 300.0,
    "preswirl": 1.0,
    "entrance_loss_coefficient": 0.1,
    "exit_loss_coefficient": 0.5,
}

MANUAL_PARAMS = {
    "sutherland_b": 1.458e-6,
    "sutherland_s": 110.4,
    "molar_mass": 29.0,
    "gamma": 1.4,
}

GAS_COMPOSITION = {
    "Nitrogen": 0.7812,
    "Oxygen": 0.2096,
    "Argon": 0.0092,
}

COEFFICIENTS = ("kxx", "kxy", "cxx", "cxy")

# Childs and Wade (2004), J. Tribol. 126(2):326-333, Tables 2 and 4. The cell
# depth is the hole depth times the hole-area ratio (volume-equivalent depth);
# the hole diameter is given as cell length and width, which the model ignores.
CHILDS_WADE = {
    "n": 0,
    "shaft_diameter": 114.721e-3,
    "axial_length": 85.7e-3,
    "relative_roughness": 0.0,
    "cell_length": 3.18e-3,
    "cell_width": 3.18e-3,
    "cell_depth": 3.30e-3 * 0.684,
    "inlet_pressure": 70e5,
    "entrance_loss_coefficient": 0.1,
    "exit_loss_coefficient": 0.5,
}
CLEARANCE_020 = 0.5 * (0.2115 + 0.2102) * 1e-3
CLEARANCE_010 = 0.5 * (0.1099 + 0.1086) * 1e-3

AIR = {
    "molar_mass": 28.97,
    "gamma": 1.4,
    "sutherland_b": 1.458e-6,
    "sutherland_s": 110.4,
}

FIG4 = {
    **CHILDS_WADE,
    **AIR,
    "radial_clearance": CLEARANCE_020,
    "preswirl": 0.598,
    "outlet_pressure": 0.49 * 70e5,
    "inlet_temperature": 292.21,
    "speed": Q_([20200], "RPM"),
}

FIG6 = {
    **CHILDS_WADE,
    **AIR,
    "radial_clearance": CLEARANCE_010,
    "preswirl": 0.303,
    "outlet_pressure": 0.47 * 70e5,
    "inlet_temperature": 285.02,
    "speed": Q_([20200], "RPM"),
}

METHANE = {
    **CHILDS_WADE,
    "radial_clearance": CLEARANCE_020,
    "inlet_pressure": 20e6,
    "outlet_pressure": 10e6,
    "inlet_temperature": 300.0,
    "preswirl": 0.2,
    "gas_composition": {"methane": 1.0},
    "speed": Q_([15200], "RPM"),
}

VDW_SEAL = {
    **CHILDS_WADE,
    **AIR,
    "radial_clearance": CLEARANCE_020,
    "relative_roughness": 1e-3,
    "inlet_pressure": 30e6,
    "outlet_pressure": 15e6,
    "inlet_temperature": 380.0,
    "preswirl": 0.3,
    "speed": Q_([15200], "RPM"),
}


def _rad(rpm):
    return Q_(rpm, "RPM").to("rad/s").m


def _unsolved(**inputs):
    """Build a seal from placeholder coefficients, so that nothing is solved."""
    return HolePatternSeal(**inputs, kxx=0.0, cxx=0.0)


def _relative(a, b):
    return float(np.max(np.abs(np.asarray(a, float) / np.asarray(b, float) - 1.0)))


def _state_functions(gas):
    """Return ``function(p, T) -> (rho, h, s, mu)`` of a closed-form gas."""

    def function(p, T):
        point = gas.point(p, T)
        return point.rho, point.h, gas.entropy(p, T), point.mu

    return function


def _van_der_waals():
    """Van der Waals gas with a density-dependent viscosity, in closed form.

    ``p = rho R T / (1 - b rho) - a rho^2``, ``h = cv T - a rho + p / rho``,
    ``s = cv ln T + R ln((1 - b rho) / rho)`` and ``mu = mu0 (T / T0)^0.7 (1 +
    c rho)``. Every state derivative that vanishes for a perfect gas (``h_p``,
    ``mu_p``, the pressure dependence of ``cp``) is non-zero.
    """
    import math

    from ross.seals.gas_model import GasPoint, StateGas

    class VanDerWaals(StateGas):
        def __init__(self):
            self.gas_constant, self.a, self.b = 430.0, 60.0, 1.2e-3
            self.cv, self.c, self.mu0, self.t0 = 1700.0, 2e-2, 1.8e-5, 300.0

        def density(self, p, T):
            R, a, b = self.gas_constant, self.a, self.b
            rho = p / (R * T)
            for _ in range(100):
                f = rho * R * T / (1 - b * rho) - a * rho**2 - p
                step = f / (R * T / (1 - b * rho) ** 2 - 2 * a * rho)
                rho -= step
                if abs(step) < 1e-14 * rho:
                    return rho
            raise RuntimeError("no van der Waals density")

        def functions(self, p, T):
            rho = self.density(p, T)
            h = self.cv * T - self.a * rho + p / rho
            s = self.cv * math.log(T) + self.gas_constant * math.log(
                (1 - self.b * rho) / rho
            )
            mu = self.mu0 * (T / self.t0) ** 0.7 * (1 + self.c * rho)
            return rho, h, s, mu

        def point(self, p, T):
            R, a, b = self.gas_constant, self.a, self.b
            rho, h, _, mu = self.functions(p, T)
            p_rho = R * T / (1 - b * rho) ** 2 - 2 * a * rho
            p_t = rho * R / (1 - b * rho)
            rho_p, rho_t = 1 / p_rho, -p_t / p_rho
            h_rho = -a + (p_rho * rho - p) / rho**2
            h_t = self.cv + p_t / rho
            mu_rho = self.mu0 * (T / self.t0) ** 0.7 * self.c
            mu_t = 0.7 * mu / T
            return GasPoint(
                p=p,
                T=T,
                rho=rho,
                rho_p=rho_p,
                rho_T=rho_t,
                h=h,
                cp=h_t + h_rho * rho_t,
                h_p=h_rho * rho_p,
                mu=mu,
                mu_p=mu_rho * rho_p,
                mu_T=mu_t + mu_rho * rho_t,
            )

        def entropy(self, p, T):
            return self.functions(p, T)[2]

    return VanDerWaals()


def _narrow_gases(limit):
    """Return ``(Narrow, NeverWide)`` gas classes that refuse T > ``limit``.

    ``Narrow`` widens to the plain perfect gas with the same constants;
    ``NeverWide`` cannot widen.
    """
    from ross.seals.gas_model import GasRangeError, SutherlandGas

    class NeverWide(SutherlandGas):
        def point(self, p, T):
            if T > limit:
                raise GasRangeError(
                    f"state p = {p:.6g} Pa, T = {T:.6g} K is outside the test gas",
                    p,
                    T,
                    "above",
                )
            return super().point(p, T)

    class Narrow(NeverWide):
        def widened(self, error):
            return SutherlandGas(
                self.gas_constant, self.gamma, self.sutherland_b, self.sutherland_s
            )

    return Narrow, NeverWide


@pytest.fixture
def heos():
    original = ccp.config.EOS
    try:
        ccp.config.EOS = "HEOS"
        yield
    finally:
        ccp.config.EOS = original


@pytest.fixture(scope="module")
def methane():
    """METHANE seal, real and ideal closures, built under HEOS."""
    original = ccp.config.EOS
    try:
        ccp.config.EOS = "HEOS"
        return {
            "real": HolePatternSeal(**METHANE, gas_model="real"),
            "ideal": HolePatternSeal(**METHANE),
        }
    finally:
        ccp.config.EOS = original


@pytest.fixture
def holepattern_manual():
    """HolePatternSeal with manual thermodynamic parameters."""
    seal = HolePatternSeal(**COMMON_PARAMS, **MANUAL_PARAMS)
    return seal


@pytest.fixture
def holepattern_gas_composition():
    """HolePatternSeal with gas_composition."""
    seal = HolePatternSeal(**COMMON_PARAMS, gas_composition=GAS_COMPOSITION)
    return seal


def test_holepattern_manual_coefficients(holepattern_manual):
    """The coefficients are isotropic and carry no mass terms.

    This test should always work regardless of REFPROP availability.
    """
    seal = holepattern_manual
    assert_array_equal(seal.kyy, seal.kxx)
    assert_array_equal(seal.kyx, -np.asarray(seal.kxy))
    assert_array_equal(seal.cyy, seal.cxx)
    assert_array_equal(seal.cyx, -np.asarray(seal.cxy))
    assert_array_equal(seal.mxx, [0.0])
    assert_array_equal(seal.mxy, [0.0])


def test_holepattern_manual_attributes(holepattern_manual):
    """Test that manual parameters are correctly stored."""
    assert holepattern_manual.molar_mass == 29.0
    assert holepattern_manual.gamma == 1.4
    assert holepattern_manual.sutherland_b == 1.458e-6
    assert holepattern_manual.sutherland_s == 110.4


def test_holepattern_gas_composition_creation(holepattern_gas_composition):
    """Test that HolePatternSeal can be created with gas_composition.

    This should work with both REFPROP and HEOS backends.
    """
    assert holepattern_gas_composition is not None
    assert hasattr(holepattern_gas_composition, "kxx")
    assert hasattr(holepattern_gas_composition, "seal_leakage")


def test_holepattern_gas_composition_derived_properties(holepattern_gas_composition):
    """Test that thermodynamic properties are auto-derived correctly."""
    # Check that properties were derived
    assert holepattern_gas_composition.molar_mass is not None
    assert holepattern_gas_composition.gamma is not None
    assert holepattern_gas_composition.sutherland_b is not None
    assert holepattern_gas_composition.sutherland_s is not None

    # Molar mass should be close to air (28.97 g/mol)
    # Expected: ~28.96 kg/kgmol, tolerance: 2%
    assert_allclose(holepattern_gas_composition.molar_mass, 28.97, rtol=0.02)

    # Gamma should be close to air (1.4)
    # Expected: ~1.4, tolerance: 3% (HEOS and REFPROP differ slightly)
    assert_allclose(holepattern_gas_composition.gamma, 1.4, rtol=0.03)

    # Sutherland coefficients should be in reasonable range for air
    # Expected: ~1.46e-6, tolerance: 25% (varies between HEOS and REFPROP)
    assert_allclose(holepattern_gas_composition.sutherland_b, 1.46e-6, rtol=0.25)
    # Expected: ~100, tolerance: 25% (varies between HEOS and REFPROP)
    assert_allclose(holepattern_gas_composition.sutherland_s, 100, rtol=0.25)


def test_holepattern_gas_composition_coefficients_range(holepattern_gas_composition):
    """The leakage of the air seal stays in its range on both backends."""
    assert_allclose(
        holepattern_gas_composition.seal_leakage[0], 0.610, rtol=0.02
    )  # ±2%


def test_holepattern_gas_composition_vs_manual_similarity():
    """Composition and manual inputs reach the same perfect-gas closure.

    A manual seal built with the molar mass, gamma and Sutherland constants
    that the composition seal derived must give the same results: the two
    input paths build the same gas. Against textbook air (gamma 1.4) the
    damping and the leakage stay close; the stiffness at the whirl frequency
    follows the cell compressibility 1/(gamma p) and is not compared.
    """
    holepattern_gas = HolePatternSeal(**COMMON_PARAMS, gas_composition=GAS_COMPOSITION)
    derived = {
        name: getattr(holepattern_gas, name)
        for name in ("molar_mass", "gamma", "sutherland_b", "sutherland_s")
    }
    holepattern_same = HolePatternSeal(**COMMON_PARAMS, **derived)
    # two input paths to the same closure: rounding only
    for name in COEFFICIENTS + ("seal_leakage",):
        assert_allclose(
            getattr(holepattern_same, name),
            getattr(holepattern_gas, name),
            rtol=1e-12,
            err_msg=name,
        )

    holepattern_man = HolePatternSeal(**COMMON_PARAMS, **MANUAL_PARAMS)
    assert_allclose(holepattern_gas.cxx[0], holepattern_man.cxx[0], rtol=0.05)
    assert_allclose(
        holepattern_gas.seal_leakage[0], holepattern_man.seal_leakage[0], rtol=0.01
    )


@pytest.mark.skipif(not REFPROP_AVAILABLE, reason="Requires REFPROP")
def test_holepattern_refprop_backend():
    """Test HolePatternSeal with REFPROP backend explicitly.

    This test only runs when REFPROP is available.
    """
    # Ensure we're using REFPROP
    original_eos = ccp.config.EOS
    try:
        ccp.config.EOS = "REFPROP"

        holepattern = HolePatternSeal(**COMMON_PARAMS, gas_composition=GAS_COMPOSITION)

        assert_allclose(holepattern.seal_leakage[0], 0.609685, rtol=1e-3)

        # Check derived properties
        assert_allclose(holepattern.molar_mass, 28.9586, rtol=1e-3)
        assert_allclose(holepattern.gamma, 1.4321, rtol=1e-3)

    finally:
        ccp.config.EOS = original_eos


def test_holepattern_heos_backend():
    """Test HolePatternSeal with HEOS backend explicitly.

    This test should always work.
    """
    original_eos = ccp.config.EOS
    try:
        ccp.config.EOS = "HEOS"

        holepattern = HolePatternSeal(**COMMON_PARAMS, gas_composition=GAS_COMPOSITION)

        assert_allclose(holepattern.seal_leakage[0], 0.609739, rtol=1e-3)

        # Check derived properties
        assert_allclose(holepattern.molar_mass, 28.9586, rtol=1e-3)
        # HEOS gamma calculation should be similar to REFPROP
        assert_allclose(holepattern.gamma, 1.4321, rtol=1e-2)

    finally:
        ccp.config.EOS = original_eos


@pytest.mark.skipif(not REFPROP_AVAILABLE, reason="Requires REFPROP")
def test_holepattern_refprop_vs_heos_consistency():
    """Compare REFPROP and HEOS results for the same configuration.

    Results should be within 1% of each other.
    """
    original_eos = ccp.config.EOS

    try:
        # Test with REFPROP
        ccp.config.EOS = "REFPROP"
        holepattern_refprop = HolePatternSeal(
            **COMMON_PARAMS, gas_composition=GAS_COMPOSITION
        )

        # Test with HEOS
        ccp.config.EOS = "HEOS"
        holepattern_heos = HolePatternSeal(
            **COMMON_PARAMS, gas_composition=GAS_COMPOSITION
        )

        # Compare coefficients (should be within 1%)
        assert_allclose(
            holepattern_refprop.kxx[0],
            holepattern_heos.kxx[0],
            rtol=0.01,
            err_msg="kxx differs by >1% between REFPROP and HEOS",
        )
        assert_allclose(
            holepattern_refprop.cxx[0],
            holepattern_heos.cxx[0],
            rtol=0.01,
            err_msg="cxx differs by >1% between REFPROP and HEOS",
        )
        assert_allclose(
            holepattern_refprop.seal_leakage[0],
            holepattern_heos.seal_leakage[0],
            rtol=0.001,
            err_msg="seal_leakage differs by >0.1% between REFPROP and HEOS",
        )

        # Derived properties should match closely
        assert_allclose(
            holepattern_refprop.molar_mass, holepattern_heos.molar_mass, rtol=1e-4
        )
        assert_allclose(holepattern_refprop.gamma, holepattern_heos.gamma, rtol=1e-2)

    finally:
        ccp.config.EOS = original_eos


def test_holepattern_without_gas_params_raises():
    """Test that creating HolePatternSeal without gas params raises error."""
    with pytest.raises(TypeError, match="gas_composition"):
        # Should fail because neither gas_composition nor manual params provided
        HolePatternSeal(**COMMON_PARAMS)


def test_holepattern_invalid_gas_composition():
    """Test that invalid gas composition raises appropriate error."""
    invalid_gas = {"InvalidFluid123": 1.0}

    with pytest.raises((ValueError, KeyError)):
        HolePatternSeal(**COMMON_PARAMS, gas_composition=invalid_gas)


def test_holepattern_multiple_frequencies():
    """Test HolePatternSeal with multiple frequency points."""
    params = COMMON_PARAMS.copy()
    params["speed"] = Q_([3000, 5000, 7000], "RPM")

    holepattern = HolePatternSeal(**params, **MANUAL_PARAMS)

    # Should have 3 values for each coefficient
    assert len(holepattern.kxx) == 3
    assert len(holepattern.cxx) == 3
    assert len(holepattern.seal_leakage) == 3

    # All should be positive
    assert all(np.array(holepattern.kxx) > 0)
    assert all(np.array(holepattern.cxx) > 0)
    assert all(np.array(holepattern.seal_leakage) > 0)


def test_holepattern_whirl_frequency_grid():
    """A 2-D table shares the base state per speed and follows the whirl frequency."""
    speed = Q_([5000, 8000], "RPM").to("rad/s").m
    params = dict(COMMON_PARAMS, **MANUAL_PARAMS)
    params["speed"] = speed
    params["nz"] = 18

    synchronous = HolePatternSeal(**params)
    half_ratio = HolePatternSeal(excitation_ratio=0.5, **params)
    frequency = np.sort([0.5 * speed[0], speed[0], 0.5 * speed[1], speed[1]])
    grid = HolePatternSeal(frequency=frequency, **params)

    assert grid.kxx_interpolated.kind == "grid"
    kxx, cxx, mxx = (np.array(getattr(grid, c)) for c in ("kxx", "cxx", "mxx"))
    assert kxx.shape == (2, 4)

    # the grid points at excitation_ratio * speed reproduce the 1-D solves
    assert kxx[0, 0] == half_ratio.kxx[0]
    assert cxx[0, 0] == half_ratio.cxx[0]
    assert mxx[0, 0] == half_ratio.mxx[0]
    assert kxx[1, 1] == half_ratio.kxx[1]
    assert kxx[0, 2] == synchronous.kxx[0]
    assert cxx[1, 3] == synchronous.cxx[1]

    # the base state does not depend on the whirl frequency
    assert_allclose(grid.seal_leakage, synchronous.seal_leakage)
    assert_allclose(grid.p[1], synchronous.p[1])


def test_holepattern_solver_row_matches_single_solves():
    params = dict(COMMON_PARAMS, **MANUAL_PARAMS)
    params["nz"] = 18
    seal = HolePatternSeal(**params)
    speed = Q_(5000, "RPM").to("rad/s").m
    row = seal.solver.solve_row(speed, [0.5 * speed, speed])
    assert row[0]["kxx"] == seal.solver.solve(speed, 0.5 * speed)["kxx"]
    assert row[1]["cxx"] == seal.cxx[0]
    assert row[1]["mxx"] == seal.mxx[0]


def _static_stiffness_error(inputs, speed, nz, gas=None):
    """Return ``abs(K / K_ref - 1)`` for the static direct stiffness.

    ``K`` is the stiffness at zero whirl frequency. ``K_ref = -pi R
    integral(d p0 / d H) dz`` comes from central differences of the base
    state under a uniform clearance shift ``H_0(z) -> H_0(z) +/- delta`` at
    fixed absolute wall roughness ``e = relative_roughness * H_mean`` (steps
    of ``1e-3 H_mean``, trapezoid over the stations): with the clearance
    perturbation ``H1 = -e cos(theta)`` and ``Fx = -integral(p cos(theta) R
    dtheta dz)``, a static displacement of a seal without circumferential
    coupling is a local change of clearance. When ``gas`` is given, unsolved
    seals receive it and the base state is solved directly.
    """
    tapered = "inlet_clearance" in inputs and "outlet_clearance" in inputs
    if tapered:
        h_in, h_out = inputs["inlet_clearance"], inputs["outlet_clearance"]
        h_mean = 0.5 * (h_in + h_out)
    else:
        h_mean = inputs["radial_clearance"]
    delta = 1e-3 * h_mean
    profiles = []
    for sign in (1.0, -1.0):
        h_mean_new = h_mean + sign * delta
        changed = dict(inputs, nz=nz)
        if tapered:
            changed["inlet_clearance"] = h_in + sign * delta
            changed["outlet_clearance"] = h_out + sign * delta
        else:
            changed["radial_clearance"] = h_mean_new
        if changed.get("relative_roughness", 0.0):
            changed["relative_roughness"] = (
                inputs["relative_roughness"] * h_mean / h_mean_new
            )
        if changed.get("stator_relative_roughness", 0.0):
            changed["stator_relative_roughness"] = (
                inputs["stator_relative_roughness"] * h_mean / h_mean_new
            )
        if gas is None:
            profiles.append(np.asarray(HolePatternSeal(**changed).p[0][2:-1], float))
        else:
            seal = _unsolved(**changed)
            seal.solver.gas = gas
            profiles.append(np.asarray(seal.solver.base_state(speed).p, float))
    slope = (profiles[0] - profiles[1]) / (2.0 * delta)
    dz = inputs["axial_length"] / nz
    integral = dz * (np.sum(slope) - 0.5 * (slope[0] + slope[-1]))
    reference = -np.pi * 0.5 * inputs["shaft_diameter"] * integral

    if gas is None:
        center = HolePatternSeal(**dict(inputs, nz=nz))
    else:
        center = _unsolved(**dict(inputs, nz=nz))
        center.solver.gas = gas
    stiffness = center.solver.solve(speed, 0.0)["kxx"]
    return abs(stiffness / reference - 1.0)


@pytest.mark.parametrize(
    "gas_name, surface_speed, preswirl",
    [
        ("air", 0.0, 0.0),
        ("air", 110.0, 0.2),
        ("van_der_waals", 0.0, 0.0),
        ("van_der_waals", 110.0, 0.3),
        ("methane", 110.0, 0.2),
        ("methane_exit_choke", 110.0, 0.3),
    ],
)
def test_static_stiffness_is_the_clearance_derivative_of_the_base_state(
    heos, gas_name, surface_speed, preswirl
):
    """Static first-order solution against the clearance derivative of the base state.

    With a 1e5 m radius the circumferential coupling vanishes and a static
    displacement is a local change of clearance, so the static stiffness
    must equal ``-pi R integral(d p0 / d H) dz`` for any gas. This exercises
    the continuity, momentum and linearised energy equations, the friction
    derivatives, the entrance and exit relations and the state derivatives
    together. A frozen energy perturbation (#1475 M3) misses by 3.7 % to 18 %.

    ``methane_exit_choke`` is choked in the exit relation. The exit row must
    then be the linearised choke condition, a sonic exit; a constant exit
    Mach number, which is the same condition only for a perfect gas, misses
    by 7 % at every nz.
    """
    radius = 1e5
    gas = None
    if gas_name == "air":
        inputs = dict(FIG4)
    elif gas_name == "van_der_waals":
        inputs = dict(VDW_SEAL)
        gas = _van_der_waals()
    elif gas_name == "methane":
        inputs = dict(METHANE, gas_model="real")
    else:
        from ross.seals.gas_model import TabulatedGas

        inputs = dict(
            METHANE,
            inlet_pressure=10e6,
            outlet_pressure=3e6,
            inlet_temperature=350.0,
            gas_model="real",
        )
        gas = TabulatedGas.from_composition({"methane": 1.0}, 10e6, 350.0, 3e6)
    speed = surface_speed / radius
    inputs.update(shaft_diameter=2 * radius, preswirl=preswirl, speed=[speed])

    if gas_name == "methane_exit_choke":
        seal = _unsolved(**inputs)
        seal.solver.gas = gas
        base = seal.solver.base_state(speed)
        assert base.choked and base.choke_location == "exit"

    error = {nz: _static_stiffness_error(inputs, speed, nz, gas) for nz in (40, 80)}
    # discretisation error of the second-order march (observed 7e-5 to 5.6e-4)
    assert error[80] < 1e-3, error
    # second-order convergence: the ratio is 0.25 (observed 0.254-0.258)
    assert error[80] < 0.4 * error[40], error


def test_smooth_seal_damping_is_positive_and_static_stiffness_ignores_cell_depth():
    """A smooth annular gas seal has positive direct damping (Nelson 1985).

    Storage-only cells store no mass under a static displacement (Kleynhans
    and Childs 1996), so the static stiffness does not depend on the cell
    depth. The second part is the reproduction of petrobras/ross#1475, which
    reported ``cxx[0][0] = -1.12e5`` N s/m for a smooth seal.
    """
    speed = Q_([10200, 15200, 20200], "RPM")
    smooth = {
        **CHILDS_WADE,
        **AIR,
        "radial_clearance": CLEARANCE_020,
        "outlet_pressure": 35e5,
        "inlet_temperature": 290.0,
        "preswirl": 0.0,
        "entrance_loss_coefficient": 0.0,
        "exit_loss_coefficient": 0.0,
        "speed": speed,
    }
    for ratio in (0.5, 1.0):
        seal = HolePatternSeal(**dict(smooth, cell_depth=0.0), excitation_ratio=ratio)
        assert np.all(np.array(seal.cxx) > 0), (ratio, seal.cxx)

    static = {}
    for depth in (0.0, 1e-3, 2.257e-3, 3.3e-3):
        seal = HolePatternSeal(**dict(smooth, cell_depth=depth, speed=speed[1:2]))
        static[depth] = [seal.solver.solve(s, 0.0)["kxx"] for s in speed.to("rad/s").m]
    for depth, values in static.items():
        # rounding: observed 12 digits; the zero-frequency step adds about 3e-17
        assert_allclose(values, static[0.0], rtol=1e-10, err_msg=str(depth))

    issue = HolePatternSeal(
        n=0,
        shaft_diameter=0.1147,
        radial_clearance=0.0002,
        axial_length=0.0857,
        relative_roughness=1e-4,
        cell_length=0.0032,
        cell_width=0.0032,
        cell_depth=0.0,
        inlet_pressure=70e5,
        outlet_pressure=35e5,
        inlet_temperature=300.0,
        preswirl=0.0,
        entrance_loss_coefficient=0.1,
        exit_loss_coefficient=0.5,
        nz=80,
        speed=speed,
        frequency=speed,
        **AIR,
    )
    cxx = np.array(issue.cxx)
    assert np.all(np.diag(cxx) > 0), cxx


@pytest.mark.parametrize("exit_loss", [0.0, 0.5])
def test_choked_flow_does_not_depend_on_the_outlet_pressure(exit_loss):
    """Beyond choke the upstream flow cannot see the outlet pressure."""
    from ross.seals.holepattern_seal import CHOKED_MZ2_LIMIT

    inputs = {
        **CHILDS_WADE,
        **AIR,
        "radial_clearance": CLEARANCE_020,
        "inlet_temperature": 290.0,
        "preswirl": 0.3,
        "exit_loss_coefficient": exit_loss,
        "speed": Q_([15000], "RPM"),
    }
    seals = {
        ratio: HolePatternSeal(**inputs, outlet_pressure=ratio * 70e5)
        for ratio in (0.25, 0.10)
    }
    high, low = seals[0.25], seals[0.10]
    # the choke limit is found to 4e-16 p_in (bisection resolution); observed 10+ digits
    assert_allclose(low.seal_leakage[0], high.seal_leakage[0], rtol=1e-9)
    assert_allclose(low.p[0][-1], high.p[0][-1], rtol=1e-9)
    assert_allclose(low.kxx[0], high.kxx[0], rtol=1e-9)
    assert_allclose(low.cxx[0], high.cxx[0], rtol=1e-9)

    for ratio, seal in seals.items():
        assert seal.p[0][-1] > ratio * 70e5
        assert seal.choked == [True]
        mach2 = seal.solver.base_state(_rad(15000)).mach2[-1]
        if exit_loss == 0.0:
            # choked in the land: the accepted trial sits within 4e-16 p_in of
            # the limit, and (u/a)^2 is recomputed, so rounding can exceed it
            assert 0.95 < mach2 <= CHOKED_MZ2_LIMIT * (1 + 1e-9)
        else:
            # choked in the exit relation, below the land limit (observed 0.43)
            assert mach2 < 0.6


def test_nearly_choked_exit_gives_the_choke_limit_coefficients():
    """An outlet pressure just above the exit choke gives the choke-limit coefficients.

    Close to the sonic exit the pressure behind the exit depends on the state
    of the last station like a square root, and a perturbed state of the
    linearisation has no subsonic exit. The exit row then tends to the
    sonic-exit row of the choked flow.
    """
    inputs = {
        **CHILDS_WADE,
        **AIR,
        "radial_clearance": CLEARANCE_020,
        "inlet_temperature": 290.0,
        "preswirl": 0.3,
        "speed": Q_([15000], "RPM"),
    }
    choked = HolePatternSeal(**inputs, outlet_pressure=0.1 * 70e5)
    assert choked.choked == [True]
    near = HolePatternSeal(**inputs, outlet_pressure=choked.p[0][-1] * (1 + 1e-4))
    assert near.choked == [False]
    # the leakage depends on the outlet pressure like a square root near the
    # choke, (1e-4)^2 here
    assert_allclose(near.seal_leakage, choked.seal_leakage, rtol=1e-6)
    # 1e-4 above the choke lies inside the band where the sonic-exit row is
    # used (_boundary_relations), so the coefficients differ only through the
    # base state (observed 1e-8). The band edge, near 1e-3, is not sampled:
    # the coefficients jump there by up to 5e-3
    for name in COEFFICIENTS:
        assert_allclose(
            getattr(near, name), getattr(choked, name), rtol=1e-4, err_msg=name
        )


def test_reversed_rotation_mirrors_the_coefficients():
    """Reversed rotation and swirl: same direct terms, opposite cross-coupled terms."""
    seal = HolePatternSeal(**FIG4)
    speed = _rad(20200)
    forward = seal.solver.solve(speed, 0.7 * speed)
    backward = seal.solver.solve(-speed, 0.7 * speed)
    # mirror image of the same flow: rounding only (observed exact)
    for name in ("kxx", "cxx", "seal_leakage"):
        assert_allclose(backward[name], forward[name], rtol=1e-12, err_msg=name)
    for name in ("kxy", "cxy"):
        assert_allclose(backward[name], -forward[name], rtol=1e-12, err_msg=name)


@pytest.mark.parametrize(
    "inputs, damping, table_5_leakage",
    [
        pytest.param(
            FIG4,
            [
                (28.6, 32.80),
                (91.8, 27.31),
                (145.0, 21.45),
                (210.8, 16.84),
                (285.4, 12.17),
            ],
            0.409,
            id="fig4",
        ),
        pytest.param(
            FIG6, [(144.1, 18.64), (210.9, 11.36), (274.6, 6.94)], 0.175, id="fig6"
        ),
    ],
)
def test_childs_wade_frequency_dependence(inputs, damping, table_5_leakage):
    """Childs and Wade (2004), Figs. 4 and 6 and Table 5 under smooth Moody stator.

    The paper prints no coefficient tables. The damping values (Hz, kN s/m)
    are the means of groups of markers read from the figures (300 dpi page
    images, axes calibrated on the ticks). Under legacy inputs without hole
    geometry or Blasius parameters, the solver treats the stator as a smooth
    Moody wall, so the damping and the leakage remain above the rough
    hole-pattern test data; the bounds below hold that smooth-wall offset,
    and the frequency trends are checked strictly.
    """
    read_hz = np.array([f for f, _ in damping])
    read_damping = 1e3 * np.array([c for _, c in damping])
    grid_hz = np.arange(20, 301, 20)
    frequency_hz = np.unique(np.concatenate([grid_hz, read_hz]))
    seal = HolePatternSeal(**inputs, frequency=2 * np.pi * frequency_hz)
    kxx, kxy, cxx = (np.array(getattr(seal, name))[0] for name in ("kxx", "kxy", "cxx"))

    ratio = cxx[np.searchsorted(frequency_hz, read_hz)] / read_damping
    # the quarter-wall stator friction (M4) can only raise the damping, so the
    # ratio is above 1; the factor of 2 bounds that offset (observed 1.11-1.70)
    assert np.all((1.0 < ratio) & (ratio < 2.0)), ratio

    on_grid = np.isin(frequency_hz, grid_hz)
    assert np.all(np.diff(kxx[on_grid]) > 0), kxx[on_grid]
    assert np.all(np.diff(cxx[on_grid]) < 0), cxx[on_grid]
    assert np.all(np.diff(kxy[on_grid]) < 0), kxy[on_grid]

    # effective damping crosses zero inside the band (paper, Table 6: 95 Hz for
    # the Fig. 4 seal; no value for the 0.10 mm seal; observed 186 and 131 Hz)
    effective = cxx - kxy / (2 * np.pi * frequency_hz)
    assert effective[0] < 0 < effective[-1], effective

    # smooth-wall Moody stator still leaks more than a hole-pattern stator
    # (observed 1.62 for Fig. 4 and 1.45 for Fig. 6)
    assert 1.3 < seal.seal_leakage[0] / table_5_leakage < 1.8, seal.seal_leakage


def _simpson(values, dz):
    weights = np.ones(values.size)
    weights[1:-1:2], weights[2:-1:2] = 4.0, 2.0
    return dz / 3.0 * np.sum(weights * values)


def _conservation_residuals(seal, speed):
    """Integral balances of the base state, evaluated with Simpson's rule."""
    base = seal.solver.base_state(speed)
    clearances = base.clearance
    surface_speed = 0.5 * seal.shaft_diameter * speed
    points = [
        base.gas.point(float(p), float(T)) for p, T in zip(base.p, base.T, strict=True)
    ]
    shear = np.array(
        [
            seal.solver.shear(
                float(c), pt.rho, pt.mu, float(u), float(w), surface_speed
            )
            for c, pt, u, w in zip(clearances, points, base.u, base.w, strict=True)
        ]
    )
    rho = np.array([pt.rho for pt in points])
    h = np.array([pt.h for pt in points])
    unit_mass_flow = base.leakage / (np.pi * seal.shaft_diameter)
    dz = seal.axial_length / seal.nz
    momentum = (clearances[-1] * base.p[-1] + unit_mass_flow * base.u[-1]) - (
        clearances[0] * base.p[0] + unit_mass_flow * base.u[0]
    )
    momentum += -seal.solver.taper_slope * _simpson(base.p, dz) + _simpson(
        shear[:, 0], dz
    )
    total = h + 0.5 * (base.u**2 + base.w**2)
    energy = total[-1] - total[0]
    energy += surface_speed * _simpson(shear[:, 2], dz) / unit_mass_flow
    swirl = base.w[-1] - base.w[0] + _simpson(shear[:, 1], dz) / unit_mass_flow
    return {
        "mass": np.max(np.abs(rho * base.u * clearances / unit_mass_flow - 1.0)),
        "momentum": momentum / (seal.radial_clearance * (base.p[0] - base.p[-1])),
        "total_enthalpy": energy / (points[0].cp * base.T[0]),
        "swirl": swirl / surface_speed,
    }


@pytest.mark.parametrize("case", ["common", "fig4", "methane"])
def test_base_state_conserves_momentum_swirl_and_total_enthalpy(heos, methane, case):
    """The base state satisfies the integral conservation laws of the land."""
    if case == "common":
        seal, speed = HolePatternSeal(**COMMON_PARAMS, **MANUAL_PARAMS), _rad(5000)
    elif case == "fig4":
        seal, speed = HolePatternSeal(**FIG4), _rad(20200)
    else:
        seal, speed = methane["real"], _rad(15200)
    assert seal.nz == 80
    residuals = _conservation_residuals(seal, speed)
    # u = G / rho by construction
    assert residuals["mass"] < 1e-12, residuals
    # Simpson quadrature of the check plus the RK4 error (observed 1e-11 to 1e-9)
    for name in ("momentum", "total_enthalpy", "swirl"):
        assert abs(residuals[name]) < 1e-7, (name, residuals)


def test_coefficients_converge_at_second_order_in_nz():
    """Self-convergence of the second-order perturbation march."""
    speed = _rad(20200)
    solved = {}
    for nz in (40, 80, 160, 320):
        row = _unsolved(**FIG4, nz=nz).solver.solve_row(speed, [0.5 * speed, speed])
        solved[nz] = row
    finest = solved[320]

    def error(nz, names):
        return max(
            _relative([r[name] for r in solved[nz]], [r[name] for r in finest])
            for name in names
        )

    e40, e80, e160 = (error(nz, COEFFICIENTS) for nz in (40, 80, 160))
    # second order: the ratios are about 0.24 and 0.2 against nz = 320
    assert e80 < 0.35 * e40, (e40, e80)
    assert e160 < 0.35 * e80, (e80, e160)
    # observed 6.6e-4
    assert e80 < 2e-3, e80
    # fourth-order RK4 base state
    assert error(80, ("seal_leakage",)) < 1e-6


def test_holepattern_gas_model_default_is_ideal(holepattern_manual):
    """The default closure is the perfect gas."""
    from ross.seals.gas_model import SutherlandGas

    assert holepattern_manual.gas_model == "ideal"
    assert holepattern_manual._real_gas is False
    assert isinstance(holepattern_manual.gas, SutherlandGas)


def test_holepattern_real_requires_gas_composition():
    """gas_model='real' without gas_composition raises a clear error."""
    with pytest.raises(ValueError, match="requires gas_composition"):
        HolePatternSeal(**COMMON_PARAMS, **MANUAL_PARAMS, gas_model="real")


def test_holepattern_invalid_gas_model():
    """An unknown gas_model raises a clear error."""
    with pytest.raises(ValueError, match="Invalid gas_model"):
        HolePatternSeal(**COMMON_PARAMS, **MANUAL_PARAMS, gas_model="perfect")


def test_holepattern_needs_two_axial_intervals():
    with pytest.raises(ValueError, match="nz must be at least 2"):
        HolePatternSeal(**COMMON_PARAMS, **MANUAL_PARAMS, nz=1)


def _scaled_methane(scale, gas_model):
    return HolePatternSeal(
        **dict(
            METHANE,
            inlet_pressure=scale * METHANE["inlet_pressure"],
            outlet_pressure=scale * METHANE["outlet_pressure"],
        ),
        gas_model=gas_model,
    )


def test_real_gas_tends_to_the_ideal_gas_at_low_pressure(heos):
    """The equation of state tends to a perfect gas as the pressure goes to zero.

    What remains at low pressure is the temperature dependence of cp, which
    the constant gamma of the ideal closure ignores.
    """
    deviation = {}
    for scale in (0.1, 0.01):
        real, ideal = (_scaled_methane(scale, model) for model in ("real", "ideal"))
        deviation[scale] = max(
            _relative(getattr(real, name), getattr(ideal, name))
            for name in ("seal_leakage", "kxx", "kxy", "cxx")
        )
    # observed 0.047 and 0.0030: linear in pressure
    assert deviation[0.01] < 1e-2, deviation
    assert deviation[0.01] < 0.2 * deviation[0.1], deviation


def test_real_gas_dense_methane_leaks_more_than_ideal(methane):
    """Z = 0.89 at the inlet: the denser gas carries more mass (observed +15 %)."""
    real, ideal = methane["real"], methane["ideal"]
    assert real.seal_leakage[0] > ideal.seal_leakage[0]
    for name in COEFFICIENTS:
        assert np.all(np.isfinite(getattr(real, name))), name


def test_table_reproduces_its_closed_form_gas():
    """Closed-form gases against spline tables of the same gases.

    The table derives the state derivatives from its splines; the closed
    forms write them down. (a) is a perfect gas, (b) the van der Waals gas,
    for which ``h_p``, ``mu_p`` and the pressure dependence of ``cp`` do not
    vanish.
    """
    from ross.seals.gas_model import SutherlandGas, TabulatedGas

    air = SutherlandGas(8314.0 / 28.97, 1.4, 1.458e-6, 110.4)
    pressure = np.linspace(2e5, 7.5e5, 41)
    temperature = np.linspace(240.0, 340.0, 41)
    air_table = TabulatedGas.from_function(_state_functions(air), pressure, temperature)

    names = ("rho", "h", "cp", "rho_p", "rho_T", "mu", "mu_T", "sound_speed")
    centres = [
        (p, T)
        for p in 0.5 * (pressure[1:] + pressure[:-1])
        for T in 0.5 * (temperature[1:] + temperature[:-1])
    ]
    found = [air_table.point(p, T) for p, T in centres]
    expected = [air.point(p, T) for p, T in centres]
    for name in names:
        # interpolation error of the bicubic table at the cell centres
        assert_allclose(
            [getattr(pt, name) for pt in found],
            [getattr(pt, name) for pt in expected],
            rtol=1e-5,
            err_msg=name,
        )
    # zero for a perfect gas: 1e-12 of the scales 1/rho and mu/p is rounding
    h_p_scaled = [pt.h_p * ref.rho for pt, ref in zip(found, expected, strict=True)]
    mu_p_scaled = [
        pt.mu_p * p / ref.mu
        for pt, ref, (p, _) in zip(found, expected, centres, strict=True)
    ]
    assert np.max(np.abs(h_p_scaled)) < 1e-12
    assert np.max(np.abs(mu_p_scaled)) < 1e-12

    air_seal = {
        "n": 0,
        "shaft_diameter": 0.145,
        "radial_clearance": 0.3e-3,
        "axial_length": 46.99e-3,
        "relative_roughness": 1e-4,
        "cell_length": 3e-3,
        "cell_width": 3e-3,
        "cell_depth": 2.5e-3,
        "inlet_pressure": 7e5,
        "outlet_pressure": 4e5,
        "inlet_temperature": 322.0,
        "preswirl": 0.5,
        "speed": Q_([8000], "RPM"),
        **AIR,
    }
    vdw = _van_der_waals()
    vdw_table = TabulatedGas.from_function(
        vdw.functions, np.linspace(13e6, 30.1e6, 61), np.linspace(300.0, 440.0, 61)
    )
    # interpolation error of each table (observed 3.0e-6 for (a), 2.2e-7 for (b))
    cases = [
        (air_seal, air, air_table, _rad(8000), 2e-5),
        (VDW_SEAL, vdw, vdw_table, _rad(15200), 1e-5),
    ]
    for inputs, closed, table, speed, rtol in cases:
        solved = {}
        for name, gas in (("closed", closed), ("table", table)):
            seal = _unsolved(**inputs)
            seal.solver.gas = gas
            solved[name] = seal.solver.solve_row(speed, [0.5 * speed, speed])
        for row, reference in zip(solved["table"], solved["closed"], strict=True):
            assert_allclose(row["seal_leakage"], reference["seal_leakage"], rtol=1e-6)
            for name in COEFFICIENTS:
                assert_allclose(row[name], reference[name], rtol=rtol, err_msg=name)


def test_real_gas_table_matches_the_equation_of_state(heos):
    """Table values and derivatives against the equation of state of ccp."""
    from ross.seals.gas_model import TabulatedGas

    fluid = {"methane": 1.0}
    table = TabulatedGas.from_composition(fluid, 20e6, 300.0, 10e6)
    assert table.floor_raised is False

    def state(p, T):
        return ccp.State(p=p, T=T, fluid=fluid, EOS="HEOS", phase=False)

    for p, T in ((18e6, 300.0), (14e6, 290.0), (10.5e6, 270.0)):
        assert table.lower_temperature(p) < T < table.upper_temperature(p)
        point = table.point(p, T)
        reference = state(p, T)
        # interpolation error of the 41 x 41 table
        assert_allclose(point.rho, reference.rho().m, rtol=1e-6)
        assert_allclose(point.mu, reference.viscosity().m, rtol=1e-6)
        assert_allclose(point.cp, reference.cp().m, rtol=1e-4)
        assert_allclose(point.sound_speed, reference.speed_sound().m, rtol=1e-4)

        dp, dT = 1e-4 * p, 1e-4 * T
        up, down = state(p + dp, T), state(p - dp, T)
        warm, cold = state(p, T + dT), state(p, T - dT)
        derivatives = {
            "rho_p": (up.rho().m - down.rho().m) / (2 * dp),
            "rho_T": (warm.rho().m - cold.rho().m) / (2 * dT),
            "h_p": (up.h().m - down.h().m) / (2 * dp),
            "mu_p": (up.viscosity().m - down.viscosity().m) / (2 * dp),
            "mu_T": (warm.viscosity().m - cold.viscosity().m) / (2 * dT),
        }
        for name, value in derivatives.items():
            # central differences with 1e-4 relative steps
            assert_allclose(getattr(point, name), value, rtol=1e-4, err_msg=name)

        # (d h / d p)_T = (1 + T rho_T / rho) / rho (observed 1e-6)
        assert_allclose(
            point.h_p, (1 + T * point.rho_T / point.rho) / point.rho, rtol=1e-4
        )
        # not a perfect gas
        assert abs(point.h_p * point.rho) > 1e-2
        assert point.mu_p > 0


def test_gas_range_contract():
    """States outside a gas object's domain raise a GasRangeError with its side."""
    from ross.seals.gas_model import GasRangeError, SutherlandGas, TabulatedGas

    air = SutherlandGas(287.0, 1.4, 1.458e-6, 110.4)
    pressure = np.linspace(1e5, 5e5, 6)
    temperature = np.linspace(250.0, 350.0, 6)
    table = TabulatedGas.from_function(_state_functions(air), pressure, temperature)

    outside = [
        (0.5e5, 300.0, "below"),
        (6e5, 300.0, "above"),
        (3e5, 240.0, "below"),
        (3e5, 360.0, "above"),
    ]
    for p, T, side in outside:
        with pytest.raises(GasRangeError, match="outside the property table") as info:
            table.point(p, T)
        error = info.value
        assert (error.pressure, error.temperature, error.side) == (p, T, side)
        copy = pickle.loads(pickle.dumps(error))
        assert type(copy) is GasRangeError
        assert str(copy) == str(error)
        assert (copy.pressure, copy.temperature, copy.side) == (p, T, side)

    with pytest.raises(GasRangeError) as info:
        table.temperature_ps(3e5, air.entropy(3e5, 200.0), 300.0)
    assert info.value.side == "below"

    with pytest.raises(GasRangeError) as info:
        SutherlandGas(287.0, 1.4, 1.458e-6, -150.0).point(1e5, 140.0)
    assert info.value.side == "below"

    with pytest.raises(ValueError):
        TabulatedGas.from_function(_state_functions(air), pressure[:3], temperature[:3])

    values = np.array(
        [[_state_functions(air)(p, T) for T in temperature] for p in pressure]
    )
    rho, h, s, mu = (values[:, :, k] for k in range(4))
    lower = np.full(pressure.size, temperature[0])
    offset = temperature - temperature[0]
    TabulatedGas(pressure, offset, lower, rho, h, s, mu)
    with pytest.raises(ValueError):
        TabulatedGas(pressure, offset + 1.0, lower, rho, h, s, mu)


def test_sutherland_gas_closed_forms():
    """Perfect gas with the Sutherland viscosity, in closed form."""
    from ross.seals.gas_model import SutherlandGas

    R, gamma, b, S = 287.0, 1.4, 1.458e-6, 110.4
    gas = SutherlandGas(R, gamma, b, S)
    cp = gamma * R / (gamma - 1)
    for p, T in ((1e5, 250.0), (5e5, 300.0), (2e6, 400.0)):
        point = gas.point(p, T)
        rho = p / (R * T)
        expected = {
            "rho": rho,
            "rho_p": 1 / (R * T),
            "rho_T": -rho / T,
            "h": cp * T,
            "cp": cp,
            "mu": b * T**1.5 / (S + T),
            "sound_speed": np.sqrt(gamma * R * T),
            "kappa_s": 1 / (gamma * p),
            "p_rho": R * T,
            "p_t": rho * R,
            "h_t": cp,
        }
        for name, value in expected.items():
            assert_allclose(getattr(point, name), value, rtol=1e-12, err_msg=name)
        assert point.h_p == 0.0
        assert point.mu_p == 0.0
        assert point.h_rho == 0.0

        dT = 1e-4 * T
        derivative = (gas.viscosity(T + dT) - gas.viscosity(T - dT)) / (2 * dT)
        # central difference, truncation error about (dT / T)^2
        assert_allclose(point.mu_T, derivative, rtol=1e-7)

        assert_allclose(gas.temperature_ph(p, cp * T), T, rtol=1e-12)
        assert_allclose(gas.temperature_ps(p, gas.entropy(p, T)), T, rtol=1e-12)


def test_flow_that_leaves_the_gas_range_is_retried_or_reported(holepattern_manual):
    """A gas that refuses a state is widened and retried, or the point fails alone."""
    seal = holepattern_manual
    speed = _rad(5000)
    expected = seal.solver.solve(speed)
    Narrow, NeverWide = _narrow_gases(seal.inlet_temperature - 1.0)
    constants = (seal.gas.gas_constant, seal.gas.gamma, seal.gas.sutherland_b)
    constants += (seal.gas.sutherland_s,)

    seal.solver.gas = Narrow(*constants)
    found = seal.solver.solve(speed)
    for name in COEFFICIENTS + ("kyy", "kyx", "cyy", "cyx", "mxx", "seal_leakage"):
        assert found[name] == expected[name], name
    assert np.array_equal(found["pressure"], expected["pressure"])

    seal.solver.gas = NeverWide(*constants)
    with pytest.warns(UserWarning, match="outside"):
        failed = seal.solver.solve(speed)
    for name in COEFFICIENTS + ("seal_leakage",):
        assert np.isnan(failed[name]), name


def test_table_widening_rules(heos):
    """A table rebuilt for a state outside it contains that state.

    The rules: a state below the pressure range lowers ``p_low`` by 0.9, one
    above it triples the excess of ``p_high`` over 1, a hotter state triples
    ``t_above``, a colder one ``t_below``, and an error without a state triples
    both temperature margins.
    """
    from ross.seals.gas_model import GasRangeError, TabulatedGas

    table = TabulatedGas.from_composition({"methane": 1.0}, 20e6, 300.0, 10e6)
    margins = table.margins
    p_band = 18e6
    cases = [
        (0.95 * table.p_min, 290.0, {"p_low": 0.9 * margins["p_low"]}),
        (1.0005 * table.p_max, 300.0, {"p_high": 1 + 3 * (margins["p_high"] - 1)}),
        (p_band, table.upper_temperature(p_band) + 10.0, {"t_above": 75.0}),
        (p_band, table.lower_temperature(p_band) - 3.0, {"t_below": 15.0}),
    ]
    for p, T, changed in cases:
        with pytest.raises(GasRangeError) as info:
            table.point(p, T)
        wide = table.widened(info.value)
        assert wide.margins == dict(margins, **changed), (p, T, wide.margins)
        assert wide.p_min <= p <= wide.p_max
        assert wide.lower_temperature(p) <= T <= wide.upper_temperature(p)
        wide.point(p, T)

    wide = table.widened(GasRangeError("no state"))
    assert wide.margins == dict(margins, t_above=75.0, t_below=15.0)


@pytest.mark.parametrize("outlet_pressure", [3e6, 4.5e6])
def test_real_gas_refuses_a_liquid_inlet(heos, outlet_pressure):
    """CO2 at 6 MPa and 280 K is a liquid (T_sat = 295 K, p below p_crit 7.38 MPa)."""
    with pytest.raises(ValueError, match="the inlet state .* not a single-phase gas"):
        HolePatternSeal(
            **dict(CHILDS_WADE, inlet_pressure=6e6),
            radial_clearance=CLEARANCE_020,
            gas_model="real",
            gas_composition={"co2": 1.0},
            inlet_temperature=280.0,
            outlet_pressure=outlet_pressure,
            speed=Q_([15200], "RPM"),
        )


AIR_COMPOSITION = {"nitrogen": 0.7812, "oxygen": 0.2096, "argon": 0.0092}

# AGA Report No. 8, Ekofisk gas (mole fractions)
EKOFISK = {
    "methane": 0.859,
    "nitrogen": 0.010,
    "co2": 0.015,
    "ethane": 0.085,
    "propane": 0.023,
    "isobutane": 0.0035,
    "butane": 0.0035,
    "isopentane": 0.0005,
    "pentane": 0.0005,
}


@pytest.mark.skipif(not REFPROP_AVAILABLE, reason="Requires REFPROP")
def test_real_gas_accepts_refprop_spurious_split():
    """REFPROP splits air (N2/O2/Ar) at 5 MPa, 290 K, far above its critical point.

    The free flash reports a two-phase state with a quality of 3e-7 and
    saturated densities 2.1e-3 apart, which is ccp's spurious-split criterion
    (within 1e-2). HEOS reports single phase there. The table must accept the
    state as a gas and hold the imposed root, which agrees with HEOS; the split
    density is 4.6e-4 off.
    """
    from CoolProp import CoolProp as coolprop

    from ross.seals.gas_model import TabulatedGas

    free = ccp.State(p=5e6, T=290.0, fluid=AIR_COMPOSITION, EOS="REFPROP", phase=False)
    assert 0.0 <= free.Q() <= 1.0
    rho_l = free.saturated_liquid_keyed_output(coolprop.iDmass)
    rho_v = free.saturated_vapor_keyed_output(coolprop.iDmass)
    # ccp 0.5.1 State._spurious_two_phase: saturated densities within 1e-2
    assert abs(rho_l - rho_v) <= 1e-2 * max(rho_l, rho_v)

    table = TabulatedGas.from_composition(
        AIR_COMPOSITION, 5e6, 290.0, 3e6, eos="REFPROP"
    )
    assert table.floor_raised is False
    heos = ccp.State(p=5e6, T=290.0, fluid=AIR_COMPOSITION, EOS="HEOS", phase=False)
    # imposed root against HEOS 1.4e-6 (observed); the split density is
    # 4.6e-4 off, so 1e-4 tells the stored root from the split
    rho = table.point(5e6, 290.0).rho
    assert_allclose(rho, heos.rho().m, rtol=1e-4)
    assert abs(rho / free.rho().m - 1) > 2e-4


@pytest.mark.skipif(not REFPROP_AVAILABLE, reason="Requires REFPROP")
def test_real_gas_refprop_refuses_an_ekofisk_split_that_heos_accepts():
    """A known limitation: REFPROP splits whose saturated densities differ by over 1 %.

    The cold edge of the Ekofisk table for 9 to 7 MPa at 324 K passes
    (8.06 MPa, 310.6 K), about 60 K above the cricondentherm. REFPROP's free
    flash reports a two-phase state there whose saturated densities differ by
    more than ccp's spurious-split criterion (1e-2), so the guard refuses the
    seal; HEOS calls the state single phase and builds the table.
    """
    from ross.seals.gas_model import TabulatedGas

    with pytest.raises(ValueError, match="reaches a liquid or two-phase state"):
        TabulatedGas.from_composition(EKOFISK, 9e6, 324.0, 7e6, eos="REFPROP")
    table = TabulatedGas.from_composition(EKOFISK, 9e6, 324.0, 7e6, eos="HEOS")
    assert table.floor_raised is False


def test_real_gas_table_floor_at_the_critical_pressure(heos):
    """Pure fluids whose isentrope passes the critical point build and solve.

    The floor of these tables sits at the critical pressure. A choked seal
    does not see its outlet pressure, so it gives the same result as a seal
    choked at a higher outlet pressure, whose table lies far from the critical
    point (same bounds and sources as the choked pair of N21).
    """
    from CoolProp.CoolProp import PropsSI

    cases = [
        ({"methane": 1.0}, "Methane", 50e6, 300.0, (5e6, 10e6)),
        ({"nitrogen": 1.0}, "Nitrogen", 30e6, 200.0, (3e6, 6e6)),
    ]
    for composition, name, inlet, temperature, outlets in cases:
        seals = [
            HolePatternSeal(
                **dict(CHILDS_WADE, inlet_pressure=inlet),
                radial_clearance=CLEARANCE_020,
                gas_model="real",
                gas_composition=composition,
                inlet_temperature=temperature,
                outlet_pressure=outlet,
                preswirl=0.2,
                speed=Q_([15200], "RPM"),
            )
            for outlet in outlets
        ]
        critical, far = seals
        p_crit = PropsSI("Pcrit", f"HEOS::{name}")
        # 12 bisections of [0.9 p_out, p_in]
        resolution = (inlet - 0.9 * outlets[0]) / 2**12
        assert p_crit <= critical.gas.p_min <= p_crit + resolution, name
        assert far.gas.floor_raised is False
        assert critical.choked == [True] and far.choked == [True]
        assert_allclose(critical.seal_leakage, far.seal_leakage, rtol=1e-6)
        for coefficient in ("kxx", "kxy", "cxx"):
            assert_allclose(
                getattr(critical, coefficient),
                getattr(far, coefficient),
                rtol=1e-4,
                err_msg=f"{name} {coefficient}",
            )


def test_real_gas_table_refusals_name_the_state(heos):
    """Refusals near the phase boundary are ValueErrors or NaN with a message.

    CO2 at 5 MPa and 288 K is a vapour 0.6 K above saturation, so its
    isentrope, 5 K colder, is not a gas at any pressure of the seal; the
    equation of state has metastable roots with cp < 0 there. CO2 from 8 to
    7.6 MPa at 310 K stays just above the critical pressure, where the spline
    table is not thermodynamically stable at some states of the flow.
    """
    from ross.seals.gas_model import TabulatedGas

    with pytest.raises(ValueError, match="single-phase"):
        TabulatedGas.from_composition({"co2": 1.0}, 5e6, 288.0, 2.5e6)

    with pytest.warns(UserWarning, match="not thermodynamically stable"):
        seal = HolePatternSeal(
            **dict(CHILDS_WADE, inlet_pressure=8e6),
            radial_clearance=CLEARANCE_020,
            gas_model="real",
            gas_composition={"co2": 1.0},
            outlet_pressure=7.6e6,
            inlet_temperature=310.0,
            preswirl=0.2,
            speed=Q_([15200], "RPM"),
        )
    for name in COEFFICIENTS + ("seal_leakage",):
        assert np.all(np.isnan(getattr(seal, name))), name
    assert seal.choked == [None]


def test_holepattern_save_load_round_trip(tmp_path, heos, methane):
    """Saved seals load with the same coefficients, without solving again."""
    speed = Q_([5000, 8000], "RPM").to("rad/s").m
    grid = HolePatternSeal(
        **dict(COMMON_PARAMS, speed=speed, nz=18),
        **AIR,
        frequency=[0.5 * speed[0], speed[1]],
    )
    file = tmp_path / "holepattern_grid.toml"
    grid.save(file)
    loaded = HolePatternSeal.load(file)
    assert isinstance(loaded, HolePatternSeal)
    assert loaded.gas_model == "ideal"
    assert_allclose(loaded.speed, grid.speed)
    assert_allclose(loaded.frequency, grid.frequency)
    for name in ("kxx", "cxx", "seal_leakage"):
        assert_allclose(np.array(getattr(loaded, name)), np.array(getattr(grid, name)))
    assert_allclose(
        loaded.K(frequency=500.0, speed=700.0), grid.K(frequency=500.0, speed=700.0)
    )

    real = methane["real"]
    file = tmp_path / "holepattern_real.toml"
    real.save(file)
    loaded = HolePatternSeal.load(file)
    assert loaded.gas_model == "real"
    assert loaded.gas is None
    for name in COEFFICIENTS + ("seal_leakage",):
        assert_allclose(getattr(loaded, name), getattr(real, name), err_msg=name)


def test_solver_pickles(holepattern_manual, methane):
    """The solver crosses a process boundary, as the pool requires."""
    for seal, speed in (
        (holepattern_manual, _rad(5000)),
        (methane["real"], _rad(15200)),
    ):
        copy = pickle.loads(pickle.dumps(seal.solver))
        assert copy.solve(speed)["kxx"] == seal.solver.solve(speed)["kxx"]


def test_zero_frequency_damping_is_the_limit(holepattern_manual):
    """C(Omega) is even and continuous: at Omega = 0 it is the limit, not zero."""
    speed = _rad(5000)
    solver = holepattern_manual.solver
    at_zero, near_zero = solver.solve(speed, 0.0), solver.solve(speed, 1e-4 * speed)
    # C(Omega) - C(0) is of order (1e-4)^2
    for name in ("cxx", "cxy"):
        assert_allclose(at_zero[name], near_zero[name], rtol=1e-6, err_msg=name)


def test_real_gas_table_floor_keeps_the_inlet_isentrope_single_phase(heos):
    """The table floor sits where the inlet isentrope, 5 K colder, meets saturation.

    The reference curves come from CoolProp's own (P, S) and (P, Q) flashes,
    not from the imposed-root Newton of the table code. A choked seal does
    not see its outlet pressure, so the seal with a raised floor and the one
    without give the same result to the interpolation error of their tables.
    """
    from CoolProp.CoolProp import PropsSI

    from ross.seals.gas_model import TabulatedGas

    table = TabulatedGas.from_composition({"methane": 1.0}, 20e6, 300.0, 1e6)
    assert table.floor_raised is True
    assert table.p_min > 0.9e6
    s_in = PropsSI("S", "P", 20e6, "T", 300.0, "HEOS::Methane")
    edge = PropsSI("T", "P", table.p_min, "S", s_in, "HEOS::Methane") - 5.0
    saturation = PropsSI("T", "P", table.p_min, "Q", 1, "HEOS::Methane")
    # bisection resolution 4.7 kPa times about 7 K/MPa is 0.03 K (observed 0.013 K)
    assert 0.0 < edge - saturation < 0.1, (table.p_min, edge, saturation)

    seals = {
        outlet: HolePatternSeal(
            **dict(METHANE, outlet_pressure=outlet), gas_model="real"
        )
        for outlet in (1e6, 4e6)
    }
    low, high = seals[1e6], seals[4e6]
    assert low.choked == [True] and high.choked == [True]
    assert low.gas.floor_raised is True
    assert high.gas.floor_raised is False
    # interpolation error of two different tables: the leakage depends on the
    # tabulated values (observed 3.7e-8), the coefficients also on cp and the
    # sound speed, which N12 bounds at 1e-4 (observed 3.8e-6; a constant-Mach
    # exit row instead of the sonic-exit row gives 1.8e-4)
    assert_allclose(low.seal_leakage, high.seal_leakage, rtol=1e-6)
    for name in ("kxx", "kxy", "cxx"):
        assert_allclose(
            getattr(low, name), getattr(high, name), rtol=1e-4, err_msg=name
        )


def test_real_gas_seal_that_expands_into_the_two_phase_region_is_refused(heos):
    """The CO2 isentrope from 10 MPa, 330 K passes the critical point on the liquid side.

    Below the critical pressure the expansion meets the saturation curve, so
    the floor is the critical pressure, and a seal whose flow needs lower
    pressures fails with a message.
    """
    from CoolProp.CoolProp import PropsSI

    from ross.seals.gas_model import TabulatedGas

    table = TabulatedGas.from_composition({"co2": 1.0}, 10e6, 330.0, 2e6)
    p_crit = PropsSI("Pcrit", "HEOS::CO2")
    assert table.floor_raised is True
    # bisection resolution 2.0 kPa, 2.7e-4 of p_crit
    assert p_crit <= table.p_min <= p_crit * (1 + 1e-3), (table.p_min, p_crit)

    with pytest.warns(UserWarning, match="single-phase"):
        seal = HolePatternSeal(
            **dict(CHILDS_WADE, inlet_pressure=10e6),
            radial_clearance=CLEARANCE_020,
            gas_model="real",
            gas_composition={"co2": 1.0},
            outlet_pressure=2e6,
            inlet_temperature=330.0,
            preswirl=0.2,
            speed=Q_([15200], "RPM"),
        )
    for name in COEFFICIENTS + ("seal_leakage",):
        assert np.all(np.isnan(getattr(seal, name))), name
    assert seal.choked == [None]


def _co2_low_pressure_seal():
    """A CO2 seal below the triple-point pressure (0.518 MPa), not solved."""
    return _unsolved(
        **dict(CHILDS_WADE, **AIR, inlet_pressure=0.3e6),
        radial_clearance=CLEARANCE_020,
        outlet_pressure=0.2e6,
        inlet_temperature=300.0,
        preswirl=0.2,
        speed=Q_([15000], "RPM"),
    )


def test_real_gas_below_the_triple_point_pressure(heos):
    """Below the triple-point pressure a pure gas borders the solid.

    The vapour-liquid line ends at the triple point, so the phase test uses
    the triple-point temperature there; the sublimation temperature is lower,
    so this is conservative. CO2 from 0.3 to 0.2 MPa at 300 K is a gas
    (triple point 216.6 K, 0.518 MPa) and builds. The isentrope from 1 MPa,
    300 K, 5 K colder, reaches the triple-point temperature near 0.28 MPa, so
    the table floor is raised there; before, HEOS extrapolated the
    vapour-liquid line and the cold edge reached 196.6 K at 0.195 MPa, below
    the sublimation temperature.
    """
    from CoolProp.CoolProp import PropsSI

    from ross.seals.gas_model import TabulatedGas

    T_triple = PropsSI("Ttriple", "HEOS::CO2")
    table = TabulatedGas.from_composition({"co2": 1.0}, 0.3e6, 300.0, 0.2e6)
    assert table.floor_raised is False
    assert table.p_min == 0.9 * 0.2e6

    table = TabulatedGas.from_composition({"co2": 1.0}, 1e6, 300.0, 0.2e6)
    assert table.floor_raised is True
    s_in = PropsSI("S", "P", 1e6, "T", 300.0, "HEOS::CO2")
    edge = PropsSI("T", "P", table.p_min, "S", s_in, "HEOS::CO2") - 5.0
    # bisection resolution 200 Pa times the isentrope slope of about 1.5e-4 K/Pa
    # is 0.03 K; observed +0.009 K
    assert 0.0 <= edge - T_triple < 0.1, edge - T_triple
    assert np.all(table.lower > T_triple)


@pytest.mark.skipif(not REFPROP_AVAILABLE, reason="Requires REFPROP")
def test_real_gas_below_the_triple_point_pressure_refprop():
    """REFPROP builds and solves the CO2 seal below the triple-point pressure.

    REFPROP's saturation flash raises below the triple-point pressure; that
    used to count as not single phase and refused the inlet. Both backends
    implement the same reference equation of state for CO2, so the seal
    agrees with HEOS (observed 1e-9).
    """
    from ross.seals.gas_model import TabulatedGas

    speed = _rad(15000)
    results = []
    for eos in ("REFPROP", "HEOS"):
        seal = _co2_low_pressure_seal()
        seal.solver.gas = TabulatedGas.from_composition(
            {"co2": 1.0}, 0.3e6, 300.0, 0.2e6, eos=eos
        )
        results.append(seal.solver.solve(speed))
    refprop, heos = results
    for name in COEFFICIENTS + ("seal_leakage",):
        assert np.isfinite(refprop[name]), name
        assert_allclose(refprop[name], heos[name], rtol=1e-6, err_msg=name)


@pytest.mark.skipif(not REFPROP_AVAILABLE, reason="Requires REFPROP")
def test_real_gas_table_above_the_critical_pressure_holds_the_stable_root():
    """Pure-fluid nodes above p_crit and below T_crit hold the stable density.

    The floor of the ethane table for 20 to 4 MPa at 350 K is just above the
    critical pressure (4.872 MPa), and its cold edge is below the critical
    temperature (305.3 K). There REFPROP's root with the "supercritical_gas"
    phase imposed is the vapour-like one (151 against 322 kg/m^3, 53 % off at
    a node); the table fills pure fluids by free flash. HEOS implements the
    same reference equation of state (observed 3e-15 at these nodes).
    """
    from CoolProp.CoolProp import PropsSI

    from ross.seals.gas_model import TabulatedGas

    T_crit = PropsSI("Tcrit", "HEOS::Ethane")
    p_crit = PropsSI("Pcrit", "HEOS::Ethane")
    table = TabulatedGas.from_composition(
        {"ethane": 1.0}, 20e6, 350.0, 4e6, eos="REFPROP"
    )
    assert table.p_min >= p_crit
    nodes = [
        (float(p), float(lower + offset))
        for p, lower in zip(table.pressure, table.lower, strict=True)
        for offset in table.offset
        if lower + offset < T_crit
    ]
    assert len(nodes) >= 2
    for p, T in nodes:
        reference = PropsSI("D", "P", p, "T", T, "HEOS::Ethane")
        assert_allclose(table.point(p, T).rho, reference, rtol=1e-6, err_msg=(p, T))


def test_trial_that_leaves_the_gas_range_inside_the_outlet_bracket_widens(
    holepattern_manual, monkeypatch
):
    """A Brent trial that leaves the gas range widens the gas like any other.

    The injected gas refuses every state (side "below") once the Brent search
    of the outlet pressure starts, and widens to the plain perfect gas. The
    retry must give exactly the result of the perfect gas; before, the
    failure inside the bracket was a plain RuntimeError and the point NaN.
    """
    import ross.seals.holepattern_seal as module
    from ross.seals.gas_model import GasRangeError, SutherlandGas

    seal = holepattern_manual
    speed = _rad(5000)
    expected = seal.solver.solve(speed)

    class RefusesInBracket(SutherlandGas):
        active = False

        def point(self, p, T):
            if self.active:
                raise GasRangeError(
                    f"state p = {p:.6g} Pa, T = {T:.6g} K is outside the test gas",
                    p,
                    T,
                    "below",
                )
            return super().point(p, T)

        def widened(self, error):
            return SutherlandGas(
                self.gas_constant, self.gamma, self.sutherland_b, self.sutherland_s
            )

    gas = RefusesInBracket(
        seal.gas.gas_constant,
        seal.gas.gamma,
        seal.gas.sutherland_b,
        seal.gas.sutherland_s,
    )
    brentq = module.brentq

    def outlet_bracket_activates(function, *args, **kwargs):
        if function.__name__ == "residual":
            gas.active = True
        return brentq(function, *args, **kwargs)

    monkeypatch.setattr(module, "brentq", outlet_bracket_activates)
    seal.solver.gas = gas
    found = seal.solver.solve(speed)
    assert gas.active, "the outlet search did not reach its Brent bracket"
    for name in COEFFICIENTS + ("kyy", "kyx", "cyy", "cyx", "mxx", "seal_leakage"):
        assert found[name] == expected[name], name
    assert np.array_equal(found["pressure"], expected["pressure"])


def _failing_inputs(rpm):
    """COMMON with a Sutherland pole above the inlet temperature: every speed fails."""
    return dict(
        COMMON_PARAMS, **dict(MANUAL_PARAMS, sutherland_s=-400.0), speed=Q_(rpm, "RPM")
    )


def test_failed_speeds_warn_and_a_pchip_table_refuses_them():
    """A failed speed gives NaN with a warning; three or more speeds cannot hold NaN.

    The pchip interpolation of a table of three or more speeds needs finite
    values, so the element raises a ValueError that names the failed speeds
    and the first error instead of a bare interpolation error.
    """
    with pytest.warns(UserWarning, match="no positive viscosity"):
        seal = HolePatternSeal(**_failing_inputs([4000, 5000]))
    assert np.all(np.isnan(seal.kxx)) and seal.choked == [None, None]

    with pytest.warns(UserWarning, match="no positive viscosity"):
        with pytest.raises(ValueError, match="failed speeds") as info:
            HolePatternSeal(**_failing_inputs([3000, 4000, 5000]))
    assert "no positive viscosity" in str(info.value)
    assert f"{_rad(3000)!r}" in str(info.value)


def test_failed_speeds_of_a_pool_run_warn_in_the_caller():
    """Warnings raised in pool workers never reach the caller; the caller re-emits them."""
    import warnings

    seal = _unsolved(**_failing_inputs([5000]))
    speeds = [_rad(4000), _rad(5000)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = seal.solver.solve_grid(speeds, [_rad(5000)], parallel_threshold=1)
    messages = [str(w.message) for w in caught if "hole-pattern" in str(w.message)]
    assert len(messages) == len(speeds), messages
    assert all("no positive viscosity" in message for message in messages)
    assert all(np.isnan(row[0]["kxx"]) for row in rows)


def test_shear_blasius_and_moody_exact_formulas():
    """Verify HolePatternSolver.shear() against analytical Fanning formulas."""
    from ross.seals.holepattern_seal import (
        MOODY_FRICTION_COEFFICIENT,
        MOODY_ROUGHNESS_SCALE,
        MOODY_VISCOSITY_SCALE,
    )

    h, rho, mu, u, w, surface_speed = 2.0e-4, 40.0, 1.8e-5, 120.0, 60.0, 110.0
    us = np.hypot(u, w)
    w_rel = w - surface_speed
    ur = np.hypot(u, w_rel)

    ns, ms = 0.0785, -0.1101
    nr, mr = 0.0586, -0.217
    scale = 1.35
    seal_blasius = _unsolved(
        **FIG4,
        friction_model="blasius",
        stator_blasius=(ns, ms),
        rotor_blasius=(nr, mr),
        stator_friction_scale=scale,
    )
    tx, tt, trt = seal_blasius.solver.shear(h, rho, mu, u, w, surface_speed)
    re_s = 2.0 * rho * us * h / mu
    re_r = 2.0 * rho * ur * h / mu
    stator_ref = 0.5 * rho * us * ns * (re_s**ms) * scale
    rotor_ref = 0.5 * rho * ur * nr * (re_r**mr)
    assert_allclose(tx, u * (stator_ref + rotor_ref), rtol=1e-14)
    assert_allclose(tt, w * stator_ref + w_rel * rotor_ref, rtol=1e-14)
    assert_allclose(trt, w_rel * rotor_ref, rtol=1e-14)
    assert seal_blasius.solver.shear(h, rho, mu, 0.0, 0.0, 0.0) == (0.0, 0.0, 0.0)

    er, es, m_scale = 2.0e-3, 1.5e-2, 2.5
    seal_moody = _unsolved(
        **dict(FIG4, relative_roughness=er),
        friction_model="moody",
        stator_relative_roughness=es,
        stator_friction_scale=m_scale,
    )
    for local_h in (seal_moody.radial_clearance, h):
        tx_m, tt_m, trt_m = seal_moody.solver.shear(
            local_h, rho, mu, u, w, surface_speed
        )
        viscous = MOODY_VISCOSITY_SCALE * mu / (rho * local_h)
        ratio = seal_moody.radial_clearance / local_h
        fs = MOODY_FRICTION_COEFFICIENT * (
            1.0 + (MOODY_ROUGHNESS_SCALE * es * ratio + viscous / us) ** (1.0 / 3.0)
        )
        fr = MOODY_FRICTION_COEFFICIENT * (
            1.0 + (MOODY_ROUGHNESS_SCALE * er * ratio + viscous / ur) ** (1.0 / 3.0)
        )
        s_ref = 0.5 * rho * us * fs * m_scale
        r_ref = 0.5 * rho * ur * fr
        assert_allclose(tx_m, u * (s_ref + r_ref), rtol=1e-14)
        assert_allclose(tt_m, w * s_ref + w_rel * r_ref, rtol=1e-14)
        assert_allclose(trt_m, w_rel * r_ref, rtol=1e-14)

    # Symmetry check: identical smooth walls at zero shaft speed share axial shear equally.
    smooth_moody = _unsolved(**FIG4, friction_model="moody")
    tx_s, tt_s, trt_s = smooth_moody.solver.shear(h, rho, mu, u, 0.0, 0.0)
    f_smooth = MOODY_FRICTION_COEFFICIENT * (1.0 + (viscous / u) ** (1.0 / 3.0))
    assert_allclose(tx_s, 2.0 * (0.5 * rho * u * u * f_smooth), rtol=1e-14)
    assert tt_s == 0.0 and trt_s == 0.0


def test_moody_stator_roughness_and_scale_reduce_leakage():
    """Higher Moody stator roughness or scale reduces leakage monotonically."""
    quarter = HolePatternSeal(
        **FIG4, friction_model="moody", stator_friction_scale=0.25
    )
    smooth = HolePatternSeal(**FIG4, friction_model="moody")
    rough = HolePatternSeal(
        **FIG4, friction_model="moody", stator_relative_roughness=0.05
    )
    scaled = HolePatternSeal(**FIG4, friction_model="moody", stator_friction_scale=4.0)
    assert quarter.seal_leakage[0] > smooth.seal_leakage[0] > rough.seal_leakage[0]
    assert smooth.seal_leakage[0] > scaled.seal_leakage[0]


def test_childs_wade_blasius_validation():
    """Validate Blasius friction against Childs & Wade (2004), Table 5, Fig. 4 and Table 6.

    Reference: D. W. Childs and J. Wade, ASME J. Tribol. 126(2):326-333 (2004).
    Eq. (8) gives the published Blasius parameters: rotor (0.0586, -0.217),
    stator (0.0785, -0.1101).
    """
    # Table 5 leakage for 0.20 mm clearance across all three speeds (rpm, T_in C, measured kg/s)
    table5_020 = [
        (10200.0, 17.44, 0.436),
        (15200.0, 19.94, 0.429),
        (20200.0, 19.06, 0.409),
    ]
    for rpm, t_c, measured in table5_020:
        seal = HolePatternSeal(
            **dict(
                FIG4,
                inlet_temperature=t_c + 273.15,
                speed=Q_([rpm], "RPM"),
            ),
            stator_blasius=(0.0785, -0.1101),
            rotor_blasius=(0.0586, -0.217),
        )
        assert seal.friction_model == "blasius"
        assert_allclose(seal.seal_leakage[0], measured, rtol=0.10, err_msg=f"{rpm} rpm")

    # Fig. 4 frequency-dependent k (MN/m) and C (kN s/m) and Table 6 Ceff crossover (95 Hz)
    read_k = [
        (27.9, 21.17e6),
        (92.9, 16.89e6),
        (145.0, 13.47e6),
        (209.7, 10.05e6),
        (284.0, 8.10e6),
    ]
    read_c = [
        (28.6, 32.80e3),
        (91.8, 27.31e3),
        (145.0, 21.45e3),
        (210.8, 16.84e3),
        (285.4, 12.17e3),
    ]
    freqs_hz = np.arange(20.0, 301.0, 5.0)
    seal = HolePatternSeal(
        **FIG4,
        frequency=2.0 * np.pi * freqs_hz,
        stator_blasius=(0.0785, -0.1101),
        rotor_blasius=(0.0586, -0.217),
    )
    kxx = np.asarray(seal.kxx)[0]
    kxy = np.asarray(seal.kxy)[0]
    cxx = np.asarray(seal.cxx)[0]

    assert np.all(np.diff(kxx) > 0)
    assert np.all(np.diff(kxy) < 0)
    assert np.all(np.diff(cxx) < 0)

    for f_hz, k_meas in read_k:
        assert_allclose(np.interp(f_hz, freqs_hz, kxy), k_meas, rtol=0.15)
    for f_hz, c_meas in read_c:
        assert_allclose(np.interp(f_hz, freqs_hz, cxx), c_meas, rtol=0.20)

    # Table 6: measured Ceff crossover at 20,200 rpm, preswirl 0.598 is 95 Hz (+/- 5 Hz)
    ceff = cxx - kxy / (2.0 * np.pi * freqs_hz)
    idx = int(np.where((ceff[:-1] < 0.0) & (ceff[1:] >= 0.0))[0][0])
    crossover_hz = freqs_hz[idx] + (-ceff[idx]) * (
        freqs_hz[idx + 1] - freqs_hz[idx]
    ) / (ceff[idx + 1] - ceff[idx])
    assert abs(crossover_hz - 95.0) < 10.0, crossover_hz


def test_estimate_hole_pattern_blasius_exact_and_log_f_interpolation():
    """Verify exact table recovery, log-f interpolation bounds, units, and warnings."""
    from ross.seals.holepattern_seal import (
        BLASIUS_LITERATURE_DATA,
        DEFAULT_ROTOR_BLASIUS,
        estimate_hole_pattern_blasius,
    )

    for entry in BLASIUS_LITERATURE_DATA:
        ns, ms = estimate_hole_pattern_blasius(
            hole_diameter=entry["hole_diameter"],
            hole_depth=entry["hole_depth"],
            hole_area_ratio=entry["hole_area_ratio"],
            radial_clearance=entry["radial_clearance"],
        )
        assert_allclose(ns, entry["ns"], rtol=1e-12, err_msg=entry["source"])
        assert_allclose(ms, entry["ms"], rtol=1e-12, err_msg=entry["source"])

    ns_q, ms_q = estimate_hole_pattern_blasius(
        hole_diameter=Q_(3.18, "mm"),
        hole_depth=Q_(3.30, "mm"),
        hole_area_ratio=Q_(0.684, "dimensionless"),
        radial_clearance=Q_(0.20, "mm"),
    )
    assert_allclose((ns_q, ms_q), (0.0785, -0.1101), rtol=1e-12)

    assert (
        estimate_hole_pattern_blasius(3.18e-3, 0.0, 0.684, 0.20e-3)
        == DEFAULT_ROTOR_BLASIUS
    )
    assert (
        estimate_hole_pattern_blasius(3.18e-3, 3.30e-3, 0.0, 0.20e-3)
        == DEFAULT_ROTOR_BLASIUS
    )

    re_grid = np.geomspace(1.0e4, 1.0e5, 25)
    f_table = np.array(
        [e["ns"] * (re_grid ** e["ms"]) for e in BLASIUS_LITERATURE_DATA]
    )
    f_min, f_max = f_table.min(axis=0), f_table.max(axis=0)

    mid_geoms = [
        (3.18e-3, 2.0e-3, 0.50, 0.25e-3),
        (5.0e-3, 2.5e-3, 0.45, 0.30e-3),
        (1.59e-3, 2.03e-3, 0.43, 0.203e-3),
    ]
    for d, hd, gamma, cr in mid_geoms:
        ns, ms = estimate_hole_pattern_blasius(d, hd, gamma, cr)
        f_interp = ns * (re_grid**ms)
        assert np.all(
            (f_interp >= f_min * (1 - 1e-12)) & (f_interp <= f_max * (1 + 1e-12))
        )

    # Naive linear interpolation of (ns, ms) between Childs & Wade and Childs & Kim
    # overshoots both tabulated friction factors at Re = 1e5.
    e_cw, e_ck = BLASIUS_LITERATURE_DATA[0], BLASIUS_LITERATURE_DATA[2]
    f_cw = e_cw["ns"] * (1.0e5 ** e_cw["ms"])
    f_ck = e_ck["ns"] * (1.0e5 ** e_ck["ms"])
    f_naive = (0.5 * (e_cw["ns"] + e_ck["ns"])) * (
        1.0e5 ** (0.5 * (e_cw["ms"] + e_ck["ms"]))
    )
    assert f_naive > max(f_cw, f_ck)

    oob_cases = [
        (3.18e-3, 3.30e-3, 0.95, 0.20e-3, "hole_area_ratio"),
        (1.59e-3, 4.00e-3, 0.50, 0.20e-3, "hole_depth/hole_diameter"),
        (15.0e-3, 3.00e-3, 0.50, 0.10e-3, "radial_clearance/hole_diameter"),
    ]
    for d, hd, gamma, cr, pattern in oob_cases:
        with pytest.warns(UserWarning, match=pattern):
            ns, ms = estimate_hole_pattern_blasius(d, hd, gamma, cr)
        f_clamped = ns * (re_grid**ms)
        assert np.all(
            (f_clamped >= f_min * (1 - 1e-12)) & (f_clamped <= f_max * (1 + 1e-12))
        )

    for bad in (
        (0.0, 3.3e-3, 0.684, 0.2e-3),
        (3.18e-3, -1.0e-3, 0.684, 0.2e-3),
        (3.18e-3, 3.3e-3, 1.2, 0.2e-3),
        (3.18e-3, 3.3e-3, 0.684, -0.1e-3),
    ):
        with pytest.raises(ValueError):
            estimate_hole_pattern_blasius(*bad)


def _without_legacy_cells(inputs):
    """Strip legacy cell/roughness keys when supplying explicit hole geometry."""
    return {
        k: v
        for k, v in inputs.items()
        if k not in ("cell_length", "cell_width", "cell_depth", "relative_roughness")
    }


def test_hole_pattern_geometry_auto_lookup_in_seal():
    """Hole-pattern geometric inputs auto-compute cell_depth and resolve Blasius."""
    seal = HolePatternSeal(
        **_without_legacy_cells(FIG4),
        hole_diameter=Q_(3.18, "mm"),
        hole_depth=Q_(3.30, "mm"),
        hole_area_ratio=0.684,
    )
    assert seal.friction_model == "blasius"
    assert_allclose(seal.cell_depth, 3.30e-3 * 0.684, rtol=1e-12)
    assert_allclose(seal.stator_blasius, (0.0785, -0.1101), rtol=1e-2)
    assert seal.rotor_blasius == (0.0586, -0.217)
    assert_allclose(seal.seal_leakage[0], 0.409, rtol=0.05)

    seal_010 = HolePatternSeal(
        **_without_legacy_cells(FIG6),
        hole_diameter=3.18e-3,
        hole_depth=3.30e-3,
        hole_area_ratio=0.684,
    )
    f_020 = seal.stator_blasius[0] * (1.0e5 ** seal.stator_blasius[1])
    f_010 = seal_010.stator_blasius[0] * (1.0e5 ** seal_010.stator_blasius[1])
    assert f_010 < f_020


@pytest.mark.parametrize("gas_name", ["air", "methane"])
def test_blasius_static_stiffness_and_conservation(heos, gas_name):
    """Static perturbation self-consistency and integral conservation under Blasius."""
    radius = 1e5
    if gas_name == "air":
        inputs = dict(
            FIG4,
            stator_blasius=(0.0785, -0.1101),
            rotor_blasius=(0.0586, -0.217),
        )
    else:
        inputs = dict(
            METHANE,
            gas_model="real",
            stator_blasius=(0.0785, -0.1101),
            rotor_blasius=(0.0586, -0.217),
        )
    speed = 110.0 / radius

    phys_seal = HolePatternSeal(**inputs)
    phys_speed = float(np.atleast_1d(phys_seal.speed)[0])
    residuals = _conservation_residuals(phys_seal, phys_speed)
    assert residuals["mass"] < 1e-12, residuals
    # Simpson quadrature + RK4 error under steep rough-stator inlet swirl decay
    # (observed 1.7e-6 at nz=80, decaying as O(dz^4) to 1.1e-7 at nz=160)
    for name in ("momentum", "total_enthalpy", "swirl"):
        assert abs(residuals[name]) < 1e-5, (name, residuals)

    large_r = dict(inputs, shaft_diameter=2.0 * radius, speed=[speed])
    error = {nz: _static_stiffness_error(large_r, speed, nz) for nz in (40, 80)}
    assert error[80] < 1e-3, error
    assert error[80] < 0.4 * error[40], error


def test_from_leakage_calibration_blasius_moody_and_real_gas(heos):
    """Calibrate stator friction to match a target leakage in Blasius, Moody, and real gas."""
    cal_010 = HolePatternSeal.from_leakage(
        target_leakage=Q_(0.175, "kg/s"),
        **FIG6,
        stator_blasius=(0.0785, -0.1101),
    )
    assert cal_010.friction_model == "blasius"
    assert_allclose(cal_010.seal_leakage[0], 0.175, rtol=1e-5)
    assert cal_010.stator_blasius[1] == -0.1101
    assert cal_010.stator_blasius[0] < 0.0785

    freqs_hz = np.arange(30.0, 201.0, 10.0)
    cal_020 = HolePatternSeal.from_leakage(
        target_leakage=0.409,
        **FIG4,
        frequency=2.0 * np.pi * freqs_hz,
    )
    assert_allclose(cal_020.seal_leakage[0], 0.409, rtol=1e-5)
    kxy = np.asarray(cal_020.kxy)[0]
    cxx = np.asarray(cal_020.cxx)[0]
    ceff = cxx - kxy / (2.0 * np.pi * freqs_hz)
    idx = int(np.where((ceff[:-1] < 0.0) & (ceff[1:] >= 0.0))[0][0])
    crossover_hz = freqs_hz[idx] + (-ceff[idx]) * (
        freqs_hz[idx + 1] - freqs_hz[idx]
    ) / (ceff[idx + 1] - ceff[idx])
    assert abs(crossover_hz - 95.0) < 10.0, crossover_hz

    cal_moody = HolePatternSeal.from_leakage(
        target_leakage=0.409,
        friction_model="moody",
        **FIG4,
    )
    assert cal_moody.friction_model == "moody"
    assert cal_moody.stator_friction_scale > 1.0
    assert_allclose(cal_moody.seal_leakage[0], 0.409, rtol=1e-5)

    ref_methane = HolePatternSeal(
        **METHANE,
        gas_model="real",
        stator_blasius=(0.0785, -0.1101),
    )
    target_real = 0.90 * ref_methane.seal_leakage[0]
    cal_real = HolePatternSeal.from_leakage(
        target_leakage=target_real,
        **METHANE,
        gas_model="real",
        stator_blasius=(0.0785, -0.1101),
    )
    assert cal_real.gas_model == "real"
    assert_allclose(cal_real.seal_leakage[0], target_real, rtol=1e-5)
    assert cal_real.stator_blasius[0] > 0.0785

    with pytest.raises(ValueError, match="could not be bracketed"):
        HolePatternSeal.from_leakage(
            target_leakage=10.0,
            **FIG4,
            scale_bounds=(0.5, 2.0),
        )


def test_blasius_save_load_pickle_and_validation(tmp_path):
    """Save/load round-trip, pickling, backwards compatibility, and error checks."""
    base = _without_legacy_cells(FIG4)
    seal = HolePatternSeal(
        **base,
        hole_diameter=3.18e-3,
        hole_depth=3.30e-3,
        hole_area_ratio=0.684,
        nz=20,
    )
    file = tmp_path / "holepattern_blasius.toml"
    seal.save(file)
    loaded = HolePatternSeal.load(file)
    assert isinstance(loaded, HolePatternSeal)
    assert loaded.friction_model == "blasius"
    assert_allclose(loaded.stator_blasius, seal.stator_blasius)
    assert_allclose(loaded.rotor_blasius, seal.rotor_blasius)
    assert_allclose(loaded.hole_diameter, 3.18e-3)
    assert_allclose(loaded.hole_depth, 3.30e-3)
    assert_allclose(loaded.hole_area_ratio, 0.684)
    assert_allclose(loaded.kxx, seal.kxx)
    assert_allclose(loaded.seal_leakage, seal.seal_leakage)

    speed = _rad(20200)
    copied = pickle.loads(pickle.dumps(seal.solver))
    assert copied.solve(speed)["kxx"] == seal.solver.solve(speed)["kxx"]

    moody = HolePatternSeal(
        **dict(COMMON_PARAMS, nz=20),
        **MANUAL_PARAMS,
        stator_relative_roughness=0.02,
        stator_friction_scale=1.5,
    )
    file_m = tmp_path / "holepattern_moody.toml"
    moody.save(file_m)
    loaded_m = HolePatternSeal.load(file_m)
    assert isinstance(loaded_m, HolePatternSeal)
    assert loaded_m.friction_model == "moody"
    assert loaded_m.stator_blasius is None
    assert loaded_m.stator_relative_roughness == 0.02
    assert loaded_m.stator_friction_scale == 1.5

    with pytest.warns(UserWarning, match="Childs & Wade"):
        fallback = _unsolved(**FIG4, friction_model="blasius")
    assert fallback.stator_blasius == (0.0785, -0.1101)

    with pytest.raises(ValueError, match="Invalid friction_model"):
        _unsolved(**FIG4, friction_model="darcy")
    with pytest.raises(ValueError, match="cannot be used with friction_model='moody'"):
        _unsolved(**FIG4, friction_model="moody", stator_blasius=(0.0785, -0.1101))
    with pytest.raises(ValueError, match="stator_relative_roughness"):
        _unsolved(**FIG4, friction_model="blasius", stator_relative_roughness=0.01)
    with pytest.raises(ValueError, match="must be positive"):
        _unsolved(**FIG4, stator_blasius=(-0.05, -0.1))
    with pytest.raises(ValueError, match="stator_friction_scale"):
        _unsolved(**FIG4, stator_friction_scale=0.0)
    with pytest.raises(TypeError, match="cell_depth"):
        HolePatternSeal(**base, kxx=0.0, cxx=0.0)


def _without_clearance(inputs):
    return {k: v for k, v in inputs.items() if k != "radial_clearance"}


@pytest.mark.parametrize("friction_model", ["blasius", "moody"])
def test_taper_zero_regression(friction_model):
    """inlet_clearance == outlet_clearance == H matches uniform radial_clearance == H."""
    h = FIG4["radial_clearance"]
    freqs = 2.0 * np.pi * np.array([40.0, 140.0, 260.0])
    extra = (
        {"stator_blasius": (0.0785, -0.1101), "rotor_blasius": (0.0586, -0.217)}
        if friction_model == "blasius"
        else {
            "friction_model": "moody",
            "relative_roughness": 2.0e-3,
            "stator_relative_roughness": 1.0e-2,
        }
    )
    uniform = HolePatternSeal(**{**FIG4, **extra}, frequency=freqs)
    zero_taper = HolePatternSeal(
        **{**_without_clearance(FIG4), **extra},
        inlet_clearance=h,
        outlet_clearance=h,
        frequency=freqs,
    )
    assert zero_taper.radial_clearance == h
    assert zero_taper.inlet_clearance == h
    assert zero_taper.outlet_clearance == h
    assert zero_taper.solver.taper_slope == 0.0
    # identical code path: machine-precision equality
    assert_allclose(zero_taper.seal_leakage, uniform.seal_leakage, rtol=1e-14)
    assert_allclose(zero_taper.p[0], uniform.p[0], rtol=1e-14)
    for name in COEFFICIENTS:
        assert_allclose(
            getattr(zero_taper, name),
            getattr(uniform, name),
            rtol=1e-13,
            err_msg=name,
        )


@pytest.mark.parametrize(
    "case, h_in_factor, h_out_factor",
    [
        ("blasius", 1.25, 0.75),
        ("blasius", 0.75, 1.25),
        ("moody", 1.25, 0.75),
        ("moody", 0.75, 1.25),
        ("real_methane", 1.20, 0.80),
        ("real_methane", 0.80, 1.20),
    ],
)
def test_taper_conservation_invariants(heos, case, h_in_factor, h_out_factor):
    """Tapered lands conserve mass, axial momentum, swirl, and total enthalpy."""
    if case == "real_methane":
        base_inputs = _without_clearance(METHANE)
        h_mean = METHANE["radial_clearance"]
        extra = {"gas_model": "real", "stator_blasius": (0.0785, -0.1101)}
        speed = _rad(15200)
    elif case == "blasius":
        base_inputs = _without_clearance(FIG4)
        h_mean = FIG4["radial_clearance"]
        extra = {"stator_blasius": (0.0785, -0.1101)}
        speed = _rad(20200)
    else:
        base_inputs = _without_clearance(FIG4)
        h_mean = FIG4["radial_clearance"]
        extra = {
            "friction_model": "moody",
            "relative_roughness": 2.0e-3,
            "stator_relative_roughness": 1.0e-2,
        }
        speed = _rad(20200)

    h_in = h_in_factor * h_mean
    h_out = h_out_factor * h_mean
    seal = HolePatternSeal(
        **{**base_inputs, **extra},
        inlet_clearance=h_in,
        outlet_clearance=h_out,
    )
    base = seal.solver.base_state(speed)
    assert base.clearance[0] == pytest.approx(h_in, rel=1e-14)
    assert base.clearance[-1] == pytest.approx(h_out, rel=1e-14)

    residuals = _conservation_residuals(seal, speed)
    # u = q_m / (rho * H_0(z)) by construction
    assert residuals["mass"] < 1e-12, residuals
    # Simpson quadrature + RK4 error along tapered rough-stator land
    for name in ("momentum", "total_enthalpy", "swirl"):
        assert abs(residuals[name]) < 1e-5, (case, h_in_factor, name, residuals)


@pytest.mark.parametrize(
    "h_in, h_out, p_out",
    [
        (0.30e-3, 0.20e-3, 4.0e5),
        (0.20e-3, 0.30e-3, 4.6e5),
    ],
    ids=["converging_nozzle", "diverging_diffuser"],
)
def test_taper_isentropic_nozzle_analytical_limit(h_in, h_out, p_out):
    """Frictionless tapered duct reproduces the 1-D isentropic area-Mach relation.

    Independent analytical reference: Anderson, Modern Compressible Flow,
    A/A* = (1/M) * ((2/(gamma+1)) * (1 + (gamma-1)/2 * M^2))^((gamma+1)/(2*(gamma-1)))
    and p / rho^gamma = const.
    """
    gamma = 1.4
    seal = _unsolved(
        n=0,
        shaft_diameter=0.1,
        axial_length=0.05,
        inlet_clearance=h_in,
        outlet_clearance=h_out,
        inlet_pressure=5.0e5,
        outlet_pressure=p_out,
        inlet_temperature=300.0,
        speed=[0.0],
        cell_depth=0.0,
        entrance_loss_coefficient=0.0,
        exit_loss_coefficient=0.0,
        friction_model="blasius",
        stator_blasius=(1.0e-12, 0.0),
        rotor_blasius=(1.0e-12, 0.0),
        **AIR,
        nz=80,
    )
    base = seal.solver.base_state(0.0)
    assert base.choked is False
    mach = np.sqrt(base.mach2)
    m0 = mach[0]
    exp = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    area_ratio_exact = (m0 / mach) * (
        ((1.0 + 0.5 * (gamma - 1.0) * mach**2) / (1.0 + 0.5 * (gamma - 1.0) * m0**2))
        ** exp
    )
    area_ratio_geom = base.clearance / base.clearance[0]
    isentrope = (base.p / base.p[0]) / ((base.rho / base.rho[0]) ** gamma)
    # 1e-12 floor friction + RK4 truncation error (observed ~1e-10)
    assert_allclose(area_ratio_exact, area_ratio_geom, rtol=1e-8)
    assert_allclose(isentrope, 1.0, rtol=1e-8)


@pytest.mark.parametrize(
    "case, h_in_factor, h_out_factor",
    [
        ("blasius", 1.25, 0.75),
        ("blasius", 0.75, 1.25),
        ("moody_rough", 1.25, 0.75),
        ("moody_rough", 0.75, 1.25),
        ("van_der_waals", 1.20, 0.80),
        ("van_der_waals", 0.80, 1.20),
        ("real_methane", 1.20, 0.80),
    ],
)
def test_taper_static_stiffness_matches_clearance_derivative(
    heos, case, h_in_factor, h_out_factor
):
    """Static first-order K(0) equals -pi R integral(d p0 / d H) dz for tapered seals.

    At radius 1e5 m circumferential coupling vanishes, so shifting H_0(z) ->
    H_0(z) +/- delta at fixed taper slope and absolute roughness checks every
    taper term in both the base-state ODEs and the first-order perturbation.
    """
    radius = 1e5
    speed = 110.0 / radius
    gas = None
    if case == "blasius":
        h_mean = FIG4["radial_clearance"]
        inputs = dict(_without_clearance(FIG4), stator_blasius=(0.0785, -0.1101))
    elif case == "moody_rough":
        h_mean = FIG4["radial_clearance"]
        inputs = dict(
            _without_clearance(FIG4),
            friction_model="moody",
            relative_roughness=2.0e-3,
            stator_relative_roughness=1.0e-2,
        )
    elif case == "van_der_waals":
        h_mean = VDW_SEAL["radial_clearance"]
        inputs = _without_clearance(VDW_SEAL)
        gas = _van_der_waals()
    else:
        h_mean = METHANE["radial_clearance"]
        inputs = dict(
            _without_clearance(METHANE),
            gas_model="real",
            stator_blasius=(0.0785, -0.1101),
        )

    inputs.update(
        shaft_diameter=2.0 * radius,
        speed=[speed],
        inlet_clearance=h_in_factor * h_mean,
        outlet_clearance=h_out_factor * h_mean,
    )
    error = {nz: _static_stiffness_error(inputs, speed, nz, gas) for nz in (40, 80)}
    # second-order discretisation error (observed 2e-6 to 4.4e-4 at nz=80)
    assert error[80] < 1e-3, error
    # second-order convergence ratio is 0.25 (observed 0.24-0.35)
    assert error[80] < 0.45 * error[40], error


@pytest.mark.parametrize("friction_model", ["blasius", "moody"])
@pytest.mark.parametrize("rpm", [10200, 20200])
def test_taper_lomakin_stiffness_trend_nelson_1985(friction_model, rpm):
    """At fixed mean clearance, convergent taper increases K(0) and divergent decreases it.

    Reference: C. C. Nelson (1985), Rotordynamic coefficients for compressible
    flow in tapered annular seals, ASME J. Tribol. 107(3), 318-325.
    """
    h_mean = FIG4["radial_clearance"]
    base = _without_clearance(dict(FIG4, speed=Q_([rpm], "RPM")))
    extra = (
        {"stator_blasius": (0.0785, -0.1101), "rotor_blasius": (0.0586, -0.217)}
        if friction_model == "blasius"
        else {"friction_model": "moody", "relative_roughness": 1.0e-3}
    )
    speed = _rad(rpm)

    k_static = {}
    leakage = {}
    for label, delta in (
        ("div_strong", -0.25),
        ("div_mild", -0.10),
        ("uniform", 0.0),
        ("conv_mild", 0.10),
        ("conv_strong", 0.25),
    ):
        seal = _unsolved(
            **{**base, **extra},
            inlet_clearance=(1.0 + delta) * h_mean,
            outlet_clearance=(1.0 - delta) * h_mean,
        )
        solved = seal.solver.solve(speed, 0.0)
        k_static[label] = solved["kxx"]
        leakage[label] = solved["seal_leakage"]

    assert (
        k_static["div_strong"]
        < k_static["div_mild"]
        < k_static["uniform"]
        < k_static["conv_mild"]
        < k_static["conv_strong"]
    ), k_static
    assert k_static["conv_strong"] > 0.0
    # Jensen's inequality on hydraulic resistance: uniform clearance leaks most
    # at a given mean clearance
    assert leakage["conv_strong"] < leakage["uniform"]
    assert leakage["div_strong"] < leakage["uniform"]


def test_taper_second_order_convergence_and_choked_flow():
    """Tapered coefficients converge at O(dz^2) and choked flow ignores outlet pressure."""
    h_mean = FIG4["radial_clearance"]
    base = _without_clearance(FIG4)
    speed = _rad(20200)
    solved = {}
    for nz in (40, 80, 160, 320):
        seal = _unsolved(
            **base,
            inlet_clearance=1.25 * h_mean,
            outlet_clearance=0.75 * h_mean,
            stator_blasius=(0.0785, -0.1101),
            nz=nz,
        )
        solved[nz] = seal.solver.solve_row(speed, [0.5 * speed, speed])
    finest = solved[320]

    def error(nz, names):
        return max(
            _relative([r[name] for r in solved[nz]], [r[name] for r in finest])
            for name in names
        )

    e40, e80, e160 = (error(nz, COEFFICIENTS) for nz in (40, 80, 160))
    assert e80 < 0.35 * e40, (e40, e80)
    assert e160 < 0.35 * e80, (e80, e160)
    assert e80 < 2e-3, e80
    assert error(80, ("seal_leakage",)) < 1e-6

    choked_hi = HolePatternSeal(
        **dict(base, outlet_pressure=0.20 * 70e5),
        inlet_clearance=1.3 * h_mean,
        outlet_clearance=0.7 * h_mean,
        stator_blasius=(0.0785, -0.1101),
    )
    choked_lo = HolePatternSeal(
        **dict(base, outlet_pressure=0.10 * 70e5),
        inlet_clearance=1.3 * h_mean,
        outlet_clearance=0.7 * h_mean,
        stator_blasius=(0.0785, -0.1101),
    )
    assert choked_hi.choked == [True] and choked_lo.choked == [True]
    assert_allclose(choked_lo.seal_leakage, choked_hi.seal_leakage, rtol=1e-9)
    for name in COEFFICIENTS:
        assert_allclose(
            getattr(choked_lo, name), getattr(choked_hi, name), rtol=1e-9, err_msg=name
        )

    # Frictionless diverging duct choked at the inlet throat finds the choke limit cleanly.
    div_choked = _unsolved(
        n=0,
        shaft_diameter=0.1,
        axial_length=0.05,
        inlet_clearance=0.20e-3,
        outlet_clearance=0.30e-3,
        inlet_pressure=5.0e5,
        outlet_pressure=4.0e5,
        inlet_temperature=300.0,
        speed=[0.0],
        cell_depth=0.0,
        entrance_loss_coefficient=0.0,
        exit_loss_coefficient=0.0,
        friction_model="blasius",
        stator_blasius=(1.0e-12, 0.0),
        rotor_blasius=(1.0e-12, 0.0),
        **AIR,
    )
    div_base = div_choked.solver.base_state(0.0)
    assert div_base.choked is True
    assert div_base.p5 > 4.0e5


def test_taper_api_units_blasius_from_leakage_save_load_and_clearance(tmp_path):
    """Taper API: pint units, Blasius lookup, from_leakage, save/load, pickle, Rotor clearance."""
    import ross as rs
    from ross.seals.holepattern_seal import estimate_hole_pattern_blasius

    ns_mean, ms_mean = estimate_hole_pattern_blasius(
        3.18e-3, 3.30e-3, 0.684, radial_clearance=0.20e-3
    )
    ns_taper, ms_taper = estimate_hole_pattern_blasius(
        hole_diameter=Q_(3.18, "mm"),
        hole_depth=Q_(3.30, "mm"),
        hole_area_ratio=0.684,
        inlet_clearance=Q_(0.24, "mm"),
        outlet_clearance=Q_(0.16, "mm"),
    )
    assert_allclose((ns_taper, ms_taper), (ns_mean, ms_mean), rtol=1e-14)

    base = _without_clearance(_without_legacy_cells(FIG4))
    seal = HolePatternSeal(
        **base,
        inlet_clearance=Q_(0.24, "mm"),
        outlet_clearance=Q_(0.16, "mm"),
        hole_diameter=Q_(3.18, "mm"),
        hole_depth=Q_(3.30, "mm"),
        hole_area_ratio=0.684,
        nz=20,
    )
    assert seal.friction_model == "blasius"
    assert_allclose(seal.radial_clearance, 0.20e-3, rtol=1e-14)
    assert_allclose(seal.inlet_clearance, 0.24e-3, rtol=1e-14)
    assert_allclose(seal.outlet_clearance, 0.16e-3, rtol=1e-14)
    assert_allclose(seal.stator_blasius, (ns_mean, ms_mean), rtol=1e-14)

    # Save/load round-trip in both TOML and JSON
    for ext in ("toml", "json"):
        file = tmp_path / f"tapered_seal.{ext}"
        seal.save(file)
        loaded = HolePatternSeal.load(file)
        assert isinstance(loaded, HolePatternSeal)
        assert_allclose(loaded.inlet_clearance, seal.inlet_clearance)
        assert_allclose(loaded.outlet_clearance, seal.outlet_clearance)
        assert_allclose(loaded.radial_clearance, seal.radial_clearance)
        assert_allclose(loaded.kxx, seal.kxx)
        assert_allclose(loaded.cxx, seal.cxx)
        assert_allclose(loaded.seal_leakage, seal.seal_leakage)

    # Pickling the tapered solver
    speed = _rad(20200)
    copied = pickle.loads(pickle.dumps(seal.solver))
    assert copied.solve(speed)["kxx"] == seal.solver.solve(speed)["kxx"]

    # from_leakage with tapered clearances (Blasius and Moody)
    target = 0.90 * seal.seal_leakage[0]
    cal_blasius = HolePatternSeal.from_leakage(
        target_leakage=Q_(target, "kg/s"),
        **base,
        inlet_clearance=Q_(0.24, "mm"),
        outlet_clearance=Q_(0.16, "mm"),
        hole_diameter=Q_(3.18, "mm"),
        hole_depth=Q_(3.30, "mm"),
        hole_area_ratio=0.684,
        nz=40,
    )
    assert_allclose(cal_blasius.seal_leakage[0], target, rtol=1e-5)
    assert_allclose(cal_blasius.inlet_clearance, 0.24e-3)
    assert_allclose(cal_blasius.outlet_clearance, 0.16e-3)

    cal_moody = HolePatternSeal.from_leakage(
        target_leakage=target,
        friction_model="moody",
        **_without_clearance(FIG4),
        inlet_clearance=0.24e-3,
        outlet_clearance=0.16e-3,
        nz=40,
    )
    assert cal_moody.friction_model == "moody"
    assert_allclose(cal_moody.seal_leakage[0], target, rtol=1e-5)

    # Rotor integration & API 617 clearance analysis uses min(inlet, outlet)
    steel = rs.Material(name="steel", rho=7810, E=211e9, G_s=81.2e9)
    shaft = [rs.ShaftElement(L=0.15, idl=0, odl=0.05, material=steel) for _ in range(4)]
    disks = [
        rs.DiskElement.from_geometry(
            n=2, material=steel, width=0.05, i_d=0.05, o_d=0.20
        )
    ]
    bearings = [
        rs.BearingElement(n=0, kxx=1e7, cxx=1e3, radial_clearance=0.15e-3, tag="DE"),
        rs.BearingElement(n=4, kxx=1e7, cxx=1e3, radial_clearance=0.15e-3, tag="NDE"),
    ]
    taper_seal = HolePatternSeal(
        **dict(
            _without_clearance(FIG4),
            n=2,
            speed=Q_([2000, 3500, 5000, 6500, 8000], "RPM"),
            nz=20,
        ),
        inlet_clearance=0.24e-3,
        outlet_clearance=0.16e-3,
        stator_blasius=(0.0785, -0.1101),
        tag="tapered_hp",
    )
    rotor = rs.Rotor(shaft, disks, bearings + [taper_seal])
    probes = [rs.Probe(1, 0), rs.Probe(3, 0)]
    cl = rotor.run_clearance_analysis(
        speed_range=Q_(np.linspace(2000, 8000, 10), "RPM"),
        minimum_allowable_speed=Q_(3000, "RPM"),
        maximum_continuous_speed=Q_(7000, "RPM"),
        probes=probes,
        node=2,
        unbalance_magnitude=1e-4,
        unbalance_phase=0.0,
    )
    idx = cl.clearance_tags.index("tapered_hp")
    assert_allclose(cl.diametral_clearance[idx], 2.0 * 0.16e-3, rtol=1e-14)

    # Validation errors
    with pytest.raises(TypeError, match="Specify radial_clearance"):
        HolePatternSeal(**_without_clearance(FIG4), kxx=0.0, cxx=0.0)
    with pytest.raises(ValueError, match="specified together"):
        _unsolved(**_without_clearance(FIG4), inlet_clearance=0.24e-3)
    with pytest.raises(ValueError, match="specified together"):
        _unsolved(**_without_clearance(FIG4), outlet_clearance=0.16e-3)
    with pytest.raises(ValueError, match="conflicts with inlet_clearance"):
        _unsolved(
            **_without_clearance(FIG4),
            radial_clearance=0.25e-3,
            inlet_clearance=0.24e-3,
            outlet_clearance=0.16e-3,
        )
    with pytest.raises(ValueError, match="inlet_clearance must be positive"):
        _unsolved(
            **_without_clearance(FIG4),
            inlet_clearance=0.0,
            outlet_clearance=0.20e-3,
        )
    with pytest.raises(ValueError, match="outlet_clearance must be positive"):
        _unsolved(
            **_without_clearance(FIG4),
            inlet_clearance=0.20e-3,
            outlet_clearance=-0.10e-3,
        )


def test_solve_frequencies_caps_pool_workers(monkeypatch):
    """Cap multiprocessing.Pool worker count to min(len(frequencies), os.cpu_count() or 1)."""
    import multiprocessing
    import os

    from ross.seals.solver_tools import solve_frequencies

    recorded_processes = []

    class FakePool:
        def __init__(self, processes=None):
            recorded_processes.append(processes)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, func, iterable):
            return [func(item) for item in iterable]

    monkeypatch.setattr(multiprocessing, "Pool", FakePool)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)

    def double(x):
        return 2.0 * x

    # Below or at parallel_threshold: sequential, no pool created
    assert solve_frequencies(double, [1.0, 2.0, 3.0, 4.0], parallel_threshold=4) == [
        2.0,
        4.0,
        6.0,
        8.0,
    ]
    assert recorded_processes == []

    # Above threshold with fewer frequencies than CPUs: cap to len(frequencies)
    assert solve_frequencies(
        double, [1.0, 2.0, 3.0, 4.0, 5.0], parallel_threshold=4
    ) == [2.0, 4.0, 6.0, 8.0, 10.0]
    assert recorded_processes == [5]

    # More frequencies than CPUs: cap to os.cpu_count()
    freqs = [float(i) for i in range(12)]
    assert solve_frequencies(double, freqs, parallel_threshold=4) == [
        2.0 * x for x in freqs
    ]
    assert recorded_processes == [5, 8]

    # Fallback when os.cpu_count() returns None
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert solve_frequencies(double, [1.0, 2.0, 3.0], parallel_threshold=1) == [
        2.0,
        4.0,
        6.0,
    ]
    assert recorded_processes == [5, 8, 1]

    # Iterable (generator) input and empty input
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert solve_frequencies(
        double, (float(i) for i in range(5)), parallel_threshold=2
    ) == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert recorded_processes == [5, 8, 1, 5]

    assert solve_frequencies(double, [], parallel_threshold=-1) == []
    assert recorded_processes == [5, 8, 1, 5]
