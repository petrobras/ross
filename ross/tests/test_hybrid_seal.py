import numpy as np
import pytest

from numpy.testing import assert_allclose

from ross.seals.hybrid_seal import HybridSeal
from ross.units import Q_


# Common test parameters for hybrid seal
COMMON_PARAMS = {
    "n": 0,
    "shaft_diameter": Q_(50, "mm"),
    "inlet_pressure": 500000,
    "outlet_pressure": 100000,
    "inlet_temperature": 300.0,
    "speed": Q_([5000], "RPM"),
    "molar_mass": 28.96807,
    "gamma": 1.4,
}

# Labyrinth seal parameters (to be passed via labyrinth_parameters dict)
LABYRINTH_PARAMS = {
    "radial_clearance": Q_(0.25, "mm"),
    "n_teeth": 10,
    "pitch": Q_(3, "mm"),
    "tooth_height": Q_(3, "mm"),
    "tooth_width": Q_(0.15, "mm"),
    "seal_type": "inter",
    "preswirl": 0.9,
    "reference_temperatures": [300.0, 299.5],
    "reference_viscosities": [1.85e-05, 1.84e-05],
}

# Hole-pattern seal parameters (to be passed via hole_pattern_parameters dict)
# For tests without gas composition
HOLEPATTERN_PARAMS = {
    "radial_clearance": 0.0003,
    "axial_length": 0.04,
    "relative_roughness": 0.0001,
    "cell_length": 0.003,
    "cell_width": 0.003,
    "cell_depth": 0.002,
    "preswirl": 0.8,
    "entrance_loss_coefficient": 0.5,
    "exit_loss_coefficient": 1.0,
    "sutherland_b": 1.458e-6,
    "sutherland_s": 110.4,
}

# Hole-pattern seal parameters for gas composition tests
HOLEPATTERN_PARAMS_GC = {
    "radial_clearance": 0.0003,
    "axial_length": 0.04,
    "relative_roughness": 0.0001,
    "cell_length": 0.003,
    "cell_width": 0.003,
    "cell_depth": 0.002,
    "preswirl": 0.8,
    "entrance_loss_coefficient": 0.5,
    "exit_loss_coefficient": 1.0,
}

# Gas composition (air)
GAS_COMPOSITION = {
    "Nitrogen": 0.7812,
    "Oxygen": 0.2096,
    "Argon": 0.0092,
}


@pytest.fixture(scope="module")
def hybrid_seal():
    """HybridSeal fixture for testing hybrid seal functionality."""
    seal = HybridSeal(
        **COMMON_PARAMS,
        hole_pattern_parameters=HOLEPATTERN_PARAMS,
        labyrinth_parameters=LABYRINTH_PARAMS,
    )
    return seal


def _assert_hole_pattern_stage_physics(hybrid):
    """Check the signs of the hole-pattern stage at synchronous whirl.

    Childs and Wade (2004) measure positive direct damping for hole-pattern
    seals at every whirl frequency, and forward inlet swirl (0.8 here) gives
    a positive cross-coupled stiffness (Childs 1993). The stage physics
    itself is tested in test_holepattern.py.
    """
    assert hybrid.hole_pattern.cxx[0] > 0
    assert hybrid.hole_pattern.kxy[0] > 0
    assert hybrid.cxx[0] > hybrid.laby.cxx[0]


def test_hybrid_interface_pressure(hybrid_seal):
    """Test that interface pressure is within physical bounds."""
    assert hybrid_seal.interface_pressure > COMMON_PARAMS["outlet_pressure"]
    assert hybrid_seal.interface_pressure < COMMON_PARAMS["inlet_pressure"]

    assert_allclose(hybrid_seal.interface_pressure, 473920.917511, rtol=1e-2)


def test_hybrid_leakage_matching(hybrid_seal):
    """Test that leakage is matched between labyrinth and hole-pattern stages."""
    laby_leakage = hybrid_seal.laby.seal_leakage[0]
    hole_leakage = hybrid_seal.hole_pattern.seal_leakage[0]
    hybrid_leakage = hybrid_seal.seal_leakage

    assert_allclose(laby_leakage, hole_leakage, rtol=1e-5)
    assert_allclose(hybrid_leakage, 0.012881, rtol=1e-2)


def test_hybrid_coefficients_combination(hybrid_seal):
    """Test that hybrid coefficients are proper series combination."""
    laby_kxx = hybrid_seal.laby.kxx[0]
    hole_kxx = hybrid_seal.hole_pattern.kxx[0]
    hybrid_kxx = hybrid_seal.kxx[0]
    assert_allclose(hybrid_kxx, laby_kxx + hole_kxx, rtol=1e-6)

    laby_kxy = hybrid_seal.laby.kxy[0]
    hole_kxy = hybrid_seal.hole_pattern.kxy[0]
    hybrid_kxy = hybrid_seal.kxy[0]
    assert_allclose(hybrid_kxy, laby_kxy + hole_kxy, rtol=1e-6)

    # Check direct damping
    laby_cxx = hybrid_seal.laby.cxx[0]
    hole_cxx = hybrid_seal.hole_pattern.cxx[0]
    hybrid_cxx = hybrid_seal.cxx[0]
    assert_allclose(hybrid_cxx, laby_cxx + hole_cxx, rtol=1e-6)

    # Check cross-coupled damping
    laby_cxy = hybrid_seal.laby.cxy[0]
    hole_cxy = hybrid_seal.hole_pattern.cxy[0]
    hybrid_cxy = hybrid_seal.cxy[0]
    assert_allclose(hybrid_cxy, laby_cxy + hole_cxy, rtol=1e-6)

    _assert_hole_pattern_stage_physics(hybrid_seal)


def test_hybrid_coefficient_keys(hybrid_seal):
    """The coefficient sum runs over the 15 translational names only."""
    expected = [
        "kxx", "kyy", "kxy", "kyx", "kzz",
        "cxx", "cyy", "cxy", "cyx", "czz",
        "mxx", "myy", "mxy", "myx", "mzz",
    ]  # fmt: skip
    assert hybrid_seal.laby._get_coefficient_list() == expected
    assert hybrid_seal.hole_pattern._get_coefficient_list() == expected
    assert hybrid_seal._get_coefficient_list() == expected
    assert hybrid_seal.dof_mapping() == {"x_0": 0, "y_0": 1, "z_0": 2}


@pytest.fixture(scope="module")
def hybrid_seal_gc():
    """HybridSeal fixture for testing hybrid seal with gas composition."""
    seal = HybridSeal(
        **COMMON_PARAMS,
        hole_pattern_parameters=HOLEPATTERN_PARAMS_GC,
        labyrinth_parameters=LABYRINTH_PARAMS,
        gas_composition=GAS_COMPOSITION,
    )
    return seal


def test_hybrid_gc_interface_pressure(hybrid_seal_gc):
    """Test that interface pressure is within physical bounds."""
    assert hybrid_seal_gc.interface_pressure > COMMON_PARAMS["outlet_pressure"]
    assert hybrid_seal_gc.interface_pressure < COMMON_PARAMS["inlet_pressure"]

    assert_allclose(hybrid_seal_gc.interface_pressure, 473830.795288, rtol=1e-2)


def test_hybrid_gc_leakage_matching(hybrid_seal_gc):
    """Test that leakage is matched between labyrinth and hole-pattern stages."""
    laby_leakage = hybrid_seal_gc.laby.seal_leakage[0]
    hole_leakage = hybrid_seal_gc.hole_pattern.seal_leakage[0]
    hybrid_leakage = hybrid_seal_gc.seal_leakage

    assert_allclose(laby_leakage, hole_leakage, rtol=1e-5)
    assert_allclose(hybrid_leakage, 0.012895, rtol=1e-2)


def test_hybrid_gc_coefficients_combination(hybrid_seal_gc):
    """Test that hybrid coefficients are proper series combination."""
    laby_kxx = hybrid_seal_gc.laby.kxx[0]
    hole_kxx = hybrid_seal_gc.hole_pattern.kxx[0]
    hybrid_kxx = hybrid_seal_gc.kxx[0]
    assert_allclose(hybrid_kxx, laby_kxx + hole_kxx, rtol=1e-6)

    laby_kxy = hybrid_seal_gc.laby.kxy[0]
    hole_kxy = hybrid_seal_gc.hole_pattern.kxy[0]
    hybrid_kxy = hybrid_seal_gc.kxy[0]
    assert_allclose(hybrid_kxy, laby_kxy + hole_kxy, rtol=1e-6)

    # Check direct damping
    laby_cxx = hybrid_seal_gc.laby.cxx[0]
    hole_cxx = hybrid_seal_gc.hole_pattern.cxx[0]
    hybrid_cxx = hybrid_seal_gc.cxx[0]
    assert_allclose(hybrid_cxx, laby_cxx + hole_cxx, rtol=1e-6)

    # Check cross-coupled damping
    laby_cxy = hybrid_seal_gc.laby.cxy[0]
    hole_cxy = hybrid_seal_gc.hole_pattern.cxy[0]
    hybrid_cxy = hybrid_seal_gc.cxy[0]
    assert_allclose(hybrid_cxy, laby_cxy + hole_cxy, rtol=1e-6)

    _assert_hole_pattern_stage_physics(hybrid_seal_gc)


def test_hybrid_whirl_frequency_grid():
    """The 2-D hybrid table combines 2-D stages built at the matched pressure."""
    speed = Q_([3000, 5000], "RPM").to("rad/s").m
    params = dict(COMMON_PARAMS)
    params["speed"] = speed
    holep_params = dict(HOLEPATTERN_PARAMS, nz=18)

    synchronous = HybridSeal(
        hole_pattern_parameters=holep_params,
        labyrinth_parameters=LABYRINTH_PARAMS,
        **params,
    )
    grid = HybridSeal(
        frequency=[0.5 * speed[0], speed[0], speed[1]],
        hole_pattern_parameters=holep_params,
        labyrinth_parameters=LABYRINTH_PARAMS,
        **params,
    )

    assert grid.interface_pressure == synchronous.interface_pressure
    assert grid.seal_leakage == synchronous.seal_leakage
    assert grid.kxx_interpolated.kind == "grid"

    kxx = np.array(grid.kxx)
    assert kxx.shape == (2, 3)
    assert kxx[0, 1] == synchronous.kxx[0]
    assert kxx[1, 2] == synchronous.kxx[1]
    assert_allclose(kxx, np.array(grid.laby.kxx) + np.array(grid.hole_pattern.kxx))
    assert_allclose(
        np.array(grid.cxy), np.array(grid.laby.cxy) + np.array(grid.hole_pattern.cxy)
    )
    assert grid.laby.kxx_interpolated.kind == "grid"
    assert grid.hole_pattern.kxx_interpolated.kind == "grid"


def test_hybrid_with_blasius_hole_pattern_parameters():
    """HybridSeal forwards Blasius hole-pattern friction parameters cleanly."""
    holep_params = dict(
        HOLEPATTERN_PARAMS,
        stator_blasius=(0.0785, -0.1101),
        rotor_blasius=(0.0586, -0.217),
        nz=18,
    )
    hybrid = HybridSeal(
        **COMMON_PARAMS,
        hole_pattern_parameters=holep_params,
        labyrinth_parameters=LABYRINTH_PARAMS,
    )
    assert hybrid.hole_pattern.friction_model == "blasius"
    assert hybrid.hole_pattern.stator_blasius == (0.0785, -0.1101)
    assert_allclose(
        hybrid.laby.seal_leakage[0], hybrid.hole_pattern.seal_leakage[0], rtol=1e-5
    )
    _assert_hole_pattern_stage_physics(hybrid)


def test_hybrid_with_tapered_hole_pattern_seal():
    """HybridSeal propagates inlet/outlet clearance taper to the hole-pattern stage."""
    base_hp = {k: v for k, v in HOLEPATTERN_PARAMS.items() if k != "radial_clearance"}
    base_hp.update(
        stator_blasius=(0.0785, -0.1101), rotor_blasius=(0.0586, -0.217), nz=18
    )

    hybrids = {}
    for label, h_in, h_out in (
        ("divergent", Q_(0.24, "mm"), Q_(0.36, "mm")),
        ("uniform", Q_(0.30, "mm"), Q_(0.30, "mm")),
        ("convergent", Q_(0.36, "mm"), Q_(0.24, "mm")),
    ):
        hybrids[label] = HybridSeal(
            **COMMON_PARAMS,
            hole_pattern_parameters={
                **base_hp,
                "inlet_clearance": h_in,
                "outlet_clearance": h_out,
            },
            labyrinth_parameters=LABYRINTH_PARAMS,
        )

    conv = hybrids["convergent"]
    assert_allclose(conv.hole_pattern.inlet_clearance, 0.36e-3, rtol=1e-14)
    assert_allclose(conv.hole_pattern.outlet_clearance, 0.24e-3, rtol=1e-14)
    assert_allclose(conv.hole_pattern.radial_clearance, 0.30e-3, rtol=1e-14)
    assert_allclose(
        conv.laby.seal_leakage[0], conv.hole_pattern.seal_leakage[0], rtol=1e-5
    )
    assert_allclose(conv.kxx[0], conv.laby.kxx[0] + conv.hole_pattern.kxx[0], rtol=1e-6)
    assert_allclose(conv.cxx[0], conv.laby.cxx[0] + conv.hole_pattern.cxx[0], rtol=1e-6)
    _assert_hole_pattern_stage_physics(conv)

    # Convergent taper raises static direct stiffness of the hole-pattern stage
    speed = Q_(5000, "RPM").to("rad/s").m
    k0 = {
        label: h.hole_pattern.solver.solve(speed, 0.0)["kxx"]
        for label, h in hybrids.items()
    }
    assert k0["divergent"] < k0["uniform"] < k0["convergent"], k0

    # 2-D whirl-frequency grid preserves tapered clearances on rebuild
    grid = HybridSeal(
        **COMMON_PARAMS,
        frequency=[0.5 * speed, speed],
        hole_pattern_parameters={
            **base_hp,
            "inlet_clearance": Q_(0.36, "mm"),
            "outlet_clearance": Q_(0.24, "mm"),
        },
        labyrinth_parameters=LABYRINTH_PARAMS,
    )
    assert_allclose(grid.hole_pattern.inlet_clearance, 0.36e-3)
    assert_allclose(grid.hole_pattern.outlet_clearance, 0.24e-3)
    assert_allclose(
        np.array(grid.kxx),
        np.array(grid.laby.kxx) + np.array(grid.hole_pattern.kxx),
    )
