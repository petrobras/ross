import numpy as np
import pytest
from numpy.testing import assert_allclose

import ross as rs
from ross.materials import Material

steel = Material(name="Steel_dual_test", rho=7810, E=211e9, G_s=81.2e9)


def _rotor_mass_matrix(rotor):
    try:
        return rotor.M(0)
    except TypeError:
        return rotor.M()


@pytest.fixture
def dual():
    # mass geometry larger than stiffness geometry (gear teeth / hub)
    return rs.DualDiameterShaftElement(
        L=0.05, idl=0.01, odl=0.12, idl_k=0.01, odl_k=0.09, material=steel
    )


def test_equal_diameters_equal_shaft_element():
    a = rs.ShaftElement(L=0.05, idl=0.01, odl=0.08, idr=0.01, odr=0.07, material=steel)
    b = rs.DualDiameterShaftElement(
        L=0.05, idl=0.01, odl=0.08, idr=0.01, odr=0.07, material=steel
    )
    for name in ("K", "M", "G", "C"):
        assert_allclose(getattr(b, name)(), getattr(a, name)(), rtol=1e-12, atol=0)
    assert b.m == pytest.approx(a.m)
    assert (b.idr_k, b.odr_k) == (0.01, 0.07)


def test_default_stiffness_diameters():
    tapered = rs.DualDiameterShaftElement(
        L=0.05, idl=0.0, odl=0.08, odr=0.07, material=steel
    )
    assert (tapered.odl_k, tapered.odr_k) == (0.08, 0.07)
    cyl_k = rs.DualDiameterShaftElement(
        L=0.05, idl=0.0, odl=0.08, odr=0.07, odl_k=0.05, material=steel
    )
    assert (cyl_k.odl_k, cyl_k.odr_k) == (0.05, 0.05)


def test_matrices_from_respective_geometry(dual):
    mass_el = rs.ShaftElement(L=0.05, idl=0.01, odl=0.12, material=steel)
    stiff_el = rs.ShaftElement(L=0.05, idl=0.01, odl=0.09, material=steel)
    assert_allclose(dual.K(), stiff_el.K(), rtol=1e-12, atol=0)
    assert_allclose(dual.M(), mass_el.M(), rtol=1e-12, atol=0)
    assert_allclose(dual.G(), mass_el.G(), rtol=1e-12, atol=0)
    assert dual.m == pytest.approx(mass_el.m)


def test_mass_diameter_smaller_than_stiffness_diameter():
    # e.g. hollow sleeve counted for stiffness only
    el = rs.DualDiameterShaftElement(
        L=0.03, idl=0.0, odl=0.024, idl_k=0.0, odl_k=0.06, material=steel
    )
    stiff_el = rs.ShaftElement(L=0.03, idl=0.0, odl=0.06, material=steel)
    assert_allclose(el.K(), stiff_el.K(), rtol=1e-12, atol=0)


def _rotor(cls, n=10, **diam):
    shaft = [
        cls(
            L=0.1,
            material=steel,
            shear_effects=False,
            rotary_inertia=False,
            gyroscopic=False,
            **diam,
        )
        for _ in range(n)
    ]
    brg = [
        rs.BearingElement(n=0, kxx=1e7, cxx=0),
        rs.BearingElement(n=n, kxx=1e7, cxx=0),
    ]
    return rs.Rotor(shaft, bearing_elements=brg)


def test_rotor_matrices():
    d_m, d_k = 0.06, 0.05
    dual = _rotor(rs.DualDiameterShaftElement, idl=0.0, odl=d_m, idl_k=0.0, odl_k=d_k)
    by_k = _rotor(rs.ShaftElement, idl=0.0, odl=d_k)
    by_m = _rotor(rs.ShaftElement, idl=0.0, odl=d_m)
    assert_allclose(dual.K(0), by_k.K(0), rtol=1e-12, atol=0)
    assert_allclose(
        _rotor_mass_matrix(dual), _rotor_mass_matrix(by_m), rtol=1e-12, atol=0
    )
    assert dual.m == pytest.approx(by_m.m)


def test_lateral_frequencies_scale_with_area_ratio():
    """Euler-Bernoulli without rotary inertia: M ~ rho*A, so with K from d_k and
    M from d_m the lateral frequencies are those of the d_k rotor times
    sqrt(A_k / A_m) (bearing stiffness enters K identically)."""
    d_m, d_k = 0.06, 0.05
    dual = _rotor(rs.DualDiameterShaftElement, idl=0.0, odl=d_m, idl_k=0.0, odl_k=d_k)
    by_k = _rotor(rs.ShaftElement, idl=0.0, odl=d_k)
    wn_dual = np.sort(dual.run_modal(speed=0, num_modes=24).wn)
    wn_k = np.sort(by_k.run_modal(speed=0, num_modes=24).wn)
    wn_dual = wn_dual[wn_dual > 1.0][:4]  # first two lateral pairs
    wn_k = wn_k[wn_k > 1.0][:4]
    assert_allclose(wn_dual, wn_k * d_k / d_m, rtol=1e-6)


def test_save_load(tmp_path):
    rotor = _rotor(
        rs.DualDiameterShaftElement, idl=0.0, odl=0.06, idl_k=0.0, odl_k=0.05
    )
    file = tmp_path / "dual_rotor.toml"
    rotor.save(file)
    loaded = rs.Rotor.load(file)
    assert isinstance(loaded.shaft_elements[0], rs.DualDiameterShaftElement)
    assert loaded.shaft_elements[0].odl_k == pytest.approx(0.05)
    assert_allclose(loaded.K(0), rotor.K(0), rtol=1e-12, atol=0)
