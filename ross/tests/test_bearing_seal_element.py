import os
import pickle
from hashlib import sha256
from pathlib import Path
from tempfile import tempdir
import control as ct

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ross.bearing_seal_element import (
    ROTATIONAL_COEFFICIENTS,
    BallBearingElement,
    BearingElement,
    CylindricalBearing,
    MagneticBearingElement,
    RollerBearingElement,
    SealElement,
    bearing_example,
    coefficient_units,
    seal_example,
)
from ross.bearings.magnetic.amb_controllers import laplace_variable
from ross.stochastic.st_bearing_seal_element import ST_BearingElement
from ross.units import Q_


@pytest.fixture
def bearing0():
    Kxx_bearing = np.array(
        [8.5e07, 1.1e08, 1.3e08, 1.6e08, 1.8e08, 2.0e08, 2.3e08, 2.5e08, 2.6e08]
    )
    Kyy_bearing = np.array(
        [9.2e07, 1.1e08, 1.4e08, 1.6e08, 1.9e08, 2.1e08, 2.3e08, 2.5e08, 2.6e08]
    )
    Cxx_bearing = np.array(
        [226837, 211247, 197996, 185523, 174610, 163697, 153563, 144209, 137973]
    )
    Cyy_bearing = np.array(
        [235837, 211247, 197996, 185523, 174610, 163697, 153563, 144209, 137973]
    )
    wb = np.array([314.2, 418.9, 523.6, 628.3, 733.0, 837.8, 942.5, 1047.2, 1151.9])
    bearing0 = BearingElement(
        4,
        kxx=Kxx_bearing,
        kyy=Kyy_bearing,
        cxx=Cxx_bearing,
        cyy=Cyy_bearing,
        speed=wb,
    )
    return bearing0


def test_bearing_interpol_kxx(bearing0):
    assert_allclose(bearing0.kxx_interpolated(314.2), 8.5e7)
    assert_allclose(bearing0.kxx_interpolated(1151.9), 2.6e8)


def test_bearing_interpol_kyy(bearing0):
    assert_allclose(bearing0.kyy_interpolated(314.2), 9.2e7)
    assert_allclose(bearing0.kyy_interpolated(1151.9), 2.6e8)


def test_bearing_interpol_cxx(bearing0):
    assert_allclose(bearing0.cxx_interpolated(314.2), 226837, rtol=1e5)
    assert_allclose(bearing0.cxx_interpolated(1151.9), 137973, rtol=1e5)


def test_bearing_interpol_cyy(bearing0):
    assert_allclose(bearing0.kxx_interpolated(314.2), 235837, rtol=1e5)
    assert_allclose(bearing0.kxx_interpolated(1151.9), 2.6e8, rtol=1e5)


@pytest.fixture
def bearing1():
    # using lists
    kxx_bearing = [
        8.5e07,
        1.1e08,
        1.3e08,
        1.6e08,
        1.8e08,
        2.0e08,
        2.3e08,
        2.5e08,
        2.6e08,
    ]
    kyy_bearing = np.array(
        [9.2e07, 1.1e08, 1.4e08, 1.6e08, 1.9e08, 2.1e08, 2.3e08, 2.5e08, 2.6e08]
    )
    cxx_bearing = np.array(
        [226837, 211247, 197996, 185523, 174610, 163697, 153563, 144209, 137973]
    )
    cyy_bearing = np.array(
        [235837, 211247, 197996, 185523, 174610, 163697, 153563, 144209, 137973]
    )
    mxx_bearing = np.array(
        [1e-3, 1.1e-3, 1.2e-3, 1.3e-3, 1.4e-3, 1.5e-3, 1.6e-3, 1.7e-3, 1.8e-3]
    )
    wb = [314.2, 418.9, 523.6, 628.3, 733.0, 837.8, 942.5, 1047.2, 1151.9]
    bearing1 = BearingElement(
        4,
        kxx=kxx_bearing,
        kyy=kyy_bearing,
        cxx=cxx_bearing,
        cyy=cyy_bearing,
        mxx=mxx_bearing,
        speed=wb,
    )
    return bearing1


def test_index(bearing1):
    assert bearing1.dof_local_index()[0] == 0
    assert bearing1.dof_local_index().x_0 == 0
    assert bearing1.dof_local_index()[1] == 1
    assert bearing1.dof_local_index().y_0 == 1


def test_bearing1_interpol_kxx(bearing1):
    assert_allclose(bearing1.kxx_interpolated(314.2), 8.5e7)
    assert_allclose(bearing1.kxx_interpolated(1151.9), 2.6e8)


def test_bearing1_interpol_kyy(bearing1):
    assert_allclose(bearing1.kyy_interpolated(314.2), 9.2e7)
    assert_allclose(bearing1.kyy_interpolated(1151.9), 2.6e8)


def test_bearing1_interpol_cxx(bearing1):
    assert_allclose(bearing1.cxx_interpolated(314.2), 226837, rtol=1e5)
    assert_allclose(bearing1.cxx_interpolated(1151.9), 137973, rtol=1e5)


def test_bearing1_interpol_cyy(bearing1):
    assert_allclose(bearing1.kxx_interpolated(314.2), 235837, rtol=1e5)
    assert_allclose(bearing1.kxx_interpolated(1151.9), 2.6e8, rtol=1e5)


def test_bearing1_interpol_mxx(bearing1):
    assert_allclose(bearing1.mxx_interpolated(314.2), 1e-3, rtol=1e5)
    assert_allclose(bearing1.mxx_interpolated(1151.9), 1.8e-3, rtol=1e5)
    assert_allclose(bearing1.myy_interpolated(314.2), 1e-3, rtol=1e5)
    assert_allclose(bearing1.myy_interpolated(1151.9), 1.8e-3, rtol=1e5)


def test_bearing1_matrices(bearing1):
    # fmt: off
    K = np.array([[8.5e7,    0., 0.],
                  [   0., 9.2e7, 0.],
                  [   0.,    0., 0.]])
    C = np.array([[226837.,      0., 0.],
                  [     0., 235837., 0.],
                  [     0.,      0., 0.]])
    M = np.array([[1e-3,   0., 0.],
                  [  0., 1e-3, 0.],
                  [  0.,   0., 0.]])
    # fmt: on
    assert_allclose(bearing1.K(314.2), K, rtol=1e-5)
    assert_allclose(bearing1.C(314.2), C, rtol=1e-5)
    assert_allclose(bearing1.M(314.2), M, rtol=1e-5)


def test_bearing_error_speed_not_given():
    speed = np.linspace(0, 10000, 5)
    kx = 1e8 * speed
    cx = 1e8 * speed
    with pytest.raises(Exception) as excinfo:
        BearingElement(-1, kxx=kx, cxx=cx)
    assert (
        "Arguments (coefficients, speed and frequency) must have the same dimension"
        in str(excinfo.value)
    )


def test_bearing_error2():
    with pytest.raises(ValueError) as excinfo:
        BearingElement(
            4, kxx=[7e8, 8e8, 9e8], cxx=[0, 0, 0, 0], speed=[10, 100, 1000, 10000]
        )
    assert (
        "Arguments (coefficients, speed and frequency) must have the same dimension"
        in str(excinfo.value)
    )

    with pytest.raises(ValueError) as excinfo:
        BearingElement(4, kxx=[6e8, 7e8, 8e8, 9e8], cxx=[0, 0, 0, 0, 0])
    assert (
        "Arguments (coefficients, speed and frequency) must have the same dimension"
        in str(excinfo.value)
    )


@pytest.fixture
def bearing_constant():
    bearing = BearingElement(n=4, kxx=8e7, cxx=0)
    return bearing


def test_bearing_constant(bearing_constant):
    assert_allclose(bearing_constant.kxx_interpolated(314.2), 8e7, rtol=1e5)
    assert_allclose(bearing_constant.cxx_interpolated(300.9), 0, rtol=1e5)


def test_bearing_len_2():
    bearing = BearingElement(
        n=0,
        kxx=[481, 4810],
        cxx=[3.13, 10.81],
        kyy=[481, 4810],
        kxy=[194, 2078],
        kyx=[-194, -2078],
        cyy=[3.13, 10.81],
        cxy=[0.276, 0.69],
        cyx=[-0.276, -0.69],
        speed=[115.19, 345.575],
    )
    assert_allclose(bearing.kxx_interpolated(115.19), 481, rtol=1e5)


def test_bearing_len_3():
    bearing = BearingElement(
        n=0,
        kxx=[481, 4810, 18810],
        cxx=[3.13, 10.81, 22.99],
        kyy=[481, 4810, 18810],
        kxy=[194, 2078, 8776],
        kyx=[-194, -2078, -8776],
        cyy=[3.13, 10.81, 22.99],
        cxy=[0.276, 0.69, 1.19],
        cyx=[-0.276, -0.69, -1.19],
        speed=[115.19, 345.575, 691.15],
    )
    assert_allclose(bearing.kxx_interpolated(115.19), 481, rtol=1e5)


def test_equality(bearing0, bearing1, bearing_constant):
    assert bearing0 == bearing0
    assert not bearing0 == bearing1
    assert not bearing0 == bearing_constant
    assert not bearing0 == 1


def test_from_table():
    bearing_file = (
        os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        + "/data/bearing_seal_si.xls"
    )

    bearing = BearingElement.from_table(0, bearing_file)
    assert bearing.n == 0
    assert_allclose(bearing.speed[2], 523.5987755985)
    assert_allclose(bearing.kxx[2], 53565700)

    # bearing with us units
    bearing_file = (
        os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        + "/data/bearing_seal_us.xls"
    )
    bearing = BearingElement.from_table(0, bearing_file)
    assert bearing.n == 0
    assert_allclose(bearing.speed[2], 523.5987755985)
    assert_allclose(bearing.kxx[2], 53565700)


def test_bearing_link_matrices():
    b0 = BearingElement(n=0, n_link=3, kxx=1, cxx=1)
    # fmt: off
    M = np.array([
        [ 1.,  0.,  0., -1., -0., -0.],
        [ 0.,  1.,  0., -0., -1., -0.],
        [ 0.,  0.,  0., -0., -0., -0.],
        [-1., -0., -0.,  1.,  0.,  0.],
        [-0., -1., -0.,  0.,  1.,  0.],
        [-0., -0., -0.,  0.,  0.,  0.]
    ])
    # fmt: on

    assert_allclose(b0.K(0), M)
    assert_allclose(b0.C(0), M)


def test_ball_bearing_element():
    n = 0
    n_balls = 8
    d_balls = 0.03
    fs = 500.0
    alpha = np.pi / 6
    tag = "ballbearing"
    ballbearing = BallBearingElement(
        n=n, n_balls=n_balls, d_balls=d_balls, fs=fs, alpha=alpha, tag=tag
    )

    K = np.array([[4.64168838e07, 0.00000000e00], [0.00000000e00, 1.00906269e08]])
    K = np.pad(K, pad_width=((0, 1), (0, 1)))

    C = np.array([[580.2110481, 0.0], [0.0, 1261.32836543]])
    C = np.pad(C, pad_width=((0, 1), (0, 1)))

    assert_allclose(ballbearing.M(0), np.zeros((3, 3)))
    assert_allclose(ballbearing.K(0), K)
    assert_allclose(ballbearing.C(0), C)
    assert_allclose(ballbearing.G(), np.zeros((3, 3)))


def test_roller_bearing_element():
    n = 0
    n_rollers = 8
    l_rollers = 0.03
    fs = 500.0
    alpha = np.pi / 6
    tag = "rollerbearing"
    rollerbearing = RollerBearingElement(
        n=n, n_rollers=n_rollers, l_rollers=l_rollers, fs=fs, alpha=alpha, tag=tag
    )

    K = np.array([[2.72821927e08, 0.00000000e00], [0.00000000e00, 5.56779444e08]])
    K = np.pad(K, pad_width=((0, 1), (0, 1)))

    C = np.array([[3410.27409251, 0.0], [0.0, 6959.74304593]])
    C = np.pad(C, pad_width=((0, 1), (0, 1)))

    assert_allclose(rollerbearing.M(0), np.zeros((3, 3)))
    assert_allclose(rollerbearing.K(0), K)
    assert_allclose(rollerbearing.C(0), C)
    assert_allclose(rollerbearing.G(), np.zeros((3, 3)))


@pytest.fixture
def magnetic_bearing():
    n = 0
    g0 = 1e-3
    i0 = 1.0
    ag = 1e-4
    nw = 200
    alpha = 0.392
    kp_pid = 1.0
    kd_pid = 1.0
    k_amp = 1.0
    k_sense = 1.0
    tag = "magneticbearing"
    magnetic_bearing = MagneticBearingElement(
        n=n,
        g0=g0,
        i0=i0,
        ag=ag,
        nw=nw,
        alpha=alpha,
        kp_pid=kp_pid,
        kd_pid=kd_pid,
        k_amp=k_amp,
        k_sense=k_sense,
        tag=tag,
    )
    return magnetic_bearing


def test_magnetic_bearing_element(magnetic_bearing):
    # K(0) and C(0) extrapolate the table below its first frequency (1 rad/s);
    # the linear end-slope extrapolation lands within 1e-3 of the analytical
    # zero-frequency values ks + ki and kd * ki.
    K_ref = np.array(
        [
            [-4640.623841708167, 0.0],
            [0.0, -4640.623841708167],
        ]
    )

    C_ref = np.array(
        [
            [4.645268692279841, 0.0],
            [0.0, 4.645268692279841],
        ]
    )

    K = magnetic_bearing.K(0)[0:2, 0:2]
    C = magnetic_bearing.C(0)[0:2, 0:2]

    main_diag_index = np.eye(K.shape[0]).astype(bool)
    sec_diag_index = ~main_diag_index

    # M and G matrices
    assert_allclose(
        magnetic_bearing.M(0),
        np.zeros((3, 3)),
        rtol=0.0,
        atol=1e-10,
    )
    assert_allclose(
        magnetic_bearing.G(),
        np.zeros((3, 3)),
        rtol=0.0,
        atol=1e-10,
    )

    # K and C matrices
    # Main diagonal
    assert_allclose(
        K[main_diag_index],
        K_ref[main_diag_index],
        rtol=1e-8,
        atol=0.0,
    )
    assert_allclose(
        C[main_diag_index],
        C_ref[main_diag_index],
        rtol=1e-8,
        atol=0.0,
    )

    # Secondary diagonal
    assert_allclose(
        K[sec_diag_index],
        K_ref[sec_diag_index],
        rtol=0.0,
        atol=1e-10,
    )
    assert_allclose(
        C[sec_diag_index],
        C_ref[sec_diag_index],
        rtol=0.0,
        atol=1e-10,
    )


def test_magnetic_bearing_default_sensor_node(
    magnetic_bearing,
):
    """Sensor should be collocated with the actuator by default."""
    assert magnetic_bearing.sensor_node == magnetic_bearing.n
    assert magnetic_bearing.is_non_collocated is False


@pytest.mark.parametrize(
    (
        "sensor_node",
        "expected_sensor_node",
        "expected_is_non_collocated",
    ),
    [
        (None, 12, False),
        (12, 12, False),
        (10, 10, True),
        (np.int64(10), 10, True),
    ],
    ids=[
        "none",
        "collocated",
        "non_collocated",
        "numpy_integer",
    ],
)
def test_magnetic_bearing_sensor_node(
    sensor_node,
    expected_sensor_node,
    expected_is_non_collocated,
):
    """Sensor node should define the AMB collocation configuration."""
    amb = MagneticBearingElement(
        n=12,
        sensor_node=sensor_node,
        g0=1e-3,
        i0=1.0,
        ag=1e-4,
        nw=200,
        kp_pid=1000,
    )

    assert amb.sensor_node == expected_sensor_node
    assert isinstance(amb.sensor_node, int)
    assert amb.is_non_collocated is expected_is_non_collocated


def test_magnetic_bearing_is_non_collocated_updates_with_sensor_node(
    magnetic_bearing,
):
    """Collocation property should reflect the current sensor node."""
    assert magnetic_bearing.is_non_collocated is False

    magnetic_bearing.sensor_node = magnetic_bearing.n + 1

    assert magnetic_bearing.is_non_collocated is True

    magnetic_bearing.sensor_node = magnetic_bearing.n

    assert magnetic_bearing.is_non_collocated is False


@pytest.mark.parametrize(
    "invalid_sensor_node",
    [
        10.5,
        "10",
        True,
        [10],
    ],
    ids=[
        "float",
        "string",
        "boolean",
        "list",
    ],
)
def test_magnetic_bearing_invalid_sensor_node(
    invalid_sensor_node,
):
    """Invalid sensor-node types should be rejected."""
    with pytest.raises(
        TypeError,
        match=r"sensor_node must be an integer or None",
    ):
        MagneticBearingElement(
            n=12,
            sensor_node=invalid_sensor_node,
            g0=1e-3,
            i0=1.0,
            ag=1e-4,
            nw=200,
            kp_pid=1000,
        )


def _to_real_array(list_of_scalars):
    return np.array([np.real(float(x)) for x in list_of_scalars], dtype=float)


def test_magnetic_bearing_with_lead_controller_matches_frequency_response():
    n = 0
    g0 = 1e-3  # m
    i0 = 1.0  # A
    ag = 1e-4  # m^2
    nw = 200
    alpha = 0.0
    freq = np.array([10.0, 100.0, 1000.0])  # rad/s

    # --- Lead Controller: C(s) = K * (τ s + 1) / (a τ s + 1), com 0 < a < 1 ---
    K = 2.0
    tau = 1e-3
    a = 0.2
    s = laplace_variable()
    C_lead = K * (tau * s + 1) / (a * tau * s + 1)

    mb = MagneticBearingElement(
        n=n,
        g0=g0,
        i0=i0,
        ag=ag,
        nw=nw,
        alpha=alpha,
        frequency=freq,
        controller_transfer_function=C_lead,
    )

    C_back = mb.get_analog_controller()
    num_ref = np.array(C_lead.num).squeeze().astype(float)
    den_ref = np.array(C_lead.den).squeeze().astype(float)
    num_got = np.array(C_back.num).squeeze().astype(float)
    den_got = np.array(C_back.den).squeeze().astype(float)

    # Normalization by the first nonzero coefficient
    num_ref = num_ref / num_ref[np.flatnonzero(num_ref)[0]]
    den_ref = den_ref / den_ref[np.flatnonzero(den_ref)[0]]
    num_got = num_got / num_got[np.flatnonzero(num_got)[0]]
    den_got = den_got / den_got[np.flatnonzero(den_got)[0]]

    assert np.allclose(num_got, num_ref, rtol=1e-10, atol=1e-12)
    assert np.allclose(den_got, den_ref, rtol=1e-10, atol=1e-12)

    # Compute the frequency response of C(jw) to check kxx and cxx
    mag, phase, _ = ct.frequency_response(C_lead, freq)
    Hjw = (mag * np.exp(1j * phase)).squeeze()

    ks = mb.ks
    ki = mb.ki

    k_eq_expected = ks + ki * np.real(Hjw)
    c_eq_expected = (ki / freq) * np.imag(Hjw)

    kxx = _to_real_array(mb.kxx)
    kyy = _to_real_array(mb.kyy)
    cxx = _to_real_array(mb.cxx)
    cyy = _to_real_array(mb.cyy)

    # As alpha = 0, kxx == kyy == k_eq and cxx == cyy == c_eq
    assert np.allclose(kxx, k_eq_expected, rtol=1e-6, atol=1e-9)
    assert np.allclose(kyy, k_eq_expected, rtol=1e-6, atol=1e-9)
    assert np.allclose(cxx, c_eq_expected, rtol=1e-6, atol=1e-12)
    assert np.allclose(cyy, c_eq_expected, rtol=1e-6, atol=1e-12)

    kxy = _to_real_array(mb.kxy)
    kyx = _to_real_array(mb.kyx)
    cxy = _to_real_array(mb.cxy)
    cyx = _to_real_array(mb.cyx)

    assert np.allclose(kxy, 0.0, atol=1e-10)
    assert np.allclose(kyx, 0.0, atol=1e-10)
    assert np.allclose(cxy, 0.0, atol=1e-12)
    assert np.allclose(cyx, 0.0, atol=1e-12)


@pytest.fixture
def bearing_6dof():
    bearing_6dof = BearingElement(
        n=0, kxx=1e6, kyy=0.8e6, kzz=1e5, cxx=2e2, cyy=1.5e2, czz=0.5e2
    )

    return bearing_6dof


def test_bearing6(bearing_6dof):
    # fmt: off
    K = np.array(
        [[1000000.,      0.,      0.],
         [      0., 800000.,      0.],
         [      0.,      0., 100000.]])
    C = np.array(
        [[200.,   0.,  0.],
         [  0., 150.,  0.],
         [  0.,   0., 50.]])
    M = np.zeros((3, 3))
    G = np.zeros((3, 3))
    # fmt: on

    assert_allclose(bearing_6dof.K(0), K, rtol=1e-3)
    assert_allclose(bearing_6dof.C(0), C, rtol=1e-3)
    assert_allclose(bearing_6dof.M(0), M, rtol=1e-3)
    assert_allclose(bearing_6dof.G(), G, rtol=1e-3)


def test_bearing_6dof_equality():
    bearing_6dof_0 = BearingElement(
        n=0, kxx=1e6, kyy=0.8e6, kzz=1e5, cxx=2e2, cyy=1.5e2, czz=0.5e2
    )
    bearing_6dof_1 = BearingElement(
        n=0, kxx=1e6, kyy=0.8e6, kzz=1e5, cxx=2e2, cyy=1.5e2, czz=0.5e2
    )
    bearing_6dof_2 = BearingElement(
        n=0, kxx=2e6, kyy=0.8e6, kzz=1e5, cxx=2e2, cyy=1.5e2, czz=0.5e2
    )

    assert bearing_6dof_0 == bearing_6dof_1
    assert bearing_6dof_1 != bearing_6dof_2
    assert bearing_6dof_0 != bearing_6dof_2


def test_pickle(bearing0, bearing_constant, bearing_6dof, magnetic_bearing):
    for bearing in [bearing0, bearing_constant, bearing_6dof, magnetic_bearing]:
        bearing_pickled = pickle.loads(pickle.dumps(bearing))
        assert bearing == bearing_pickled


def test_save_load(bearing0, bearing_constant, bearing_6dof, magnetic_bearing):
    file = Path(tempdir) / "bearing0.toml"
    bearing0.save(file)
    bearing0_loaded = BearingElement.load(file)
    assert bearing0 == bearing0_loaded

    file = Path(tempdir) / "bearing_constant.toml"
    bearing_constant.save(file)
    bearing_constant_loaded = BearingElement.load(file)
    assert bearing_constant == bearing_constant_loaded

    file = Path(tempdir) / "bearing_6dof.toml"
    bearing_6dof.save(file)
    bearing_6dof_loaded = BearingElement.load(file)
    assert bearing_6dof == bearing_6dof_loaded

    file = Path(tempdir) / "magnetic_bearing.toml"
    magnetic_bearing.save(file)
    magnetic_bearing_loaded = MagneticBearingElement.load(file)
    assert magnetic_bearing == magnetic_bearing_loaded


def test_save_load_json(bearing0, bearing_constant, bearing_6dof, magnetic_bearing):
    file = Path(tempdir) / "bearing0.json"
    bearing0.save(file)
    bearing0_loaded = BearingElement.load(file)
    assert bearing0 == bearing0_loaded

    file = Path(tempdir) / "bearing_constant.json"
    bearing_constant.save(file)
    bearing_constant_loaded = BearingElement.load(file)
    assert bearing_constant == bearing_constant_loaded

    file = Path(tempdir) / "bearing_6dof.json"
    bearing_6dof.save(file)
    bearing_6dof_loaded = BearingElement.load(file)
    assert bearing_6dof == bearing_6dof_loaded

    file = Path(tempdir) / "magnetic_bearing.json"
    magnetic_bearing.save(file)
    magnetic_bearing_loaded = MagneticBearingElement.load(file)
    assert magnetic_bearing == magnetic_bearing_loaded


def test_save_load_subclasses():
    """Test save/load round-trip for bearing subclasses.

    Verifies that subclass-specific attributes are preserved and that
    loading from file skips expensive computation by using pre-computed
    coefficients passed through kwargs.
    """
    # BallBearingElement
    ball = BallBearingElement(
        n=0, n_balls=8, d_balls=0.03, fs=500.0, alpha=np.pi / 6, tag="ball"
    )
    file = Path(tempdir) / "ball_bearing.json"
    ball.save(file)
    ball_loaded = BallBearingElement.load(file)
    assert ball == ball_loaded
    assert isinstance(ball_loaded, BallBearingElement)
    assert ball_loaded.n_balls == 8

    # RollerBearingElement
    roller = RollerBearingElement(
        n=0, n_rollers=8, l_rollers=0.03, fs=500.0, alpha=np.pi / 6, tag="roller"
    )
    file = Path(tempdir) / "roller_bearing.json"
    roller.save(file)
    roller_loaded = RollerBearingElement.load(file)
    assert roller == roller_loaded
    assert isinstance(roller_loaded, RollerBearingElement)
    assert roller_loaded.n_rollers == 8

    # CylindricalBearing
    cylindrical = CylindricalBearing(
        n=0,
        speed=Q_([1500, 2000], "RPM"),
        weight=525,
        bearing_length=Q_(30, "mm"),
        journal_diameter=Q_(100, "mm"),
        radial_clearance=Q_(0.1, "mm"),
        oil_viscosity=0.1,
        tag="cylindrical",
    )
    file = Path(tempdir) / "cylindrical_bearing.json"
    cylindrical.save(file)
    cylindrical_loaded = CylindricalBearing.load(file)
    assert cylindrical == cylindrical_loaded
    assert isinstance(cylindrical_loaded, CylindricalBearing)
    assert_allclose(cylindrical_loaded.weight, 525)
    # verify derived attributes are preserved via _save_attrs
    assert_allclose(cylindrical_loaded.eccentricity, cylindrical.eccentricity)
    assert_allclose(cylindrical_loaded.attitude_angle, cylindrical.attitude_angle)
    assert_allclose(cylindrical_loaded.sommerfeld, cylindrical.sommerfeld)
    assert_allclose(
        cylindrical_loaded.modified_sommerfeld, cylindrical.modified_sommerfeld
    )

    # MagneticBearingElement
    magnetic = MagneticBearingElement(
        n=0,
        g0=1e-3,
        i0=1.0,
        ag=1e-4,
        nw=200,
        alpha=0.392,
        kp_pid=1.0,
        kd_pid=1.0,
        k_amp=1.0,
        k_sense=1.0,
        tag="magnetic",
    )
    file = Path(tempdir) / "magnetic_bearing_subclass.json"
    magnetic.save(file)
    magnetic_loaded = MagneticBearingElement.load(file)
    assert magnetic == magnetic_loaded
    assert isinstance(magnetic_loaded, MagneticBearingElement)
    assert_allclose(magnetic_loaded.g0, 1e-3)


def test_save_load_skips_computation(magnetic_bearing):
    """Test that loading from file skips computation and uses saved coefficients."""
    file = Path(tempdir) / "magnetic_skip_test.json"
    magnetic_bearing.save(file)

    # verify that loading produces matching K and C matrices
    loaded = MagneticBearingElement.load(file)
    freq = magnetic_bearing.frequency[0]
    assert_allclose(loaded.K(freq), magnetic_bearing.K(freq))
    assert_allclose(loaded.C(freq), magnetic_bearing.C(freq))


def test_plot(bearing0):
    fig = bearing0.plot(coefficients="kxx")
    expected_x = np.array(
        [
            314.2,
            343.0862069,
            371.97241379,
            400.85862069,
            429.74482759,
        ]
    )
    expected_y = np.array(
        [
            8.50000000e07,
            9.24121279e07,
            9.94509523e07,
            1.06081472e08,
            1.12218094e08,
        ]
    )
    assert_allclose(fig.data[0]["x"][:5], expected_x)
    assert_allclose(fig.data[0]["y"][:5], expected_y)

    fig = bearing0.plot(coefficients="cxx")
    expected_x = np.array(
        [314.2, 343.0862069, 371.97241379, 400.85862069, 429.74482759]
    )
    expected_y = np.array(
        [
            226837.0,
            222296.93006288,
            217932.41219196,
            213755.39734994,
            209781.15947754,
        ]
    )
    assert_allclose(fig.data[0]["x"][:5], expected_x)
    assert_allclose(fig.data[0]["y"][:5], expected_y)


def test_cylindrical_hydrodynamic():
    cylindrical = CylindricalBearing(
        n=0,
        speed=Q_([1500, 2000], "RPM"),
        weight=525,
        bearing_length=Q_(30, "mm"),
        journal_diameter=Q_(100, "mm"),
        radial_clearance=Q_(0.1, "mm"),
        oil_viscosity=0.1,
    )
    expected_modified_sommerfeld = np.array([1.009798, 1.346397])
    expected_sommerfeld = np.array([3.571429, 4.761905])
    expected_eccentricity = np.array([0.266298, 0.212571])
    expected_attitude_angle = np.array([0.198931, 0.161713])
    expected_k = np.array([[12.80796, 16.393593], [-25.060393, 8.815303]])
    expected_k = np.pad(expected_k, pad_width=((0, 1), (0, 1)))
    expected_c = np.array([[232.89693, -81.924371], [-81.924371, 294.911619]])
    expected_c = np.pad(expected_c, pad_width=((0, 1), (0, 1)))
    assert_allclose(
        cylindrical.modified_sommerfeld, expected_modified_sommerfeld, rtol=1e-6
    )
    assert_allclose(cylindrical.sommerfeld, expected_sommerfeld, rtol=1e-6)
    assert_allclose(cylindrical.eccentricity, expected_eccentricity, rtol=1e-5)
    assert_allclose(cylindrical.attitude_angle, expected_attitude_angle, rtol=1e-5)
    assert_allclose(cylindrical.K(Q_(1500, "RPM")) / 1e6, expected_k, rtol=1e-6)
    assert_allclose(cylindrical.C(Q_(1500, "RPM")) / 1e3, expected_c, rtol=1e-6)


@pytest.fixture
def bearing_2d():
    speed = np.array([100.0, 200.0, 300.0])
    frequency = np.array([50.0, 150.0, 250.0, 350.0])
    kxx = np.outer(speed, np.ones(len(frequency))) * 1e4
    kxx += np.outer(np.ones(len(speed)), frequency) * 1e3
    cxx = kxx / 1e3
    return BearingElement(
        n=0, kxx=kxx, kyy=kxx, cxx=cxx, cyy=cxx, speed=speed, frequency=frequency
    )


def test_bearing_2d_interpolation(bearing_2d):
    kxx = bearing_2d.kxx_interpolated
    assert kxx.kind == "grid"
    assert np.array(bearing_2d.kxx).shape == (3, 4)
    assert_allclose(float(kxx(frequency=150.0, speed=200.0)), 200.0 * 1e4 + 150.0 * 1e3)
    assert_allclose(float(kxx(frequency=100.0, speed=150.0)), 150.0 * 1e4 + 100.0 * 1e3)
    # single value evaluates the synchronous diagonal
    assert_allclose(float(kxx(200.0)), 200.0 * 1e4 + 200.0 * 1e3)
    assert_allclose(kxx(np.array([100.0, 200.0]), 150.0), [1.6e6, 1.7e6])
    assert_allclose(bearing_2d.K(frequency=250.0, speed=100.0)[0, 0], 1.25e6)
    assert_allclose(bearing_2d.C(250.0, 100.0)[1, 1], 1.25e3)


def test_bearing_2d_scalar_broadcast():
    bearing = BearingElement(
        n=0, kxx=1e6, cxx=1e2, speed=[100.0, 200.0], frequency=[50.0, 150.0]
    )
    assert np.array(bearing.kxx).shape == (2, 2)
    assert_allclose(float(bearing.kxx_interpolated(frequency=1000.0, speed=0.0)), 1e6)


def test_bearing_2d_errors():
    with pytest.raises(ValueError, match="same dimension"):
        BearingElement(
            n=0, kxx=[[1e6, 2e6]], cxx=1e2, speed=[100.0, 200.0], frequency=[50.0]
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        BearingElement(
            n=0,
            kxx=[[1e6, 2e6], [3e6, 4e6]],
            cxx=1e2,
            speed=[200.0, 100.0],
            frequency=[50.0, 150.0],
        )


def test_bearing_axis_kinds():
    speed_table = BearingElement(n=0, kxx=[1e6, 2e6], cxx=1e2, speed=[100.0, 200.0])
    frequency_table = BearingElement(
        n=0, kxx=[1e6, 2e6], cxx=1e2, frequency=[100.0, 200.0]
    )
    assert speed_table.kxx_interpolated.kind == "speed"
    assert frequency_table.kxx_interpolated.kind == "frequency"
    # a speed table is constant with respect to the whirl frequency
    assert_allclose(
        float(speed_table.kxx_interpolated(frequency=500.0, speed=150.0)), 1.5e6
    )
    # a frequency table is constant with respect to the rotor speed
    assert_allclose(
        float(frequency_table.kxx_interpolated(frequency=150.0, speed=500.0)), 1.5e6
    )
    # both give the synchronous value for a single argument
    assert_allclose(speed_table.K(150.0), frequency_table.K(150.0))
    constant = BearingElement(n=0, kxx=1e6, cxx=1e2)
    assert constant.kxx_interpolated.kind == "constant"
    assert float(constant.kxx_interpolated(123.4)) == 1e6


def test_bearing_2d_save_load(bearing_2d):
    file = Path(tempdir) / "bearing_2d.toml"
    bearing_2d.save(file)
    loaded = BearingElement.load(file)
    assert loaded == bearing_2d
    assert_allclose(loaded.speed, bearing_2d.speed)
    assert_allclose(loaded.frequency, bearing_2d.frequency)
    assert_allclose(
        loaded.K(frequency=120.0, speed=250.0),
        bearing_2d.K(frequency=120.0, speed=250.0),
    )
    file = Path(tempdir) / "bearing_2d.json"
    bearing_2d.save(file)
    assert BearingElement.load(file) == bearing_2d


def test_bearing_2d_table_and_plot(bearing_2d):
    table = bearing_2d.format_table(
        speed=[100.0], frequency=[50.0, 150.0], coefficients=["kxx"]
    )
    assert table.field_names[:2] == ["Speed [rad/s]", "Frequency [rad/s]"]
    assert len(table.rows) == 2
    fig = bearing_2d.plot("kxx")
    assert len(fig.data) == 3


def test_radial_clearance_save_load():
    bearing = BearingElement(
        n=0, kxx=1e6, cxx=1e3, radial_clearance=Q_(100, "um"), tag="brg_clr"
    )
    seal = SealElement(n=1, kxx=1e5, cxx=1e2, radial_clearance=250e-6, tag="seal_clr")
    assert_allclose(bearing.radial_clearance, 100e-6)
    assert_allclose(seal.radial_clearance, 250e-6)
    assert BearingElement(n=0, kxx=1e6, cxx=0).radial_clearance is None

    file = Path(tempdir) / "bearing_radial_clearance.toml"
    bearing.save(file)
    loaded = BearingElement.load(file)
    assert loaded == bearing
    assert_allclose(loaded.radial_clearance, 100e-6)

    file = Path(tempdir) / "seal_radial_clearance.toml"
    seal.save(file)
    loaded = SealElement.load(file)
    assert isinstance(loaded, SealElement)
    assert_allclose(loaded.radial_clearance, 250e-6)


def test_coefficient_table_keeps_radial_clearance():
    bearing = CylindricalBearing(
        n=0,
        speed=Q_([1000, 2000, 3000, 4000, 5000], "RPM"),
        weight=525,
        bearing_length=Q_(30, "mm"),
        journal_diameter=Q_(100, "mm"),
        radial_clearance=Q_(120, "um"),
        oil_viscosity=0.1,
        tag="cyl_clr",
    )
    file = Path(tempdir) / "cylindrical_table.toml"
    bearing.save_coefficient_table(file)
    loaded = BearingElement.load(file)
    assert type(loaded) is BearingElement
    assert_allclose(loaded.radial_clearance, 120e-6)
    assert_allclose(loaded.K(bearing.speed[2]), bearing.K(bearing.speed[2]))


def test_cylindrical_rejects_speed_without_equilibrium():
    with pytest.raises(ValueError, match="no equilibrium eccentricity at 0 rad/s"):
        CylindricalBearing(
            n=0,
            speed=Q_([0, 1500, 2000], "RPM"),
            weight=525,
            bearing_length=Q_(30, "mm"),
            journal_diameter=Q_(100, "mm"),
            radial_clearance=Q_(0.1, "mm"),
            oil_viscosity=0.1,
        )


BEARING_EXAMPLE_TOML = """\
[BearingElement_None]
color = "#355d7a"
cxx = [ 200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0,]
cxy = [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,]
cyx = [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,]
cyy = [ 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0,]
czz = [ 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0,]
interpolation = "pchip"
kxx = [ 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0,]
kxy = [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,]
kyx = [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,]
kyy = [ 800000.0, 800000.0, 800000.0, 800000.0, 800000.0, 800000.0, 800000.0, 800000.0, 800000.0, 800000.0, 800000.0,]
kzz = [ 100000.0, 100000.0, 100000.0, 100000.0, 100000.0, 100000.0, 100000.0, 100000.0, 100000.0, 100000.0, 100000.0,]
mxx = [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,]
mxy = [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,]
myx = [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,]
myy = [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,]
mzz = [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,]
n = 0
scale_factor = 1
speed = [ 0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0, 180.0, 200.0,]
"""
BASELINE_SHA256 = {
    "save.toml": "b931a77a0035fb7503670ac8940cf2458d4b08539ce76a16d7f188fe189c9fa1",
    "save.json": "d4f242ec65df183308512919932d83f6ea35fe31040f7a0b85dc4c24966f8017",
    "table.toml": "ce037ecd41db67a73c11b74da8050e056e9a16c0a10dc4296709b9be2c37b2ec",
    "table.json": "321aa5bc2e6e55056afdd13c19f474ac57b59c51d1d13f903051d2db3382d32b",
    "seal.toml": "ddc9680cd55bc14847e1a5d78ad76af2fd40283fca6f942754b44ac6626800f6",
    "seal.json": "bc91f9189c7f88ac1de5e9b5816a70a32c1800b8dd6238383f08204a2017dc28",
}
BASELINE_FORMAT_TABLE_ROW = (
    "|      0.0      | 1000000.0 |  800000.0 |    0.0    |    0.0    |  100000.0 "
    "|    200.0    |    150.0    |     0.0     |     0.0     |     50.0    |"
)
BASELINE_FORMAT_TABLE_HEADER = (
    "| Speed [rad/s] | kxx [N/m] | kyy [N/m] | kxy [N/m] | kyx [N/m] | kzz [N/m] "
    "| cxx [N*s/m] | cyy [N*s/m] | cxy [N*s/m] | cyx [N*s/m] | czz [N*s/m] |"
)
BASELINE_FORMAT_TABLE_SHA256 = (
    "72bf37e93c106a80a847b29b976dad003a6a2cb4703cd2b40e908ac35b47cbcd"
)

TRANSLATIONAL = [
    "kxx", "kyy", "kxy", "kyx", "kzz",
    "cxx", "cyy", "cxy", "cyx", "czz",
    "mxx", "myy", "mxy", "myx", "mzz",
]  # fmt: skip

NON_SI_UNITS = {
    "N*m/rad": "lbf*inch/degree",
    "N/rad": "lbf/degree",
    "N": "lbf",
    "N*m*s/rad": "lbf*inch*s/degree",
    "N*s/rad": "lbf*s/degree",
    "N*s": "lbf*s",
    "kg*m**2": "lb*inch**2",
    "kg*m/rad": "lb*inch/degree",
    "kg*m": "lb*inch",
}


def _sha256(path):
    return sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _distinct_rotational_values():
    """One distinct nonzero value per rotational coefficient name."""
    return {name: float(i + 1) for i, name in enumerate(ROTATIONAL_COEFFICIENTS)}


def test_rotational_names_and_units():
    assert len(ROTATIONAL_COEFFICIENTS) == 48
    assert len(set(ROTATIONAL_COEFFICIENTS)) == 48
    expected = {
        "kaa": "N*m/rad", "kab": "N*m/rad", "kba": "N*m/rad", "kbb": "N*m/rad",
        "kza": "N/rad", "kzb": "N/rad", "kaz": "N", "kbz": "N",
        "kxa": "N/rad", "kxb": "N/rad", "kya": "N/rad", "kyb": "N/rad",
        "kax": "N", "kbx": "N", "kay": "N", "kby": "N",
        "caa": "N*m*s/rad", "cbb": "N*m*s/rad", "cza": "N*s/rad", "caz": "N*s",
        "cxa": "N*s/rad", "cby": "N*s",
        "maa": "kg*m**2", "mab": "kg*m**2", "mza": "kg*m/rad", "mbz": "kg*m",
        "mxa": "kg*m/rad", "max": "kg*m", "may": "kg*m",
        "kxx": "N/m", "czz": "N*s/m", "mxy": "kg",
    }  # fmt: skip
    for name, unit in expected.items():
        assert coefficient_units(name) == unit, name
    for name in ROTATIONAL_COEFFICIENTS:
        si = coefficient_units(name)
        prefix, row, col = name
        length_power = (row in "ab") + (col in "ab")
        base = {"k": "N/m", "c": "N*s/m", "m": "kg"}[prefix]
        assert (
            Q_(1.0, si).dimensionality
            == (Q_(1.0, base) * Q_(1.0, "m") ** length_power).dimensionality
        ), name


def test_dof_mapping_3_and_5():
    plain = BearingElement(n=0, kxx=1e6, cxx=1e2, kzz=1e5)
    assert plain.dof_mapping() == {"x_0": 0, "y_0": 1, "z_0": 2}
    assert plain.K(0).shape == (3, 3)

    tilt = BearingElement(n=0, kxx=1e6, cxx=1e2, kzz=1e5, kaa=2e4)
    assert tilt.dof_mapping() == {
        "x_0": 0,
        "y_0": 1,
        "z_0": 2,
        "alpha_0": 3,
        "beta_0": 4,
    }
    assert tuple(tilt.dof_local_index()._fields) == (
        "x_0",
        "y_0",
        "z_0",
        "alpha_0",
        "beta_0",
    )
    for matrix in (tilt.K(0), tilt.C(0), tilt.M(0), tilt.G()):
        assert matrix.shape == (5, 5)

    assert len(BearingElement(n=0, kxx=1, cxx=1, cza=3.0).dof_mapping()) == 5
    assert len(BearingElement(n=0, kxx=1, cxx=1, mbb=3.0).dof_mapping()) == 5


def test_rotational_zero_is_not_created():
    speed = [100.0, 200.0, 300.0]
    for zero in (0, 0.0, [0.0, 0.0, 0.0], np.zeros(3), Q_(0.0, "N*m/rad")):
        bearing = BearingElement(n=0, kxx=1e6, cxx=1e2, kaa=zero, speed=speed)
        assert bearing.dof_mapping() == {"x_0": 0, "y_0": 1, "z_0": 2}
        assert "kaa" not in bearing.__dict__
        assert "kaa_interpolated" not in bearing.__dict__
        assert bearing._get_coefficient_list() == TRANSLATIONAL
    partly = BearingElement(n=0, kxx=1e6, cxx=1e2, kaa=[0.0, 0.0, 1.0], speed=speed)
    assert partly._get_coefficient_list() == TRANSLATIONAL + ["kaa"]


def test_rotational_matrix_positions():
    values = _distinct_rotational_values()
    bearing = BearingElement(
        n=0,
        kxx=1e6,
        kyy=2e6,
        kxy=3e6,
        kyx=4e6,
        kzz=5e6,
        cxx=10.0,
        cyy=20.0,
        cxy=30.0,
        cyx=40.0,
        czz=50.0,
        mxx=0.1,
        myy=0.2,
        mxy=0.3,
        myx=0.4,
        mzz=0.5,
        **values,
    )
    symbols = "xyzab"
    translational = {
        "k": [[1e6, 3e6, 0], [4e6, 2e6, 0], [0, 0, 5e6]],
        "c": [[10.0, 30.0, 0], [40.0, 20.0, 0], [0, 0, 50.0]],
        "m": [[0.1, 0.3, 0], [0.4, 0.2, 0], [0, 0, 0.5]],
    }
    for prefix, method in (("k", bearing.K), ("c", bearing.C), ("m", bearing.M)):
        matrix = method(0)
        expected = np.zeros((5, 5))
        expected[:3, :3] = translational[prefix]
        for i, row in enumerate(symbols):
            for j, col in enumerate(symbols):
                name = f"{prefix}{row}{col}"
                if name in values:
                    expected[i, j] = values[name]
        assert_allclose(matrix, expected, rtol=0, atol=0)
        assert matrix[3, 3] == values[f"{prefix}aa"]
        assert matrix[3, 4] == values[f"{prefix}ab"]
        assert matrix[4, 3] == values[f"{prefix}ba"]
        assert matrix[2, 3] == values[f"{prefix}za"]
        assert matrix[3, 2] == values[f"{prefix}az"]
        assert matrix[0, 4] == values[f"{prefix}xb"]
        assert matrix[4, 1] == values[f"{prefix}by"]
        assert matrix[0, 2] == matrix[2, 0] == matrix[1, 2] == matrix[2, 1] == 0

    tilt = BearingElement(n=0, kxx=1e6, cxx=1e2, kzz=1e5, kaa=2e4, kbb=3e4, kza=7.0)
    # fmt: off
    assert_allclose(tilt.K(0), np.array(
        [[1e6, 0.0, 0.0, 0.0, 0.0],
         [0.0, 1e6, 0.0, 0.0, 0.0],
         [0.0, 0.0, 1e5, 7.0, 0.0],
         [0.0, 0.0, 0.0, 2e4, 0.0],
         [0.0, 0.0, 0.0, 0.0, 3e4]]), rtol=0, atol=0)
    # fmt: on


def test_rotational_link_block_form():
    linked = BearingElement(n=0, n_link=7, kxx=1e6, cxx=1e2, kaa=2e4, caa=3.0)
    grounded = BearingElement(n=0, kxx=1e6, cxx=1e2, kaa=2e4, caa=3.0)
    for name in ("K", "C", "M"):
        block = getattr(grounded, name)(0)
        expected = np.block([[block, -block], [-block, block]])
        assert_allclose(getattr(linked, name)(0), expected, rtol=0, atol=0)
    assert linked.K(0).shape == (10, 10)
    assert linked.dof_mapping() == grounded.dof_mapping()


def test_rotational_tables_are_interpolated():
    speed = [100.0, 200.0, 300.0]
    frequency = [50.0, 150.0]
    kaa = [[1e4, 2e4], [3e4, 4e4], [5e4, 6e4]]
    bearing = BearingElement(
        n=0,
        kxx=np.ones((3, 2)) * 1e6,
        cxx=np.ones((3, 2)) * 1e2,
        kaa=kaa,
        kza=[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        speed=speed,
        frequency=frequency,
        interpolation="linear",
    )
    assert bearing.kaa_interpolated.kind == "grid"
    assert bearing.K(frequency=100.0, speed=200.0)[3, 3] == pytest.approx(3.5e4)
    assert bearing.K(frequency=100.0, speed=200.0)[2, 3] == pytest.approx(3.5)


def test_unknown_coefficient_names_raise():
    for name in ("kxz", "kzx", "cyz", "mzy", "czx"):
        with pytest.raises(TypeError, match=name):
            BearingElement(n=0, kxx=1e6, cxx=1e2, **{name: 1.0})
    for name in ("kzz_extra", "color_map", "kaq"):
        BearingElement(n=0, kxx=1e6, cxx=1e2, **{name: 1.0})
    with pytest.raises(TypeError, match="kzy"):
        CylindricalBearing(
            n=0,
            speed=Q_([1500, 2000], "RPM"),
            weight=525,
            bearing_length=Q_(30, "mm"),
            journal_diameter=Q_(100, "mm"),
            radial_clearance=Q_(0.1, "mm"),
            oil_viscosity=0.1,
            kzy=1.0,
        )
    with pytest.raises(TypeError, match="kxz"):
        BearingElement(n=0, kxx=1e6, cxx=1e2, kxz=0.0)


def test_rotational_pint_quantities_convert_to_si():
    values = _distinct_rotational_values()
    quantities = {
        name: Q_(value, coefficient_units(name)).to(
            NON_SI_UNITS[coefficient_units(name)]
        )
        for name, value in values.items()
    }
    bearing = BearingElement(n=0, kxx=1e6, cxx=1e2, **quantities)
    for name, value in values.items():
        assert_allclose(getattr(bearing, name), [value], rtol=1e-12, err_msg=name)
        assert not np.isclose(quantities[name].m, value), name

    bearing = BearingElement(
        n=0,
        kxx=1e6,
        cxx=1e2,
        kaa=Q_([1.0, 2.0], "kN*m/rad"),
        cza=Q_([3.0, 4.0], "N*s/mrad"),
        speed=Q_([1000, 2000], "RPM"),
    )
    assert_allclose(bearing.kaa, [1e3, 2e3], rtol=1e-12)
    assert_allclose(bearing.cza, [3e3, 4e3], rtol=1e-12)


def test_format_table_rotational_units():
    bearing = BearingElement(
        n=0,
        kxx=1e6,
        cxx=1e2,
        kaa=[2e4, 4e4],
        kza=[3.0, 5.0],
        kaz=[7.0, 9.0],
        caa=[1.0, 1.0],
        maa=[0.5, 0.5],
        speed=[100.0, 200.0],
    )
    table = bearing.format_table(coefficients=["kaa", "kza"])
    header = table.field_names
    assert header == ["Speed [rad/s]", "kaa [N*m/rad]", "kza [N/rad]"]
    assert table.rows[0] == [100.0, 2e4, 3.0]
    assert table.rows[-1] == [200.0, 4e4, 5.0]

    table = bearing.format_table(coefficients=["kxx", "kaz", "caa", "cxx"])
    assert table.field_names == [
        "Speed [rad/s]",
        "kxx [N/m]",
        "kaz [N]",
        "caa [N*m*s/rad]",
        "cxx [N*s/m]",
    ]

    table = bearing.format_table(
        coefficients=["kxx", "kaa"], stiffness_units="lbf/inch"
    )
    assert table.field_names[1:] == ["kxx [lbf/inch]", "kaa [N*m/rad]"]
    table = bearing.format_table(
        coefficients=["kaa", "kxx"], stiffness_units="kN*m/rad"
    )
    assert table.field_names[1:] == ["kaa [kN*m/rad]", "kxx [N/m]"]
    assert table.rows[0][1] == pytest.approx(20.0)

    default = bearing.format_table()
    assert default.field_names[-4:] == [
        "kaa [N*m/rad]",
        "kza [N/rad]",
        "kaz [N]",
        "caa [N*m*s/rad]",
    ]

    plain = bearing_example()
    table = plain.format_table(speed=[0.0, 100.0], coefficients=["kaa", "kzb"])
    assert table.field_names == ["Speed [rad/s]", "kaa [N*m/rad]", "kzb [N/rad]"]
    assert table.rows == [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]]


def test_plot_rotational_units():
    bearing = BearingElement(
        n=0, kxx=1e6, cxx=1e2, kaa=[2e4, 4e4], kbb=[2e4, 4e4], speed=[100.0, 200.0]
    )
    fig = bearing.plot(["kaa", "kbb"])
    assert len(fig.data) == 2
    assert "N*m/rad" in fig.data[0].hovertemplate
    assert_allclose(fig.data[0].y[[0, -1]], [2e4, 4e4])
    fig = bearing.plot("kaa", stiffness_units="kN*m/rad")
    assert_allclose(fig.data[0].y[[0, -1]], [20.0, 40.0])
    with pytest.raises(ValueError, match="same units"):
        bearing.plot(["kxx", "kaa"])
    fig = bearing.plot("kxx")
    assert "Coefficient (N/m)" in fig.data[0].hovertemplate


def test_lazy_creation_keeps_existing_outputs(tmp_path):
    bearing = bearing_example()
    assert bearing._get_coefficient_list() == TRANSLATIONAL

    bearing.save(tmp_path / "save.toml")
    assert (tmp_path / "save.toml").read_text() == BEARING_EXAMPLE_TOML
    bearing.save(tmp_path / "save.json")
    bearing.save_coefficient_table(tmp_path / "table.toml")
    bearing.save_coefficient_table(tmp_path / "table.json")
    seal = seal_example()
    seal.save(tmp_path / "seal.toml")
    seal.save(tmp_path / "seal.json")
    for name, digest in BASELINE_SHA256.items():
        assert _sha256(tmp_path / name) == digest, name

    table_text = f"{bearing.format_table()}\n{seal.format_table()}".replace(
        "\r\n", "\n"
    )
    assert sha256(table_text.encode()).hexdigest() == BASELINE_FORMAT_TABLE_SHA256
    lines = str(bearing.format_table()).splitlines()
    assert lines[1] == BASELINE_FORMAT_TABLE_HEADER
    assert lines[3] == BASELINE_FORMAT_TABLE_ROW

    assert repr(bearing).count("=") == 20
    assert "kaa" not in repr(bearing)


def test_rotational_equality():
    plain = BearingElement(n=0, kxx=1e6, cxx=1e2)
    tilt = BearingElement(n=0, kxx=1e6, cxx=1e2, kaa=2e4)
    zero = BearingElement(n=0, kxx=1e6, cxx=1e2, kaa=0.0)
    assert plain == zero
    assert plain != tilt
    assert tilt != plain
    assert tilt == BearingElement(n=0, kxx=1e6, cxx=1e2, kaa=2e4)
    assert tilt != BearingElement(n=0, kxx=1e6, cxx=1e2, kaa=3e4)
    assert tilt != BearingElement(n=0, kxx=1e6, cxx=1e2, kbb=2e4)
    assert "kaa=[20000.0]" in repr(tilt)


def test_speed_extrapolation_hold_above(tmp_path):
    with pytest.raises(ValueError, match="speed_extrapolation"):
        BearingElement(n=0, kxx=1e6, cxx=0, speed_extrapolation="invalid")

    speed = [100.0, 200.0, 300.0]
    kzz = [9e8, 6e8, 4e8]
    kaa = [9e6, 6e6, 4e6]
    held = BearingElement(
        n=0,
        kxx=0,
        cxx=0,
        kzz=kzz,
        kaa=kaa,
        speed=speed,
        speed_extrapolation="hold_above",
        tag="thrust",
    )
    linear = BearingElement(n=0, kxx=0, cxx=0, kzz=kzz, kaa=kaa, speed=speed)
    assert held != linear
    assert not held.radial_support

    with pytest.warns(UserWarning, match="speed_extrapolation='hold_above'"):
        K_high = held.K(1000.0)
    assert_allclose(K_high, held.K(300.0), rtol=1e-14)
    # warns once per element
    assert_allclose(held.K(2000.0), held.K(300.0), rtol=1e-14)

    table = held.format_table(speed=[300.0, 1000.0], coefficients=["kzz", "kaa"])
    assert table.rows[0][1:] == table.rows[1][1:]

    file = tmp_path / "held.toml"
    held.save(file)
    loaded = BearingElement.load(file)
    assert loaded == held
    with pytest.warns(UserWarning, match="hold_above"):
        assert_allclose(loaded.K(1000.0), held.K(300.0), rtol=1e-14)

    table_file = tmp_path / "held_table.toml"
    held.save_coefficient_table(table_file)
    reloaded = BearingElement.load(table_file)
    assert reloaded == held
    with pytest.warns(UserWarning, match="hold_above"):
        assert_allclose(reloaded.K(1000.0), held.K(300.0), rtol=1e-14)


@pytest.mark.parametrize("suffix", [".toml", ".json"])
def test_rotational_save_load_round_trip(tmp_path, suffix):
    speed = [100.0, 200.0, 300.0]
    frequency = [50.0, 150.0]
    rng = np.random.default_rng(0)
    tilt_2d = {
        name: rng.uniform(1.0, 2.0, (3, 2)) * scale
        for name, scale in (("kaa", 1e4), ("kbb", 1e4), ("kza", 10.0), ("caa", 5.0))
    }
    bearing = BearingElement(
        n=3,
        kxx=np.full((3, 2), 1e6),
        cxx=np.full((3, 2), 1e2),
        kzz=rng.uniform(1e5, 2e5, (3, 2)),
        speed=speed,
        frequency=frequency,
        tag="tilt2d",
        **tilt_2d,
    )
    file = tmp_path / f"tilt{suffix}"
    bearing.save(file)
    loaded = BearingElement.load(file)
    assert loaded == bearing
    assert loaded._get_coefficient_list() == bearing._get_coefficient_list()
    assert len(loaded.dof_mapping()) == 5
    for f, w in ((50.0, 100.0), (120.0, 250.0), (150.0, 300.0)):
        for name in ("K", "C", "M"):
            assert_allclose(
                getattr(loaded, name)(frequency=f, speed=w),
                getattr(bearing, name)(frequency=f, speed=w),
                rtol=1e-15,
            )

    table_file = tmp_path / f"table{suffix}"
    bearing.save_coefficient_table(table_file)
    table = BearingElement.load(table_file)
    assert table == bearing

    bearing_1d = BearingElement(
        n=0, kxx=1e6, cxx=1e2, kaa=[1e4, 2e4, 3e4], mbb=0.3, speed=speed
    )
    file = tmp_path / f"tilt1d{suffix}"
    bearing_1d.save(file)
    loaded = BearingElement.load(file)
    assert loaded == bearing_1d
    assert_allclose(loaded.K(150.0), bearing_1d.K(150.0), rtol=1e-15)
    assert_allclose(loaded.M(150.0), bearing_1d.M(150.0), rtol=1e-15)


def test_rotational_pickle():
    bearing = BearingElement(n=0, kxx=1e6, cxx=1e2, kaa=2e4, cbb=1.0)
    restored = pickle.loads(pickle.dumps(bearing))
    assert restored == bearing
    assert_allclose(restored.K(10.0), bearing.K(10.0))


def test_st_bearing_element_accepts_rotational_coefficients():
    elements = ST_BearingElement(
        n=1,
        kxx=[1e6, 2e6],
        cxx=[1e3, 2e3],
        kaa=[3e4, 4e4],
        kza=Q_(5.0, "N/mrad"),
        is_random=["kxx", "cxx", "kaa"],
    )
    bearings = list(iter(elements))
    assert [b.kaa for b in bearings] == [[3e4], [4e4]]
    assert all(b.kza == [5e3] for b in bearings)
    assert all(len(b.dof_mapping()) == 5 for b in bearings)
    fig = elements.plot_random_var(["kaa"])
    assert len(fig.data) > 0
    with pytest.raises(TypeError, match="kxz"):
        ST_BearingElement(n=1, kxx=[1e6, 2e6], cxx=1e3, kxz=1.0, is_random=["kxx"])


def test_st_bearing_element_accepts_axial_coefficients():
    elements = ST_BearingElement(
        n=1,
        kxx=0,
        cxx=0,
        kzz=[1e9, 2e9],
        czz=Q_(3.0, "kN*s/m"),
        kaa=[1e6, 2e6],
        is_random=["kzz", "kaa"],
    )
    bearings = list(iter(elements))
    assert [b.kzz for b in bearings] == [[1e9], [2e9]]
    assert all(b.czz == [3e3] for b in bearings)
    assert [b.kaa for b in bearings] == [[1e6], [2e6]]
    K = bearings[1].K(0)
    dofs = bearings[1].dof_mapping()
    assert K[dofs["z_0"], dofs["z_0"]] == 2e9
    radial = ST_BearingElement(
        n=1, kxx=[1e6, 2e6], cxx=1e3, kzz=5e8, czz=1e3, is_random=["kxx"]
    )
    assert all(b.kzz == [5e8] and b.czz == [1e3] for b in radial)
