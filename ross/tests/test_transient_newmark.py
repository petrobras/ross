import pytest
from numpy.testing import assert_allclose
import numpy as np
from scipy import integrate

from ross.bearing_seal_element import BearingElement
from ross.disk_element import DiskElement
from ross.materials import steel
from ross.rotor_assembly import Rotor
from ross.shaft_element import ShaftElement
from ross.utils import newmark


@pytest.fixture
def rotor1():
    #  Rotor with damping
    #  Rotor with 6 shaft elements, 2 disks and 2 bearings
    i_d = 0
    o_d = 0.05
    n = 6
    L = [0.25 for _ in range(n)]

    shaft_elem = [
        ShaftElement(
            l,
            i_d,
            o_d,
            material=steel,
            shear_effects=True,
            rotary_inertia=True,
            gyroscopic=True,
            alpha=10,
            beta=1e-4,
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(2, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(4, steel, 0.07, 0.05, 0.35)

    stfx = 1e6
    stfy = 1e6
    c = 1e3
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=c, cyy=c)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=c, cyy=c)

    return Rotor(shaft_elem, [disk0, disk1], [bearing0, bearing1])


@pytest.fixture
def rotor2():
    #  Rotor with damping
    #  Rotor with 6 shaft elements, 2 disks and 2 bearings with frequency dependent coefficients
    i_d = 0
    o_d = 0.05
    n = 6
    L = [0.25 for _ in range(n)]

    shaft_elem = [
        ShaftElement(
            l,
            i_d,
            o_d,
            material=steel,
            shear_effects=True,
            rotary_inertia=True,
            gyroscopic=True,
            alpha=10,
            beta=1e-4,
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(2, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(4, steel, 0.07, 0.05, 0.35)

    stfx = [1e6, 1.5e6]
    stfy = [1e6, 1.5e6]
    c = [1e3, 1.5e3]
    frequency = [50, 5000]
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=c, cyy=c, speed=frequency)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=c, cyy=c, speed=frequency)

    return Rotor(
        shaft_elem,
        [disk0, disk1],
        [bearing0, bearing1],
    )


def simulation_parameters():
    dt = 5e-4
    t0 = 0
    tf = 3.5
    t = np.arange(t0, tf + dt, dt)

    step1 = np.where(t == 3.0)[0][0]
    step2 = len(t) - 1

    probe_node = 3
    number_dof = 6
    dofx = probe_node * number_dof
    dofy = dofx + 1

    probe_params = {"time": [step1, step2], "dofs": [dofx, dofy]}

    return t, probe_params


def unbalance_force(rotor, speed, t):
    nodes = [2, 4]
    mag_unb = [0.01, 0.01]
    phase_unb = [np.pi / 2, 0]

    num_dof = rotor.number_dof
    F_size = rotor.ndof

    F = np.zeros((len(t), F_size))

    speed_is_array = isinstance(speed, (list, tuple, np.ndarray))

    if speed_is_array:
        theta = integrate.cumulative_trapezoid(speed, t, initial=0)
    else:
        theta = speed * t

    for i, node in enumerate(nodes):
        phi = phase_unb[i] + theta

        Fx = mag_unb[i] * (speed**2) * np.cos(phi)
        Fy = mag_unb[i] * (speed**2) * np.sin(phi)

        F[:, node * num_dof + 0] += Fx
        F[:, node * num_dof + 1] += Fy

    return F


def test_for_cte_speed(rotor1, rotor2):
    # Test for constant speed
    t, probe_params = simulation_parameters()
    speed = 50.0

    F = unbalance_force(rotor1, speed, t)

    response1 = rotor1.run_time_response(speed, F, t, method="newmark")
    response2 = rotor2.run_time_response(speed, F, t, method="newmark")

    s0 = probe_params["time"][0]
    s1 = probe_params["time"][1]
    dofx = probe_params["dofs"][0]
    dofy = probe_params["dofs"][1]

    assert_allclose(response1.yout[s0:s1, dofx], response2.yout[s0:s1, dofx])
    assert_allclose(response1.yout[s0:s1, dofy], response2.yout[s0:s1, dofy])

    change_sign = np.where(np.diff(np.sign(response1.yout[s0:s1, dofx])))[0]
    freq = 1 / (t[change_sign[2]] - t[change_sign[0]])
    abs_max = np.max(np.abs(response1.yout[s0:s1, dofx]))

    assert_allclose(freq, 7.968127, rtol=1e-3, atol=1e-2)
    assert_allclose(abs_max, 7.449248e-05, rtol=1e-3, atol=1e-6)


def test_for_var_speed_1(rotor1):
    # Test for variable speed and bearings with fixed coefficients
    t, probe_params = simulation_parameters()
    speed = np.linspace(50, 500, len(t))

    F = unbalance_force(rotor1, speed, t)

    # Running with direct method
    resp_common = rotor1.run_time_response(speed, F, t)

    # Running with pseudo-modal method
    resp_pseudo_modal = rotor1.run_time_response(
        speed, F, t, model_reduction={"num_modes": 24}
    )

    # Running with pseudo-modal method and add_to_RHS callable function
    def unb_force(step, **curr_state):
        return F[step, :]

    resp_add_to_RHS = rotor1.run_time_response(
        speed,
        np.zeros((len(t), rotor1.ndof)),
        t,
        add_to_RHS=unb_force,
        model_reduction={"num_modes": 24},
        progress_interval=5,
    )

    n = len(t)
    s0 = probe_params["time"][0]
    s1 = probe_params["time"][1]
    dofx = probe_params["dofs"][0]
    dofy = probe_params["dofs"][1]

    mse_x = 1 / n * np.sum(resp_pseudo_modal.yout[s0:s1, dofx] ** 2)
    mse_y = 1 / n * np.sum(resp_pseudo_modal.yout[s0:s1, dofy] ** 2)

    assert_allclose(mse_x, np.float64(1.608634e-09), rtol=1e-3, atol=1e-11)
    assert_allclose(mse_y, np.float64(1.617385e-09), rtol=1e-3, atol=1e-11)

    assert_allclose(
        resp_pseudo_modal.yout[s0:s1, dofx], resp_add_to_RHS.yout[s0:s1, dofx]
    )
    assert_allclose(
        resp_pseudo_modal.yout[s0:s1, dofy], resp_add_to_RHS.yout[s0:s1, dofy]
    )

    change_sign = np.where(np.diff(np.sign(resp_common.yout[s0:s1, dofx])))[0]
    freq = 1 / (t[change_sign[2]] - t[change_sign[0]])
    abs_max = np.max(np.abs(resp_common.yout[s0:s1, dofx]))

    assert_allclose(freq, 68.96552, rtol=1e-3, atol=1e-2)
    assert_allclose(abs_max, 0.000152, rtol=1e-3, atol=1e-6)


def test_for_var_speed_2(rotor2):
    # Test for variable speed and bearings with frequency dependent coefficients
    t, probe_params = simulation_parameters()
    speed = np.linspace(50, 500, len(t))

    F = unbalance_force(rotor2, speed, t)

    # Running with direct method
    resp_common = rotor2.run_time_response(speed, F, t)

    # Running with pseudo-modal method
    resp_pseudo_modal = rotor2.run_time_response(
        speed, F, t, model_reduction={"num_modes": 24}
    )

    # Running with pseudo-modal method and add_to_RHS callable function
    def unb_force(step, **curr_state):
        return F[step, :]

    resp_add_to_RHS = rotor2.run_time_response(
        speed,
        np.zeros((len(t), rotor2.ndof)),
        t,
        add_to_RHS=unb_force,
        model_reduction={"num_modes": 24},
        progress_interval=5,
    )

    n = len(t)
    s0 = probe_params["time"][0]
    s1 = probe_params["time"][1]
    dofx = probe_params["dofs"][0]
    dofy = probe_params["dofs"][1]

    mse_x = 1 / n * np.sum(resp_pseudo_modal.yout[s0:s1, dofx] ** 2)
    mse_y = 1 / n * np.sum(resp_pseudo_modal.yout[s0:s1, dofy] ** 2)

    assert_allclose(mse_x, np.float64(1.627082e-09), rtol=1e-3, atol=1e-11)
    assert_allclose(mse_y, np.float64(1.635272e-09), rtol=1e-3, atol=1e-11)

    assert_allclose(
        resp_pseudo_modal.yout[s0:s1, dofx], resp_add_to_RHS.yout[s0:s1, dofx]
    )
    assert_allclose(
        resp_pseudo_modal.yout[s0:s1, dofy], resp_add_to_RHS.yout[s0:s1, dofy]
    )

    change_sign = np.where(np.diff(np.sign(resp_common.yout[s0:s1, dofx])))[0]
    freq = 1 / (t[change_sign[2]] - t[change_sign[0]])
    abs_max = np.max(np.abs(resp_common.yout[s0:s1, dofx]))

    assert_allclose(freq, 68.96552, rtol=1e-3, atol=1e-2)
    assert_allclose(abs_max, 0.000153, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("speed", [0.0, 100.0, 500.0])
def test_newmark_cached_lu_matches_uncached_solve(rotor1, speed):
    t = np.linspace(0.0, 0.25, 501)
    F = np.zeros((len(t), rotor1.ndof))
    dof_x = 2 * rotor1.number_dof
    dof_y = dof_x + 1
    F[:, dof_x] = 20.0 * np.cos(40.0 * t)
    F[:, dof_y] = 20.0 * np.sin(40.0 * t)

    M = rotor1.M()
    C = rotor1.C(speed) + rotor1.G() * speed
    K = rotor1.K(speed)
    gamma = 0.5
    beta = 0.25

    # Reference: direct uncached step-by-step Newmark-beta solve (Newmark 1959).
    y = np.zeros(rotor1.ndof)
    ydot = np.zeros(rotor1.ndof)
    y2dot = np.zeros(rotor1.ndof)
    ref = np.zeros((len(t), rotor1.ndof))
    for step in range(1, len(t)):
        dt = t[step] - t[step - 1]
        ydot_pred = ydot + (1.0 - gamma) * dt * y2dot
        y_pred = y + dt * ydot + (0.5 - beta) * (dt**2) * y2dot
        J = M + gamma * dt * C + beta * (dt**2) * K
        y2dot = np.linalg.solve(J, F[step] - C @ ydot_pred - K @ y_pred)
        ydot = ydot_pred + gamma * dt * y2dot
        y = y_pred + beta * (dt**2) * y2dot
        ref[step] = y

    yout_cached = newmark(
        lambda step, **state: (M, C, K, F[step]),
        lambda step, **state: F[step],
        t,
        rotor1.ndof,
        gamma=gamma,
        beta=beta,
    )
    yout_rotor = rotor1.run_time_response(speed, F, t, method="newmark").yout

    assert_allclose(yout_cached, ref, rtol=1e-11, atol=1e-14)
    assert_allclose(yout_rotor, ref, rtol=1e-11, atol=1e-14)


@pytest.mark.parametrize(
    "force_scale, stiffness_variation",
    [(20.0, 1.5), (1e-4, 0.01)],
)
def test_newmark_in_place_matrix_mutation(rotor1, force_scale, stiffness_variation):
    t = np.linspace(0.0, 0.1, 201)
    speed = 100.0
    F = np.zeros((len(t), rotor1.ndof))
    dof_x = 2 * rotor1.number_dof
    dof_y = dof_x + 1
    F[:, dof_x] = force_scale * np.cos(40.0 * t)
    F[:, dof_y] = force_scale * np.sin(40.0 * t)

    M = rotor1.M()
    C = rotor1.C(speed) + rotor1.G() * speed
    K_base = rotor1.K(speed)
    K_inplace = K_base.copy()
    k_id = id(K_inplace)

    def system_inplace(step, **state):
        scale = 1.0 + stiffness_variation * (1.0 - np.cos(25.0 * t[step]))
        np.multiply(K_base, scale, out=K_inplace)
        assert id(K_inplace) == k_id
        return M, C, K_inplace, F[step]

    def system_fresh(step, **state):
        scale = 1.0 + stiffness_variation * (1.0 - np.cos(25.0 * t[step]))
        return M, C, K_base * scale, F[step]

    rhs = lambda step, **state: F[step]
    yout_inplace = newmark(system_inplace, rhs, t, rotor1.ndof)
    yout_fresh = newmark(system_fresh, rhs, t, rotor1.ndof)

    assert_allclose(yout_inplace, yout_fresh, rtol=1e-11, atol=1e-14)
