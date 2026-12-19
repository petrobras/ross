import pickle
import warnings
from copy import deepcopy as copy
from pathlib import Path
from tempfile import tempdir
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import linalg as la
from scipy.signal import find_peaks
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal

from ross import SensitivityResults
from ross.bearing_seal_element import *
from ross.coupling_element import CouplingElement
from ross.disk_element import *
from ross.materials import Material, steel
from ross.motors.electric_motor import ElectricMotor, motor_example
from ross.coupling_element import CouplingElement
from ross.bearings.magnetic.amb_models import rotor_example_amb_simple
from ross.multi_rotor.multi_rotor import two_shaft_rotor_example
from ross.point_mass import *
from ross.probe import Probe
from ross.rotor_assembly import *
from ross.rotor_assembly import _shaft_envelope
from ross.shaft_element import *
from ross.units import Q_
from ross.utils import convert_6dof_to_4dof, convert_6dof_to_torsional
from ross.results import AmbTimeResponseResults


def get_dofs(ndof):
    dofs_6 = np.arange(2, ndof, 3)
    dofs_4 = np.setdiff1d(np.arange(0, ndof), dofs_6)
    return dofs_4, dofs_6


@pytest.fixture
def rotor1():
    #  Rotor without damping with 2 shaft elements - no disks and no bearings
    le_ = 0.25
    i_d_ = 0
    o_d_ = 0.05

    tim0 = ShaftElement(
        le_,
        i_d_,
        o_d_,
        material=steel,
        shear_effects=True,
        rotary_inertia=True,
        gyroscopic=True,
    )
    tim1 = ShaftElement(
        le_,
        i_d_,
        o_d_,
        material=steel,
        shear_effects=True,
        rotary_inertia=True,
        gyroscopic=True,
    )

    shaft_elm = [tim0, tim1]
    return Rotor(shaft_elm)


def test_index_eigenvalues_rotor1(rotor1):
    evalues = np.array(
        [
            -3.8 + 68.6j,
            -3.8 - 68.6j,
            -1.8 + 30.0j,
            -1.8 - 30.0j,
            -0.7 + 14.4j,
            -0.7 - 14.4j,
        ]
    )
    evalues2 = np.array(
        [0.0 + 68.7j, 0.0 - 68.7j, 0.0 + 30.1j, 0.0 - 30.1j, -0.0 + 14.4j, -0.0 - 14.4j]
    )
    assert_almost_equal([4, 2, 0, 1, 3, 5], rotor1._index(evalues))
    assert_almost_equal([4, 2, 0, 1, 3, 5], rotor1._index(evalues2))


def test_mass_matrix_rotor1(rotor1):
    # fmt: off
    M4r1 = np.array([[ 1.421,  0.   ,  0.   ,  0.049,  0.496,  0.   ,  0.   , -0.031,  0.   ,  0.   ,  0.   ,  0.   ],
                    [ 0.   ,  1.421, -0.049,  0.   ,  0.   ,  0.496,  0.031,  0.   ,  0.   ,  0.   ,  0.   ,  0.   ],
                    [ 0.   , -0.049,  0.002,  0.   ,  0.   , -0.031, -0.002,  0.   ,  0.   ,  0.   ,  0.   ,  0.   ],
                    [ 0.049,  0.   ,  0.   ,  0.002,  0.031,  0.   ,  0.   , -0.002,  0.   ,  0.   ,  0.   ,  0.   ],
                    [ 0.496,  0.   ,  0.   ,  0.031,  2.841,  0.   ,  0.   ,  0.   ,  0.496,  0.   ,  0.   , -0.031],
                    [ 0.   ,  0.496, -0.031,  0.   ,  0.   ,  2.841,  0.   ,  0.   ,  0.   ,  0.496,  0.031,  0.   ],
                    [ 0.   ,  0.031, -0.002,  0.   ,  0.   ,  0.   ,  0.005,  0.   ,  0.   , -0.031, -0.002,  0.   ],
                    [-0.031,  0.   ,  0.   , -0.002,  0.   ,  0.   ,  0.   ,  0.005,  0.031,  0.   ,  0.   , -0.002],
                    [ 0.   ,  0.   ,  0.   ,  0.   ,  0.496,  0.   ,  0.   ,  0.031,  1.421,  0.   ,  0.   , -0.049],
                    [ 0.   ,  0.   ,  0.   ,  0.   ,  0.   ,  0.496, -0.031,  0.   ,  0.   ,  1.421,  0.049,  0.   ],
                    [ 0.   ,  0.   ,  0.   ,  0.   ,  0.   ,  0.031, -0.002,  0.   ,  0.   ,  0.049,  0.002,  0.   ],
                    [ 0.   ,  0.   ,  0.   ,  0.   , -0.031,  0.   ,  0.   , -0.002, -0.049,  0.   ,  0.   ,  0.002]])
    M6r1 = np.array([[ 1.278, 0.   , 0.639, 0.   , 0.   , 0.],
                     [ 0.   , 0.   , 0.   , 0.   , 0.   , 0.],
                     [ 0.639, 0.   , 2.556, 0.   , 0.639, 0.],
                     [ 0.   , 0.   , 0.   , 0.001, 0.   , 0.],
                     [ 0.   , 0.   , 0.639, 0.   , 1.278, 0.],
                     [ 0.   , 0.   , 0.   , 0.   , 0.   , 0.]])
    # fmt: on
    dofs_4, dofs_6 = get_dofs(rotor1.ndof)
    assert_almost_equal(rotor1.M(0)[np.ix_(dofs_4, dofs_4)], M4r1, decimal=3)
    assert_almost_equal(rotor1.M(0)[np.ix_(dofs_6, dofs_6)], M6r1, decimal=3)


def test_raise_if_element_outside_shaft():
    le_ = 0.25
    i_d_ = 0
    o_d_ = 0.05

    tim0 = ShaftElement(
        le_,
        i_d_,
        o_d_,
        material=steel,
        shear_effects=True,
        rotary_inertia=True,
        gyroscopic=True,
    )
    tim1 = ShaftElement(
        le_,
        i_d_,
        o_d_,
        material=steel,
        shear_effects=True,
        rotary_inertia=True,
        gyroscopic=True,
    )

    shaft_elm = [tim0, tim1]
    disk0 = DiskElement.from_geometry(3, steel, 0.07, 0.05, 0.28, tag="disk0")
    stf = 1e6
    bearing0 = BearingElement(0, kxx=stf, cxx=0, tag="bearing0")
    bearing1 = BearingElement(3, kxx=stf, cxx=0, tag="bearing1")
    bearings = [bearing0, bearing1]

    with pytest.raises(ValueError) as excinfo:
        Rotor(shaft_elm, [disk0])
    assert "Trying to set disk0 outside shaft" == str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        Rotor(shaft_elm, bearing_elements=bearings)
    assert "Trying to set bearing1 outside shaft" == str(excinfo.value)


@pytest.fixture
def rotor2():
    #  Rotor without damping with 2 shaft elements 1 disk and 2 bearings
    le_ = 0.25
    i_d_ = 0
    o_d_ = 0.05

    tim0 = ShaftElement(
        le_,
        i_d_,
        o_d_,
        material=steel,
        shear_effects=True,
        rotary_inertia=True,
        gyroscopic=True,
    )
    tim1 = ShaftElement(
        le_,
        i_d_,
        o_d_,
        material=steel,
        shear_effects=True,
        rotary_inertia=True,
        gyroscopic=True,
    )

    shaft_elm = [tim0, tim1]
    disk0 = DiskElement.from_geometry(1, steel, 0.07, 0.05, 0.28)
    stf = 1e6
    bearing0 = BearingElement(0, kxx=stf, cxx=0)
    bearing1 = BearingElement(2, kxx=stf, cxx=0)

    return Rotor(shaft_elm, [disk0], [bearing0, bearing1])


def test_rotor_equality(rotor1, rotor2):
    assert rotor1 != rotor2


@pytest.fixture
def rotor2_bearing_mass():
    #  Rotor without damping with 2 shaft elements 1 disk and 2 bearings
    le_ = 0.25
    i_d_ = 0
    o_d_ = 0.05

    tim0 = ShaftElement(
        le_,
        i_d_,
        o_d_,
        material=steel,
        shear_effects=True,
        rotary_inertia=True,
        gyroscopic=True,
    )
    tim1 = ShaftElement(
        le_,
        i_d_,
        o_d_,
        material=steel,
        shear_effects=True,
        rotary_inertia=True,
        gyroscopic=True,
    )

    shaft_elm = [tim0, tim1]
    disk0 = DiskElement.from_geometry(1, steel, 0.07, 0.05, 0.28)
    stf = 1e6
    m = 20e-3
    bearing0 = BearingElement(0, kxx=stf, cxx=0, mxx=m)
    bearing1 = BearingElement(2, kxx=stf, cxx=0, mxx=m)

    return Rotor(shaft_elm, [disk0], [bearing0, bearing1])


def test_mass_matrix_rotor2_with_bearing_mass(rotor2_bearing_mass):
    # fmt: off
    M4r2 = np.array([[ 1.441,  0.   ,  0.   ,  0.049,  0.496,  0.   ,  0.   , -0.031, 0.   ,  0.   ,  0.   ,  0.   ],
                    [ 0.   ,  1.441, -0.049,  0.   ,  0.   ,  0.496,  0.031,  0.   , 0.   ,  0.   ,  0.   ,  0.   ],
                    [ 0.   , -0.049,  0.002,  0.   ,  0.   , -0.031, -0.002,  0.   , 0.   ,  0.   ,  0.   ,  0.   ],
                    [ 0.049,  0.   ,  0.   ,  0.002,  0.031,  0.   ,  0.   , -0.002, 0.   ,  0.   ,  0.   ,  0.   ],
                    [ 0.496,  0.   ,  0.   ,  0.031, 35.431,  0.   ,  0.   ,  0.   , 0.496,  0.   ,  0.   , -0.031],
                    [ 0.   ,  0.496, -0.031,  0.   ,  0.   , 35.431,  0.   ,  0.   , 0.   ,  0.496,  0.031,  0.   ],
                    [ 0.   ,  0.031, -0.002,  0.   ,  0.   ,  0.   ,  0.183,  0.   , 0.   , -0.031, -0.002,  0.   ],
                    [-0.031,  0.   ,  0.   , -0.002,  0.   ,  0.   ,  0.   ,  0.183, 0.031,  0.   ,  0.   , -0.002],
                    [ 0.   ,  0.   ,  0.   ,  0.   ,  0.496,  0.   ,  0.   ,  0.031, 1.441,  0.   ,  0.   , -0.049],
                    [ 0.   ,  0.   ,  0.   ,  0.   ,  0.   ,  0.496, -0.031,  0.   , 0.   ,  1.441,  0.049,  0.   ],
                    [ 0.   ,  0.   ,  0.   ,  0.   ,  0.   ,  0.031, -0.002,  0.   , 0.   ,  0.049,  0.002,  0.   ],
                    [ 0.   ,  0.   ,  0.   ,  0.   , -0.031,  0.   ,  0.   , -0.002, -0.049,  0.   ,  0.   ,  0.002]])
    M6r2 = np.array([[ 1.278,  0.   ,  0.639,  0.   ,  0.   ,  0.],
                     [ 0.   ,  0.   ,  0.   ,  0.   ,  0.   ,  0.],
                     [ 0.639,  0.   , 35.146,  0.   ,  0.639,  0.],
                     [ 0.   ,  0.   ,  0.   ,  0.33 ,  0.   ,  0.],
                     [ 0.   ,  0.   ,  0.639,  0.   ,  1.278,  0.],
                     [ 0.   ,  0.   ,  0.   ,  0.   ,  0.   ,  0.]])
    # fmt: on
    dofs_4, dofs_6 = get_dofs(rotor2_bearing_mass.ndof)
    assert_almost_equal(
        rotor2_bearing_mass.M(0)[np.ix_(dofs_4, dofs_4)], M4r2, decimal=3
    )
    assert_almost_equal(
        rotor2_bearing_mass.M(0)[np.ix_(dofs_6, dofs_6)], M6r2, decimal=3
    )


def test_mass_matrix_rotor2(rotor2):
    # fmt: off
    M4r2 = np.array([[  1.421,   0.   ,   0.   ,   0.049,   0.496,   0.   ,   0.   ,  -0.031,   0.   ,   0.   ,   0.   ,   0.   ],
                    [  0.   ,   1.421,  -0.049,   0.   ,   0.   ,   0.496,   0.031,   0.   ,   0.   ,   0.   ,   0.   ,   0.   ],
                    [  0.   ,  -0.049,   0.002,   0.   ,   0.   ,  -0.031,  -0.002,   0.   ,   0.   ,   0.   ,   0.   ,   0.   ],
                    [  0.049,   0.   ,   0.   ,   0.002,   0.031,   0.   ,   0.   ,  -0.002,   0.   ,   0.   ,   0.   ,   0.   ],
                    [  0.496,   0.   ,   0.   ,   0.031,  35.431,   0.   ,   0.   ,   0.   ,   0.496,   0.   ,   0.   ,  -0.031],
                    [  0.   ,   0.496,  -0.031,   0.   ,   0.   ,  35.431,   0.   ,   0.   ,   0.   ,   0.496,   0.031,   0.   ],
                    [  0.   ,   0.031,  -0.002,   0.   ,   0.   ,   0.   ,   0.183,   0.   ,   0.   ,  -0.031,  -0.002,   0.   ],
                    [ -0.031,   0.   ,   0.   ,  -0.002,   0.   ,   0.   ,   0.   ,   0.183,   0.031,   0.   ,   0.   ,  -0.002],
                    [  0.   ,   0.   ,   0.   ,   0.   ,   0.496,   0.   ,   0.   ,   0.031,   1.421,   0.   ,   0.   ,  -0.049],
                    [  0.   ,   0.   ,   0.   ,   0.   ,   0.   ,   0.496,  -0.031,   0.   ,   0.   ,   1.421,   0.049,   0.   ],
                    [  0.   ,   0.   ,   0.   ,   0.   ,   0.   ,   0.031,  -0.002,   0.   ,   0.   ,   0.049,   0.002,   0.   ],
                    [  0.   ,   0.   ,   0.   ,   0.   ,  -0.031,   0.   ,   0.   ,  -0.002,  -0.049,   0.   ,   0.   ,   0.002]])
    M6r2 = np.array([[ 1.278,  0.   ,  0.639,  0.   ,  0.   ,  0.],
                     [ 0.   ,  0.   ,  0.   ,  0.   ,  0.   ,  0.],
                     [ 0.639,  0.   , 35.146,  0.   ,  0.639,  0.],
                     [ 0.   ,  0.   ,  0.   ,  0.33 ,  0.   ,  0.],
                     [ 0.   ,  0.   ,  0.639,  0.   ,  1.278,  0.],
                     [ 0.   ,  0.   ,  0.   ,  0.   ,  0.   ,  0.]])
    # fmt: on
    dofs_4, dofs_6 = get_dofs(rotor2.ndof)
    assert_almost_equal(rotor2.M(0)[np.ix_(dofs_4, dofs_4)], M4r2, decimal=3)
    assert_almost_equal(rotor2.M(0)[np.ix_(dofs_6, dofs_6)], M6r2, decimal=3)


def test_a0_0_matrix_rotor2(rotor2):
    # fmt: off
    A0_0 = np.array([[ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
                     [ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
                     [ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
                     [ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
                     [ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
                     [ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
                     [ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
                     [ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
                     [ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
                     [ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
                     [ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
                     [ 0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.]])
    # fmt: on
    assert_almost_equal(rotor2.A()[:12, :12], A0_0, decimal=3)


def test_a0_1_matrix_rotor2(rotor2):
    A0_1 = np.diag(np.ones(rotor2.ndof))
    dof = 3 * rotor2.number_dof
    assert_almost_equal(rotor2.A()[:dof, dof : 2 * dof], A0_1, decimal=3)


def test_a1_0_matrix_rotor2(rotor2):
    # fmt: off
    A1_0 = np.array([[  20.63 ,   -0.   ,    0.   ,    4.114,  -20.958,    0.   ,    0.   ,    1.11 ,    0.056,   -0.   ,   -0.   ,   -0.014],
                     [   0.   ,   20.63 ,   -4.114,    0.   ,   -0.   ,  -20.958,   -1.11 ,    0.   ,   -0.   ,    0.056,    0.014,    0.   ],
                     [   0.   ,  697.351, -131.328,    0.   ,   -0.   , -705.253,  -44.535,    0.   ,   -0.   ,    2.079,    0.596,    0.   ],
                     [-697.351,    0.   ,   -0.   , -131.328,  705.253,   -0.   ,   -0.   ,  -44.535,   -2.079,    0.   ,    0.   ,    0.596],
                     [   0.442,    0.   ,   -0.   ,    0.072,   -0.887,   -0.   ,   -0.   ,   -0.   ,    0.442,    0.   ,    0.   ,   -0.072],
                     [   0.   ,    0.442,   -0.072,    0.   ,   -0.   ,   -0.887,    0.   ,    0.   ,    0.   ,    0.442,    0.072,   -0.   ],
                     [   0.   ,    6.457,   -0.837,    0.   ,   -0.   ,    0.   ,   -1.561,    0.   ,   -0.   ,   -6.457,   -0.837,   -0.   ],
                     [  -6.457,   -0.   ,    0.   ,   -0.837,    0.   ,    0.   ,    0.   ,   -1.561,    6.457,    0.   ,    0.   ,   -0.837],
                     [   0.056,   -0.   ,    0.   ,    0.014,  -20.958,    0.   ,    0.   ,   -1.11 ,   20.63 ,    0.   ,    0.   ,   -4.114],
                     [   0.   ,    0.056,   -0.014,    0.   ,   -0.   ,  -20.958,    1.11 ,    0.   ,    0.   ,   20.63 ,    4.114,   -0.   ],
                     [  -0.   ,   -2.079,    0.596,   -0.   ,    0.   ,  705.253,  -44.535,   -0.   ,   -0.   , -697.351, -131.328,    0.   ],
                     [   2.079,    0.   ,   -0.   ,    0.596, -705.253,   -0.   ,    0.   ,  -44.535,  697.351,    0.   ,    0.   , -131.328]])
    # fmt: on
    dofs_4, dofs_6 = get_dofs(2 * rotor2.ndof)
    dof = 3 * rotor2.number_dof
    row = np.intersect1d(np.arange(dof, 2 * dof), dofs_4)
    col = np.intersect1d(np.arange(0, dof), dofs_4)
    assert_almost_equal(rotor2.A()[np.ix_(row, col)] / 1e7, A1_0, decimal=3)

    # fmt: off
    A1_0 = np.array([[-133.282,   -0.   ,  136.884,   -0.   ,   -3.602,   -0.   ],
                     [  -0.   ,  -49.951,   -0.   ,   49.996,   -0.   ,   -0.045],
                     [   7.204,   -0.   ,  -14.408,   -0.   ,    7.204,   -0.   ],
                     [  -0.   ,    0.091,   -0.   ,   -0.181,   -0.   ,    0.091],
                     [  -3.602,   -0.   ,  136.884,   -0.   , -133.282,   -0.   ],
                     [  -0.   ,   -0.045,   -0.   ,   49.996,   -0.   ,  -49.951]])
    # fmt: on
    row = np.intersect1d(np.arange(dof, 2 * dof), dofs_6)
    col = np.intersect1d(np.arange(0, dof), dofs_6)
    assert_almost_equal(rotor2.A()[np.ix_(row, col)] / 1e7, A1_0, decimal=3)


def test_a1_1_matrix_rotor2(rotor2):
    A1_1 = np.zeros((rotor2.ndof, rotor2.ndof))
    dof = 3 * rotor2.number_dof
    assert_almost_equal(rotor2.A()[dof : 2 * dof, dof : 2 * dof] / 1e7, A1_1, decimal=3)


def test_evals_sorted_rotor2(rotor2):
    evals_sorted = np.array(
        [
            1.4667459679e-12 + 215.3707255735j,
            3.9623200168e-12 + 215.3707255733j,
            7.4569772223e-11 + 598.0247411492j,
            1.1024641658e-11 + 598.0247411456j,
            4.3188161105e-09 + 3956.2249777612j,
            2.5852376472e-11 + 3956.2249797838j,
        ]
    )

    evals_sorted_w_10000 = np.array(
        [
            -4.838034e-14 + 34.822138j,
            -5.045245e-01 + 215.369011j,
            5.045245e-01 + 215.369011j,
            8.482603e-08 + 3470.897616j,
            4.878990e-07 + 3850.212629j,
            4.176291e01 + 3990.22903j,
        ]
    )
    modal2_0 = rotor2.run_modal(speed=0)
    rotor2_evals, rotor2_evects = rotor2._eigen(speed=0, sparse=False)
    assert_allclose(rotor2_evals[:6], evals_sorted, rtol=1e-3)
    assert_allclose(modal2_0.evalues[:6], evals_sorted, rtol=1e-3)
    modal2_10000 = rotor2.run_modal(speed=10000)
    assert_allclose(modal2_10000.evalues[:6], evals_sorted_w_10000, rtol=1e-1)

    # test run_modal with Q_
    modal2_10000 = rotor2.run_modal(speed=Q_(95492.96585513721, "RPM"))
    assert_allclose(modal2_10000.evalues[:6], evals_sorted_w_10000, rtol=1e-1)


@pytest.fixture
def rotor3():
    #  Rotor without damping with 6 shaft elements 2 disks and 2 bearings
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
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(2, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(4, steel, 0.07, 0.05, 0.35)

    stfx = 1e6
    stfy = 0.8e6
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=0)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=0)

    return Rotor(shaft_elem, [disk0, disk1], [bearing0, bearing1])


@pytest.mark.parametrize(
    "invalid",
    [
        "junk",
        None,
        {"n": 3, "kxx": 1e6},
        Material(name="add_elements_mat", rho=7800, E=2e11, G_s=8e10),
        [DiskElement(n=3, m=1, Id=0.1, Ip=0.2)],
        motor_example(),
    ],
    ids=["str", "None", "dict", "Material", "nested-list", "motor"],
)
def test_add_elements_rejects_invalid(rotor3, invalid):
    # Reference: ROSS 3.0.0 raised ValueError for any object that is not
    # a shaft, disk, bearing or point mass element. A motor is added with
    # Rotor.add_motor.
    with pytest.raises(ValueError, match="is not a valid element"):
        rotor3.add_elements([invalid])


def test_add_elements_valid(rotor3):
    seal = SealElement(n=3, kxx=1e6, kyy=0.8e6, cxx=2e2, cyy=1.5e2)
    disk = DiskElement(n=5, m=32, Id=0.2, Ip=0.3)
    point_mass = PointMass(n=3, m=1.0)

    new_rotor = rotor3.add_elements([seal, disk, point_mass])

    assert len(new_rotor.bearing_elements) == len(rotor3.bearing_elements) + 1
    assert len(new_rotor.disk_elements) == len(rotor3.disk_elements) + 1
    assert len(new_rotor.point_mass_elements) == 1
    added_seals = [b for b in new_rotor.bearing_elements if isinstance(b, SealElement)]
    assert [s.n for s in added_seals] == [3]
    assert sorted(d.n for d in new_rotor.disk_elements) == [2, 4, 5]
    assert new_rotor.point_mass_elements[0].n == 3
    assert_allclose(new_rotor.m_disks, rotor3.m_disks + 32)


def test_add_nodes_simple(rotor3):
    new_nodes_pos = [0.42, 1.036]
    modified_rotor = rotor3.add_nodes(new_nodes_pos)

    assert_equal(modified_rotor.nodes[-1], rotor3.nodes[-1] + len(new_nodes_pos))
    assert_equal(
        len(modified_rotor.shaft_elements),
        len(rotor3.shaft_elements) + len(new_nodes_pos),
    )
    assert_almost_equal(modified_rotor.m, rotor3.m)
    assert_almost_equal(modified_rotor.CG, rotor3.CG)

    assert_equal(modified_rotor.nodes_pos[2], 0.42)
    assert_equal(
        modified_rotor.shaft_elements_length[1]
        + modified_rotor.shaft_elements_length[2],
        rotor3.shaft_elements_length[1],
    )
    assert_equal(
        modified_rotor.shaft_elements[1].L + modified_rotor.shaft_elements[2].L,
        rotor3.shaft_elements[1].L,
    )

    assert_equal(modified_rotor.nodes_pos[6], 1.036)
    assert_equal(
        modified_rotor.shaft_elements_length[5]
        + modified_rotor.shaft_elements_length[6],
        rotor3.shaft_elements_length[5],
    )
    assert_equal(
        modified_rotor.shaft_elements[5].L + modified_rotor.shaft_elements[6].L,
        rotor3.shaft_elements[5].L,
    )

    assert_equal(modified_rotor.disk_elements[0].n, rotor3.disk_elements[0].n + 1)
    assert_equal(modified_rotor.disk_elements[1].n, rotor3.disk_elements[1].n + 1)

    assert_equal(modified_rotor.bearing_elements[0].n, rotor3.bearing_elements[0].n)
    assert_equal(
        modified_rotor.bearing_elements[-1].n, rotor3.bearing_elements[-1].n + 2
    )


def test_modal_fig_orientation(rotor3):
    modal1 = rotor3.run_modal(Q_(900, "RPM"))
    fig1 = modal1.plot_mode_2d(1, orientation="major")
    data_major = fig1.data[0].y

    # fmt: off
    expected_data_major = np.array([
        0.3330699 , 0.41684076, 0.49947039, 0.5796177 , 0.65594162,
        0.65594162, 0.72732014, 0.79268256, 0.85076468, 0.90030229,
        0.90030229, 0.9402937 , 0.97041024, 0.99039723, 1.        ,
        1.        , 0.99901483, 0.98731591, 0.9647654 , 0.93122548,
        0.93122548, 0.88677476, 0.83255026, 0.77000169, 0.70057879,
        0.70057879, 0.62550815, 0.54607111, 0.46379946, 0.38022502
    ])
    # fmt: on

    modal2 = rotor3.run_modal(Q_(900, "RPM"))
    fig2 = modal2.plot_mode_2d(1, orientation="x")
    data_x = fig2.data[0].y

    modal3 = rotor3.run_modal(Q_(900, "RPM"))
    fig3 = modal3.plot_mode_2d(1, orientation="y")
    data_y = fig3.data[0].y

    # fmt: off
    expected_data_y = np.array([
        1.63888742e-13, 1.97035201e-13, 2.29738935e-13, 2.61467959e-13,
        2.91690288e-13, 2.91690288e-13, 3.19972642e-13, 3.45901475e-13,
        3.68974412e-13, 3.88689077e-13, 3.88689077e-13, 4.04657656e-13,
        4.16754177e-13, 4.24869024e-13, 4.28892585e-13, 4.28892585e-13,
        4.28743563e-13, 4.24376114e-13, 4.15733802e-13, 4.02760190e-13,
        4.02760190e-13, 3.85469076e-13, 3.64306492e-13, 3.39864356e-13,
        3.12734588e-13, 3.12734588e-13, 2.83402610e-13, 2.52356655e-13,
        2.20192854e-13, 1.87507335e-13
    ])
    # fmt: on

    assert_almost_equal(data_major, expected_data_major)
    assert_almost_equal(data_x, expected_data_major)
    assert_almost_equal(data_y, expected_data_y)


@pytest.fixture
def rotor3_odd():
    #  Rotor without damping with odd number of shaft elements (7)
    #  2 disks and 2 bearings
    i_d = 0
    o_d = 0.05
    n = 7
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
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(2, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(4, steel, 0.07, 0.05, 0.35)

    stfx = 1e6
    stfy = 0.8e6
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=0)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=0)

    return Rotor(shaft_elem, [disk0, disk1], [bearing0, bearing1])


def test_rotor_attributes(rotor1, rotor3, rotor3_odd):
    assert len(rotor1.nodes) == 3
    assert len(rotor1.nodes_i_d) == 3
    assert len(rotor1.nodes_o_d) == 3
    assert rotor1.L == 0.5
    assert rotor1.m_disks == 0
    assert rotor1.m_shaft == 7.6674495701675891
    assert rotor1.m == 7.6674495701675891
    assert rotor1.nodes_pos[0] == 0
    assert rotor1.nodes_pos[1] == 0.25
    assert rotor1.nodes_pos[-1] == 0.5
    assert len(rotor3.shaft_elements_length) == 6
    assert len(rotor3_odd.shaft_elements_length) == 7


def test_kappa_rotor3(rotor3):
    # TODO: Move this to test_results.py
    modal3_0 = rotor3.run_modal(speed=0)
    assert_allclose(modal3_0.kappa(0, 0)["Frequency"], 82.653037, rtol=1e-3)
    assert_allclose(modal3_0.kappa(0, 0)["Major axis"], 0.3826857177947612, rtol=1e-3)
    assert_allclose(modal3_0.kappa(0, 0)["Minor axis"], 0.0, rtol=1e-3, atol=1e-6)
    assert_allclose(modal3_0.kappa(0, 0)["kappa"], -0.0, rtol=1e-3, atol=1e-6)

    modal3_2000 = rotor3.run_modal(speed=2000)
    assert_allclose(modal3_2000.kappa(0, 0)["Frequency"], 77.37957042, rtol=1e-3)
    assert_allclose(modal3_2000.kappa(0, 0)["Major axis"], 0.384089, rtol=1e-3)
    assert_allclose(modal3_2000.kappa(0, 0)["Minor axis"], 0.23617, rtol=1e-3)
    assert_allclose(modal3_2000.kappa(0, 0)["kappa"], -0.6148843693807821, rtol=1e-3)

    assert_allclose(modal3_2000.kappa(0, 1)["Frequency"], 88.98733511566752, rtol=1e-3)
    assert_allclose(modal3_2000.kappa(0, 1)["Major axis"], 0.353984, rtol=1e-3)
    assert_allclose(modal3_2000.kappa(0, 1)["Minor axis"], 0.299359, rtol=1e-3)
    assert_allclose(modal3_2000.kappa(0, 1)["kappa"], 0.8456866641084784, rtol=1e-3)

    assert_allclose(modal3_2000.kappa(1, 1)["Frequency"], 88.98733511566752, rtol=1e-3)
    assert_allclose(modal3_2000.kappa(1, 1)["Major axis"], 0.671776, rtol=1e-3)
    assert_allclose(modal3_2000.kappa(1, 1)["Minor axis"], 0.510407, rtol=1e-3)
    assert_allclose(modal3_2000.kappa(1, 1)["kappa"], 0.7597878964314968, rtol=1e-3)


def test_kappa_mode_rotor3(rotor3):
    modal3_2000 = rotor3.run_modal(2000)
    assert_allclose(
        modal3_2000.kappa_mode(0),
        [-0.614884, -0.696056, -0.723983, -0.729245, -0.708471, -0.656976, -0.513044],
        rtol=1e-3,
    )

    assert_allclose(
        modal3_2000.kappa_mode(1),
        [0.845687, 0.759788, 0.734308, 0.737393, 0.778295, 0.860137, 0.948157],
        rtol=1e-3,
    )


@pytest.fixture
def rotor4():
    #  Rotor without damping with 6 shaft elements 2 disks and 2 bearings
    #  Same as rotor3, but constructed with sections.
    i_d = 0
    o_d = 0.05
    n = 6
    L = [0.25 for _ in range(n)]

    n0 = len(L) // 2
    n1 = len(L) // 2
    L0 = sum(L[:n0])
    L1 = sum(L[n1:])
    sec0 = ShaftElement.section(L0, n0, i_d, o_d, material=steel)
    sec1 = ShaftElement.section(L1, n1, i_d, o_d, material=steel)

    shaft_elem = [sec0, sec1]

    disk0 = DiskElement.from_geometry(2, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(4, steel, 0.07, 0.05, 0.35)

    stfx = 1e6
    stfy = 0.8e6
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=0)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=0)

    return Rotor(shaft_elem, [disk0, disk1], [bearing0, bearing1])


def test_evals_rotor3_rotor4(rotor3, rotor4):
    rotor3_evals, rotor3_evects = rotor3._eigen(speed=0)
    rotor4_evals, rotor4_evects = rotor4._eigen(speed=0)

    assert_allclose(rotor3_evals, rotor4_evals, rtol=1e-3)


def test_campbell(rotor4):
    speed = np.linspace(0, 300, 3)
    camp = rotor4.run_campbell(speed)

    camp_calculated = camp.wd
    # fmt: off
    camp_desired = np.array([
        [82.65303734,  86.65811435, 254.52047828, 274.31285391, 650.40786626, 679.48903239],
        [82.60929602,  86.68625235, 251.70037114, 276.87787937, 650.40786627, 652.85679897],
        [82.48132723,  86.76734307, 245.49092844, 282.33294699, 650.40786626, 614.05536277]
    ])
    # fmt: on
    assert_allclose(camp_calculated, camp_desired)


@pytest.mark.skip(reason="Needs investigation. It fails depending on system.")
def test_freq_response(rotor4):
    magdb_exp = np.array(
        [
            [
                [-120.0, -120.86944548, -115.66348242, -125.09053613],
                [-363.3527912, -151.34622928, -119.93523136, -131.80470016],
                [-354.61148814, -160.12580074, -126.60092157, -129.32321566],
                [-123.52182518, -115.10369362, -117.98804019, -114.71703185],
            ],
            [
                [-372.78089953, -151.34622928, -119.93523136, -131.80470016],
                [-118.06179974, -118.64323754, -120.32380413, -123.40124075],
                [-121.58362492, -113.542778, -118.87061678, -113.43742325],
                [-359.49336181, -167.93504252, -134.49524237, -130.94575121],
            ],
            [
                [-373.93814241, -160.12580074, -126.60092157, -129.32321566],
                [-121.58362492, -113.542778, -118.87061678, -113.43742325],
                [-101.07120376, -105.55913457, -104.14094712, -102.44191459],
                [-370.75325104, -173.53567801, -139.05415269, -127.7170584],
            ],
            [
                [-123.52182518, -115.10369362, -117.98804019, -114.71703185],
                [-362.65206982, -167.93504252, -134.49524237, -130.94575121],
                [-350.39254778, -173.53567801, -139.05415269, -127.7170584],
                [-101.29234967, -106.9521567, -104.66576262, -103.46014727],
            ],
        ]
    )

    magdb_exp_modes_4 = np.array(
        [
            [
                [-186.09498071, -141.31217447, -156.3727046, -164.2331948],
                [-343.18648319, -177.48024148, -185.20860324, -186.64998732],
                [-334.7831122, -177.53606335, -187.59501345, -184.89095401],
                [-153.70571976, -128.91233707, -141.534854, -146.49160424],
            ],
            [
                [-359.4389246, -177.48024148, -185.20860324, -186.64998732],
                [-122.88901214, -139.43588496, -154.12804564, -161.85419832],
                [-124.04894039, -128.97278476, -141.32571597, -146.31133247],
                [-347.60421616, -175.0690129, -185.41011193, -182.54955925],
            ],
            [
                [-350.13764012, -177.53606335, -187.59501345, -184.89095401],
                [-124.04894039, -128.97278476, -141.32571597, -146.31133247],
                [-111.60564526, -122.9491126, -123.76248808, -122.27201722],
                [-337.19738844, -162.11699607, -159.52366304, -159.38118889],
            ],
            [
                [-153.70571976, -128.91233707, -141.534854, -146.49160424],
                [-333.15975187, -175.0690129, -185.41011193, -182.54955925],
                [-323.43173195, -162.11699607, -159.52366304, -159.38118889],
                [-121.31645881, -120.44617713, -124.36604496, -122.47735964],
            ],
        ]
    )

    omega = np.linspace(0.0, 450.0, 4)
    freq_resp = rotor4.run_freq_response(speed_range=omega)
    magdb = 20.0 * np.log10(freq_resp.magnitude)
    assert_allclose(magdb[:4, :4, :4], magdb_exp)

    freq_resp = rotor4.run_freq_response(speed_range=omega, modes=list(range(4)))
    magdb = 20.0 * np.log10(freq_resp.magnitude)
    assert_allclose(magdb[:4, :4, :4], magdb_exp_modes_4)


def test_freq_response_w_force(rotor4):
    mag_exp = np.array(
        [
            [0.00000000e00, 1.14259057e-06, 1.88932819e-04, 4.50376020e-05],
            [0.00000000e00, 3.02252319e-06, 1.50551126e-04, 4.98323245e-05],
            [0.00000000e00, 1.97842812e-05, 5.19405022e-05, 2.80824236e-05],
            [0.00000000e00, 2.02593969e-05, 1.64498124e-05, 1.06100461e-05],
        ]
    )
    mag_exp_2_unb = np.array(
        [
            [0.00000000e00, 4.80337594e-06, 2.31170438e-04, 6.90062268e-05],
            [0.00000000e00, 3.15307288e-06, 1.87793923e-04, 8.08531462e-05],
            [0.00000000e00, 3.79692673e-05, 5.97050225e-05, 5.48105215e-05],
            [0.00000000e00, 4.16812885e-05, 1.38592416e-05, 2.20209089e-05],
        ]
    )

    omega = np.linspace(0.0, 450.0, 4)

    F0 = np.zeros((rotor4.ndof, 4), dtype=complex)
    F0[2 * rotor4.number_dof, 1] = 22.5 + 0.0j
    F0[2 * rotor4.number_dof, 2] = 90.0 + 0.0j
    F0[2 * rotor4.number_dof, 3] = 202.5 + 0.0j
    F0[2 * rotor4.number_dof + 1, 1] = 0.0 - 22.5j
    F0[2 * rotor4.number_dof + 1, 2] = 0.0 - 90j
    F0[2 * rotor4.number_dof + 1, 3] = 0.0 - 202.5j

    freq_resp = rotor4.run_forced_response(force=F0, speed_range=omega)
    mag = abs(freq_resp.forced_resp)
    assert_allclose(mag[0:2, :], mag_exp[0:2, :])
    assert_allclose(mag[3:5, :], mag_exp[2:4, :])

    freq_resp = rotor4.run_unbalance_response(2, 0.001, 0, speed_range=omega)
    mag = abs(freq_resp.forced_resp)
    assert_allclose(mag[0:2, :], mag_exp[0:2, :])
    assert_allclose(mag[3:5, :], mag_exp[2:4, :])

    freq_resp = rotor4.run_unbalance_response(2, 0.001, 0, speed_range=omega)
    mag = abs(freq_resp.forced_resp)
    assert_allclose(mag[0:2, :], mag_exp[0:2, :])
    assert_allclose(mag[3:5, :], mag_exp[2:4, :])

    freq_resp = rotor4.run_unbalance_response(
        [2, 3], [0.001, 0.001], [0.0, 0], speed_range=omega
    )
    mag = abs(freq_resp.forced_resp)
    assert_allclose(mag[0:2, :], mag_exp_2_unb[0:2, :])
    assert_allclose(mag[3:5, :], mag_exp_2_unb[2:4, :])


def test_static_analysis_rotor3(rotor3):
    static = rotor3.run_static()

    fig = static.plot_free_body_diagram()
    assert list(fig.select_annotations())[7]["text"] == "Shaft weight = 225.57N"

    expected_deformation = np.array(
        [
            -4.942745e-18,
            -4.512491e-04,
            -7.884209e-04,
            -9.181142e-04,
            -8.085602e-04,
            -4.687889e-04,
            -5.561716e-18,
        ]
    )

    assert_allclose(
        static.deformation,
        expected_deformation,
    )
    fig = static.plot_deformation()
    assert_allclose(fig.data[1]["y"], expected_deformation)

    expected_vx = np.array(
        [
            -494.274533,
            -456.679111,
            -456.679111,
            -419.083689,
            -99.492525,
            -61.897103,
            -61.897103,
            -24.301681,
            480.980792,
            518.576214,
            518.576214,
            556.171636,
        ]
    )
    assert_allclose(static.Vx, expected_vx)
    fig = static.plot_shearing_force()
    assert_allclose((fig.data[1]["y"]), expected_vx)

    expected_moment = np.array(
        [
            0.0,
            -118.8692056,
            -118.8692056,
            -228.3395557,
            -228.3395557,
            -248.5132592,
            -248.5132592,
            -259.2881072,
            -259.2881072,
            -134.3434813,
            -134.3434813,
            0.0,
        ]
    )
    assert_almost_equal(static.Bm, expected_moment)
    fig = static.plot_bending_moment()
    assert_allclose((fig.data[1]["y"]), expected_moment)


@pytest.fixture
def rotor5():
    #  Rotor without damping with 10 shaft elements 2 disks and 2 bearings
    i_d = 0
    o_d = 0.05
    n = 10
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
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(4, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(6, steel, 0.07, 0.05, 0.35)

    stfx = 1e6
    stfy = 1e6
    bearing0 = BearingElement(2, kxx=stfx, kyy=stfy, cxx=0)
    bearing1 = BearingElement(8, kxx=stfx, kyy=stfy, cxx=0)

    return Rotor(shaft_elem, [disk0, disk1], [bearing0, bearing1])


def test_static_analysis_rotor5(rotor5):
    static = rotor5.run_static()

    assert_almost_equal(
        static.deformation,
        np.array(
            [
                8.12651626e-04,
                4.08939282e-04,
                -5.69465378e-12,
                -4.05876595e-04,
                -7.15824882e-04,
                -8.36443708e-04,
                -7.35964234e-04,
                -4.23416398e-04,
                -6.31362481e-12,
                4.28859620e-04,
                8.52492302e-04,
            ]
        ),
        decimal=6,
    )
    assert_almost_equal(
        static.Vx,
        np.array(
            [
                0.0,
                37.5954,
                37.5954,
                75.1908,
                -494.2745,
                -456.6791,
                -456.6791,
                -419.0837,
                -99.4925,
                -61.8971,
                -61.8971,
                -24.3017,
                480.9808,
                518.5762,
                518.5762,
                556.1716,
                -75.1908,
                -37.5954,
                -37.5954,
                -0.0,
            ]
        ),
        decimal=3,
    )
    assert_almost_equal(
        static.Bm,
        np.array(
            [
                0.0,
                4.6994,
                4.6994,
                18.7977,
                18.7977,
                -100.0715,
                -100.0715,
                -209.5418,
                -209.5418,
                -229.7155,
                -229.7155,
                -240.4904,
                -240.4904,
                -115.5458,
                -115.5458,
                18.7977,
                18.7977,
                4.6994,
                4.6994,
                0.0,
            ]
        ),
        decimal=3,
    )


@pytest.fixture
def rotor6():
    #  Overhung rotor without damping with 10 shaft elements
    #  2 disks and 2 bearings
    i_d = 0
    o_d = 0.05
    n = 10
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
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(5, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(10, steel, 0.07, 0.05, 0.35)

    stfx = 1e6
    stfy = 1e6
    bearing0 = BearingElement(2, kxx=stfx, kyy=stfy, cxx=0)
    bearing1 = BearingElement(8, kxx=stfx, kyy=stfy, cxx=0)

    return Rotor(shaft_elem, [disk0, disk1], [bearing0, bearing1])


@pytest.fixture
def rotor9():
    # More complex rotor based on a centrifugal compressor
    rotor9 = Rotor.load(Path(__file__).parent / "data/rotor.toml")
    return rotor9


def _ratios(rotor):
    return [elm.L / max(elm.odl, elm.odr) for elm in rotor.shaft_elements]


@pytest.mark.parametrize("max_ld", [1.0, 0.5, 0.25])
def test_refine_mesh_keeps_every_element_under_the_ratio(rotor3, max_ld):
    refined = rotor3.refine_mesh(max_ld=max_ld)
    # rotor3's elements are 0.25 m long and 0.05 m across: L/D = 5.
    parts = int(np.ceil(5 / max_ld))
    assert len(refined.shaft_elements) == parts * len(rotor3.shaft_elements)
    assert max(_ratios(refined)) <= max_ld * (1 + 1e-9)
    assert_almost_equal(refined.m, rotor3.m)
    assert_almost_equal(refined.CG, rotor3.CG)
    assert_almost_equal(refined.Ip, rotor3.Ip)
    # Every node the rotor had is still there, and every disk and bearing is
    # where it was along the shaft.
    for pos in rotor3.nodes_pos:
        assert np.min(np.abs(np.array(refined.nodes_pos) - pos)) < 1e-12
    for before, after in zip(
        rotor3.disk_elements + rotor3.bearing_elements,
        refined.disk_elements + refined.bearing_elements,
        strict=True,
    ):
        assert_almost_equal(
            refined.nodes_pos[refined.nodes.index(after.n)],
            rotor3.nodes_pos[rotor3.nodes.index(before.n)],
        )


def test_refine_mesh_cuts_as_few_parts_as_the_ratio_allows(rotor3):
    # L/D = 5 exactly at 1/5: whole; a hair under it: two parts.
    assert len(rotor3.refine_mesh(max_ld=5.0).shaft_elements) == 6
    assert len(rotor3.refine_mesh(max_ld=4.99).shaft_elements) == 12
    # Nor does floating point cut one: 0.07 / (0.7 * 0.1) is 1.0000000000000002.
    shaft = ShaftElement(L=0.07, idl=0, odl=0.1, material=steel)
    rotor = Rotor(
        [shaft],
        bearing_elements=[
            BearingElement(n=0, kxx=1e6, cxx=0),
            BearingElement(n=1, kxx=1e6, cxx=0),
        ],
    )
    assert len(rotor.refine_mesh(max_ld=0.7).shaft_elements) == 1


def test_refine_mesh_leaves_the_original_rotor_alone(rotor3):
    before = [(elm.n, elm.L) for elm in rotor3.shaft_elements]
    rotor3.refine_mesh(max_ld=0.5)
    assert [(elm.n, elm.L) for elm in rotor3.shaft_elements] == before


def test_refine_mesh_converges_the_natural_frequencies(rotor3):
    coarse = rotor3.run_modal(speed=0).wn[:4]
    fine = rotor3.refine_mesh(max_ld=0.5).run_modal(speed=0).wn[:4]
    finer = rotor3.refine_mesh(max_ld=0.25).run_modal(speed=0).wn[:4]
    # Refining past the API 684 preference changes the first four frequencies
    # by far less than getting there did.
    assert np.max(np.abs(finer / fine - 1)) < 1e-3
    assert np.max(np.abs(finer / fine - 1)) < np.max(np.abs(finer / coarse - 1))


def test_refine_mesh_cuts_a_tapered_element_by_its_thicker_end():
    shaft = ShaftElement(L=1.0, idl=0.0, odl=0.1, idr=0.0, odr=0.2, material=steel)
    rotor = Rotor(
        [shaft],
        bearing_elements=[
            BearingElement(n=0, kxx=1e6, cxx=0),
            BearingElement(n=1, kxx=1e6, cxx=0),
        ],
    )
    refined = rotor.refine_mesh(max_ld=0.5)
    # 1.0 / (0.5 * 0.2) = 10 parts, the diameters interpolated between them.
    assert len(refined.shaft_elements) == 10
    assert_allclose(
        [elm.odl for elm in refined.shaft_elements], np.linspace(0.1, 0.19, 10)
    )
    assert_almost_equal(refined.m, rotor.m)


def test_refine_mesh_cuts_layered_elements_together(rotor9):
    refined = rotor9.refine_mesh(max_ld=0.5)
    assert_almost_equal(refined.m, rotor9.m)
    assert_almost_equal(refined.CG, rotor9.CG)
    # Elements on the same pair of nodes still share it, and every layer of
    # a span is as long as the others.
    spans = {}
    for elm in refined.shaft_elements:
        spans.setdefault(elm.n, set()).add(round(elm.L, 12))
    assert all(len(lengths) == 1 for lengths in spans.values())
    # Cut by the largest outer diameter of the span.
    for n, (length,) in spans.items():
        largest = max(
            max(elm.odl, elm.odr) for elm in refined.shaft_elements if elm.n == n
        )
        assert length <= 0.5 * largest * (1 + 1e-9)


def test_refine_mesh_does_not_cut_a_coupling():
    shafts = [ShaftElement(L=0.25, idl=0, odl=0.05, material=steel) for _ in range(2)]
    coupling = CouplingElement(m_l=1, m_r=1, Ip_l=0.01, Ip_r=0.01, o_d=0.05, L=0.2, n=2)
    after = ShaftElement(L=0.25, idl=0, odl=0.05, material=steel, n=3)
    rotor = Rotor(
        shafts + [coupling, after],
        bearing_elements=[
            BearingElement(n=0, kxx=1e6, cxx=0),
            BearingElement(n=4, kxx=1e6, cxx=0),
        ],
    )
    refined = rotor.refine_mesh(max_ld=0.5)
    couplings = [
        elm for elm in refined.shaft_elements if isinstance(elm, CouplingElement)
    ]
    assert len(couplings) == 1
    assert_almost_equal(couplings[0].L, 0.2)
    assert len(refined.shaft_elements) == 3 * 10 + 1


def test_refine_mesh_warns_about_elements_too_short_to_fix():
    shafts = [
        ShaftElement(L=0.004, idl=0, odl=0.05, material=steel),
        ShaftElement(L=0.25, idl=0, odl=0.05, material=steel),
    ]
    rotor = Rotor(
        shafts,
        bearing_elements=[
            BearingElement(n=0, kxx=1e6, cxx=0),
            BearingElement(n=2, kxx=1e6, cxx=0),
        ],
    )
    with pytest.warns(UserWarning, match="n=0 .L/D = 0.08"):
        refined = rotor.refine_mesh(max_ld=0.5)
    assert_almost_equal(refined.shaft_elements[0].L, 0.004)


@pytest.mark.parametrize(
    "max_ld, min_ld", [(0, 0.1), (-1, 0.1), (0.5, -0.1), (0.5, 0.6)]
)
def test_refine_mesh_refuses_ratios_that_mean_nothing(rotor3, max_ld, min_ld):
    with pytest.raises(ValueError):
        rotor3.refine_mesh(max_ld=max_ld, min_ld=min_ld)


def test_refine_mesh_cuts_every_element_in_a_number_of_parts(rotor3):
    refined = rotor3.refine_mesh(parts=4)
    assert len(refined.shaft_elements) == 4 * len(rotor3.shaft_elements)
    assert_allclose([elm.L for elm in refined.shaft_elements], 0.25 / 4)
    assert_almost_equal(refined.m, rotor3.m)
    # One part is the rotor as it is; the ratio is not looked at.
    assert len(rotor3.refine_mesh(parts=1).shaft_elements) == 6
    assert len(rotor3.refine_mesh(max_ld=0.01, parts=2).shaft_elements) == 12


@pytest.mark.parametrize("parts", [0, -2, 1.5, "3", True])
def test_refine_mesh_refuses_parts_that_are_not_a_count(rotor3, parts):
    with pytest.raises(ValueError):
        rotor3.refine_mesh(parts=parts)


def test_add_nodes_complex(rotor9):
    new_nodes_pos = [1.303, 0.054, 1.713]
    modified_rotor = rotor9.add_nodes(new_nodes_pos)

    assert_equal(modified_rotor.nodes[-1], rotor9.nodes[-1] + len(new_nodes_pos))
    assert_equal(
        len(modified_rotor.shaft_elements),
        len(rotor9.shaft_elements) + len(new_nodes_pos) + 2,
    )
    assert_almost_equal(modified_rotor.m, rotor9.m)
    assert_almost_equal(modified_rotor.CG, rotor9.CG)

    assert_equal(
        modified_rotor.shaft_elements[1].L + modified_rotor.shaft_elements[2].L,
        rotor9.shaft_elements[1].L,
    )
    assert_equal(
        modified_rotor.shaft_elements_length[1]
        + modified_rotor.shaft_elements_length[2],
        rotor9.shaft_elements_length[1],
    )
    assert_equal(modified_rotor.nodes_pos[2], 0.054)

    assert_equal(
        modified_rotor.shaft_elements[67].L, modified_rotor.shaft_elements[68].L
    )
    assert_equal(
        modified_rotor.shaft_elements[67].L + modified_rotor.shaft_elements[69].L,
        rotor9.shaft_elements[67].L,
    )
    assert_equal(
        modified_rotor.shaft_elements_length[41]
        + modified_rotor.shaft_elements_length[42],
        rotor9.shaft_elements_length[40],
    )
    assert_equal(modified_rotor.nodes_pos[42], 1.303)

    for i, elm in enumerate(rotor9.disk_elements):
        assert_equal(modified_rotor.disk_elements[i].n, elm.n + 1)

    assert_equal(modified_rotor.bearing_elements[0].n, rotor9.bearing_elements[0].n + 1)
    assert_equal(
        modified_rotor.bearing_elements[-1].n, rotor9.bearing_elements[-1].n + 2
    )


def test_static_analysis_rotor6(rotor6):
    static = rotor6.run_static()

    assert_almost_equal(
        static.deformation,
        np.array(
            [
                -1.03951876e-04,
                -4.93624668e-05,
                -1.79345202e-12,
                3.74213098e-05,
                7.66066703e-05,
                1.29084322e-04,
                1.85016673e-04,
                1.72933811e-04,
                -1.02148266e-11,
                -3.96409257e-04,
                -9.20006704e-04,
            ]
        ),
        decimal=6,
    )
    assert_almost_equal(
        static.Vx,
        np.array(
            [
                -0.0,
                37.5954,
                37.5954,
                75.1908,
                -104.1544,
                -66.5589,
                -66.5589,
                -28.9635,
                -28.9635,
                8.6319,
                328.2231,
                365.8185,
                365.8185,
                403.4139,
                403.4139,
                441.0093,
                -580.4733,
                -542.8779,
                -542.8779,
                -505.2825,
            ]
        ),
        decimal=3,
    )
    assert_almost_equal(
        static.Bm,
        np.array(
            [
                0.0,
                4.6994,
                4.6994,
                18.7977,
                18.7977,
                -2.5415,
                -2.5415,
                -14.4818,
                -14.4818,
                -17.0232,
                -17.0232,
                69.732,
                69.732,
                165.886,
                165.886,
                271.439,
                271.439,
                131.0201,
                131.02,
                0.0,
            ]
        ),
        decimal=3,
    )


def test_static_analysis_rotor9(rotor9):
    static = rotor9.run_static()
    assert_allclose(sum(static.bearing_forces.values()), rotor9.m * 9.8065)
    assert_almost_equal(static.bearing_forces["node_7"], 1179.828331515445)


def test_static_analysis_high_stiffness(rotor2):
    static = rotor2.run_static()
    assert_allclose(sum(static.bearing_forces.values()), rotor2.m * 9.8065)
    assert_almost_equal(static.bearing_forces["node_0"], 197.39100421969422)
    stf = 1e14
    bearing0 = BearingElement(0, kxx=stf, cxx=0)
    bearing1 = BearingElement(2, kxx=stf, cxx=0)
    rotor2 = Rotor(
        shaft_elements=rotor2.shaft_elements,
        disk_elements=rotor2.disk_elements,
        bearing_elements=[bearing0, bearing1],
    )
    static = rotor2.run_static()
    assert_allclose(sum(static.bearing_forces.values()), rotor2.m * 9.8065)
    assert_almost_equal(static.bearing_forces["node_0"], 197.39100421969422)


def test_static_bearing_with_disks(rotor3):
    # this test is related to #845, where a bearing is added at the same node as a disk
    disk0 = DiskElement(n=0, m=1, Id=0, Ip=0)
    disks = rotor3.disk_elements + [disk0]
    rotor = Rotor(
        shaft_elements=rotor3.shaft_elements,
        bearing_elements=rotor3.bearing_elements,
        disk_elements=disks,
    )

    static = rotor.run_static()

    assert_allclose(sum(static.bearing_forces.values()), rotor.m * 9.8065)
    assert_almost_equal(static.bearing_forces["node_0"], 504.08103349786404)
    expected_deformation = np.array(
        [
            -5.04081033e-18,
            -4.51249080e-04,
            -7.88420862e-04,
            -9.18114186e-04,
            -8.08560214e-04,
            -4.68788883e-04,
            -5.56171636e-18,
        ]
    )

    assert_allclose(static.deformation, expected_deformation)

    # test plots
    fig = static.plot_deformation()
    assert_allclose(fig.data[1]["y"], expected_deformation)


def test_run_critical_speed(rotor5, rotor6):
    results5 = rotor5.run_critical_speed(num_modes=12, rtol=0.005)
    results6 = rotor6.run_critical_speed(num_modes=12, rtol=0.005)

    wn5 = np.array(
        [
            86.10505193,
            86.60492546,
            198.93259257,
            207.97165539,
            244.95609413,
            250.53522782,
        ]
    )
    wd5 = np.array(
        [
            86.1050519,
            86.60492544,
            198.93259256,
            207.97165539,
            244.95609413,
            250.53522782,
        ]
    )
    log_dec5 = np.zeros_like(wd5)
    damping_ratio5 = np.zeros_like(wd5)

    wd6 = np.array(
        [
            61.52110644,
            63.72862198,
            117.49491374,
            118.55829416,
            233.83724523,
            236.40346235,
        ]
    )
    wn6 = np.array(
        [
            61.52110644,
            63.72862198,
            117.49491375,
            118.55829421,
            233.83724523,
            236.40346458,
        ]
    )
    log_dec6 = np.zeros_like(wd6)
    damping_ratio6 = np.zeros_like(wd6)

    assert_almost_equal(results5._wd, wd5, decimal=4)
    assert_almost_equal(results5._wn, wn5, decimal=4)
    assert_almost_equal(results5.log_dec, log_dec5, decimal=4)
    assert_almost_equal(results5.damping_ratio, damping_ratio5, decimal=4)

    assert_almost_equal(results6._wd, wd6, decimal=4)
    assert_almost_equal(results6._wn, wn6, decimal=4)
    assert_almost_equal(results6.log_dec, log_dec6, decimal=4)
    assert_almost_equal(results6.damping_ratio, damping_ratio6, decimal=4)


def test_from_section():
    #  Rotor built from classmethod from_section
    #  2 disks and 2 bearings
    leng_data = [0.5, 1.0, 2.0, 1.0, 0.5]
    leng_data_error = [0.5, 1.0, 2.0, 1.0]

    odl_data = [0.1, 0.2, 0.3, 0.2, 0.1]
    odr_data_error = [0.1, 0.2, 0.3, 0.2]

    idl_data = [0, 0, 0, 0, 0]
    material = steel
    material_error = [steel, steel]
    disk_data = [
        DiskElement.from_geometry(n=2, material=steel, width=0.07, i_d=0.05, o_d=0.28),
        DiskElement.from_geometry(n=3, material=steel, width=0.07, i_d=0.05, o_d=0.35),
    ]
    brg_seal_data = [
        BearingElement(n=0, kxx=1e6, cxx=0, kyy=1e6, cyy=0),
        BearingElement(n=5, kxx=1e6, cxx=0, kyy=1e6, cyy=0),
    ]

    rotor1 = Rotor.from_section(
        leng_data=leng_data,
        idl_data=idl_data,
        odl_data=odl_data,
        material_data=material,
        disk_data=disk_data,
        brg_seal_data=brg_seal_data,
        nel_r=4,
    )

    assert_allclose(len(rotor1.shaft_elements), 20, atol=0)
    assert_allclose(rotor1.shaft_elements[0].L, 0.125, atol=0)
    assert_allclose(rotor1.shaft_elements[4].L, 0.25, atol=0)
    assert_allclose(rotor1.shaft_elements[8].L, 0.5, atol=0)
    assert_allclose(rotor1.shaft_elements[12].L, 0.25, atol=0)
    assert_allclose(rotor1.shaft_elements[16].L, 0.125, atol=0)
    assert_allclose(rotor1.disk_elements[0].n, 8, atol=0)
    assert_allclose(rotor1.disk_elements[1].n, 12, atol=0)
    assert_allclose(rotor1.bearing_elements[0].n, 0, atol=0)
    assert_allclose(rotor1.bearing_elements[1].n, 20, atol=0)

    with pytest.raises(ValueError) as excinfo:
        Rotor.from_section(
            leng_data=leng_data_error,
            idl_data=idl_data,
            odl_data=odl_data,
            material_data=material,
            disk_data=disk_data,
            brg_seal_data=brg_seal_data,
            nel_r=4,
        )
    assert "The lists size do not match (leng_data, odl_data and idl_data)." == str(
        excinfo.value
    )

    with pytest.raises(ValueError) as excinfo:
        Rotor.from_section(
            leng_data=leng_data,
            idl_data=idl_data,
            odl_data=odl_data,
            odr_data=odr_data_error,
            material_data=material,
            disk_data=disk_data,
            brg_seal_data=brg_seal_data,
            nel_r=4,
        )
    assert "The lists size do not match (leng_data, odr_data and idr_data)." == str(
        excinfo.value
    )

    with pytest.raises(AttributeError) as excinfo:
        Rotor.from_section(
            leng_data=leng_data,
            idl_data=idl_data,
            odl_data=odl_data,
            material_data=None,
            disk_data=disk_data,
            brg_seal_data=brg_seal_data,
            nel_r=4,
        )
    assert "Please define a material or a list of materials" == str(excinfo.value)

    with pytest.raises(IndexError) as excinfo:
        Rotor.from_section(
            leng_data=leng_data,
            idl_data=idl_data,
            odl_data=odl_data,
            material_data=material_error,
            disk_data=disk_data,
            brg_seal_data=brg_seal_data,
            nel_r=4,
        )
    assert "material_data size does not match size of other lists" == str(excinfo.value)


@pytest.fixture
def rotor7():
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
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(2, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(4, steel, 0.07, 0.05, 0.35)

    stfx = 1e6
    stfy = 1e6
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=1e3, cyy=1e3)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=1e3, cyy=1e3)

    return Rotor(shaft_elem, [disk0, disk1], [bearing0, bearing1])


def test_whirl_values(rotor7):
    speed_range = np.linspace(50, 500, 10)
    for speed in speed_range:
        modal7 = rotor7.run_modal(speed, num_modes=14)
        whirl_val = modal7.whirl_values()
        whirl_dir = modal7.whirl_direction()
        assert_allclose(
            whirl_val[~np.isnan(whirl_val)], [1.0, 0.0, 1.0, 0.0, 1.0, 0.0], atol=0
        )
        assert_equal(
            whirl_dir[whirl_dir != "None"],
            np.array(
                ["Backward", "Forward", "Backward", "Forward", "Backward", "Forward"],
                dtype="<U8",
            ),
        )


def test_kappa_mode(rotor7):
    modal7 = rotor7.run_modal(100.0)
    assert_allclose(
        modal7.kappa_mode(0),
        [
            -0.999999999989335,
            -0.9999999999893868,
            -0.9999999999894262,
            -0.9999999999894176,
            -0.9999999999893875,
            -0.9999999999893159,
            -0.9999999999891641,
        ],
        rtol=1e-7,
    )
    assert_allclose(
        modal7.kappa_mode(1),
        [
            0.9999999999926857,
            0.9999999999925702,
            0.9999999999925301,
            0.9999999999924822,
            0.9999999999924919,
            0.9999999999925321,
            0.9999999999926336,
        ],
        rtol=1e-7,
    )
    assert_allclose(
        modal7.kappa_mode(2),
        [
            -0.9999999999586078,
            -0.9999999999590045,
            -0.9999999999595016,
            -0.9999999999682825,
            -0.9999999999577597,
            -0.999999999961294,
            -0.9999999999628185,
        ],
        rtol=1e-7,
    )

    modal7 = rotor7.run_modal(speed=250.0)
    assert_allclose(
        modal7.kappa_mode(0),
        [
            -0.9999999999996795,
            -0.9999999999997023,
            -0.9999999999997117,
            -0.9999999999997297,
            -0.9999999999997392,
            -0.9999999999997269,
            -0.9999999999997203,
        ],
        rtol=1e-7,
    )
    assert_allclose(
        modal7.kappa_mode(1),
        [
            0.9999999999992075,
            0.999999999999222,
            0.9999999999992263,
            0.9999999999992275,
            0.9999999999992394,
            0.9999999999992564,
            0.9999999999992875,
        ],
        rtol=1e-7,
    )
    assert_allclose(
        modal7.kappa_mode(2),
        [
            -0.9999999999955613,
            -0.999999999995006,
            -0.9999999999949597,
            -0.9999999999897796,
            -0.999999999996037,
            -0.9999999999966488,
            -0.9999999999969151,
        ],
        rtol=1e-7,
    )

    modal7 = rotor7.run_modal(500.0)
    assert_allclose(
        modal7.kappa_mode(0),
        [
            -0.9999999999986061,
            -0.999999999998796,
            -0.9999999999988834,
            -0.9999999999989619,
            -0.999999999998994,
            -0.9999999999989716,
            -0.9999999999989015,
        ],
        rtol=1e-7,
    )
    assert_allclose(
        modal7.kappa_mode(1),
        [
            0.9999999999995656,
            0.9999999999993939,
            0.9999999999993113,
            0.9999999999992302,
            0.999999999999194,
            0.9999999999992081,
            0.9999999999992395,
        ],
        rtol=1e-7,
    )
    assert_allclose(
        modal7.kappa_mode(2),
        [
            -0.999999999997584,
            -0.9999999999976369,
            -0.9999999999979048,
            -0.9999999999986678,
            -0.9999999999977003,
            -0.9999999999983235,
            -0.9999999999986461,
        ],
        rtol=1e-7,
    )


def test_kappa_axes_values(rotor7):
    modal7 = rotor7.run_modal(50)
    assert_allclose(modal7.kappa(3, 0)["Minor axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 1)["Minor axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 2)["Minor axis"], 0.128085, atol=1e-6)
    assert_allclose(modal7.kappa(3, 0)["Major axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 1)["Major axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 2)["Major axis"], 0.128085, atol=1e-6)

    modal7 = rotor7.run_modal(200)
    assert_allclose(modal7.kappa(3, 0)["Minor axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 1)["Minor axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 2)["Minor axis"], 0.132574, atol=1e-6)
    assert_allclose(modal7.kappa(3, 0)["Major axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 1)["Major axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 2)["Major axis"], 0.132574, atol=1e-6)

    modal7 = rotor7.run_modal(400)
    assert_allclose(modal7.kappa(3, 0)["Minor axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 1)["Minor axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 2)["Minor axis"], 0.131419, atol=1e-6)
    assert_allclose(modal7.kappa(3, 0)["Major axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 1)["Major axis"], 1.0, atol=1e-6)
    assert_allclose(modal7.kappa(3, 2)["Major axis"], 0.131419, atol=1e-6)


def test_plot_mode(rotor7):
    # run this test with sparse=False, since small differences in the
    # eigenvector can cause the assertion to fail
    modal7 = rotor7.run_modal(50, sparse=False)

    fig = modal7.plot_orbit(1, 3)
    expected_radius = 1

    assert fig.data[0]["line"]["color"] == "#1f77b4"  # blue
    assert_allclose(
        np.sqrt(fig.data[0].x ** 2 + fig.data[0].y ** 2)[0], expected_radius
    )

    fig = modal7.plot_mode_2d(1)

    mode_shape = fig.data[0].y
    mode_x = fig.data[0].x

    poly_coefs = np.polyfit(mode_x, mode_shape, 3)

    expected_coefs = np.array([-0.05672087, -1.04116649, 1.719815])

    assert fig.data[0]["line"]["color"] == "#1f77b4"  # blue
    assert_allclose(poly_coefs[:-1], expected_coefs, rtol=1e-5)


def test_unbalance(rotor3):
    unb = rotor3.run_unbalance_response(
        node=0, unbalance_magnitude=1, unbalance_phase=0, speed_range=[50, 100]
    )
    amplitude_expected = np.array([0.003158927232913641, 0.004620055491206476])
    data = unb.data_magnitude(probe=[Probe(0, Q_(45, "deg"), tag="Probe 1 - Node 0")])
    assert_allclose(data["Probe 1 - Node 0"], amplitude_expected, rtol=1e-4)
    data = unb.data_magnitude(probe=[Probe(0, Q_(45, "deg"))])
    assert_allclose(data["Probe 1 - Node 0 (45°)"], amplitude_expected, rtol=1e-4)
    phase_expected = np.array([0.9096239298802793, 1.0057118170915373])
    data = unb.data_phase(probe=[Probe(0, Q_(45, "deg"), tag="Probe 1 - Node 0")])
    assert_allclose(data["Probe 1 - Node 0"], phase_expected, rtol=1e-4)
    amplitude_expected = np.array([0.0035259958428500164, 0.005518031001232163])
    data = unb.data_magnitude(probe=[Probe(0, "major", tag="Probe 1 - Node 0")])
    assert_allclose(data["Probe 1 - Node 0"], amplitude_expected, rtol=1e-4)
    phase_expected = np.array([1.5707963267948966, 1.5707963267948966])
    data = unb.data_phase(probe=[Probe(0, "major", tag="Probe 1 - Node 0")])
    assert_allclose(data["Probe 1 - Node 0"], phase_expected, rtol=1e-4)


def test_tuple_probes_are_rejected(rotor3):
    unb = rotor3.run_unbalance_response(
        node=0, unbalance_magnitude=1, unbalance_phase=0, speed_range=[50, 100]
    )
    with pytest.raises(TypeError, match="ross_2to3"):
        unb.data_magnitude(probe=[(0, 45)])
    with pytest.raises(TypeError, match="Probe"):
        unb.plot_phase(probe=[Probe(0, 0), (3, 0, "tag")])


def test_deflected_shape(rotor7):
    # change to asymmetric stiffness to it is easier to get the major axis at the same place
    bearing0 = BearingElement(0, kxx=1e6, kyy=2e6, cxx=1e3, cyy=1e3)
    bearing1 = BearingElement(6, kxx=1e6, kyy=2e6, cxx=1e3, cyy=1e3)
    rotor7 = Rotor(
        shaft_elements=rotor7.shaft_elements,
        disk_elements=rotor7.disk_elements,
        bearing_elements=[bearing0, bearing1],
    )

    forced = rotor7.run_unbalance_response(
        node=0, unbalance_magnitude=1, unbalance_phase=0, speed_range=[50]
    )
    fig = forced.plot_deflected_shape_3d(speed=50)
    # check major axis
    expected_x = np.array([0.0, 0.0625, 0.125, 0.1875, 0.25, 0.25, 0.3125, 0.375])
    expected_y = np.array(
        [
            0.00274183,
            0.00269077,
            0.00263888,
            0.0025852,
            0.00252877,
            0.00252877,
            0.0024688,
            0.00240457,
        ]
    )
    expected_z = np.array(
        [
            4.91340990e-05,
            4.83692642e-05,
            4.75857863e-05,
            4.67657796e-05,
            4.58914054e-05,
            4.58914054e-05,
            4.49479010e-05,
            4.39217194e-05,
        ]
    )
    # the rotor length runs on the scene y axis and rotor x on the scene x axis
    assert_allclose(fig.data[-4]["y"][:8], expected_x, rtol=1e-4)
    assert_allclose(fig.data[-4]["x"][:8], expected_y, rtol=1e-4)
    assert_allclose(fig.data[-4]["z"][:8], expected_z, rtol=1e-4)


def test_global_index():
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
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(
        n=2, material=steel, width=0.07, i_d=0.05, o_d=0.28
    )
    disk1 = DiskElement.from_geometry(
        n=4, material=steel, width=0.07, i_d=0.05, o_d=0.28
    )

    stfx = 1e6
    stfy = 0.8e6
    bearing0 = BearingElement(0, n_link=7, kxx=stfx, kyy=stfy, cxx=0)
    support0 = BearingElement(7, kxx=stfx, kyy=stfy, cxx=0, tag="Support0")
    bearing1 = BearingElement(6, n_link=8, kxx=stfx, kyy=stfy, cxx=0)
    support1 = BearingElement(8, kxx=stfx, kyy=stfy, cxx=0, tag="Support1")

    point_mass0 = PointMass(7, m=1.0)
    point_mass1 = PointMass(8, m=1.0)

    rotor = Rotor(
        shaft_elem,
        [disk0, disk1],
        [bearing0, bearing1, support0, support1],
        [point_mass0, point_mass1],
    )

    shaft = rotor.shaft_elements
    disks = rotor.disk_elements
    bearings = rotor.bearing_elements
    pointmass = rotor.point_mass_elements

    assert shaft[0].dof_global_index["x_0"] == 0
    assert shaft[0].dof_global_index["y_0"] == 1
    assert shaft[0].dof_global_index["z_0"] == 2
    assert shaft[0].dof_global_index["alpha_0"] == 3
    assert shaft[0].dof_global_index["beta_0"] == 4
    assert shaft[0].dof_global_index["theta_0"] == 5
    assert shaft[0].dof_global_index["x_1"] == 6
    assert shaft[0].dof_global_index["y_1"] == 7
    assert shaft[0].dof_global_index["z_1"] == 8
    assert shaft[0].dof_global_index["alpha_1"] == 9
    assert shaft[0].dof_global_index["beta_1"] == 10
    assert shaft[0].dof_global_index["theta_1"] == 11

    assert disks[0].dof_global_index["x_2"] == 12
    assert disks[0].dof_global_index["y_2"] == 13
    assert disks[0].dof_global_index["z_2"] == 14
    assert disks[0].dof_global_index["alpha_2"] == 15
    assert disks[0].dof_global_index["beta_2"] == 16
    assert disks[0].dof_global_index["theta_2"] == 17

    assert bearings[0].dof_global_index["x_0"] == 0
    assert bearings[0].dof_global_index["y_0"] == 1
    assert bearings[0].dof_global_index["z_0"] == 2
    assert bearings[0].dof_global_index["x_7"] == 42
    assert bearings[0].dof_global_index["y_7"] == 43
    assert bearings[0].dof_global_index["z_7"] == 44
    assert bearings[1].dof_global_index["x_6"] == 36
    assert bearings[1].dof_global_index["y_6"] == 37
    assert bearings[1].dof_global_index["z_6"] == 38
    assert bearings[1].dof_global_index["x_8"] == 45
    assert bearings[1].dof_global_index["y_8"] == 46
    assert bearings[1].dof_global_index["z_8"] == 47
    assert bearings[2].dof_global_index["x_7"] == 42
    assert bearings[2].dof_global_index["y_7"] == 43
    assert bearings[2].dof_global_index["z_7"] == 44
    assert bearings[3].dof_global_index["x_8"] == 45
    assert bearings[3].dof_global_index["y_8"] == 46
    assert bearings[3].dof_global_index["z_8"] == 47

    assert pointmass[0].dof_global_index["x_7"] == 42
    assert pointmass[0].dof_global_index["y_7"] == 43
    assert pointmass[0].dof_global_index["z_7"] == 44
    assert pointmass[1].dof_global_index["x_8"] == 45
    assert pointmass[1].dof_global_index["y_8"] == 46
    assert pointmass[1].dof_global_index["z_8"] == 47


def _two_element_supported_rotor(point_mass_elements=None, bearing_elements=None):
    shafts = [ShaftElement(L=0.5, idl=0, odl=0.05, material=steel) for _ in range(2)]
    if bearing_elements is None:
        bearing_elements = [
            BearingElement(n=0, kxx=1e6, cxx=0),
            BearingElement(n=2, kxx=1e6, cxx=0),
        ]

    return Rotor(
        shafts,
        bearing_elements=bearing_elements,
        point_mass_elements=point_mass_elements,
    )


def test_point_mass_on_shaft_reuses_dofs_and_modal_is_regular():
    rotor_without_mass = _two_element_supported_rotor()
    rotor = _two_element_supported_rotor([PointMass(n=1, mx=2.0, my=3.0, mz=4.0)])

    assert rotor.ndof == rotor_without_mass.ndof == 18
    assert rotor.point_mass_elements[0].dof_global_index == {
        "x_1": 6,
        "y_1": 7,
        "z_1": 8,
    }

    delta_mass = rotor.M(0) - rotor_without_mass.M(0)
    assert_allclose(np.diag(delta_mass)[[6, 7, 8]], [2.0, 3.0, 4.0])
    assert np.count_nonzero(delta_mass) == 3
    assert np.linalg.matrix_rank(rotor.M(0)) == rotor.ndof
    assert not np.any(~rotor.M(0).any(axis=1))

    modal = rotor.run_modal(speed=0, num_modes=3)
    assert np.isfinite(modal.wn).all()


def test_point_mass_on_shaft_participates_in_static_weight():
    rotor_without_mass = _two_element_supported_rotor()
    rotor = _two_element_supported_rotor([PointMass(n=1, m=10.0)])

    static_without_mass = rotor_without_mass.run_static()
    static_with_mass = rotor.run_static()

    assert (
        np.max(np.abs(static_with_mass.deformation - static_without_mass.deformation))
        > 0
    )


def test_point_mass_housing_dofs_are_shared_and_n_link_is_preserved():
    shaft = ShaftElement(L=0.25, idl=0, odl=0.05, material=steel)
    bearing = BearingElement(n=0, n_link=2, kxx=1e6, cxx=0)
    support = BearingElement(n=2, kxx=1e6, cxx=0, tag="Support")
    point_masses = [
        PointMass(n=2, mx=1.0, my=1.0, mz=1.0),
        PointMass(n=2, mx=2.0, my=2.0, mz=2.0),
    ]
    rotor = Rotor(
        [shaft],
        bearing_elements=[bearing, support],
        point_mass_elements=point_masses,
    )

    assert rotor.ndof == 15
    assert rotor.bearing_elements[0].dof_global_index["x_2"] == 12
    assert rotor.point_mass_elements[0].dof_global_index == {
        "x_2": 12,
        "y_2": 13,
        "z_2": 14,
    }
    assert rotor.point_mass_elements[0].dof_global_index == (
        rotor.point_mass_elements[1].dof_global_index
    )
    assert_allclose(np.diag(rotor.M(0))[[12, 13, 14]], [3.0, 3.0, 3.0])
    assert np.linalg.matrix_rank(rotor.M(0)) == rotor.ndof
    assert not np.any(~rotor.M(0).any(axis=1))


def test_point_mass_n_link_to_shaft_node_reuses_shaft_dofs():
    bearing = BearingElement(n=0, n_link=2, kxx=1e6, cxx=0)
    rotor = _two_element_supported_rotor(
        bearing_elements=[bearing],
    )

    assert rotor.ndof == 18
    assert rotor.bearing_elements[0].dof_global_index["x_2"] == 12
    assert rotor.bearing_elements[0].dof_global_index["y_2"] == 13
    assert rotor.bearing_elements[0].dof_global_index["z_2"] == 14


def test_point_mass_external_node_requires_n_link_connection():
    with pytest.raises(ValueError, match="neither a shaft node"):
        _two_element_supported_rotor([PointMass(n=3, m=1.0)])


def test_distinct_dof_elements_error():
    with pytest.raises(Exception):
        i_d = 0
        o_d = 0.05
        n = 6
        L = [0.25 for _ in range(n)]

        shaft_elem = [
            ShaftElement(
                material=steel,
                L=0.25,
                idl=0,
                odl=0.05,
                idr=0,
                odr=0.05,
                rotary_inertia=False,
                shear_effects=False,
                alpha=0,
                beta=0,
            )
            for l in L
        ]

        # purposeful error here!
        disk0 = DiskElement.from_geometry(
            n=2, material=steel, width=0.07, i_d=0.05, o_d=0.28
        )
        disk1 = DiskElement.from_geometry(
            n=4, material=steel, width=0.07, i_d=0.05, o_d=0.28
        )

        kxx = 1e6
        kyy = 0.8e6
        kzz = 1e5
        cxx = 0
        cyy = 0
        czz = 0
        bearing0 = BearingElement(
            n=0, kxx=kxx, kyy=kyy, cxx=cxx, cyy=cyy, kzz=kzz, czz=czz
        )
        bearing1 = BearingElement(
            n=6, kxx=kxx, kyy=kyy, cxx=cxx, cyy=cyy, kzz=kzz, czz=czz
        )
        Rotor(
            shaft_elem,
            [disk0, disk1],
            [bearing0, bearing1],
            n_eigen=36,
        )


@pytest.fixture
def rotor_6dof():
    i_d = 0
    o_d = 0.05
    n = 6
    L = [0.25 for _ in range(n)]

    shaft_elem = [
        ShaftElement(l, i_d, o_d, material=steel, alpha=1, beta=1e-5) for l in L
    ]

    disk0 = DiskElement.from_geometry(
        n=2, material=steel, width=0.07, i_d=0.05, o_d=0.28
    )
    disk1 = DiskElement.from_geometry(
        n=4, material=steel, width=0.07, i_d=0.05, o_d=0.28
    )

    bearing0 = BearingElement(n=0, kxx=1e6, kyy=8e5, kzz=1e5, cxx=0, cyy=0, czz=0)
    bearing1 = BearingElement(n=6, kxx=1e6, kyy=8e5, kzz=1e5, cxx=0, cyy=0, czz=0)

    return Rotor(shaft_elem, [disk0, disk1], [bearing0, bearing1])


def test_modal_6dof(rotor_6dof):
    modal = rotor_6dof.run_modal(speed=0, sparse=False)
    wn = np.array([47.62138, 91.79647, 96.28891, 274.56591, 296.5005])
    wd = np.array([47.62156, 91.79656, 96.289, 274.56607, 296.50068])

    assert_almost_equal(modal.wn[:5], wn, decimal=2)
    assert_almost_equal(modal.wd[:5], wd, decimal=2)


def test_modal_damping():
    #  Rotor with modal damping with 6 shaft elements 2 disks and 2 bearings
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
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(2, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(4, steel, 0.07, 0.05, 0.35)

    stfx = 1e6
    stfy = 0.8e6
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=0)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=0)

    rotor = Rotor(
        shaft_elem,
        [disk0, disk1],
        [bearing0, bearing1],
        modal_damping_ratio=[0.001, 0.001],
        default_damping_ratio=0.01,
    )

    speed = Q_(np.arange(0, 10001, 200), "RPM").to("rad/s").m

    freq_response = rotor.run_freq_response(speed_range=speed)

    actual_amp = abs(freq_response.freq_resp[2 * 6, 2 * 6, :8])
    actual_phase = np.angle(freq_response.freq_resp[2 * 6, 2 * 6, :8])

    expected_amp = [
        0.000000e00,
        1.495079e-06,
        1.803400e-06,
        2.819422e-06,
        1.914051e-05,
        2.548842e-06,
        9.418038e-07,
        4.558292e-07,
    ]

    expected_phase = [
        0.000000e00,
        -6.188289e-04,
        -1.423301e-03,
        -3.157592e-03,
        -3.001839e-02,
        -3.135327e00,
        -3.135999e00,
        -3.131778e00,
    ]

    assert_allclose(actual_amp, expected_amp, rtol=1e-6)
    assert_allclose(actual_phase, expected_phase, rtol=1e-6)


def test_proportional_damping():
    #  Rotor with proportional damping in global matrix with 6 shaft elements 2 disks and 2 bearings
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
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(2, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(4, steel, 0.07, 0.05, 0.35)

    stfx = 1e6
    stfy = 0.8e6
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=0)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=0)

    rotor = Rotor(
        shaft_elem, [disk0, disk1], [bearing0, bearing1], alpha=1.6, beta=1.7e-7
    )

    speed = Q_(np.arange(0, 10001, 200), "RPM").to("rad/s").m

    freq_response = rotor.run_freq_response(speed_range=speed)

    actual_amp = abs(freq_response.freq_resp[2 * 6, 2 * 6, :8])
    actual_phase = np.angle(freq_response.freq_resp[2 * 6, 2 * 6, :8])

    expected_amp = [
        0.000000e00,
        1.495063e-06,
        1.803282e-06,
        2.818322e-06,
        1.854149e-05,
        2.545901e-06,
        9.415274e-07,
        4.557404e-07,
    ]

    expected_phase = [
        0.00e00,
        -0.004284,
        -0.010686,
        -0.026649,
        -0.268325,
        -3.089441,
        -3.111475,
        -3.114635,
    ]

    assert_allclose(actual_amp, expected_amp, rtol=1e-6)
    assert_allclose(actual_phase, expected_phase, atol=1e-5, rtol=1e-6)


@pytest.fixture
def rotor8():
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
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(2, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(4, steel, 0.07, 0.05, 0.35)

    stfx = [1e7, 1.5e7]
    stfy = [1e7, 1.5e7]
    c = [1e3, 1.5e3]
    frequency = [50, 5000]
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=c, cyy=c, speed=frequency)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=c, cyy=c, speed=frequency)

    return Rotor(shaft_elem, [disk0, disk1], [bearing0, bearing1])


def test_ucs_calc_rotor2(rotor2):
    exp_rotor_wn = np.array(
        [
            [
                215.37072557,
                283.80994851,
                366.86912206,
                460.53914551,
                555.6339197,
                640.32650515,
                706.0780713,
                751.34310872,
                779.83176945,
                796.72990074,
                806.39721162,
                811.81289519,
                814.81102149,
                816.45987555,
                817.36339085,
                817.85749941,
                818.1274194,
                818.27478247,
                818.35520922,
                818.39909624,
            ],
            [
                598.02474114,
                799.46636352,
                1057.70436175,
                1373.74248509,
                1729.64320906,
                2079.77186424,
                2367.99373458,
                2567.69744007,
                2690.52418862,
                2761.4174174,
                2801.13738888,
                2823.0913233,
                2835.14811303,
                2841.74862093,
                2845.35623074,
                2847.32634838,
                2848.40174108,
                2848.98860223,
                2849.30882097,
                2849.4835338,
            ],
            [
                3956.224973,
                4062.07552707,
                4249.58400228,
                4573.6000451,
                5112.58991935,
                5963.9057796,
                7227.66815371,
                8977.98586645,
                11209.15347504,
                13742.89203466,
                16175.83274873,
                18056.34394912,
                19282.21914334,
                20006.24626009,
                20414.15343628,
                20639.66981718,
                20763.42435719,
                20831.12561174,
                20868.11080392,
                20888.30264105,
            ],
            [
                4965.28982295,
                5025.38045612,
                5136.67510967,
                5343.17672239,
                5723.17881707,
                6398.10091437,
                7508.44360294,
                9150.62680727,
                11311.73143116,
                13795.63516793,
                16186.47408516,
                18081.26060018,
                19332.61770536,
                20072.40777584,
                20489.35934417,
                20719.90875241,
                20846.4293277,
                20915.646125,
                20953.45866009,
                20974.10006581,
            ],
        ]
    )
    ucs_results = rotor2.run_ucs()
    assert_allclose(ucs_results.wn, exp_rotor_wn, rtol=1e-6)

    exp_rotor_wn = np.array(
        [
            [
                2.15371329e02,
                2.83812357e02,
                3.66877867e02,
                4.60566615e02,
                5.55704705e02,
                6.40471324e02,
                7.06315117e02,
                7.51667171e02,
                7.80222437e02,
                7.97164913e02,
                8.06859321e02,
                8.12290756e02,
                8.15297782e02,
                8.16951585e02,
                8.17857830e02,
                8.18353436e02,
                8.18624175e02,
                8.18771986e02,
                8.18852657e02,
                8.18896678e02,
            ],
            [
                1.88802037e03,
                2.28476088e03,
                2.78000154e03,
                3.41117879e03,
                4.23129187e03,
                5.31089177e03,
                6.73193403e03,
                8.56265868e03,
                1.08004453e04,
                1.32860389e04,
                1.56703469e04,
                1.75831951e04,
                1.88890430e04,
                1.96891387e04,
                2.01514788e04,
                2.04110573e04,
                2.05547675e04,
                2.06337750e04,
                2.06770552e04,
                2.07007192e04,
            ],
            [
                4.00701928e03,
                4.11399080e03,
                4.30342165e03,
                4.63058499e03,
                5.17436636e03,
                6.03219769e03,
                7.30332537e03,
                9.05967180e03,
                1.12948065e04,
                1.38430517e04,
                1.63370844e04,
                1.83684523e04,
                1.97674949e04,
                2.06278515e04,
                2.11255558e04,
                2.14050391e04,
                2.15597608e04,
                2.16448157e04,
                2.16914058e04,
                2.17168786e04,
            ],
            [
                3.75678825e04,
                3.75949522e04,
                3.76446065e04,
                3.77357411e04,
                3.79031768e04,
                3.82113096e04,
                3.87797759e04,
                3.98314192e04,
                4.17770276e04,
                4.53362190e04,
                5.16143414e04,
                6.19874527e04,
                7.79184129e04,
                1.01059654e05,
                1.33577562e05,
                1.78470328e05,
                2.39880642e05,
                3.23483351e05,
                4.37008883e05,
                5.90956828e05,
            ],
        ]
    )
    ucs_results = rotor2.run_ucs(synchronous=True)
    assert_allclose(ucs_results.wn, exp_rotor_wn)


def test_ucs_calc(rotor8):
    exp_rotor_wn = np.array(
        [
            [
                86.65811435,
                95.66057326,
                101.86825429,
                105.77854216,
                108.09888143,
                109.42658356,
                110.17043717,
                110.58225348,
                110.80874181,
                110.93285112,
                111.00072364,
                111.03780095,
                111.05804338,
                111.06909117,
                111.07511968,
                111.07840898,
                111.0802036,
                111.08118271,
                111.08171688,
                111.0820083,
            ],
            [
                274.31285391,
                325.11814102,
                366.19875009,
                394.79384259,
                412.67726755,
                423.17290554,
                429.12464766,
                432.439225,
                434.26762238,
                435.27109643,
                435.82032762,
                436.12049426,
                436.28441024,
                436.37388292,
                436.42270952,
                436.44935147,
                436.46388748,
                436.47181809,
                436.47614484,
                436.47850536,
            ],
            [
                716.78631221,
                838.8349461,
                975.91941882,
                1094.44878855,
                1172.5681763,
                1216.43412434,
                1239.90023448,
                1252.41864548,
                1259.14192099,
                1262.77498349,
                1264.74615415,
                1265.81822821,
                1266.4021086,
                1266.72035103,
                1266.89388148,
                1266.98852606,
                1267.04015246,
                1267.06831513,
                1267.08367898,
                1267.09206063,
            ],
            [
                1066.1562004,
                1194.71380733,
                1383.21963246,
                1611.2607587,
                1811.78963328,
                1932.88449588,
                1992.93768733,
                2022.35515478,
                2037.28135654,
                2045.0830944,
                2049.23769603,
                2051.47407412,
                2052.68517943,
                2053.34324267,
                2053.70146233,
                2053.89665559,
                2054.00307642,
                2054.06111426,
                2054.09277044,
                2054.11003892,
            ],
        ]
    )
    ucs_results = rotor8.run_ucs()
    assert_allclose(ucs_results.wn, exp_rotor_wn)

    exp_rotor_wn = np.array(
        [
            [
                86.90424993,
                96.07439757,
                102.44368355,
                106.4793955,
                108.88395104,
                110.26337332,
                111.03737524,
                111.46625295,
                111.70223863,
                111.83158678,
                111.9023347,
                111.94098589,
                111.96208851,
                111.97360604,
                111.97989096,
                111.98332019,
                111.98519116,
                111.98621193,
                111.98676882,
                111.98707265,
            ],
            [
                288.61681387,
                340.2268304,
                381.1079096,
                409.06350367,
                426.3367896,
                436.40207642,
                442.08713715,
                445.24635051,
                446.98699943,
                447.94170533,
                448.46406291,
                448.7494886,
                448.90533871,
                448.99040391,
                449.03682385,
                449.0621522,
                449.07597137,
                449.08351086,
                449.0876242,
                449.08986829,
            ],
            [
                925.78185127,
                1119.90966576,
                1392.50590974,
                1750.68004093,
                2182.0883474,
                2636.00694936,
                3028.14253219,
                3302.1410502,
                3467.15137752,
                3559.91633395,
                3610.85969749,
                3638.66057981,
                3653.81442225,
                3662.07522781,
                3666.57962521,
                3669.03626945,
                3670.37627387,
                3671.10725239,
                3671.50602245,
                3671.72356858,
            ],
            [
                1115.3680757,
                1270.72738636,
                1513.13125359,
                1856.25476513,
                2290.15538281,
                2763.19618667,
                3184.21829187,
                3484.87824241,
                3668.02539974,
                3771.46132472,
                3828.3605264,
                3859.43124229,
                3876.37175328,
                3885.60756844,
                3890.64388364,
                3893.39070372,
                3894.8890089,
                3895.7063473,
                3896.15223098,
                3896.39548013,
            ],
        ]
    )
    ucs_results = rotor8.run_ucs(synchronous=True)
    assert_allclose(ucs_results.wn, exp_rotor_wn)


def test_ucs_rotor9(rotor9):
    # Simplified test: use num=5 instead of num=20 to reduce test time (~75% faster)
    exp_rotor_wn = np.array(
        [
            [
                90.61008116,
                345.17288671,
                591.20944338,
                612.72970144,
                613.92598754,
            ],
            [
                127.25397682,
                531.88354234,
                1766.94803190,
                1865.22123161,
                1867.21300101,
            ],
            [
                872.28266421,
                957.42871826,
                1946.16059484,
                2722.09651022,
                2770.43740998,
            ],
            [
                1915.66260359,
                1919.16731459,
                2240.85389447,
                3736.46879920,
                3896.44227642,
            ],
        ]
    )
    ucs_results = rotor9.run_ucs(num=5)
    assert_allclose(ucs_results.wn, exp_rotor_wn)

    exp_rotor_wn = np.array(
        [
            [
                90.61032940,
                345.44316646,
                597.36831502,
                620.20899285,
                621.48307900,
            ],
            [
                128.38432230,
                536.73858193,
                1867.03010410,
                1971.69433222,
                1973.29458066,
            ],
            [
                895.68699558,
                982.78228065,
                1977.12173532,
                2916.65984646,
                2982.06951457,
            ],
            [
                2009.14924625,
                2011.57653196,
                2269.21955902,
                3868.20262252,
                4077.38983434,
            ],
        ]
    )
    ucs_results = rotor9.run_ucs(synchronous=True, num=5)
    assert_allclose(ucs_results.wn, exp_rotor_wn, rtol=1e-6)


def test_ucs_bearing_speed_range(rotor8):
    res = rotor8.run_ucs(bearing_speed_range=(100, 1000), num=5)
    assert len(res.bearing_speed_range) == 30
    assert_allclose(res.bearing_speed_range[0], 100)
    assert_allclose(res.bearing_speed_range[-1], 1000)

    res_units = rotor8.run_ucs(bearing_speed_range=Q_((100, 1000), "rad/s"), num=5)
    assert len(res_units.bearing_speed_range) == 30
    assert_allclose(res_units.bearing_speed_range[0], 100)
    assert_allclose(res_units.bearing_speed_range[-1], 1000)


def test_pickle(rotor8):
    rotor8_pickled = pickle.loads(pickle.dumps(rotor8))
    assert rotor8 == rotor8_pickled


def test_pickle(rotor_6dof):
    rotor_6dof_pickled = pickle.loads(pickle.dumps(rotor_6dof))
    assert rotor_6dof == rotor_6dof_pickled


def test_save_load(rotor8):
    file = Path(tempdir) / "rotor8.toml"
    rotor8.save(file)
    rotor8_loaded = Rotor.load(file)

    assert rotor8 == rotor8_loaded


def test_save_load_json(rotor8):
    file = Path(tempdir) / "rotor8.json"
    rotor8.save(file)
    rotor8_loaded = Rotor.load(file)

    assert rotor8 == rotor8_loaded


def _save_with_version(rotor, version, file):
    import toml

    rotor.save(file)
    data = toml.load(file)
    data["ross_version"] = version
    with open(file, "w") as f:
        toml.dump(data, f)


def test_load_warns_only_on_major_minor_mismatch(rotor8):
    import ross

    major, minor = ross.__version__.split(".")[:2]
    file = Path(tempdir) / "rotor8_version.toml"

    _save_with_version(rotor8, f"{major}.{minor}.99.dev0", file)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Rotor.load(file) == rotor8

    _save_with_version(rotor8, f"{major}.{int(minor) + 1}.0", file)
    with pytest.warns(UserWarning, match="File was created with ROSS"):
        Rotor.load(file)

    _save_with_version(rotor8, f"{int(major) + 1}.{minor}.0", file)
    with pytest.warns(UserWarning, match="File was created with ROSS"):
        Rotor.load(file)


def test_compressor_example_does_not_warn_about_version(tmp_path):
    import toml

    import ross

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rotor = compressor_example()

    major, minor = ross.__version__.split(".")[:2]
    older = f"{major}.{int(minor) - 1}.0" if int(minor) > 0 else f"{int(major) - 1}.0.0"
    bundled = Path(ross.__file__).parent / "data/compressor_example.toml"
    data = toml.load(bundled)
    data["ross_version"] = older
    file = tmp_path / "compressor.toml"
    with open(file, "w") as f:
        toml.dump(data, f)

    with pytest.warns(UserWarning, match=f"File was created with ROSS {older}"):
        loaded = Rotor.load(file)
    assert loaded == rotor


@pytest.mark.parametrize("suffix", [".toml", ".json"])
def test_save_load_keeps_proportional_damping(suffix):
    rotor = rotor_example_with_damping()
    file = Path(tempdir) / f"rotor_proportional_damping{suffix}"
    rotor.save(file)
    loaded = Rotor.load(file)

    assert loaded.alpha == rotor.alpha
    assert loaded.beta == rotor.beta
    assert loaded == rotor
    assert_allclose(loaded.C(0), rotor.C(0))
    assert_allclose(loaded.run_modal(0).log_dec, rotor.run_modal(0).log_dec)


@pytest.mark.parametrize("suffix", [".toml", ".json"])
def test_save_load_keeps_modal_damping(rotor8, suffix):
    rotor = Rotor(
        rotor8.shaft_elements,
        rotor8.disk_elements,
        rotor8.bearing_elements,
        modal_damping_ratio=np.array([0.02, 0.03]),
        default_damping_ratio=0.01,
    )
    file = Path(tempdir) / f"rotor_modal_damping{suffix}"
    rotor.save(file)
    loaded = Rotor.load(file)

    assert loaded.modal_damping_ratio == [0.02, 0.03]
    assert loaded.default_damping_ratio == 0.01
    assert loaded == rotor
    assert_allclose(loaded.C(0), rotor.C(0))


def test_rotor_equality_sees_damping(rotor8):
    damped = Rotor(
        rotor8.shaft_elements, rotor8.disk_elements, rotor8.bearing_elements, beta=1e-5
    )

    assert damped != rotor8


def disk_traces(fig, tag):
    return [d for d in fig.data if d["name"] == tag and d["fill"] == "toself"]


def test_plot_rotor(rotor8):
    fig = rotor8.plot_rotor()

    upper, lower = disk_traces(fig, "Disk 0")
    disk = rotor8.disk_elements[0]
    heaviest = max(d.m for d in rotor8.disk_elements)
    height = np.mean(rotor8.nodes_o_d) * (0.70 + 0.55 * disk.m / heaviest)

    # the disk is drawn as an I section, from the shaft surface outwards
    assert_allclose(min(upper["y"]), 0.025)
    assert_allclose(max(upper["y"]), 0.025 + height)
    assert_allclose(min(lower["y"]), -0.025 - height)
    assert_allclose(max(lower["y"]), -0.025)

    # width of a uniform disk with the same mass and inertias
    assert_allclose(np.ptp(upper["x"]), 0.07, atol=1e-6)
    assert_allclose(np.mean([min(upper["x"]), max(upper["x"])]), 0.5)

    # mass scale factor
    for disk in rotor8.disk_elements:
        disk.scale_factor = "mass"

    fig = rotor8.plot_rotor()
    upper, lower = disk_traces(fig, "Disk 0")
    scale = 0.5 + 0.5 * rotor8.disk_elements[0].m / heaviest
    assert_allclose(max(upper["y"]), 0.025 + scale * height)


def test_plot_rotor_without_disk(rotor1):
    fig = rotor1.plot_rotor()
    upper, lower = [d for d in fig.data if d["name"] == "Shaft Element 0"]

    assert_allclose(upper["y"], [0.0, 0.025, 0.025, 0.0, 0.0])
    assert_allclose(lower["y"], [0.0, -0.025, -0.025, 0.0, 0.0])
    assert_allclose(upper["x"], [0.0, 0.0, 0.25, 0.25, 0.0])


def test_plot_rotor_shaft_envelope():
    z_grid, radius = _shaft_envelope([(0.0, 0.5, 0.1, 0.1), (0.5, 0.5, 0.2, 0.2)])

    # heatmap cells are centered on the grid, so their edges are the midpoints
    # between columns, extrapolated at both ends
    edges = np.concatenate(
        [
            [z_grid[0] - (z_grid[1] - z_grid[0]) / 2],
            (z_grid[:-1] + z_grid[1:]) / 2,
            [z_grid[-1] + (z_grid[-1] - z_grid[-2]) / 2],
        ]
    )
    for boundary in (0.0, 0.5, 1.0):
        assert np.abs(edges - boundary).min() < 1e-9

    assert_allclose(radius[0], 0.05)
    assert_allclose(radius[-1], 0.1)

    # overlapping elements are drawn with the largest radius
    _, radius = _shaft_envelope([(0.0, 0.5, 0.1, 0.1), (0.0, 0.5, 0.3, 0.3)])
    assert_allclose(np.nanmax(radius), 0.15)
    assert_allclose(np.nanmin(radius), 0.15)


def toggle_button(fig, label):
    for menu in fig.layout.updatemenus:
        if menu.buttons[0].label == label:
            return menu.buttons[0]
    raise AssertionError(f"no button labelled {label!r}")


def test_plot_rotor_mode_buttons(rotor8):
    fig = rotor8.plot_rotor()

    labels = [menu.buttons[0].label for menu in fig.layout.updatemenus]
    assert labels == ["Show axes", "Bearings: classic", "Bottom: section"]

    for menu in fig.layout.updatemenus:
        # the buttons sit below the plot so they never collide with the legend
        assert menu.y < 0
        assert len(menu.buttons) == 1

    button = toggle_button(fig, "Bottom: section")

    for styles, indices in (button.args, button.args2):
        # visibility belongs to the legend, restyling it would bring back
        # traces the user has hidden
        assert "visible" not in styles

        for values in styles.values():
            assert len(values) == len(indices)

    # only traces below the center line are morphed
    for index in button.args[1]:
        assert min(fig.data[index]["y"]) < 0


def test_plot_rotor_bearing_style_button(rotor8):
    fig = rotor8.plot_rotor()
    button = toggle_button(fig, "Bearings: classic")

    for styles, indices in (button.args, button.args2):
        assert "visible" not in styles
        for values in styles.values():
            assert len(values) == len(indices)

    # the classic drawing is bare lines, the pedestal is refilled on the
    # way back, and both reach the same support
    classic, indices = button.args
    pedestal, _ = button.args2
    assert {fill for fill in classic["fill"] if fill is not None} == {"none"}
    assert {fill for fill in pedestal["fill"] if fill is not None} == {"toself"}
    for fill, index, y_classic in zip(
        classic["fill"], indices, classic["y"], strict=True
    ):
        if fill is None:
            continue
        drawn = [y for y in fig.data[index]["y"] if y is not None]
        assert_allclose(max(y for y in y_classic if y is not None), max(drawn))
        assert_allclose(min(y for y in y_classic if y is not None), min(drawn))

    # the initial representation can be the classic one, with its button
    # already active
    fig = rotor8.plot_rotor(bearing_style="spring_damper")
    button = toggle_button(fig, "Bearings: classic")
    (menu,) = [m for m in fig.layout.updatemenus if m.buttons[0] == button]
    assert menu.active == 0
    for index, x_classic in zip(button.args[1], button.args[0]["x"], strict=True):
        assert_allclose(
            [x for x in fig.data[index]["x"] if x is not None],
            [x for x in x_classic if x is not None],
        )

    with pytest.raises(ValueError):
        rotor8.plot_rotor(bearing_style="springs")


def test_plot_rotor_axes_indicator(rotor8):
    fig = rotor8.plot_rotor()

    # the indicator starts hidden and is pixel sized, leaving the data
    # ranges and the figure size alone
    assert len(fig.layout.shapes) > 0
    assert all(shape.visible is False for shape in fig.layout.shapes)
    assert all(shape.xsizemode == "pixel" for shape in fig.layout.shapes)

    button = toggle_button(fig, "Show axes")
    height = fig.layout.height
    y_range = fig.layout.yaxis.range

    fig.plotly_relayout(dict(button.args[0]))
    assert all(shape.visible for shape in fig.layout.shapes)
    assert any(annotation.visible for annotation in fig.layout.annotations)

    # showing the indicator never resizes the figure nor moves the legend
    assert fig.layout.height == height
    assert fig.layout.yaxis.range == y_range

    fig.plotly_relayout(dict(button.args2[0]))
    assert all(shape.visible is False for shape in fig.layout.shapes)

    fig = rotor8.plot_rotor(show_axes_indicator=True)
    assert all(shape.visible for shape in fig.layout.shapes)
    assert fig.layout.height == height
    # the plot shows the z-y plane, so x points into the page: a crossed circle
    assert [shape.type for shape in fig.layout.shapes].count("line") == 2
    labels = {a.text for a in fig.layout.annotations if a.text}
    assert {"<i>x</i>", "<i>y</i>", "<i>z</i>", "<i>ω</i>"} <= labels
    (menu,) = [m for m in fig.layout.updatemenus if m.buttons[0].label == "Show axes"]
    assert menu.active == 0


def test_plot_rotor_legend_groups(rotor8):
    fig = rotor8.plot_rotor()

    groups = {trace.name for trace in fig.data if trace.showlegend}
    assert groups == {"Steel", "Disk", "Bearing"}

    for group in groups:
        traces = [trace for trace in fig.data if trace.legendgroup == group]
        assert sum(trace.showlegend for trace in traces) == 1
        assert len(traces) > 1


def test_plot_rotor_hover(rotor8):
    fig = rotor8.plot_rotor()
    templates = {
        trace.hovertemplate for trace in fig.data if trace.hovertemplate is not None
    }

    assert (
        "Element Number: 0<br>"
        "Left Outer Diameter: 0.05 m<br>"
        "Left Inner Diameter: 0.0 m<br>"
        "Right Outer Diameter: 0.05 m<br>"
        "Right Inner Diameter: 0.0 m<br>"
        "Element Length: 0.25 m<br>"
        "Material: Steel<br>"
    ) in templates

    assert (
        "Disk Node: 2<br>"
        "Polar Inertia: 3.296e-01<br>"
        "Diametral Inertia: 1.781e-01<br>"
        "Disk mass: 32.590<br>"
    ) in templates

    assert any(template.startswith("Tag: Bearing 0<br>") for template in templates)
    assert any("Node %{customdata[0]}" in template for template in templates)


def test_axial_force():
    steel = Material("steel", E=211e9, G_s=81.2e9, rho=7810)
    L = 0.25
    N = 6
    idl = 0
    odl = 0.05

    bearings = [
        BearingElement(n=0, kxx=1e6, cxx=0, scale_factor=2),
        BearingElement(n=N, kxx=1e6, cxx=0, scale_factor=2),
    ]
    disks = [
        DiskElement.from_geometry(
            n=2, material=steel, width=0.07, i_d=odl, o_d=0.28, scale_factor="mass"
        ),
        DiskElement.from_geometry(
            n=4, material=steel, width=0.07, i_d=odl, o_d=0.35, scale_factor="mass"
        ),
    ]

    shaft = [
        ShaftElement(L=L, idl=idl, odl=odl, material=steel, axial_force=Q_(100, "kN"))
        for i in range(N)
    ]
    rotor = Rotor(shaft_elements=shaft, disk_elements=disks, bearing_elements=bearings)
    modal = rotor.run_modal(Q_(4000, "RPM"))
    expected_wd = np.array(
        [93.416071, 95.2335, 267.475281, 309.918575, 634.40757, 650.407866]
    )
    assert_allclose(modal.wd, expected_wd)


def test_torque():
    steel = Material("steel", E=211e9, G_s=81.2e9, rho=7810)
    L = 0.25
    N = 6
    idl = 0
    odl = 0.05

    bearings = [
        BearingElement(n=0, kxx=1e6, cxx=0, scale_factor=2),
        BearingElement(n=N, kxx=1e6, cxx=0, scale_factor=2),
    ]
    disks = [
        DiskElement.from_geometry(
            n=2, material=steel, width=0.07, i_d=odl, o_d=0.28, scale_factor="mass"
        ),
        DiskElement.from_geometry(
            n=4, material=steel, width=0.07, i_d=odl, o_d=0.35, scale_factor="mass"
        ),
    ]

    shaft = [
        ShaftElement(L=L, idl=idl, odl=odl, material=steel, torque=Q_(100, "kN*m"))
        for i in range(N)
    ]
    rotor = Rotor(shaft_elements=shaft, disk_elements=disks, bearing_elements=bearings)
    modal = rotor.run_modal(Q_(4000, "RPM"))
    expected_wd = np.array(
        [81.324905, 84.769077, 242.822862, 286.158147, 591.519983, 650.407866]
    )
    assert_allclose(modal.wd, expected_wd)


@pytest.fixture
def rotor_conical():
    L_total = 0.5
    odl = 0.1
    odr = 0.01
    shaft_elements = []

    N = 4
    delta_d = (odl - odr) / N

    odl_el = odl
    odr_el = odl - delta_d

    for i in range(N):
        L = L_total / N

        sh_el = ShaftElement(
            n=i,
            idl=0.0,
            odl=odl_el,
            idr=0.0,
            odr=odr_el,
            material=steel,
            L=L,
        )
        shaft_elements.append(sh_el)

        odl_el -= delta_d
        odr_el -= delta_d

    bearing0 = BearingElement(n=0, kxx=1e20, kyy=1e20, cxx=0)
    bearing1 = BearingElement(n=N, kxx=1e20, kyy=1e20, cxx=0)

    rotor_conical = Rotor(
        shaft_elements=shaft_elements, bearing_elements=[bearing0, bearing1]
    )

    return rotor_conical


def test_rotor_conical_frequencies(rotor_conical):
    modal = rotor_conical.run_modal(speed=0)
    expected_wn = np.array(
        [
            1630.7509182,
            1630.75091824,
            9899.54379138,
            9899.54396231,
            21074.45440319,
            21074.45440372,
        ]
    )
    assert_allclose(modal.wn, expected_wn, rtol=1e-5)


def test_harmonic_response(rotor9):
    speed = 200.0
    t = np.arange(0, 10, 1e-4)

    A1, A2, A3 = 1.0, 10.0, 5.0
    p1, p2, p3 = 0.0, 0.0, 0.0
    m, e = 0.2, 0.01

    probe = Probe(15, Q_(45, "deg"))

    hb_results = rotor9.run_harmonic_balance_response(
        speed=speed,
        t=t,
        harmonic_forces=[
            {
                "node": 29,
                "magnitudes": [A1, A2, A3],
                "phases": [p1, p2, p3],
                "harmonics": [1, 2, 3],
            },
            {
                "node": 33,
                "magnitudes": [m * e * speed**2],
                "phases": [0],
                "harmonics": [1],
            },
        ],
        n_harmonics=3,
    )

    hb_fig = hb_results.plot([probe], frequency_units="Hz")

    hb_time_resp = hb_results.get_time_response()
    hb_fig = hb_time_resp.plot_dfft(
        probe=[probe],
        frequency_units="Hz",
        frequency_range=(0, 100),
        yaxis_type="log",
        fig=hb_fig,
    )

    x_hb = np.nan_to_num(np.array(hb_fig.data[0].x, dtype=float), nan=0)
    y_hb = np.nan_to_num(np.array(hb_fig.data[0].y, dtype=float), nan=0)
    idx_hb = find_peaks(y_hb)[0]
    x_hb = x_hb[idx_hb]
    y_hb = y_hb[idx_hb]

    x_dfft = np.array(hb_fig.data[1].x)
    y_dfft = np.array(hb_fig.data[1].y)
    idx_dfft = find_peaks(y_dfft)[0]
    x_dfft = x_dfft[idx_dfft]
    y_dfft = y_dfft[idx_dfft]

    x = np.array([31.83098861837907, 63.66197723675814, 95.49296585513721])
    y = np.array(
        [2.1140161650605384e-07, 3.479347424205027e-08, 2.1467969724866964e-08]
    )

    assert_allclose(x_hb, x_dfft, rtol=1e-3, atol=1e-6)
    assert_allclose(x_hb, x, rtol=1e-3, atol=1e-6)
    assert_allclose(y_hb, y_dfft, rtol=1e-3, atol=1e-6)
    assert_allclose(y_hb, y, rtol=1e-3, atol=1e-6)


@pytest.fixture
def rotor3a():
    #  same as rotor 3 but no disks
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
        )
        for l in L
    ]

    stfx = 1e6
    stfy = 0.8e6
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=0)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=0)

    return Rotor(shaft_elem, [], [bearing0, bearing1])


@pytest.fixture
def rotor3b():
    #  #  same as rotor 3, disks at center.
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
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(3, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(3, steel, 0.07, 0.05, 0.35)

    stfx = 1e6
    stfy = 0.8e6
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=0)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=0)

    return Rotor(shaft_elem, [disk0, disk1], [bearing0, bearing1])


@pytest.fixture
def rotor3c():
    #  no density on shaft elements.  test ONLY the It of the disks
    i_d = 0
    o_d = 0.05
    n = 6
    L = [0.25 for _ in range(n)]

    mat0 = Material(name="Steel0", rho=0, E=211e9, Poisson=0.3)

    shaft_elem = [
        ShaftElement(
            l,
            i_d,
            o_d,
            material=mat0,
            shear_effects=True,
            rotary_inertia=True,
            gyroscopic=True,
        )
        for l in L
    ]

    disk0 = DiskElement.from_geometry(0, steel, 0.07, 0.05, 0.28)
    disk1 = DiskElement.from_geometry(6, steel, 0.07, 0.05, 0.35)

    stfx = 1e6
    stfy = 0.8e6
    bearing0 = BearingElement(0, kxx=stfx, kyy=stfy, cxx=0)
    bearing1 = BearingElement(6, kxx=stfx, kyy=stfy, cxx=0)

    return Rotor(shaft_elem, [disk0, disk1], [bearing0, bearing1])


# this test checks if Rotor.m calculates mass the same way as directly summing the mass matrix
def test_rotor_m(rotor3):
    mm = rotor3.M()[::6, ::6].sum()

    assert rotor3.m == pytest.approx(mm, rel=1e-8)


# this test checks if Rotor.CG calculates the CG same way as a direct vector calcution from the mass matrix
def test_rotor_CG(rotor3):
    mm = rotor3.M()[::6, ::6]
    mm2 = np.sum(mm, axis=0)
    CG2 = np.matmul(mm2, rotor3.nodes_pos) / rotor3.m

    assert rotor3.CG == pytest.approx(CG2, rel=1e-8)


def test_rotor_it(rotor1, rotor3, rotor3a, rotor3b, rotor3c):
    L = 0.5
    r = 0.05 / 2
    It1 = (rotor1.m / 12) * (3 * r**2 + L**2)
    tol = 2e-8

    assert rotor1.It == pytest.approx(It1, rel=tol)  # check with no disks

    L3 = 0.25 * 6
    It3a = (rotor3a.m / 12) * (3 * r**2 + L3**2)
    assert rotor3a.It == pytest.approx(It3a, rel=tol)  # second check with no disks

    # disk0 It=0.17808928257067666, m=32.58972765304033
    # disk1 It=0.42358058405433824, m=51.5252611115262

    It3b = It3a + 0.17808928257067666 + 0.42358058405433824
    assert rotor3b.It == pytest.approx(It3b, rel=tol)  # check with disks at CG

    It3c = (
        0.17808928257067666
        + 32.58972765304033 * (0 - rotor3c.CG) ** 2
        + 0.42358058405433824
        + 51.5252611115262 * (1.5 - rotor3c.CG) ** 2
    )
    assert rotor3c.It == pytest.approx(
        It3c, rel=tol
    )  # check with ONLY disks off center

    # check with off center disks and shaft elements
    It3 = (
        (It3a + (rotor3.CG - 0.75) ** 2 * rotor3a.m)
        + 0.17808928257067666
        + 32.58972765304033 * (0.5 - rotor3.CG) ** 2
        + 0.42358058405433824
        + 51.5252611115262 * (1.0 - rotor3.CG) ** 2
    )
    assert rotor3.It == pytest.approx(It3, rel=tol)


@pytest.fixture
def rotor_2d_seal():
    steel = Material(name="steel", rho=7810, E=211e9, G_s=81.2e9)
    shaft = [ShaftElement(0.25, 0, 0.05, material=steel) for _ in range(6)]
    disks = [
        DiskElement.from_geometry(n=2, material=steel, width=0.07, i_d=0.05, o_d=0.28),
        DiskElement.from_geometry(n=4, material=steel, width=0.07, i_d=0.05, o_d=0.35),
    ]
    bearings = [
        BearingElement(0, kxx=1e6, cxx=100),
        BearingElement(6, kxx=1e6, cxx=100),
    ]
    speed = np.array([100.0, 200.0, 300.0])
    frequency = np.array([50.0, 150.0, 250.0])
    kxy = np.outer(speed, np.ones(3)) * 1e2 + np.outer(np.ones(3), frequency) * 1e3
    seal = SealElement(
        3,
        kxx=1e4,
        cxx=10.0,
        kxy=kxy,
        kyx=-kxy,
        speed=speed,
        frequency=frequency,
    )
    return Rotor(shaft, disks, bearings + [seal])


def test_rotor_matrices_decoupled_speed(rotor_2d_seal):
    rotor = rotor_2d_seal
    seal = [b for b in rotor.bearing_elements if isinstance(b, SealElement)][0]
    dofs = list(seal.dof_global_index.values())

    K_sync = rotor.K(150.0)
    assert_allclose(K_sync, rotor.K(150.0, 150.0))
    assert_allclose(K_sync[dofs[0], dofs[1]], 150.0 * 1e2 + 150.0 * 1e3)

    K_async = rotor.K(frequency=50.0, speed=300.0)
    assert_allclose(K_async[dofs[0], dofs[1]], 300.0 * 1e2 + 50.0 * 1e3)

    # the state space matrix evaluates the coefficients at (frequency, speed)
    A = rotor.A(speed=300.0, frequency=50.0)
    M = rotor.M(50.0, 300.0)
    assert_allclose(A[rotor.ndof :, : rotor.ndof], la.solve(-M, K_async))

    # a single value keeps the synchronous behavior of A
    assert_allclose(rotor.A(speed=150.0), rotor.A(speed=150.0, frequency=150.0))


def test_transfer_matrix_decoupled_speed(rotor_2d_seal):
    rotor = rotor_2d_seal
    speed, frequency = 300.0, 50.0
    H = rotor.transfer_matrix(speed=speed, frequency=frequency)
    dynamic_stiffness = (
        -(frequency**2) * rotor.M(frequency, speed)
        + 1j * frequency * (rotor.C(frequency, speed) + speed * rotor.G())
        + rotor.K(frequency, speed)
    )
    assert_allclose(H @ dynamic_stiffness, np.eye(rotor.ndof), atol=1e-8)


def test_reduced_dof_matrices_accept_speed(rotor_2d_seal):
    rotor_4dof = convert_6dof_to_4dof(rotor_2d_seal)
    assert rotor_4dof.K(50.0, 300.0).shape == (rotor_4dof.ndof, rotor_4dof.ndof)
    assert_allclose(
        rotor_4dof.M(50.0, 300.0), rotor_4dof.M(frequency=50.0, speed=300.0)
    )
    rotor_t = convert_6dof_to_torsional(rotor_2d_seal)
    assert rotor_t.C(50.0, 300.0).shape == (rotor_t.ndof, rotor_t.ndof)


def test_run_modal_fixed_frequency_matches_synchronous(rotor_2d_seal):
    rotor = rotor_2d_seal
    speed = 200.0
    modal_sync = rotor.run_modal(speed, num_modes=8)
    modal_fixed = rotor.run_modal(speed, num_modes=8, frequency=speed)
    assert_allclose(modal_fixed.evalues, modal_sync.evalues)
    assert_allclose(modal_sync.whirl_frequency, speed)
    assert_allclose(modal_fixed.whirl_frequency, speed)

    modal_other = rotor.run_modal(speed, num_modes=8, frequency=50.0)
    assert_allclose(modal_other.whirl_frequency, 50.0)
    assert not np.allclose(modal_other.evalues[:4], modal_sync.evalues[:4])

    with pytest.raises(ValueError, match="mutually exclusive"):
        rotor.run_modal(speed, frequency=50.0, matched_whirl=True)


def test_run_modal_matched_whirl(rotor_2d_seal):
    rotor = rotor_2d_seal
    speed = 200.0
    modal = rotor.run_modal(speed, num_modes=8, matched_whirl=True)

    assert modal.whirl_frequency.shape == modal.wd.shape
    assert_allclose(modal.whirl_frequency, modal.wd, rtol=1e-3)

    # each converged mode is an eigenpair of the problem evaluated at its own
    # whirl frequency (within the fixed-point tolerance)
    for i in range(4):
        modal_i = rotor.run_modal(
            speed, num_modes=8, frequency=modal.whirl_frequency[i]
        )
        assert np.min(np.abs(modal_i.evalues - modal.evalues[i])) < 2e-3 * abs(
            modal.evalues[i]
        )

    # hand-rolled fixed point on the first mode
    whirl = rotor.run_modal(speed, num_modes=8).wd[0]
    for _ in range(20):
        new_whirl = rotor.run_modal(speed, num_modes=8, frequency=whirl).wd[0]
        if abs(new_whirl - whirl) <= 1e-3 * whirl:
            break
        whirl = new_whirl
    assert_allclose(modal.whirl_frequency[0], new_whirl, rtol=1e-3)


def test_run_modal_matched_whirl_constant_coefficients():
    rotor = rotor_example()
    modal_sync = rotor.run_modal(300.0, num_modes=8)
    modal_matched = rotor.run_modal(300.0, num_modes=8, matched_whirl=True)
    assert_allclose(modal_matched.evalues, modal_sync.evalues[:4])
    assert_allclose(modal_matched.wd, modal_sync.wd)
    assert_allclose(modal_matched.log_dec, modal_sync.log_dec)
    assert_allclose(modal_matched.whirl_frequency, modal_sync.wd)


def test_run_campbell_matched_whirl(rotor_2d_seal):
    rotor = rotor_2d_seal
    speed_range = np.array([100.0, 200.0, 300.0])
    campbell = rotor.run_campbell(speed_range, frequencies=4, matched_whirl=True)
    for w in speed_range:
        modal = campbell.modal_results[w]
        assert_allclose(modal.whirl_frequency, modal.wd, rtol=1e-3)
    modal_from_closure = campbell.run_modal(200.0)
    assert_allclose(
        modal_from_closure.whirl_frequency, modal_from_closure.wd, rtol=1e-3
    )

    campbell_sync = rotor.run_campbell(speed_range, frequencies=4)
    assert_allclose(campbell_sync.modal_results[200.0].whirl_frequency, 200.0)


def test_freq_response_fixed_speed(rotor_2d_seal):
    rotor = rotor_2d_seal
    speed = 250.0
    frequencies = np.array([50.0, 120.0, 300.0])
    response = rotor.run_freq_response(speed_range=frequencies, speed=speed)
    for i, frequency in enumerate(frequencies):
        expected = rotor.transfer_matrix(speed=speed, frequency=frequency)
        assert_allclose(response.freq_resp[..., i], expected)
        assert_allclose(response.velc_resp[..., i], 1j * frequency * expected)

    synchronous = rotor.run_freq_response(speed_range=frequencies)
    assert_allclose(synchronous.freq_resp[..., 1], rotor.transfer_matrix(speed=120.0))
    assert not np.allclose(response.freq_resp[..., 0], synchronous.freq_resp[..., 0])


def test_forced_response_fixed_speed(rotor_2d_seal):
    rotor = rotor_2d_seal
    speed = 250.0
    frequencies = np.array([50.0, 120.0, 300.0])
    force = np.zeros((rotor.ndof, len(frequencies)), dtype=complex)
    force[rotor.number_dof * 3, :] = 10.0
    response = rotor.run_forced_response(
        force=force, speed_range=frequencies, speed=speed
    )
    freq_resp = rotor.run_freq_response(speed_range=frequencies, speed=speed)
    for i in range(len(frequencies)):
        assert_allclose(
            response.forced_resp[:, i], freq_resp.freq_resp[..., i] @ force[:, i]
        )


@pytest.fixture
def rotor_tapered_housing():
    shaft_elements = [
        ShaftElement(
            L=0.25,
            idl=0,
            odl=0.1,
            idr=0,
            odr=0.2,
            material=steel,
            alpha=1e-4,
            beta=1e-5,
        )
    ] + [ShaftElement(L=0.25, idl=0, odl=0.2, material=steel) for _ in range(3)]
    bearing_elements = [
        BearingElement(n=0, n_link=5, kxx=1e6, cxx=1e3),
        BearingElement(n=4, kxx=1e6, cxx=1e3),
        BearingElement(n=5, kxx=1e7, cxx=1e3),
    ]
    point_mass_elements = [PointMass(n=5, m=5.0)]
    return Rotor(
        shaft_elements,
        bearing_elements=bearing_elements,
        point_mass_elements=point_mass_elements,
    )


def test_refine():
    rotor = rotor_example()
    refined = rotor.refine([1, 2, 3, 1, 2, 1])

    assert len(refined.shaft_elements) == 10
    assert [disk.n for disk in refined.disk_elements] == [3, 7]
    assert [brg.n for brg in refined.bearing_elements] == [0, 10]
    assert_allclose(refined.nodes_pos[7], rotor.nodes_pos[4])
    assert_allclose(refined.m, rotor.m)
    assert_allclose(refined.run_modal(0).wn[:4], rotor.run_modal(0).wn[:4], rtol=1e-4)
    assert len(rotor.shaft_elements) == 6


def test_refine_tapered_and_housing(rotor_tapered_housing):
    rotor = rotor_tapered_housing
    refined = rotor.refine(4)

    assert_allclose(refined.m, rotor.m)
    tapered = refined.shaft_elements[:4]
    assert_allclose([elm.odl for elm in tapered], [0.1, 0.125, 0.15, 0.175])
    assert_allclose([elm.odr for elm in tapered], [0.125, 0.15, 0.175, 0.2])
    assert all(elm.alpha == 1e-4 and elm.beta == 1e-5 for elm in tapered)
    assert [(brg.n, brg.n_link) for brg in refined.bearing_elements] == [
        (0, 17),
        (16, None),
        (17, None),
    ]
    assert [mass.n for mass in refined.point_mass_elements] == [17]
    assert_allclose(refined.run_modal(0).wn[:4], rotor.run_modal(0).wn[:4], rtol=1e-2)


def test_refine_keeps_couplings():
    coupling = CouplingElement(m_l=10, m_r=10, Ip_l=0.1, Ip_r=0.1, kt_x=1e6, kr_x=1e6)
    shaft_elements = [
        ShaftElement(L=0.25, idl=0, odl=0.05, material=steel),
        coupling,
        ShaftElement(L=0.25, idl=0, odl=0.05, material=steel),
    ]
    bearing_elements = [
        BearingElement(n=0, kxx=1e6, cxx=1e3),
        BearingElement(n=3, kxx=1e6, cxx=1e3),
    ]
    rotor = Rotor(shaft_elements, bearing_elements=bearing_elements)
    refined = rotor.refine(3)

    assert len(refined.shaft_elements) == 7
    assert [type(elm).__name__ for elm in refined.shaft_elements].count(
        "CouplingElement"
    ) == 1
    assert_allclose(refined.m, rotor.m)


def test_refine_errors():
    rotor = rotor_example()
    with pytest.raises(ValueError, match="one value for each"):
        rotor.refine([2, 2])
    with pytest.raises(ValueError, match="greater than zero"):
        rotor.refine(0)
    with pytest.raises(ValueError, match="greater than zero"):
        rotor.refine(1.5)


def test_refine_not_available_for_rotor_subclasses():
    class UserRotor(Rotor):
        pass

    rotor = rotor_example()
    user_rotor = UserRotor(
        rotor.shaft_elements, rotor.disk_elements, rotor.bearing_elements
    )
    with pytest.raises(NotImplementedError, match="UserRotor"):
        user_rotor.refine(2)
    with pytest.raises(NotImplementedError, match="MultiRotor"):
        two_shaft_rotor_example().refine(2)


def test_refine_renumbers_disks_and_amb_sensors(tmp_path):
    rotor = rotor_example()
    refined = rotor.refine(2)
    assert [(d.n, d.n_l, d.n_r) for d in refined.disk_elements] == [
        (4, 4, 4),
        (8, 8, 8),
    ]
    refined.save(tmp_path / "refined.toml")
    assert Rotor.load(tmp_path / "refined.toml") == refined

    amb_rotor = rotor_example_amb_simple()
    refined_amb = amb_rotor.refine(2)
    ambs = [
        (original, new)
        for original, new in zip(
            amb_rotor.bearing_elements, refined_amb.bearing_elements, strict=True
        )
        if isinstance(original, MagneticBearingElement)
    ]
    assert ambs
    for original, new in ambs:
        assert_allclose(
            refined_amb.nodes_pos[new.sensor_node],
            amb_rotor.nodes_pos[original.sensor_node],
        )
        assert new.sensor_node == new.n


def _non_collocated_amb_rotor():
    rotor = rotor_example_amb_simple()
    bearing_elements = copy(rotor.bearing_elements)
    bearing_elements[0].sensor_node = bearing_elements[0].n + 2
    return Rotor(rotor.shaft_elements, rotor.disk_elements, bearing_elements)


def _api684_subdivisions(rotor, max_ld=0.5):
    # One shaft element per interval in the rotors used here.
    return [
        int(np.ceil(elm.L / (max_ld * max(elm.odl, elm.odr)) - 1e-9))
        for elm in rotor.shaft_elements
    ]


def _equal_cuts(rotor, parts):
    return [
        left + k * (right - left) / parts
        for left, right in zip(rotor.nodes_pos[:-1], rotor.nodes_pos[1:], strict=True)
        for k in range(1, parts)
    ]


def _numbering(rotor):
    return {
        "disks": [(elm.n, elm.n_l, elm.n_r) for elm in rotor.disk_elements],
        "bearings": [
            (elm.n, elm.n_link, getattr(elm, "sensor_node", None))
            for elm in rotor.bearing_elements
        ],
        "point_masses": [elm.n for elm in rotor.point_mass_elements],
    }


@pytest.mark.parametrize(
    "rotor_name",
    [
        "rotor_example",
        "rotor_example_amb_simple",
        "non_collocated_amb",
        "rotor_tapered_housing",
    ],
)
@pytest.mark.parametrize(
    "subdivide, reference",
    [
        (lambda r: r.refine_mesh(parts=2), lambda r: r.refine(2)),
        (lambda r: r.refine_mesh(parts=3), lambda r: r.refine(3)),
        (lambda r: r.refine_mesh(), lambda r: r.refine(_api684_subdivisions(r))),
        (lambda r: r.add_nodes(_equal_cuts(r, 2)), lambda r: r.refine(2)),
        (lambda r: r.add_nodes(_equal_cuts(r, 3)), lambda r: r.refine(3)),
    ],
    ids=["parts=2", "parts=3", "max_ld=0.5", "add_nodes 2", "add_nodes 3"],
)
def test_refine_mesh_and_add_nodes_renumber_as_refine(
    rotor_name, subdivide, reference, request
):
    if rotor_name == "rotor_example":
        rotor = rotor_example()
    elif rotor_name == "rotor_example_amb_simple":
        rotor = rotor_example_amb_simple()
    elif rotor_name == "non_collocated_amb":
        rotor = _non_collocated_amb_rotor()
    else:
        rotor = request.getfixturevalue(rotor_name)
    refined = subdivide(rotor)
    expected = reference(rotor)

    assert_allclose(refined.nodes_pos, expected.nodes_pos, atol=1e-12)
    assert _numbering(refined) == _numbering(expected)
    for refined_matrix, expected_matrix in [
        (refined.M(), expected.M()),
        (refined.K(0), expected.K(0)),
        (refined.C(0), expected.C(0)),
        (refined.G(), expected.G()),
    ]:
        assert_allclose(
            refined_matrix,
            expected_matrix,
            rtol=0,
            atol=1e-12 * max(np.abs(expected_matrix).max(), 1.0),
        )


@pytest.mark.parametrize(
    "subdivide",
    [
        lambda r: r.add_nodes([0.123]),
        lambda r: r.add_nodes([0.05, 0.123, 0.47, 0.88]),
        lambda r: r.refine_mesh(parts=2),
        lambda r: r.refine_mesh(parts=3),
        lambda r: r.refine_mesh(),
    ],
    ids=["one node", "four nodes", "parts=2", "parts=3", "max_ld=0.5"],
)
@pytest.mark.parametrize("collocated", [True, False])
def test_subdividing_keeps_amb_sensors_and_disks_in_place(subdivide, collocated):
    rotor = rotor_example_amb_simple() if collocated else _non_collocated_amb_rotor()
    refined = subdivide(rotor)

    ambs = [
        (original, new)
        for original, new in zip(
            rotor.bearing_elements, refined.bearing_elements, strict=True
        )
        if isinstance(original, MagneticBearingElement)
    ]
    assert len(ambs) == 2
    for original, new in ambs:
        assert_allclose(refined.nodes_pos[new.n], rotor.nodes_pos[original.n])
        assert_allclose(
            refined.nodes_pos[new.sensor_node], rotor.nodes_pos[original.sensor_node]
        )
        assert new.is_non_collocated == original.is_non_collocated
    assert [amb.is_non_collocated for _, amb in ambs] == [not collocated, False]

    for original, new in zip(rotor.disk_elements, refined.disk_elements, strict=True):
        assert new.n_l == new.n_r == new.n
        assert_allclose(refined.nodes_pos[new.n], rotor.nodes_pos[original.n])


@pytest.mark.parametrize("collocated", [True, False])
def test_amb_non_collocation_same_after_refine_mesh_and_refine(collocated):
    rotor = rotor_example_amb_simple() if collocated else _non_collocated_amb_rotor()
    refined = rotor.refine(2)
    results = []
    for rotor_ in (
        refined,
        rotor.refine_mesh(parts=2),
        rotor.add_nodes(_equal_cuts(rotor, 2)),
    ):
        amb = next(
            elm
            for elm in rotor_.bearing_elements
            if isinstance(elm, MagneticBearingElement)
        )
        results.append(rotor_.run_amb_non_collocation(amb, modes=[0, 2, 4]))

    expected = results[0]
    assert expected.sensor_node == expected.actuator_node + (0 if collocated else 4)
    for result in results[1:]:
        assert result.actuator_node == expected.actuator_node
        assert result.sensor_node == expected.sensor_node
        assert_equal(result.all_sensor_nodes, expected.all_sensor_nodes)
        assert_allclose(result.natural_frequencies, expected.natural_frequencies)
        # Residues are normalized to 1; near a modal node the eigenvectors
        # differ by the eigensolver's round-off.
        assert_allclose(
            result.normalized_residues, expected.normalized_residues, atol=1e-6
        )
        assert_equal(result.classifications, expected.classifications)


def test_refine_add_nodes_and_refine_mesh_keep_the_motor():
    rotor = rotor_example()
    motor = motor_example()
    motor.n = 2
    rotor = rotor.add_motor(motor)
    for refined in (
        rotor.refine(2),
        rotor.refine_mesh(parts=2),
        rotor.add_nodes(_equal_cuts(rotor, 2)),
    ):
        new_motor = refined.motor
        assert new_motor is not None
        assert new_motor.n == new_motor.n_c == 4
        assert_allclose(refined.nodes_pos[new_motor.n], rotor.nodes_pos[2])
        assert_allclose(refined.m, rotor.m)


@pytest.mark.parametrize("side", ["left", "right"])
def test_refine_add_nodes_and_refine_mesh_keep_the_motor_with_shaft_elements(side):
    # Reference: the nodes keep their axial positions. On the left, the motor
    # starts at 0 and the joint is its length, 3 shaft elements of 0.1 m. On the
    # right, the motor is placed at the last node of the load, which is the joint.
    load = rotor_example()
    n = min(load.nodes) if side == "left" else max(load.nodes)
    rotor = load.add_motor(_motor_with_shaft_elements(n))
    if side == "left":
        motor_position, joint_position = 0.0, 0.3
    else:
        motor_position = joint_position = load.nodes_pos[max(load.nodes)]
    for refined in (
        rotor.refine(2),
        rotor.refine_mesh(parts=2),
        rotor.add_nodes(_equal_cuts(rotor, 2)),
    ):
        new_motor = refined.motor
        assert_allclose(refined.nodes_pos[new_motor.n], motor_position, atol=1e-12)
        assert_allclose(refined.nodes_pos[new_motor.n_c], joint_position)
        assert_allclose(refined.m, rotor.m)


@pytest.fixture
def rotor_with_lumped_motor():
    base = rotor_example()
    motor = motor_example()
    return base, motor, base.add_motor(motor)


@pytest.mark.parametrize("speed", [0.0, 100.0, 300.0, 600.0])
def test_lumped_motor_matches_equivalent_disk(rotor_with_lumped_motor, speed):
    # Reference: the same mass and inertias written by hand as a disk.
    base, motor, with_motor = rotor_with_lumped_motor
    disk = motor.mechanical_model
    manual_disk = DiskElement(n=disk.n, m=disk.m, Id=disk.Id, Ip=disk.Ip)
    manual = Rotor(
        base.shaft_elements,
        base.disk_elements + [manual_disk],
        base.bearing_elements,
    )

    assert_allclose(with_motor.G(), manual.G(), atol=1e-12)
    assert_allclose(with_motor.M(), manual.M(), atol=1e-12)
    assert_allclose(
        with_motor.run_modal(speed).wn, manual.run_modal(speed).wn, rtol=1e-9
    )


def test_lumped_motor_inertia_changes_gyroscopic_effect(rotor_with_lumped_motor):
    base, _, with_motor = rotor_with_lumped_motor
    wn_base = base.run_modal(600.0).wn
    wn_motor = with_motor.run_modal(600.0).wn
    assert not np.allclose(wn_base, wn_motor, rtol=1e-6)


def test_lumped_motor_inertia_is_not_duplicated(rotor_with_lumped_motor, tmp_path):
    _, motor, rotor = rotor_with_lumped_motor
    n_disks = len(rotor.disk_elements)
    bearing = BearingElement(n=3, kxx=1e5, cxx=0)

    assert n_disks == len(rotor_example().disk_elements) + 1
    assert len(rotor.add_elements([bearing]).disk_elements) == n_disks
    assert len(rotor.refine_mesh().disk_elements) == n_disks

    rotor.save(tmp_path / "rotor.toml")
    assert len(Rotor.load(tmp_path / "rotor.toml").disk_elements) == n_disks

    other = rotor_example()
    concatenated = Rotor.concatenate([rotor, other])
    assert len(concatenated.disk_elements) == n_disks + len(other.disk_elements)


def test_motor_mechanical_model_is_a_disk_with_its_mass_and_inertia():
    motor = motor_example()
    disk = motor.mechanical_model
    assert isinstance(disk, DiskElement)
    assert disk.n == motor.n
    assert_allclose(disk.m, motor.m)
    assert_allclose(disk.Ip, motor.Ip)


def test_lumped_motor_with_diametral_inertia_matches_equivalent_disk():
    # Reference: the same mass and inertias written by hand as a disk.
    base = rotor_example()
    reference = motor_example()
    motor = ElectricMotor(
        n=reference.n,
        power_rated=reference.power_rated,
        voltage_rated=reference.voltage_rated,
        speed_rated=reference.speed_rated,
        stator_resistance=reference.stator_resistance,
        rotor_resistance=reference.rotor_resistance,
        stator_reactance=reference.stator_reactance,
        rotor_reactance=reference.rotor_reactance,
        mutual_reactance=reference.mutual_reactance,
        m=reference.m,
        Ip=reference.Ip,
        Id=0.02,
    )
    with_motor = base.add_motor(motor)
    manual = Rotor(
        base.shaft_elements,
        base.disk_elements + [DiskElement(n=motor.n, m=motor.m, Id=0.02, Ip=motor.Ip)],
        base.bearing_elements,
    )

    assert_allclose(with_motor.M(), manual.M(), atol=1e-12)
    assert_allclose(
        with_motor.run_modal(300.0).wn, manual.run_modal(300.0).wn, rtol=1e-9
    )


def test_add_motor_twice_raises(rotor_with_lumped_motor):
    _, _, rotor = rotor_with_lumped_motor
    with pytest.raises(ValueError, match="already has a motor"):
        rotor.add_motor(motor_example())


def _motor_with_shaft_elements(n, core_nodes=None):
    reference = motor_example()
    shaft = [ShaftElement(L=0.1, idl=0, odl=0.05, material=steel) for _ in range(3)]
    return ElectricMotor(
        core_nodes=core_nodes,
        n=n,
        power_rated=reference.power_rated,
        voltage_rated=reference.voltage_rated,
        speed_rated=reference.speed_rated,
        stator_resistance=reference.stator_resistance,
        rotor_resistance=reference.rotor_resistance,
        stator_reactance=reference.stator_reactance,
        rotor_reactance=reference.rotor_reactance,
        mutual_reactance=reference.mutual_reactance,
        shaft_elements=shaft,
    )


@pytest.mark.parametrize("side", ["left", "right"])
def test_add_motor_with_shaft_elements_matches_concatenate(side):
    # Reference: the motor rotor concatenated by hand to the rotor of the load.
    load = rotor_example()
    n = min(load.nodes) if side == "left" else max(load.nodes)
    motor = _motor_with_shaft_elements(n)
    joined = load.add_motor(motor)

    rotors = [motor.mechanical_model, load]
    joint_node = max(motor.mechanical_model.nodes)
    if side == "right":
        rotors = rotors[::-1]
        joint_node = max(load.nodes)
    expected = Rotor.concatenate(rotors)

    assert joined.motor.n_c == joint_node
    assert_allclose(joined.M(), expected.M())
    assert_allclose(joined.K(0), expected.K(0))
    assert_allclose(joined.G(), expected.G())
    assert len(joined.shaft_elements) == len(load.shaft_elements) + 3


def test_run_with_motor_elastic_torque_replaces_the_prescribed_torque():
    # Reference: the same rotor without prescribed torque. The torque in each
    # shaft element comes from its twist, so a prescribed torque must not be
    # added to it.
    load = rotor_example()
    rotor = load.add_motor(_motor_with_shaft_elements(min(load.nodes)))
    load_with_torque = rotor_example()
    for sh in load_with_torque.shaft_elements:
        sh.torque = 1e4
    prescribed = load_with_torque.add_motor(_motor_with_shaft_elements(min(load.nodes)))
    t = np.arange(0, 0.1 + 5e-4, 1e-3)
    kwargs = dict(
        t=t,
        unbalance_node=[2],
        unbalance_magnitude=[1e-3],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        load_torque_entrance_time=0.05,
        steady_state=False,
    )

    expected = rotor.run_with_motor(**kwargs)
    results = prescribed.run_with_motor(**kwargs)

    assert not np.allclose(prescribed.K(0), rotor.K(0))
    assert_allclose(results.yout, expected.yout, rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("structure", ["left", "right", "geared"])
def test_run_with_motor_applies_the_power_of_the_motor_and_of_the_load(structure):
    # Reference: conservation of power. The torques applied on the theta DOFs,
    # each weighted by the speed of its shaft relative to the motor shaft, add up
    # to the electric torque minus the load torque of the motor simulation. On a
    # geared train a load torque applied without the speed ratio would miss it
    # by the gear ratio (about 14).
    if structure == "geared":
        motor = motor_example()
        motor.n = 8
        rotor = two_shaft_rotor_example().add_motor(motor)
    else:
        load = rotor_example()
        n = min(load.nodes) if structure == "left" else max(load.nodes)
        rotor = load.add_motor(_motor_with_shaft_elements(n))
    t = np.arange(0, 0.2, 1e-3)
    captured = {}
    original = rotor.run_time_response

    def spy(speed, F, t, **kwargs):
        captured["F"] = F.copy()
        return original(speed, F, t, **kwargs)

    rotor.run_time_response = spy
    results = rotor.run_with_motor(
        t=t,
        unbalance_node=[2],
        unbalance_magnitude=[0.0],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        load_torque_entrance_time=0.1,
        steady_state=False,
    )

    motor_ratio = rotor.to_shaft_rotation(1.0, rotor.motor.n_c)
    net = sum(
        captured["F"][:, rotor.global_dof_mapping[f"theta_{n}"]]
        * rotor.to_shaft_rotation(1.0, n)
        / motor_ratio
        for n in rotor.nodes
    )
    motor_results = results.motor_results
    expected = motor_results.sample_at("electric_torque", t) - motor_results.sample_at(
        "load_torque", t
    )

    assert np.abs(motor_results.sample_at("load_torque", t)).max() > 0
    assert_allclose(net, expected, atol=1e-8 * np.abs(expected).max())


@pytest.mark.parametrize("side", ["left", "right"])
def test_run_with_motor_shaft_transmits_the_torque_that_accelerates_what_is_beyond(
    side,
):
    # Reference: Newton's second law for the rigid torsional train. Before the load
    # torque enters, the torque transmitted across a cut accelerates only the
    # inertia beyond it, T = I_beyond * dw/dt. The torque of each element comes
    # from its twist, kt * (theta_l - theta_r). The mean over the window removes
    # the undamped torsional vibration; the rest is the one-step lag of the twist
    # (dt = 1 ms) and the shaft inertia lumped at the cut, about 0.6 % of the
    # largest torque, hence the 2 % tolerance. The electric torque, which
    # accelerates the whole train, would miss by 50 % between the disks and by
    # 100 % at the free end.
    load = rotor_example()
    n = min(load.nodes) if side == "left" else max(load.nodes)
    rotor = load.add_motor(_motor_with_shaft_elements(n))
    t = np.arange(0, 0.2 + 5e-4, 1e-3)
    results = rotor.run_with_motor(
        t=t,
        unbalance_node=[2],
        unbalance_magnitude=[0.0],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        load_torque_entrance_time=0.15,
        steady_state=False,
    )
    acceleration = np.gradient(results.motor_results.sample_at("speed", t), t)
    window = (t > 0.05) & (t < 0.15)

    sign = 1 if side == "left" else -1
    n_c = rotor.motor.n_c
    load_elements = [
        sh
        for sh in rotor.shaft_elements
        if min(sign * sh.n_l, sign * sh.n_r) >= sign * n_c
    ]
    dofs = rotor.global_dof_mapping
    transmitted, expected = [], []
    for cut in load_elements:
        far = max(sign * cut.n_l, sign * cut.n_r)
        beyond = 0.5 * cut.Im
        beyond += sum(
            sh.Im for sh in load_elements if min(sign * sh.n_l, sign * sh.n_r) >= far
        )
        beyond += sum(d.Ip for d in rotor.disk_elements if sign * d.n >= far)
        twist = (
            results.yout[:, dofs[f"theta_{cut.n_r}"]]
            - results.yout[:, dofs[f"theta_{cut.n_l}"]]
        )
        Je = cut.Ie_l + cut.Ie_r
        kt = cut.material.G_s * Je / cut.L
        transmitted.append(np.mean(-sign * kt * twist[window]))
        expected.append(np.mean(beyond * acceleration[window]))

    assert_allclose(transmitted, expected, atol=2e-2 * max(expected))


def _torque_passed_to_the_integrator(rotor, t, F):
    captured = {}

    def spy(speed, F, t, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    rotor.run_time_response = spy
    rotor.run_with_motor(
        t=t,
        unbalance_node=[2],
        unbalance_magnitude=[0.0],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        steady_state=False,
        F=F,
    )
    return captured["torque"]


@pytest.mark.parametrize("side", ["left", "right"])
def test_run_with_motor_shaft_torque_between_two_opposite_torques(side):
    # Reference: statics of a free shaft. Equal and opposite torques T at nodes a
    # and b leave the shaft in equilibrium; every element between them carries
    # T and the others carry none, whichever end of the shaft holds the motor.
    # With the sign of kt * (theta_r - theta_l), the twist decreases along +z,
    # so the torque of those elements changes by -T. The pairs overlap and T
    # varies in time, and the response is linear in F.
    load = rotor_example_6dof()
    n = min(load.nodes) if side == "left" else max(load.nodes)
    rotor = load.add_motor(_motor_with_shaft_elements(n))
    nodes = sorted(rotor.nodes)
    t = np.arange(0, 0.05, 1e-3)
    pairs = [
        ((nodes[0], nodes[-1]), 250.0 * np.ones_like(t)),
        ((nodes[2], nodes[-1]), -40.0 + 800.0 * t),
        ((nodes[0], nodes[4]), 30.0 * np.sin(100.0 * t)),
        ((nodes[3], nodes[7]), 75.0 * np.ones_like(t)),
    ]
    F = np.zeros((len(t), rotor.ndof))
    expected = np.zeros((len(t), len(rotor.shaft_elements)))
    for (a, b), T in pairs:
        F[:, rotor.global_dof_mapping[f"theta_{a}"]] += T
        F[:, rotor.global_dof_mapping[f"theta_{b}"]] -= T
        for i, sh in enumerate(rotor.shaft_elements):
            if a <= sh.n_l and sh.n_r <= b:
                expected[:, i] -= T

    without = _torque_passed_to_the_integrator(rotor, t, None)
    with_pairs = _torque_passed_to_the_integrator(rotor, t, F)

    # Cumulative sums of torques of order 1e2 N.m: round-off of machine epsilon
    # relative to the largest torque in the shaft.
    scale = max(np.abs(without).max(), np.abs(expected).max())
    assert_allclose(with_pairs - without, expected, atol=1e-12 * scale)


@pytest.mark.parametrize("a, b", [(1, 7), (2, 6), (0, 8)])
def test_run_with_motor_shaft_torque_across_a_gear_mesh(a, b):
    # Reference: statics of a geared train. A torque T at node a of the driving
    # shaft and a torque -T * r_a / r_b at node b of the driven shaft deliver no
    # net power, so the train is in equilibrium. Each shaft is a free body closed
    # by the mesh torque at its gear (nodes 4 and 5): on the driving shaft the
    # elements between a and the gear carry -T, on the driven shaft those
    # between the gear and b carry -T * r_a / r_b, and the others carry none,
    # the free ends of both shafts included. The motor is at the end of the
    # driven shaft.
    motor = motor_example()
    motor.n = 8
    rotor = two_shaft_rotor_example().add_motor(motor)
    r_a = rotor.to_shaft_rotation(1.0, a)
    r_b = rotor.to_shaft_rotation(1.0, b)
    t = np.arange(0, 0.05, 1e-3)
    T = 120.0 + 3000.0 * t
    F = np.zeros((len(t), rotor.ndof))
    F[:, rotor.global_dof_mapping[f"theta_{a}"]] += T
    F[:, rotor.global_dof_mapping[f"theta_{b}"]] -= T * r_a / r_b
    expected = np.zeros((len(t), len(rotor.shaft_elements)))
    for i, sh in enumerate(rotor.shaft_elements):
        if a <= sh.n_l and sh.n_r <= 4:
            expected[:, i] = -T
        if 5 <= sh.n_l and sh.n_r <= b:
            expected[:, i] = -T * r_a / r_b

    without = _torque_passed_to_the_integrator(rotor, t, None)
    with_torques = _torque_passed_to_the_integrator(rotor, t, F)

    # Sums of torques of order 1e2 N.m over the train: round-off of machine
    # epsilon relative to the largest torque in the shafts.
    scale = max(np.abs(without).max(), np.abs(expected).max())
    assert_allclose(with_torques - without, expected, atol=1e-12 * scale)


def _two_layer_shaft(n_sections, L):
    shaft = []
    for i in range(n_sections):
        shaft.append(ShaftElement(n=i, L=L, idl=0, odl=0.03, material=steel))
        shaft.append(ShaftElement(n=i, L=L, idl=0.03, odl=0.05, material=steel))
    return shaft


def _load_rotor(shaft):
    disks = [
        DiskElement.from_geometry(n=n, material=steel, width=0.07, i_d=0.05, o_d=0.28)
        for n in (2, 4)
    ]
    bearings = [BearingElement(n=n, kxx=1e6, cxx=0) for n in (0, 6)]
    return Rotor(shaft, disks, bearings)


def _opposite_torques_at_the_ends(rotor, t, T):
    nodes = sorted(rotor.nodes)
    F = np.zeros((len(t), rotor.ndof))
    F[:, rotor.global_dof_mapping[f"theta_{nodes[0]}"]] += T
    F[:, rotor.global_dof_mapping[f"theta_{nodes[-1]}"]] -= T
    return F


@pytest.mark.parametrize("side", ["left", "right"])
def test_run_with_motor_torque_stiffness_of_layers_is_that_of_the_section(side):
    # Reference: statics of a free shaft. Equal and opposite torques T at the
    # end nodes give a section torque of -T in every section (sign of
    # kt * (theta_r - theta_l)). Layers between the same nodes twist together,
    # so each one carries J / sum(J) of it, with J = pi * (odl**4 - idl**4) / 32
    # (G and L are the same in the layers). torque_stiffness(T) is T over the
    # length, so the stiffness added by the section is torque_stiffness(-T) of
    # one element, whatever the layers.
    load = _load_rotor(_two_layer_shaft(6, 0.25))
    n = min(load.nodes) if side == "left" else max(load.nodes)
    rotor = load.add_motor(_motor_with_shaft_elements(n))
    t = np.arange(0, 0.05, 1e-3)
    T = 250.0 + 800.0 * t
    F = _opposite_torques_at_the_ends(rotor, t, T)

    sections = {}
    for sh in rotor.shaft_elements:
        sections.setdefault((sh.n_l, sh.n_r), sh)
    assert len(sections) < len(rotor.shaft_elements)
    unit = np.zeros((rotor.ndof, rotor.ndof))
    for sh in sections.values():
        dofs = list(sh.dof_global_index.values())
        unit[np.ix_(dofs, dofs)] += sh.torque_stiffness(1.0)
    expected = -T[:, np.newaxis, np.newaxis] * unit

    without = _torque_passed_to_the_integrator(rotor, t, None)
    with_pair = _torque_passed_to_the_integrator(rotor, t, F)
    added = np.zeros_like(expected)
    for i, sh in enumerate(rotor.shaft_elements):
        dofs = list(sh.dof_global_index.values())
        added[np.ix_(range(len(t)), dofs, dofs)] += (with_pair - without)[
            :, i, np.newaxis, np.newaxis
        ] * sh.torque_stiffness(1.0)

    J = lambda sh: np.pi * (sh.odl**4 - sh.idl**4) / 32
    J_section = {}
    for sh in rotor.shaft_elements:
        J_section[(sh.n_l, sh.n_r)] = J_section.get((sh.n_l, sh.n_r), 0.0) + J(sh)
    expected_layers = np.array(
        [-T * J(sh) / J_section[(sh.n_l, sh.n_r)] for sh in rotor.shaft_elements]
    ).T

    # Cumulative sums of torques of order 1e2 N.m times stiffness ratios and
    # matrices of order 1 / L: round-off of machine epsilon relative to the
    # largest term.
    assert_allclose(with_pair - without, expected_layers, atol=1e-12 * np.abs(T).max())
    assert_allclose(added, expected, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("side", ["left", "right"])
def test_run_with_motor_applies_the_electric_torque_once_on_a_layered_core(side):
    # Reference: the electromagnetic torque Te is uniform along the core, so
    # a node takes Te times half the length of the core sections next to it
    # over the length of the core. Two layers between the same nodes are one
    # section and do not change it; the shares add up to Te.
    reference = motor_example()
    load = _load_rotor(
        [ShaftElement(L=0.25, idl=0, odl=0.05, material=steel) for _ in range(6)]
    )
    motor = ElectricMotor(
        core_nodes=[1, 3],
        n=min(load.nodes) if side == "left" else max(load.nodes),
        power_rated=reference.power_rated,
        voltage_rated=reference.voltage_rated,
        speed_rated=reference.speed_rated,
        stator_resistance=reference.stator_resistance,
        rotor_resistance=reference.rotor_resistance,
        stator_reactance=reference.stator_reactance,
        rotor_reactance=reference.rotor_reactance,
        mutual_reactance=reference.mutual_reactance,
        shaft_elements=_two_layer_shaft(4, 0.1),
    )
    rotor = load.add_motor(motor)
    t = np.arange(0, 0.05, 1e-3)

    captured = {}

    def spy(speed, F, t, **kwargs):
        captured.update(F=F, t=t)
        return SimpleNamespace()

    rotor.run_time_response = spy
    results = rotor.run_with_motor(
        t=t,
        unbalance_node=[2],
        unbalance_magnitude=[0.0],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        steady_state=False,
    )
    Te = results.motor_results.sample_at("electric_torque", captured["t"])

    core = sorted(rotor.motor.core_nodes)
    core = list(range(core[0], core[-1] + 1))
    pos = {n: rotor.nodes_pos[rotor.nodes.index(n)] for n in core}
    L_core = abs(pos[core[-1]] - pos[core[0]])
    expected = dict.fromkeys(core, 0.0)
    for a, b in zip(core[:-1], core[1:], strict=True):
        expected[a] += 0.5 * abs(pos[b] - pos[a]) / L_core
        expected[b] += 0.5 * abs(pos[b] - pos[a]) / L_core

    applied = np.array(
        [captured["F"][:, rotor.global_dof_mapping[f"theta_{n}"]] for n in core]
    ).T
    # Shares of Te of order 1e1 N.m: round-off of machine epsilon.
    assert_allclose(sum(expected.values()), 1.0)
    assert_allclose(
        applied,
        Te[:, np.newaxis] * np.array([expected[n] for n in core]),
        atol=1e-12 * np.abs(Te).max(),
    )


def test_run_with_motor_shaft_torque_through_a_coupling():
    # Reference: statics of a free shaft. Equal and opposite torques T at the
    # end nodes give a torque of -T in every element, the coupling included.
    coupling = CouplingElement(
        m_l=0.5,
        m_r=0.5,
        Ip_l=2e-4,
        Ip_r=2e-4,
        kt_x=1e7,
        kt_y=1e7,
        kr_x=1e4,
        kr_y=1e4,
        kr_z=5e3,
        o_d=0.06,
        L=0.05,
    )
    shaft = [ShaftElement(L=0.25, idl=0, odl=0.05, material=steel) for _ in range(6)]
    load = _load_rotor([coupling, *shaft])
    rotor = load.add_motor(_motor_with_shaft_elements(min(load.nodes)))
    assert any(isinstance(sh, CouplingElement) for sh in rotor.shaft_elements)
    t = np.arange(0, 0.05, 1e-3)
    T = 250.0 + 800.0 * t
    F = _opposite_torques_at_the_ends(rotor, t, T)

    without = _torque_passed_to_the_integrator(rotor, t, None)
    with_pair = _torque_passed_to_the_integrator(rotor, t, F)

    # Cumulative sums of torques of order 1e2 N.m: round-off of machine epsilon
    # relative to the largest torque in the shaft.
    expected = -np.repeat(T[:, np.newaxis], len(rotor.shaft_elements), axis=1)
    scale = max(np.abs(without).max(), np.abs(expected).max())
    assert_allclose(with_pair - without, expected, atol=1e-12 * scale)


@pytest.mark.parametrize("side", ["left", "right"])
def test_run_with_motor_shaft_torque_accelerates_the_inertia_beyond(side):
    # Reference: Newton's second law for the part of the rotor beyond each
    # element, on the side away from the motor. Before the load enters, the
    # element transmits the torque that accelerates the inertia beyond it, minus
    # the torques applied there; at the free end, almost nothing. The code sums
    # the other side, so both agree only if the motor model accelerated the rotor
    # with its whole inertia. Without the inertia torques, every element of the
    # load would carry the full electric torque.
    load = rotor_example()
    n = min(load.nodes) if side == "left" else max(load.nodes)
    rotor = load.add_motor(_motor_with_shaft_elements(n))
    captured = {}

    def spy(speed, F, t, **kwargs):
        captured.update(kwargs, F=F, speed=np.asarray(speed), t=t)
        return SimpleNamespace()

    rotor.run_time_response = spy
    rotor.run_with_motor(
        t=np.arange(0, 0.3, 1e-4),
        unbalance_node=[2],
        unbalance_magnitude=[0.0],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        load_torque_entrance_time=0.25,
        steady_state=False,
    )

    t = captured["t"]
    nodes = sorted(rotor.nodes)
    dofs = [rotor.global_dof_mapping[f"theta_{k}"] for k in nodes]
    inertia = rotor.M()[np.ix_(dofs, dofs)].sum(axis=1)
    alpha = np.gradient(captured["speed"], t)[:, np.newaxis]
    net = captured["F"][:, dofs] - inertia * alpha

    expected = np.zeros_like(captured["torque"])
    for i, sh in enumerate(rotor.shaft_elements):
        if side == "left":
            expected[:, i] = net[:, nodes.index(sh.n_r) :].sum(axis=1)
        else:
            expected[:, i] = -net[:, : nodes.index(sh.n_l) + 1].sum(axis=1)

    # The angular acceleration is the central difference of the motor speed,
    # whose error over the 60 Hz electrical oscillation is about
    # (2 * pi * 60 * dt)**2 / 6 = 2.4e-4 of the torque; ten times that.
    before_load = t < 0.2
    scale = np.abs(captured["F"][:, dofs]).sum(axis=1).max()
    assert_allclose(
        captured["torque"][before_load],
        expected[before_load],
        atol=3e-3 * scale,
    )


def test_torque_stiffness_of_the_integrator_adds_that_of_each_shaft_element():
    # Reference: the stiffness of a shaft element under a torque T is
    # torque_stiffness(T), and the global matrix adds those of the elements.
    rotor = rotor_example_6dof()
    shafts = rotor.shaft_elements
    t = np.array([0.0, 1e-3])
    speed = np.array([10.0, 10.0])
    torque = np.array(
        [np.linspace(-200.0, 300.0, len(shafts)), np.linspace(50.0, -10.0, len(shafts))]
    )
    identity = (lambda A: A, lambda f: f, lambda y: y)
    no_force = lambda step, **state: np.zeros(rotor.ndof)
    without, _ = rotor._rotor_system_for_integrate(rotor, speed, t, identity, no_force)
    with_torque, _ = rotor._rotor_system_for_integrate(
        rotor, speed, t, identity, no_force, torque=torque
    )

    for step in range(len(t)):
        expected = np.zeros((rotor.ndof, rotor.ndof))
        for sh, T in zip(shafts, torque[step], strict=True):
            dofs = list(sh.dof_global_index.values())
            expected[np.ix_(dofs, dofs)] += sh.torque_stiffness(T)

        added = with_torque(step)[2] - without(step)[2]

        # Sums of a few torques times matrices of order L: round-off of machine
        # epsilon relative to the largest term.
        assert np.abs(expected).max() > 0
        assert_allclose(added, expected, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("side", ["left", "right"])
def test_run_with_motor_reacts_the_viscous_torque_on_the_bearings(side):
    # Reference: the mechanical equation of the motor model,
    # Ip * dw/dt = Te - B * w - Tl. The torques applied on the theta DOFs add
    # up to its right-hand side, and the viscous part B * w reacts on the
    # bearings in equal shares.
    load = rotor_example()
    n = min(load.nodes) if side == "left" else max(load.nodes)
    rotor = load.add_motor(_motor_with_shaft_elements(n))
    B = 0.5
    rotor.motor.viscosity_coeff = B
    t = np.arange(0, 0.3, 1e-3)
    captured = {}
    original = rotor.run_time_response

    def spy(speed, F, t, **kwargs):
        captured.update(F=F.copy(), t=t)
        return original(speed, F, t, **kwargs)

    rotor.run_time_response = spy
    results = rotor.run_with_motor(
        t=t,
        unbalance_node=[2],
        unbalance_magnitude=[0.0],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        load_torque_entrance_time=0.15,
    )

    t = captured["t"]
    F = captured["F"]
    motor_results = results.motor_results
    Te = motor_results.sample_at("electric_torque", t)
    Tl = motor_results.sample_at("load_torque", t)
    viscous = B * motor_results.sample_at("speed", t)
    dofs = rotor.global_dof_mapping

    # The bearing at the far end carries no other torque; the other one shares
    # its node with the motor core.
    bearing_nodes = [brg.n for brg in rotor.bearing_elements]
    far_end = max(rotor.nodes) if side == "left" else min(rotor.nodes)
    assert far_end in bearing_nodes
    assert_allclose(
        F[:, dofs[f"theta_{far_end}"]],
        -viscous / len(bearing_nodes),
        atol=1e-12 * viscous.max(),
    )

    net = sum(F[:, dofs[f"theta_{n}"]] for n in rotor.nodes)
    unbalance = Te - viscous - Tl
    assert np.abs(viscous).max() > 0.01 * np.abs(Te).max()
    assert_allclose(net, unbalance, atol=1e-9 * np.abs(Te).max())


@pytest.mark.parametrize("structure", ["lumped", "fem-left", "fem-right"])
@pytest.mark.parametrize("operation", ["none", "add_elements", "concatenate"])
def test_run_with_motor_uses_the_inertia_of_the_load_rotor(structure, operation):
    # Reference: the motor alone, simulated with Ip_load equal to the polar
    # inertia of the load rotor built without the motor.
    load = rotor_example()
    extra_disk = DiskElement(n=3, m=10, Id=0.1, Ip=0.2)
    expected_load_inertia = load.Ip

    rotor = _rotor_with_motor(structure)
    if operation == "add_elements":
        rotor = rotor.add_elements([extra_disk])
        expected_load_inertia += extra_disk.Ip
    elif operation == "concatenate":
        other = rotor_example()
        rotor = Rotor.concatenate([rotor, other])
        expected_load_inertia += other.Ip

    t = np.arange(0, 0.3 + 1e-3, 1e-3)
    results = rotor.run_with_motor(
        t=t,
        unbalance_node=[2],
        unbalance_magnitude=[5e-4],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        load_torque_entrance_time=0.1,
        load_torque_ratio=1.0,
    )

    reference = rotor.motor.run_direct_on_line(
        t,
        load_torque_entrance_time=0.1,
        load_torque_ratio=1.0,
        Ip_load=expected_load_inertia,
    )

    assert_allclose(
        results.motor_results.sample_at("speed", t),
        reference.sample_at("speed", t),
        rtol=1e-8,
    )


def test_motor_core_nodes_defaults_and_validation():
    assert motor_example().core_nodes == [motor_example().n]

    motor = _motor_with_shaft_elements(0)
    assert motor.core_nodes is None
    motor.n_c = 3
    assert motor.core_nodes == [3]

    assert _motor_with_shaft_elements(0, core_nodes=[1, 2]).core_nodes == [1, 2]

    with pytest.raises(ValueError, match="nodes not found: \\[9\\]"):
        _motor_with_shaft_elements(0, core_nodes=[1, 9])
    with pytest.raises(ValueError, match="only used with 'shaft_elements'"):
        ElectricMotor(
            n=0, m=1.0, Ip=1e-3, core_nodes=[0], **_motor_electric_arguments()
        )


def _motor_electric_arguments():
    reference = motor_example()
    return dict(
        power_rated=reference.power_rated,
        voltage_rated=reference.voltage_rated,
        speed_rated=reference.speed_rated,
        stator_resistance=reference.stator_resistance,
        rotor_resistance=reference.rotor_resistance,
        stator_reactance=reference.stator_reactance,
        rotor_reactance=reference.rotor_reactance,
        mutual_reactance=reference.mutual_reactance,
    )


@pytest.mark.parametrize("side", ["left", "right"])
def test_add_motor_and_refinement_keep_the_core_nodes(side):
    # Reference: the nodes of the motor rotor, shifted by the nodes of the load
    # rotor that come before it; the core span does not change when refining.
    load = rotor_example()
    n = min(load.nodes) if side == "left" else max(load.nodes)
    rotor = load.add_motor(_motor_with_shaft_elements(n, core_nodes=[0, 2]))

    offset = 0 if side == "left" else max(load.nodes)
    assert rotor.motor.core_nodes == [offset, offset + 2]

    refined = rotor.refine(2)
    positions = [rotor.nodes_pos[rotor.nodes.index(n)] for n in rotor.motor.core_nodes]
    refined_positions = [
        refined.nodes_pos[refined.nodes.index(n)] for n in refined.motor.core_nodes
    ]
    assert_allclose(refined_positions, positions)


@pytest.mark.parametrize("file_format", [".toml", ".json"])
def test_save_and_load_keep_the_core_nodes(file_format, tmp_path):
    rotor = rotor_example().add_motor(_motor_with_shaft_elements(0, core_nodes=[0, 2]))
    file = tmp_path / f"rotor{file_format}"
    rotor.save(file)

    assert Rotor.load(file).motor.core_nodes == rotor.motor.core_nodes


@pytest.mark.parametrize("drive_mode", ["XX", 1, None])
def test_run_with_motor_invalid_drive_mode_raises(drive_mode):
    rotor = rotor_example().add_motor(motor_example())
    with pytest.raises(ValueError, match="drive_mode must be"):
        rotor.run_with_motor(
            t=np.arange(0, 0.1, 1e-3),
            unbalance_node=[2],
            unbalance_magnitude=[5e-4],
            unbalance_phase=[0.0],
            drive_mode=drive_mode,
        )


@pytest.mark.parametrize(
    "drive_mode, ignored",
    [
        ("DOL", {"time_step": 1e-5}),
        ("DOL", {"frequency_ref": Q_(60.0, "Hz")}),
        ("VFD_VF", {"ac_source_harmonics": {"enable": False}}),
        ("VFD_FOC", {"ac_source_unbalances": {"enable": False}}),
    ],
)
def test_run_with_motor_warns_about_arguments_of_another_drive_mode(
    drive_mode, ignored
):
    rotor = rotor_example().add_motor(motor_example())
    arguments = dict(time_step=1e-5, time_ramp=0.01) if drive_mode != "DOL" else {}
    arguments.update(ignored)

    with pytest.warns(UserWarning, match=f"'{next(iter(ignored))}' is used only"):
        rotor.run_with_motor(
            t=np.arange(0, 0.02, 1e-3),
            unbalance_node=[2],
            unbalance_magnitude=[5e-4],
            unbalance_phase=[0.0],
            drive_mode=drive_mode,
            steady_state=False,
            **arguments,
        )


def test_run_with_motor_foc_is_tuned_with_the_inertia_of_the_rotor():
    # Reference: the motor alone under the same drive, with the polar inertia
    # of the load rotor as Ip_load, which tunes the speed controller.
    load = rotor_example()
    rotor = load.add_motor(motor_example())
    t = np.arange(0, 0.3 + 1e-3, 1e-3)
    drive = dict(time_step=1e-5, time_ramp=0.1, frequency_ref=Q_(60.0, "Hz"))

    results = rotor.run_with_motor(
        t=t,
        unbalance_node=[2],
        unbalance_magnitude=[5e-4],
        unbalance_phase=[0.0],
        drive_mode="VFD_FOC",
        load_torque_entrance_time=0.1,
        steady_state=False,
        **drive,
    )
    reference = rotor.motor.run_with_inverter_foc(
        t,
        load_torque_entrance_time=0.1,
        Ip_load=load.Ip,
        frequency_s=Q_(5000, "Hz"),
        **drive,
    )

    # The PWM comparators amplify the round-off of Ip_load (about 1e-15) to a
    # relative speed difference of about 5e-4. rtol is ten times that and still
    # fails for a 10 % error in the inertia, which gives 1e-1.
    assert_allclose(
        results.motor_results.sample_at("speed", t),
        reference.sample_at("speed", t),
        rtol=5e-3,
    )


def test_run_with_motor_does_not_modify_the_force_of_the_user():
    # Reference: the force array before the call.
    rotor = rotor_example().add_motor(motor_example())
    t = np.arange(0, 0.3 + 1e-3, 1e-3)
    F = np.full((len(t), rotor.ndof), 3.0)

    rotor.run_with_motor(
        t=t,
        unbalance_node=[2],
        unbalance_magnitude=[5e-4],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        load_torque_entrance_time=0.1,
        F=F,
    )

    assert_equal(F, np.full((len(t), rotor.ndof), 3.0))


def test_run_with_motor_with_a_disconnected_torsional_train_raises():
    # Reference: a coupling without torsional stiffness leaves the motor node
    # and the load in two torsional trains, so the load has no torque.
    coupling = CouplingElement(
        m_l=0.5,
        m_r=0.5,
        Ip_l=2e-4,
        Ip_r=2e-4,
        kt_x=1e7,
        kt_y=1e7,
        kr_x=1e4,
        kr_y=1e4,
        kr_z=0,
        o_d=0.06,
        L=0.05,
    )
    shaft = [ShaftElement(L=0.25, idl=0, odl=0.05, material=steel) for _ in range(6)]
    load = Rotor(
        [coupling, *shaft],
        [
            DiskElement.from_geometry(
                n=3, material=steel, width=0.07, i_d=0.05, o_d=0.28
            )
        ],
        [BearingElement(n=1, kxx=1e6, cxx=0), BearingElement(n=7, kxx=1e6, cxx=0)],
    )
    rotor = load.add_motor(motor_example())

    with pytest.raises(ValueError, match="single train"):
        rotor.run_with_motor(
            t=np.arange(0, 0.1, 1e-3),
            unbalance_node=[3],
            unbalance_magnitude=[5e-4],
            unbalance_phase=[0.0],
            drive_mode="DOL",
            load_torque_entrance_time=0.05,
        )


def test_run_with_motor_on_the_driven_rotor_uses_the_speed_of_the_driving_rotor():
    # Reference: the speed of the driving rotor is the motor speed divided by the
    # signed speed ratio of the shaft that holds the motor (negative: meshed
    # gears turn in opposite directions). Without the division, the driving rotor
    # would turn at the speed of the motor, 14 times faster than the gear ratio
    # allows.
    motor = motor_example()
    motor.n = 8
    rotor = two_shaft_rotor_example().add_motor(motor)
    t = np.arange(0, 0.2, 1e-3)
    captured = {}
    original = rotor.run_time_response

    def spy(speed, F, t, **kwargs):
        captured["speed"] = np.array(speed)
        return original(speed, F, t, **kwargs)

    rotor.run_time_response = spy
    results = rotor.run_with_motor(
        t=t,
        unbalance_node=[2],
        unbalance_magnitude=[1e-3],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        load_torque_entrance_time=0.1,
        steady_state=False,
    )

    ratio = rotor.to_shaft_rotation(1.0, rotor.motor.n_c)
    expected = results.motor_results.sample_at("speed", t) / ratio

    assert ratio < 0
    assert_allclose(captured["speed"], expected, rtol=1e-12)


def test_run_with_motor_reflects_the_inertia_of_a_geared_rotor_to_the_motor_shaft():
    # Reference: the motor simulated alone with the load inertia seen from its shaft,
    # the sum of Ip * r**2 over the elements, with r the speed of each shaft divided
    # by the speed of the motor shaft (kinetic energy is conserved through the mesh).
    motor = motor_example()
    motor.n = 8
    rotor = two_shaft_rotor_example().add_motor(motor)
    t = np.arange(0, 0.2, 1e-3)

    results = rotor.run_with_motor(
        t=t,
        unbalance_node=[2],
        unbalance_magnitude=[1e-3],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        load_torque_entrance_time=0.1,
        steady_state=False,
    )

    ratio = rotor.to_shaft_rotation(1.0, rotor.motor.n_c)

    def reflected(inertia, node):
        return inertia * (rotor.to_shaft_rotation(1.0, node) / ratio) ** 2

    total_Ip = sum(reflected(sh.Im, sh.n_l) for sh in rotor.shaft_elements)
    total_Ip += sum(reflected(disk.Ip, disk.n) for disk in rotor.disk_elements)
    expected = rotor.motor.run_direct_on_line(
        t,
        load_torque_entrance_time=0.1,
        Ip_load=total_Ip - rotor.motor.Ip,
    )

    unreflected_Ip = sum(sh.Im for sh in rotor.shaft_elements)
    unreflected_Ip += sum(disk.Ip for disk in rotor.disk_elements)
    assert abs(total_Ip - unreflected_Ip) > 0.5 * unreflected_Ip
    assert_allclose(results.motor_results.speed, expected.speed, rtol=1e-9, atol=1e-12)


def _rotor_with_motor(structure):
    load = rotor_example()
    if structure == "lumped":
        return load.add_motor(motor_example())
    n = min(load.nodes) if structure == "fem-left" else max(load.nodes)
    return load.add_motor(_motor_with_shaft_elements(n))


@pytest.mark.parametrize("file_format", [".toml", ".json"])
@pytest.mark.parametrize("structure", ["lumped", "fem-left", "fem-right"])
def test_save_and_load_keep_the_motor(structure, file_format, tmp_path):
    # Reference: the rotor that was saved.
    rotor = _rotor_with_motor(structure)
    file = tmp_path / f"rotor{file_format}"
    rotor.save(file)
    loaded = Rotor.load(file)

    assert loaded.motor is not None
    assert loaded == rotor
    assert loaded.motor.n == rotor.motor.n
    assert loaded.motor.n_c == rotor.motor.n_c
    assert loaded.motor.dof_global_index == rotor.motor.dof_global_index
    assert_allclose(loaded.M(), rotor.M())

    refined = loaded.refine(2)
    reference = rotor.refine(2)
    assert refined.motor.n == reference.motor.n
    assert refined.motor.n_c == reference.motor.n_c
    loaded.plot_rotor()


@pytest.mark.parametrize("structure", ["lumped", "fem-left", "fem-right"])
def test_run_with_motor_after_load_matches_the_saved_rotor(structure, tmp_path):
    # Reference: the same simulation on the rotor that was saved.
    rotor = _rotor_with_motor(structure)
    rotor.save(tmp_path / "rotor.toml")
    loaded = Rotor.load(tmp_path / "rotor.toml")

    arguments = dict(
        t=np.arange(0, 0.3 + 1e-3, 1e-3),
        unbalance_node=[2],
        unbalance_magnitude=[5e-4],
        unbalance_phase=[0.0],
        drive_mode="DOL",
        load_torque_entrance_time=0.1,
        load_torque_ratio=1.0,
    )

    assert_allclose(
        loaded.run_with_motor(**arguments).yout,
        rotor.run_with_motor(**arguments).yout,
    )


def test_save_a_motor_with_shaft_elements_not_connected_raises(tmp_path):
    with pytest.raises(ValueError, match="connected"):
        _motor_with_shaft_elements(0).save(tmp_path / "motor.toml")


def test_update_element_tag_changes_only_the_given_tag():
    rotor = rotor_example()
    names = ("df", "df_shaft", "df_disks", "df_bearings", "df_seals", "df_point_mass")
    before = {
        name: set(getattr(rotor, name)["tag"])
        for name in names
        if "tag" in getattr(rotor, name)
    }
    disk = next(elm for elm in rotor.disk_elements if elm.tag == "Disk 0")

    rotor.update_element_tag(disk, "Generator")

    assert disk.tag == "Generator"
    for name, tags in before.items():
        expected = {"Generator" if tag == "Disk 0" else tag for tag in tags}
        assert set(getattr(rotor, name)["tag"]) == expected


def test_plot_rotor_after_add_motor_with_a_lumped_motor():
    motor = motor_example()
    motor.tag = "M1"
    base = rotor_example()
    rotor = base.add_motor(motor)
    disk_tags = set(rotor.df[rotor.df["type"] == "DiskElement"]["tag"])

    assert {disk.tag for disk in rotor.disk_elements} == disk_tags
    assert f"Disk {len(base.disk_elements)} (from M1)" in disk_tags
    rotor.plot_rotor()


@pytest.mark.parametrize("operation", ["add", "refine", "load", "concatenate"])
def test_lumped_motor_mechanical_model_is_the_disk_of_the_rotor(operation, tmp_path):
    rotor = rotor_example().add_motor(motor_example())
    if operation == "refine":
        rotor = rotor.refine(2)
    elif operation == "load":
        rotor.save(tmp_path / "rotor.toml")
        rotor = Rotor.load(tmp_path / "rotor.toml")
    elif operation == "concatenate":
        rotor = Rotor.concatenate([rotor, rotor_example()])

    assert any(disk is rotor.motor.mechanical_model for disk in rotor.disk_elements)


@pytest.mark.parametrize("structure", ["fem-left", "fem-right"])
def test_plot_rotor_draws_a_fem_motor_at_the_torque_node(structure):
    # Reference: the axial position of the joint node, where the torque acts.
    rotor = _rotor_with_motor(structure)
    motor = rotor.motor
    z_torque = rotor.nodes_pos[rotor.nodes.index(motor.n_c)]
    fig = rotor.plot_rotor()
    motor_trace = next(trace for trace in fig.data if trace.name == motor.tag)

    assert_allclose(rotor.df_motor["nodes_pos_l"].values[0], z_torque)
    assert_allclose(motor_trace.x[0], z_torque)


def test_add_motor_with_shaft_elements_at_a_middle_node_raises():
    load = rotor_example()
    with pytest.raises(ValueError, match="first or the last node"):
        load.add_motor(_motor_with_shaft_elements(3))


def test_speed_dependent_stiffness_sums_each_shaft_and_disk_once():
    """`Ksdt0` holds the `Kst` of every shaft element and the `Kdt` of every disk."""
    rotor = rotor_example()
    shafts = np.zeros_like(rotor.Ksdt0)
    for elm in rotor.shaft_elements:
        dofs = list(elm.dof_global_index.values())
        shafts[np.ix_(dofs, dofs)] += elm.Kst()
    disks = np.zeros_like(rotor.Ksdt0)
    for elm in rotor.disk_elements:
        dofs = list(elm.dof_global_index.values())
        disks[np.ix_(dofs, dofs)] += elm.Kdt()

    assert np.any(shafts)
    assert np.any(disks)
    assert_allclose(rotor.Ksdt0, shafts + disks)
