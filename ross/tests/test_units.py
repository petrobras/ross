import pickle
import subprocess
import sys
from collections import namedtuple

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ross.units import Q_, check_units


def test_new_units_loaded():
    speed = Q_(1, "RPM")
    assert speed.m == 1
    # check if h is hour instead of planck constant
    v = Q_(3600, "m/h")
    assert v.to("m/s").m == 1


@pytest.mark.parametrize(
    "value, unit", [(150, "Hz"), (150, "hertz"), (0.15, "kHz"), (0.15, "kilohertz")]
)
def test_hz_is_revolutions_per_second(value, unit):
    # pint defines hertz as 1/s, which converts 1 Hz to 1 rad/s
    assert_allclose(Q_(value, unit).to("rpm").m, 9000)
    assert_allclose(Q_(1, "Hz").to("rad/s").m, 2 * np.pi)


def test_check_units_converts_tuple_of_quantities():
    @check_units
    def limits(oil_supply_temperature=None, frequency=None):
        return oil_supply_temperature, frequency

    temperature, frequency = limits(
        oil_supply_temperature=(Q_(30, "degC"), Q_(40, "degC")),
        frequency=(Q_(60, "RPM"), Q_(120, "RPM")),
    )
    assert isinstance(temperature, tuple)
    assert_allclose(temperature, [303.15, 313.15])
    assert_allclose(frequency, [2 * np.pi, 4 * np.pi])


def test_hz_label():
    assert str(Q_(1, "hertz").units) == "Hz"
    assert f"{Q_(1, 'Hz'):~P}" == "1 Hz"


def test_new_units_loaded_into_existing_registry():
    # another library (e.g. ccp) may set the application registry before
    # ross is imported; ross must still load its definitions into it
    code = (
        "import pint\n"
        "pint.set_application_registry(pint.UnitRegistry())\n"
        "from ross.units import Q_\n"
        "assert Q_ is pint.get_application_registry().Quantity\n"
        "print('RESULT', Q_(150, 'Hz').to('rpm').m, Q_(1, 'pkpk').to('').m,"
        " Q_(1, 'cv').to('W').m)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    # importing ross may print other messages (e.g. CoolProp when REFPROP
    # cannot be loaded), so read only the result line
    line = next(
        line for line in result.stdout.splitlines() if line.startswith("RESULT ")
    )
    hz_rpm, pkpk, cv = map(float, line.split()[1:])
    assert_allclose(hz_rpm, 9000)
    assert_allclose(pkpk, 0.5)
    assert_allclose(cv, 735.49875)


def test_units_pickle():
    speed = Q_(1, "RPM")
    speed_pickled = pickle.loads(pickle.dumps(speed))
    assert speed == speed_pickled


# each possible argument
Argument = namedtuple(
    "Argument", ["single_value", "si_unit", "other_unit", "expected_converted_value"]
)
arguments = {
    "E": Argument(1, "N/m²", "lbf/in²", 6894.7572931683635),
    "G_s": Argument(1, "N/m²", "lbf/in²", 6894.7572931683635),
    "rho": Argument(1, "kg/m³", "lb/foot**3", 16.01846337396014),
    "L": Argument(1, "meter", "inches", 0.0254),
    "idl": Argument(1, "meter", "inches", 0.0254),
    "idr": Argument(1, "meter", "inches", 0.0254),
    "odl": Argument(1, "meter", "inches", 0.0254),
    "odr": Argument(1, "meter", "inches", 0.0254),
    "speed": Argument(1, "rad/s", "RPM", 0.10471975511965977),
    "frequency": Argument(1, "rad/s", "RPM", 0.10471975511965977),
    "frequency_range": Argument(
        (1, 1), "rad/s", "RPM", (0.10471975511965977, 0.10471975511965977)
    ),
    "m": Argument(1, "kg", "lb", 0.4535923700000001),
    "mx": Argument(1, "kg", "lb", 0.4535923700000001),
    "my": Argument(1, "kg", "lb", 0.4535923700000001),
    "Ip": Argument(1, "kg*m²", "lb*in²", 0.0002926396534292),
    "Id": Argument(1, "kg*m²", "lb*in²", 0.0002926396534292),
    "width": Argument(1, "meter", "inches", 0.0254),
    "depth": Argument(1, "meter", "inches", 0.0254),
    "pitch": Argument(1, "meter", "inches", 0.0254),
    "height": Argument(1, "meter", "inches", 0.0254),
    "shaft_diameter": Argument(1, "meter", "inches", 0.0254),
    "radial_clearance": Argument(1, "meter", "inches", 0.0254),
    "i_d": Argument(1, "meter", "inches", 0.0254),
    "o_d": Argument(1, "meter", "inches", 0.0254),
    "length": Argument(1, "meter", "inches", 0.0254),
    "distance": Argument(1, "meter", "inches", 0.0254),
    "area": Argument(1, "meter**2", "inches**2", 0.00064516),
    "unbalance_magnitude": Argument(1, "kg*m", "lb*in", 0.011521246198000002),
    "unbalance_phase": Argument(1, "rad", "deg", 0.017453292519943295),
    "inlet_pressure": Argument(1, "pascal", "kgf/cm²", 98066.5),
    "outlet_pressure": Argument(1, "pascal", "kgf/cm²", 98066.5),
    "inlet_temperature": Argument(1, "degK", "degC", 274.15),
    "inlet_swirl_velocity": Argument(1, "m/s", "ft/s", 0.3048),
    "pad_thickness": Argument(1, "meter", "inches", 0.0254),
    "kxx": Argument(1, "N/m", "lbf/in", 175.12683524647645),
    "kxy": Argument(1, "N/m", "lbf/in", 175.12683524647645),
    "kxz": Argument(1, "N/m", "lbf/in", 175.12683524647645),
    "kyx": Argument(1, "N/m", "lbf/in", 175.12683524647645),
    "kyy": Argument(1, "N/m", "lbf/in", 175.12683524647645),
    "kyz": Argument(1, "N/m", "lbf/in", 175.12683524647645),
    "kzx": Argument(1, "N/m", "lbf/in", 175.12683524647645),
    "kzy": Argument(1, "N/m", "lbf/in", 175.12683524647645),
    "kzz": Argument(1, "N/m", "lbf/in", 175.12683524647645),
    "cxx": Argument(1, "N*s/m", "lbf*s/in", 175.12683524647645),
    "cxy": Argument(1, "N*s/m", "lbf*s/in", 175.12683524647645),
    "cxz": Argument(1, "N*s/m", "lbf*s/in", 175.12683524647645),
    "cyx": Argument(1, "N*s/m", "lbf*s/in", 175.12683524647645),
    "cyy": Argument(1, "N*s/m", "lbf*s/in", 175.12683524647645),
    "cyz": Argument(1, "N*s/m", "lbf*s/in", 175.12683524647645),
    "czx": Argument(1, "N*s/m", "lbf*s/in", 175.12683524647645),
    "czy": Argument(1, "N*s/m", "lbf*s/in", 175.12683524647645),
    "czz": Argument(1, "N*s/m", "lbf*s/in", 175.12683524647645),
    "viscosity": Argument(1, "Pa*s", "lb/ft/s", 1.488164),
    "weight": Argument(1, "N", "lbf", 4.4482216152605005),
    "load": Argument(1, "N", "lbf", 4.4482216152605005),
    "force": Argument(1, "N", "lbf", 4.4482216152605005),
    "torque": Argument(1, "N*m", "lbf*ft", 1.3558179483314006),
}


@pytest.fixture
def auxiliary_function():
    @check_units
    def func(
        E,
        G_s,
        rho,
        L,
        idl,
        idr,
        odl,
        odr,
        speed,
        frequency,
        frequency_range,
        m,
        mx,
        my,
        Ip,
        Id,
        width,
        depth,
        pitch,
        height,
        shaft_diameter,
        radial_clearance,
        i_d,
        o_d,
        length,
        distance,
        area,
        unbalance_magnitude,
        unbalance_phase,
        inlet_pressure,
        outlet_pressure,
        inlet_temperature,
        inlet_swirl_velocity,
        pad_thickness,
        kxx,
        kxy,
        kxz,
        kyx,
        kyy,
        kyz,
        kzx,
        kzy,
        kzz,
        cxx,
        cxy,
        cxz,
        cyx,
        cyy,
        cyz,
        czx,
        czy,
        czz,
        viscosity,
        weight,
        load,
        force,
        torque,
    ):
        return (
            E,
            G_s,
            rho,
            L,
            idl,
            idr,
            odl,
            odr,
            speed,
            frequency,
            frequency_range,
            m,
            mx,
            my,
            Ip,
            Id,
            width,
            depth,
            pitch,
            height,
            shaft_diameter,
            radial_clearance,
            i_d,
            o_d,
            length,
            distance,
            area,
            unbalance_magnitude,
            unbalance_phase,
            inlet_pressure,
            outlet_pressure,
            inlet_temperature,
            inlet_swirl_velocity,
            pad_thickness,
            kxx,
            kxy,
            kxz,
            kyx,
            kyy,
            kyz,
            kzx,
            kzy,
            kzz,
            cxx,
            cxy,
            cxz,
            cyx,
            cyy,
            cyz,
            czx,
            czy,
            czz,
            viscosity,
            weight,
            load,
            force,
            torque,
        )

    return func


def test_units(auxiliary_function):
    results = auxiliary_function(**{k: v.single_value for k, v in arguments.items()})
    results_dict = {k: v for k, v in zip(arguments.keys(), results, strict=True)}
    for arg, actual in results_dict.items():
        assert_allclose(actual, arguments[arg].single_value)


def test_unit_Q_(auxiliary_function):
    kwargs = {k: Q_(v.single_value, v.si_unit) for k, v in arguments.items()}
    results = auxiliary_function(**kwargs)
    results_dict = {k: v for k, v in zip(arguments.keys(), results, strict=True)}
    for arg, actual in results_dict.items():
        assert_allclose(actual, arguments[arg].single_value)


def test_unit_Q_conversion(auxiliary_function):
    kwargs = {k: Q_(v.single_value, v.other_unit) for k, v in arguments.items()}
    results = auxiliary_function(**kwargs)
    results_dict = {k: v for k, v in zip(arguments.keys(), results, strict=True)}
    for arg, actual in results_dict.items():
        assert_allclose(actual, arguments[arg].expected_converted_value)


@pytest.mark.parametrize("option", ["major", "minor", "wd", "wn", "x", "3"])
def test_check_units_passes_strings_through(option):
    @check_units
    def func(angle, frequency_type=None, speed=None):
        return angle, frequency_type, speed

    assert func(option, frequency_type=option, speed=option) == (option,) * 3


def test_string_options_reach_the_rotor_methods():
    from ross import Probe, rotor_example

    assert Probe(3, "major").angle == "major"
    assert Probe(3, "minor").angle == "minor"

    rotor = rotor_example()
    campbell = rotor.run_campbell(np.linspace(0, 100, 3), frequency_type="wn")
    modal = rotor.run_modal(speed=100)
    assert_allclose(campbell.wd[-1], np.sort(modal.wn)[:6])


def test_rotational_coefficient_units_full_name_only():
    """Rotational coefficient names convert by full name only.

    Some names are words or abbreviations ("max", "may", "cab"); an argument
    such as ``t_max`` must not be converted to the unit of ``max`` (kg*m).
    """

    @check_units
    def func(kaa=None, kza=None, max=None, t_max=None, cab_length=None):
        return kaa, kza, max, t_max, cab_length

    kaa, kza, max_, t_max, cab_length = func(
        kaa=Q_(1, "kN*m/rad"),
        kza=Q_(2, "N/mrad"),
        max=Q_(3, "g*m"),
        t_max=Q_(4, "ms"),
        cab_length=Q_(5, "mm"),
    )
    assert_allclose(kaa, 1000.0)
    assert_allclose(kza, 2000.0)
    assert_allclose(max_, 3e-3)
    # not converted by the "max" entry: the quantity passes through as before
    assert t_max == Q_(4, "ms")
    # converted by its "length" component, not by "cab" (N*m*s/rad)
    assert_allclose(cab_length, 5e-3)

    # positional arguments go through the same path
    assert_allclose(func(Q_(1, "kN*m/rad"))[0], 1000.0)
    # plain numbers pass through
    assert func(kaa=7.0)[0] == 7.0


def test_check_units_preserves_extra_positional_args():
    @check_units
    def func(a, b=1):
        return a, b

    with pytest.raises(TypeError):
        func(1, 2, 3)

    @check_units
    def variadic(a, *rest):
        return a, rest

    assert variadic(1, 2, 3) == (1, (2, 3))
