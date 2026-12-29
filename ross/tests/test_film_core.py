"""Verification of the fluid-film core ``ross.bearings.film``.

Condensation against its closed-form low- and high-frequency limits, the
viscosity laws against the table points of ``lubricants_dict``, and the
lubricant resolver, exponential law, hot-oil mixing and turbulence constants
against the journal-engine rules they replace.
"""

import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ross.bearings.film import (
    ConvergenceRecord,
    ConvergenceWarning,
    Lubricant,
    blas_single_thread,
    condense,
    condense_limit,
    condense_static,
    dynamic_matrix,
    exponential_viscosity,
    lubricant_data,
)
from ross.bearings.film.lubricant import LUBRICANT_KEYS
from ross.bearings.lubricants import lubricants_dict
from ross.units import Q_


def _random_pads(rng, n_pads=3, inertia=False, physical=False):
    """Per-pad K5, C5 (and M5) on (z, alpha, beta, a_k, b_k) with K3-like structure.

    ``K3`` is non-symmetric with a positive definite symmetric part, ``C3`` is
    symmetric positive definite, both mapped by the pad matrix ``G_k``. With
    ``physical=True`` the magnitudes are those of a thrust pad (K ~ 1e9 N/m,
    C ~ 1e7 N s/m); otherwise they are of order one, so that ``w = 1e8`` is far
    beyond every transition frequency.
    """
    rp = 0.08
    K5, C5, M5 = [], [], []
    for k in range(n_pads):
        psi = 2 * np.pi * k / n_pads + 0.3
        G = np.array(
            [
                [1.0, rp * np.sin(psi), -rp * np.cos(psi), 0.0, 0.0],
                [0.0, np.cos(psi), np.sin(psi), 1.0, 0.0],
                [0.0, np.sin(psi), -np.cos(psi), 0.0, 1.0],
            ]
        )
        A = rng.normal(size=(3, 3))
        sym = A @ A.T + 3 * np.eye(3)
        B = rng.normal(size=(3, 3))
        skew = 0.3 * (B - B.T)
        B = rng.normal(size=(3, 3))
        spd = B @ B.T + 3 * np.eye(3)
        if physical:
            scale = np.diag([1.0, 30.0, 30.0])
            K3 = scale @ (sym + skew) @ scale * 1e9
            C3 = scale @ spd @ scale * 1e7
        else:
            K3, C3 = sym + skew, spd
        K5.append(G.T @ K3 @ G)
        C5.append(G.T @ C3 @ G)
        M = np.zeros((5, 5))
        if inertia:
            Bm = rng.normal(size=(2, 2))
            M[3:, 3:] = Bm @ Bm.T + np.eye(2)
            if physical:
                M[3:, 3:] *= 0.05
        M5.append(M)
    return K5, C5, M5


def test_condensation_low_frequency_limit():
    rng = np.random.default_rng(15)
    for inertia, physical in (
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ):
        K5, C5, M5 = _random_pads(rng, inertia=inertia, physical=physical)
        K0, C0 = condense_static(K5, C5, 3)
        w = 1e-6
        D = dynamic_matrix(K5, C5, M5, 3, 1j * w)
        assert np.abs(D.real - K0).max() <= 1e-8 * np.abs(K0).max()
        assert np.abs(D.imag / w - C0).max() <= 1e-8 * np.abs(C0).max()
        Kw, Cw = condense(K5, C5, M5, 3, [0.0, w])
        assert_allclose(Kw[0], K0, rtol=0, atol=0)
        assert np.abs(Cw[1] - C0).max() <= 1e-8 * np.abs(C0).max()


def test_condensation_high_frequency_limits():
    rng = np.random.default_rng(16)
    for inertia in (False, True):
        K5, C5, M5 = _random_pads(rng, inertia=inertia)
        Ki, Ci = condense_limit(K5, C5, M5 if inertia else None, 3)
        Kw, Cw = condense(K5, C5, M5, 3, 1e8)
        assert np.abs(Kw - Ki).max() <= 1e-6 * np.abs(Ki).max()
        assert np.abs(Cw - Ci).max() <= 1e-6 * np.abs(Ci).max()
        # the pad coordinates held fixed (sum of K_uu) is not the limit
        Kf = sum(K[:3, :3] for K in K5)
        if inertia:
            assert_allclose(Ci, sum(C[:3, :3] for C in C5), rtol=1e-14)
        assert np.abs(Kf - Ki).max() > 1e-3 * np.abs(Ki).max()


def test_condensation_fixed_pads_and_input_checks():
    rng = np.random.default_rng(17)
    K = [rng.normal(size=(3, 3)) for _ in range(2)]
    C = [np.eye(3) for _ in range(2)]
    Kw, Cw = condense(K, C, None, 3, [0.0, 2.0])
    assert_allclose(Kw[1], K[0] + K[1])
    assert_allclose(Cw[0], 2 * np.eye(3))
    with pytest.raises(ValueError):
        condense(K, C, None, 3, [-1.0])
    with pytest.raises(ValueError):
        condense(K, C[:1], None, 3, 1.0)


@pytest.mark.parametrize("name", ["ISOVG32", "ISOVG46", "ISOVG68", "TEST"])
@pytest.mark.parametrize("model", ["walther", "exponential"])
def test_lubricant_reproduces_table_points(name, model):
    data = lubricants_dict[name]
    oil = Lubricant.create(name, model)
    assert_allclose(
        oil.viscosity(data["temperature1"]), data["liquid_viscosity1"], rtol=1e-10
    )
    assert_allclose(
        oil.viscosity(data["temperature2"]), data["liquid_viscosity2"], rtol=1e-10
    )
    T = np.linspace(300.0, 400.0, 11)
    assert np.all(np.diff(oil.viscosity(T)) < 0)


def test_lubricant_case_g_walther_and_exponential_parity():
    # case G oil: 39.0 / 5.4 mPa s at 40 / 100 degC, rho 855
    oil = Lubricant(
        Q_(39.0, "mPa*s"), Q_(40.0, "degC"), Q_(5.4, "mPa*s"), Q_(100.0, "degC"), 855.0
    )
    assert_allclose(oil.temperature_1, 313.15)
    assert_allclose(oil.viscosity([313.15, 373.15]), [0.039, 0.0054], rtol=1e-10)
    # Walther sits below the exponential law between the table points
    exp = Lubricant(0.039, 313.15, 0.0054, 373.15, 855.0, viscosity_model="exponential")
    assert oil.viscosity(343.15) < exp.viscosity(343.15)
    # exponential law equals the journal engine's two-point law
    from ross.bearings.fluid_film.state import Lubricant as JournalLubricant

    journal = JournalLubricant(0.039, 0.0054, 313.15, 373.15, 855.0, 2090.0, 0.13)
    T = np.array([300.0, 330.0, 360.0, 390.0])
    assert_allclose(exp.viscosity(T), journal.viscosity_at(T), rtol=1e-13)
    # isoviscous lubricant
    iso = Lubricant(0.0570722, 313.15, 0.0570722, 373.15, 867.0)
    assert_allclose(iso.viscosity([300.0, 400.0]), 0.0570722, rtol=1e-12)


def test_lubricant_input_checks():
    with pytest.raises(ValueError):
        Lubricant(0.03, 313.15, 0.01, 373.15, 860.0, viscosity_model="roelands")
    with pytest.raises(ValueError):
        Lubricant(-0.03, 313.15, 0.01, 373.15, 860.0)
    with pytest.raises(ValueError, match="Walther"):
        Lubricant(1e-3, 293.15, 2e-4, 373.15, 1000.0)  # below 0.3 cSt
    with pytest.raises(ValueError, match="lubricant must be one of"):
        Lubricant.from_name("NOPE")
    with pytest.raises(TypeError):
        Lubricant.create(3.0)
    with pytest.raises(ValueError):
        Lubricant.create("ISOVG46").viscosity(-1.0)


def test_lubricant_errors_are_those_of_the_journal_bearing():
    """lubricant_data raises what the journal bearing raised before the film core."""
    from ross.bearings.fluid_film_bearing import _lubricant_properties

    def message(error_type, call):
        with pytest.raises(error_type) as info:
            call()
        return str(info.value)

    expected = {
        "NOPE": (
            ValueError,
            f"lubricant must be one of {sorted(lubricants_dict)} or a dict of "
            "properties, not 'NOPE'",
        ),
        3.0: (
            TypeError,
            "lubricant must be a lubricant name (str) or a dict of properties, "
            "not float",
        ),
    }
    for bad, (error_type, text) in expected.items():
        assert message(error_type, lambda b=bad: _lubricant_properties(b)) == text
        assert message(error_type, lambda b=bad: lubricant_data(b)) == text
        assert message(error_type, lambda b=bad: Lubricant.create(b)) == text
    assert message(
        ValueError, lambda: _lubricant_properties({"liquid_viscosity1": 0.02})
    ).startswith("lubricant is missing properties: ['temperature1'")
    assert lubricant_data("ISOVG46") is lubricants_dict["ISOVG46"]


def test_exponential_law_is_the_journal_law():
    """film.Lubricant('exponential'), the journal state and its kernel share one law."""
    from ross.bearings.film.lubricant import exponential_viscosity_jit
    from ross.bearings.fluid_film import _numba_kernels
    from ross.bearings.fluid_film.state import Lubricant as JournalLubricant

    assert _numba_kernels.viscosity_temp_jit is exponential_viscosity_jit
    assert exponential_viscosity_jit.py_func is exponential_viscosity
    T = np.linspace(290.0, 410.0, 25)
    for name in ("ISOVG32", "ISOVG46", "ISOVG68", "TEST", "SEAWATER"):
        data = lubricants_dict[name]
        film = Lubricant.create(name, "exponential")
        journal = JournalLubricant(
            data["liquid_viscosity1"],
            data["liquid_viscosity2"],
            data["temperature1"],
            data["temperature2"],
            data["liquid_density"],
            data["liquid_specific_heat"],
            data["liquid_thermal_conductivity"],
        )
        # same arithmetic: bit-identical
        assert np.array_equal(film.viscosity(T), journal.viscosity_at(T))
        jit = [
            exponential_viscosity_jit(
                data["liquid_viscosity1"],
                data["liquid_viscosity2"],
                data["temperature1"],
                data["temperature2"],
                float(t),
            )
            for t in T
        ]
        assert_allclose(jit, film.viscosity(T), rtol=1e-14)


def _kinematic_cst(oil, temperature):
    """Kinematic viscosity in cSt, from the dynamic viscosity and density."""
    return np.asarray(oil.viscosity(temperature)) / oil.density_at(temperature) * 1e6


def test_from_datasheet_reproduces_the_datasheet_viscosities():
    oil = Lubricant.from_datasheet(Q_(32.0, "cSt"), Q_(5.4, "cSt"), 870.0)
    assert (oil.temperature_1, oil.temperature_2) == (313.15, 373.15)
    assert oil.viscosity_model == "walther"
    # ISO 3104 datasheet values, 40 and 100 C
    assert_allclose(_kinematic_cst(oil, 313.15), 32.0, rtol=1e-12)
    assert_allclose(_kinematic_cst(oil, 373.15), 5.4, rtol=1e-12)
    # SI input (m^2/s) and the exponential law give the same two points
    exp = Lubricant.from_datasheet(32e-6, 5.4e-6, 870.0, viscosity_model="exponential")
    assert_allclose(_kinematic_cst(exp, [313.15, 373.15]), [32.0, 5.4], rtol=1e-12)
    for bad in (
        dict(nu40=0.0, nu100=5.4e-6, rho15=870.0),
        dict(nu40=32e-6, nu100=np.nan, rho15=870.0),
        dict(nu40=32e-6, nu100=5.4e-6, rho15=-1.0),
    ):
        with pytest.raises(ValueError, match="positive and finite"):
            Lubricant.from_datasheet(**bad)


@pytest.mark.parametrize(
    "nu40, nu100, rho15", [(32e-6, 5.4e-6, 870.0), (320e-6, 25e-6, 900.0)]
)
def test_walther_kernel_equals_the_lubricant_law(nu40, nu100, rho15):
    from ross.bearings.film.lubricant import walther_viscosity_jit
    from ross.bearings.fluid_film import _numba_kernels
    from ross.bearings.fluid_film.state import Lubricant as JournalLubricant

    oil = Lubricant.from_datasheet(nu40, nu100, rho15)
    assert oil.volumetric_expansion > 0.0  # the density term is exercised
    T = np.linspace(280.0, 420.0, 57)
    args = (
        oil.walther_a,
        oil.walther_b,
        oil.density,
        oil.volumetric_expansion,
        oil.temperature_1,
    )
    jit = np.array([walther_viscosity_jit(*args, float(t)) for t in T])
    # numpy's log10 and the libm log10 of numba differ by one ulp on some
    # temperatures; the double exponential multiplies that 2.2e-16 by
    # ln(10)^2 log10(nu + 0.7) b log10(T) / (1 - 0.7 / (nu + 0.7)), about 150
    # at 280 K for the 320 cSt oil, hence 5e-14
    assert_allclose(jit, oil.viscosity(T), rtol=5e-14, atol=0.0)
    # the journal state (numpy) and its kernel dispatch (model 1)
    journal = JournalLubricant(
        oil.viscosity_1,
        oil.viscosity_2,
        oil.temperature_1,
        oil.temperature_2,
        oil.density,
        oil.specific_heat,
        oil.thermal_conductivity,
        model=1,
        walther_a=oil.walther_a,
        walther_b=oil.walther_b,
        walther_density=oil.density,
        walther_expansion=oil.volumetric_expansion,
    )
    assert np.array_equal(journal.viscosity_at(T), oil.viscosity(T))
    kernel = [
        _numba_kernels.viscosity_law_jit(
            1,
            oil.viscosity_1,
            oil.viscosity_2,
            oil.temperature_1,
            oil.temperature_2,
            *args[:4],
            float(t),
        )
        for t in T
    ]
    assert_allclose(kernel, oil.viscosity(T), rtol=5e-14, atol=0.0)


@pytest.mark.parametrize(
    "oil",
    [
        Lubricant.from_datasheet(32e-6, 5.4e-6, 870.0),
        Lubricant.from_datasheet(220e-6, 19e-6, 895.0),
    ],
    ids=["VG32", "VG220"],
)
def test_walther_chart_is_a_straight_line(oil):
    # ASTM D341 chart: log10 log10(nu + 0.7) linear in log10 T (nu in cSt)
    T = np.array([313.15, 343.15, 373.15])
    y = np.log10(np.log10(_kinematic_cst(oil, T) + 0.7))
    x = np.log10(T)
    middle = y[0] + (y[2] - y[0]) * (x[1] - x[0]) / (x[2] - x[0])
    assert_allclose(y[1], middle, rtol=0.0, atol=1e-13)


def test_cragoe_against_the_publication():
    from ross.bearings.film.lubricant import (
        cragoe_specific_heat,
        cragoe_thermal_conductivity,
    )

    # Cragoe (1929), Bureau of Standards Misc. Publ. 97, in the printed units:
    # equation (5), p. 26, c = (0.388 + 0.00045 t_F) / sqrt(d) Btu/(lb F), and
    # equation (4), p. 24, K = 0.813 [1 - 0.0003 (t_F - 32)] / d
    # Btu in/(h ft^2 F); d is the specific gravity at 60/60 F
    btu_per_lb_f = 4186.8  # J/(kg K), international-table calorie
    btu_in = 1055.05585262 * 0.0254 / (3600.0 * 0.3048**2 * 5.0 / 9.0)  # W/(m K)
    for d in (0.78, 0.87, 0.95):
        for celsius in (0.0, 40.0, 100.0, 200.0):
            t_f = 1.8 * celsius + 32.0
            c = (0.388 + 0.00045 * t_f) / np.sqrt(d) * btu_per_lb_f
            k = 0.813 * (1.0 - 0.0003 * (t_f - 32.0)) / d * btu_in
            # the SI constants 1684, 3.39 and 0.1172 are rounded conversions:
            # 5e-4 covers the rounding, well below the stated 5 % and 10 %
            assert_allclose(cragoe_specific_heat(d, celsius + 273.15), c, rtol=5e-4)
            assert_allclose(
                cragoe_thermal_conductivity(d, celsius + 273.15), k, rtol=5e-4
            )


def test_cragoe_reproduces_the_isovg32_table():
    # ross.bearings.lubricants ISOVG32 at 40 C: c_p 1948.80 and k 0.13126,
    # consistent with the same correlations at d = 0.8718
    table = lubricants_dict["ISOVG32"]
    rho = table["liquid_density"]
    nu40 = table["liquid_viscosity1"] / rho
    nu100 = table["liquid_viscosity2"] / rho
    oil = Lubricant.from_datasheet(nu40, nu100, 0.8718 * 999.0)
    assert_allclose(
        oil.specific_heat_at(313.15), table["liquid_specific_heat"], rtol=1e-3
    )
    assert_allclose(
        oil.thermal_conductivity_at(313.15),
        table["liquid_thermal_conductivity"],
        rtol=5e-3,
    )
    # the slope of c_p is Cragoe's; an explicit c_p is a constant
    assert_allclose(oil.specific_heat_slope, 3.39 / np.sqrt(0.8718))
    fixed = Lubricant.from_datasheet(nu40, nu100, 871.0, specific_heat=2000.0)
    assert fixed.specific_heat_at(373.15) == 2000.0


def test_api_density():
    from ross.bearings.film.lubricant import api_density

    rho15 = 870.0
    assert api_density(rho15, 288.15) == rho15
    assert api_density(rho15, Q_(15.0, "degC")) == rho15
    # by hand at 40 C: a15 = 0.6278 / 870, dT = 25 K
    a15 = 0.6278 / 870.0
    assert_allclose(
        api_density(rho15, 313.15),
        870.0 * np.exp(-a15 * 25.0 * (1.0 + 0.8 * a15 * 25.0)),
        rtol=1e-14,
    )
    oil = Lubricant.from_datasheet(32e-6, 5.4e-6, rho15)
    T = np.linspace(288.15, 393.15, 106)
    linear = oil.density_at(T)
    assert np.max(np.abs(linear / api_density(rho15, T) - 1.0)) < 3e-3
    assert_allclose(oil.density, api_density(rho15, 313.15), rtol=1e-15)


def test_lubricant_to_dict_round_trip():
    for oil in (
        Lubricant.from_datasheet(46e-6, 6.8e-6, 865.0),
        Lubricant.from_name("ISOVG46", "exponential"),
        Lubricant(0.03, 313.15, 0.006, 373.15, 860.0),  # no c_p, no k
    ):
        data = oil.to_dict()
        assert data["viscosity_model"] == oil.viscosity_model
        assert set(LUBRICANT_KEYS) <= set(data)
        back = Lubricant.from_dict(data, None)
        assert repr(back) == repr(oil).replace(f"name={oil.name!r}", "name=None")
        T = np.linspace(290.0, 410.0, 13)
        assert np.array_equal(back.viscosity(T), oil.viscosity(T))
    # from_dict still defaults to Walther for a table entry
    assert Lubricant.from_dict(lubricants_dict["ISOVG46"]).viscosity_model == "walther"


def test_journal_state_lubricant_keeps_the_seven_argument_call():
    from ross.bearings.fluid_film.state import Lubricant as JournalLubricant

    oil = JournalLubricant(0.039, 0.0054, 313.15, 373.15, 855.0, 2090.0, 0.13)
    assert oil.model == 0
    T = np.array([300.0, 340.0, 380.0])
    assert np.array_equal(
        oil.viscosity_at(T), exponential_viscosity(0.039, 0.0054, 313.15, 373.15, T)
    )
    with pytest.raises(ValueError, match="model must be 0"):
        JournalLubricant(0.039, 0.0054, 313.15, 373.15, 855.0, 2090.0, 0.13, model=2)
    # isoviscous limit of the Walther law: b = 0 gives the table viscosity
    iso = Lubricant(0.03, 313.15, 0.03, 373.15, 860.0)
    walther = JournalLubricant(
        0.03,
        0.03,
        313.15,
        373.15,
        860.0,
        2000.0,
        0.13,
        model=1,
        walther_a=iso.walther_a,
        walther_b=iso.walther_b,
        walther_density=860.0,
    )
    assert iso.walther_b == 0.0
    assert_allclose(walther.viscosity_at(T), 0.03, rtol=1e-12)


def test_convergence_record_warns():
    rec = ConvergenceRecord("x", 3, [1.0, 0.5], False, "max_iterations")
    with pytest.warns(ConvergenceWarning, match="x stopped after 3"):
        rec.warn()
    assert issubclass(ConvergenceWarning, RuntimeWarning)


def test_blas_single_thread_with_threadpoolctl():
    threadpoolctl = pytest.importorskip("threadpoolctl")
    ctx = blas_single_thread()
    assert isinstance(ctx, threadpoolctl.threadpool_limits)
    with ctx:
        for info in threadpoolctl.threadpool_info():
            if info["user_api"] == "blas":
                assert info["num_threads"] == 1
    ctx.restore_original_limits()


def test_blas_single_thread_without_threadpoolctl(monkeypatch):
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)  # import raises ImportError
    ctx = blas_single_thread()
    with ctx:
        x = np.ones(3) @ np.ones(3)
    assert x == 3.0


def test_film_does_not_import_fluid_film():
    import ast
    from pathlib import Path

    import ross.bearings.film

    film_dir = Path(ross.bearings.film.__file__).parent
    for path in film_dir.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any("fluid_film" in n for n in names), path


def _result_line(code):
    """Run ``code`` in a fresh interpreter and return what it prints as ``RESULT``.

    Packages that ``ross`` imports may print to stdout while being imported
    (``ccp`` prints a notice when REFPROP cannot be loaded), so the value is
    printed on its own prefixed line and only that line is read.
    """
    import subprocess

    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    lines = [
        line.removeprefix("RESULT ")
        for line in out.stdout.splitlines()
        if line.startswith("RESULT ")
    ]
    assert len(lines) == 1, out.stdout
    return lines[0]


@pytest.fixture(scope="module")
def film_import_signature_counts():
    """Return JIT signature counts right after importing ``ross.bearings.film``."""
    code = (
        "import ross.bearings.film, ross.bearings.film.lubricant as m, "
        "ross.bearings.film._kernels as k, ross.bearings.film.energy as e;"
        "lub = len(m.exponential_viscosity_jit.signatures);"
        "fe = sum(len(getattr(k, n).signatures) for n in "
        "('assemble_band', 'assemble_vector', 'apply_elements', 'band_matvec', "
        "'restrict_band', 'gauss_values', 'projected_sor'));"
        "en = sum(len(getattr(e, n).signatures) for n in "
        "('_assemble_station', '_assemble_station_rhs', '_compute_wall_heat'));"
        "print('RESULT', lub, fe, en)"
    )
    lub, fe, en = (int(v) for v in _result_line(code).split())
    return {"lubricant": lub, "fe_kernels": fe, "energy": en}


def test_importing_the_core_compiles_nothing(film_import_signature_counts):
    assert film_import_signature_counts["lubricant"] == 0
    assert film_import_signature_counts["energy"] == 0


def test_importing_ross_does_not_load_the_core():
    code = (
        "import sys, ross;"
        "print('RESULT', any(m.startswith('ross.bearings.film') for m in sys.modules))"
    )
    assert _result_line(code) == "False"


def test_turbulence_constants_are_the_journal_values():
    """The journal engine uses the film-core constants, at the values it had."""
    from ross.bearings.film import turbulence
    from ross.bearings.fluid_film import thermal as journal_thermal
    from ross.bearings.fluid_film_bearing import FluidFilmBearing

    class _Stub:
        lubricant_properties = {}
        initial_position = (0.0, 0.0)
        probes = []
        excitation_ratio = 1.0

        def __getattr__(self, name):
            return 0

    inputs = FluidFilmBearing._engine_inputs(_Stub(), 100.0)
    assert inputs["reichardt_kappa"] == turbulence.REICHARDT_KAPPA == 0.4
    assert inputs["reichardt_delta"] == turbulence.REICHARDT_DELTA == 8.8
    assert journal_thermal.PR_TURB == turbulence.TURBULENT_PRANDTL == 0.769


def _journal_carryover_mixing(n, operating_type, q_in, q_c, t_sump, t_out):
    """Pad inlet temperatures as the journal engine computed them before the film core."""
    t_in = np.zeros(n)
    for p in range(n):
        u = n - 1 if p == 0 else p - 1
        if q_c[u] > q_in[p]:
            t_in[p] = t_out[u]
        else:
            t_in[p] = (q_c[u] * t_out[u] + (q_in[p] - q_c[u]) * t_sump) / q_in[p]
    if operating_type in ("axial_flow", "oil_ring_lubricated"):
        t_in[:] = t_sump
    return t_in


@pytest.mark.parametrize(
    "operating_type", ["regular_flooded", "axial_flow", "oil_ring_lubricated"]
)
def test_carryover_mixing_matches_the_journal_rule(operating_type):
    """film.mixing reproduces the journal hot-oil rule; the weights are its form."""
    from ross.bearings.film import mixing
    from ross.bearings.fluid_film import thd

    assert thd.temp_mixing_carryover is mixing.temp_mixing_carryover
    assert mixing.upstream_pads(3).tolist() == [2, 0, 1]
    rng = np.random.default_rng(3)
    lam, t_f = 0.8, 315.0
    for n in (1, 2, 5):
        q_in = rng.uniform(1.0, 2.0, n)
        q_tr = rng.uniform(0.5, 2.6, n)  # some carry-overs above the inflow
        q_c = lam * q_tr
        t_out = rng.uniform(330.0, 360.0, n)
        t_in = mixing.temp_mixing_carryover(
            n, operating_type, q_in, q_c, t_f, t_out, np.zeros(n)
        )
        # same arithmetic: bit-identical
        assert np.array_equal(
            t_in, _journal_carryover_mixing(n, operating_type, q_in, q_c, t_f, t_out)
        )
        w = mixing.carryover_weights(q_in, q_c)
        assert np.all((w > 0.0) & (w <= 1.0))
        assert_allclose(mixing.carryover_flows(q_in, q_c), w * q_in, rtol=1e-14)
        if operating_type == "regular_flooded":
            up = mixing.upstream_pads(n)
            assert_allclose(t_in, w * t_out[up] + (1.0 - w) * t_f, rtol=1e-14)
    # no inflow: no hot oil
    assert mixing.carryover_weights([0.0, 1.0], [1.0, 1.0]).tolist() == [0.0, 1.0]


import warnings  # noqa: E402

from ross.bearings.film import (  # noqa: E402
    ReynoldsProblem,
    StructuredMesh,
    Tolerances,
    _kernels,
    damped_newton,
    frozen,
    generalized_forces,
    graded_nodes,
    perturbation,
    projected_sor,
)
from ross.bearings.film.condense import frozen_partial  # noqa: E402
from ross.bearings.film.mesh import _force_lines  # noqa: E402

RI, RO, BETA = 57.15e-3, 114.3e-3, np.deg2rad(50.0)
RP, THP = 0.5 * (RI + RO), 0.6 * np.deg2rad(50.0)
MU, OMEGA = 0.0396, 3000 * np.pi / 30


def dense(band):
    """Dense symmetric matrix from lower band storage."""
    n, w = band.shape
    A = np.zeros((n, n))
    for d in range(w):
        idx = np.arange(n - d)
        A[idx + d, idx] = band[: n - d, d]
        A[idx, idx + d] = band[: n - d, d]
    return A


@pytest.fixture(scope="module")
def pad_mesh():
    mesh = StructuredMesh.sector(RI, RO, BETA, 17, 21, grading=0.5)
    Phi = mesh.basis((RP, THP))
    return mesh, Phi, mesh.load_vectors(Phi)


CAVITATION_CASES = {
    # crowned tilting pad: converging, then diverging toward the trailing edge
    "crowned": lambda x, y: 30e-6 - 3e-4 * x + 25e-6 * (x / (0.5 * RP * BETA)) ** 2,
    # land with an interior minimum and a radial (misalignment) slope
    "misaligned": lambda x, y: 40e-6 + 4e-4 * np.abs(x - 0.2 * RP * BETA) + 1e-4 * y,
    # diverging-converging pad
    "diverging_converging": lambda x, y: 40e-6 + 2.5e-4 * np.abs(x + 0.1 * RP * BETA),
}


def test_mesh_band_ordering_and_edges():
    mesh = StructuredMesh.sector(RI, RO, BETA, 5, 9)
    assert mesh.half_bandwidth == 5 + 1  # radial direction is shorter -> fastest
    # radial index runs fastest
    assert mesh.node_index[1, 0] - mesh.node_index[0, 0] == 1
    wide = StructuredMesh.sector(RI, RO, BETA, 9, 5)
    assert wide.half_bandwidth == 5 + 1
    assert wide.node_index[0, 1] - wide.node_index[0, 0] == 1
    # every element couples nodes within the half-bandwidth
    for m in (mesh, wide):
        spread = m.conn.max(axis=1) - m.conn.min(axis=1)
        assert spread.max() == m.half_bandwidth
        assert m.edges["inner"].sum() == m.n2 and m.edges["leading"].sum() == m.n1
        assert_allclose(m.s1_nodes[m.edges["outer"]], RO)
        assert_allclose(m.s2_nodes[m.edges["trailing"]], BETA)
        assert np.array_equal(m.from_grid(m.to_grid(m.s2_nodes)), m.s2_nodes)
    with pytest.raises(ValueError):
        mesh.conn[0, 0] = 1  # immutable


def test_mesh_area_mass_and_load_vectors():
    for quadrature in ("gauss", "centroid"):
        mesh = StructuredMesh.sector(
            RI, RO, BETA, 9, 11, grading=0.5, quadrature=quadrature
        )
        exact = 0.5 * (RO**2 - RI**2) * BETA
        assert_allclose(mesh.area, exact, rtol=1e-13)
        M = dense(mesh.mass_band)
        assert np.all(np.linalg.eigvalsh(M) > 0)
        S = mesh.load_vectors(mesh.basis((RP, THP)))
        assert_allclose(S, M @ mesh.basis((RP, THP)), rtol=1e-13, atol=1e-18)
        assert_allclose(S[:, 0].sum(), exact, rtol=1e-13)


def test_mesh_grading_and_forced_lines():
    x = graded_nodes(0.0, 1.0, 21, 0.5, "end")
    assert np.all(np.diff(x) > 0) and np.diff(x)[-1] < np.diff(x)[0]
    r = graded_nodes(0.0, 1.0, 17, 0.5, "both")
    assert np.diff(r)[0] < np.diff(r)[8] and np.diff(r)[-1] < np.diff(r)[8]
    mesh = StructuredMesh.sector(
        RI, RO, BETA, 9, 11, grading=0.5, forced_radii=[RP], forced_angles=[THP]
    )
    assert np.min(np.abs(mesh.s1 - RP)) == 0.0 and np.min(np.abs(mesh.s2 - THP)) == 0.0
    with pytest.raises(ValueError):
        _force_lines([0.0, 0.5, 1.0], [0.2, 0.3])  # one interior line, two forced
    with pytest.raises(ValueError):
        StructuredMesh([0.0, 1.0], [0.0, 1.0])  # zero radius in polar
    with pytest.raises(ValueError):
        StructuredMesh([1.0, 2.0], [0.0, 1.0], coordinates="spherical")


def _infinite_slider(n_theta):
    mu, U, L, h1, h2, R0, width = 0.03, 10.0, 0.05, 100e-6, 50e-6, 100.0, 2e-3
    mesh = StructuredMesh(
        np.linspace(R0 - width / 2, R0 + width / 2, 3),
        np.linspace(0.0, L / R0, n_theta),
    )
    problem = ReynoldsProblem(mesh, U / R0, boundary={"inner": None, "outer": None})
    h = h1 + (h2 - h1) * mesh.s2_nodes / (L / R0)
    sol = problem.solve(h, mu)
    Phi = np.column_stack([np.ones(mesh.n_nodes), mesh.s1_nodes * mesh.s2_nodes])
    Q = generalized_forces(mesh.load_vectors(Phi), sol.p)
    return Q[0] / width, Q[1] / Q[0] / L


def test_V1_infinite_slider():
    mu, U, L, h1, h2 = 0.03, 10.0, 0.05, 100e-6, 50e-6
    K = h1 / h2 - 1
    W_exact = 6 * mu * U * L**2 / (h2**2 * K**2) * (np.log(1 + K) - 2 * K / (2 + K))
    assert_allclose(W_exact, 4.766493e4, rtol=1e-6)
    xcp_exact = 0.568688
    results = {n: _infinite_slider(n) for n in (21, 41, 81)}
    W41, x41 = results[41]
    assert abs(W41 / W_exact - 1) < 5e-3
    assert abs(x41 / xcp_exact - 1) < 5e-3
    eW = [abs(results[n][0] / W_exact - 1) for n in (21, 41, 81)]
    ex = [abs(results[n][1] - xcp_exact) for n in (21, 41, 81)]
    for e in (eW, ex):
        orders = np.log2(np.array(e[:-1]) / np.array(e[1:]))
        assert np.all((orders > 1.9) & (orders < 2.1)), orders


def test_V2_square_slider():
    mesh = StructuredMesh.rectangle(1.0, 1.0, 41, 41)  # L = B = 1, h2 = 1, mu = U = 1
    problem = ReynoldsProblem(mesh, 1.0)
    sol = problem.solve(2.0 - mesh.s2_nodes, 1.0)
    assert not sol.cavitated.any()
    W = generalized_forces(mesh.load_vectors(np.ones((mesh.n_nodes, 1))), sol.p)[0]
    assert abs(W / 0.069276 - 1) < 5e-3


def _mms_error(n, quadrature, grading):
    ri, ro, beta = 0.05, 0.1, np.deg2rad(50.0)
    rp, thp = 0.075, 0.6 * beta
    mu, omega = 0.03, 300.0
    h0, a, b = 60e-6, -2e-4, 5e-5
    P0, P1 = 1e6, 1e5

    def film(r, t):
        return h0 + a * r * np.sin(t - thp) + b * (r * np.cos(t - thp) - rp)

    def exact(r, t):
        return P0 * np.sin(np.pi * (r - ri) / (ro - ri)) * np.sin(np.pi * t / beta) + P1

    def squeeze(r, t):
        # hdot that makes `exact` the solution: div(k grad p) = (omega/2) dh/dtheta + hdot
        kr, kt = np.pi / (ro - ri), np.pi / beta
        sr, cr = np.sin(kr * (r - ri)), np.cos(kr * (r - ri))
        st, ct = np.sin(kt * t), np.cos(kt * t)
        p_r, p_rr = P0 * kr * cr * st, -P0 * kr**2 * sr * st
        p_t, p_tt = P0 * kt * sr * ct, -P0 * kt**2 * sr * st
        h = film(r, t)
        h_r = a * np.sin(t - thp) + b * np.cos(t - thp)
        h_t = a * r * np.cos(t - thp) - b * r * np.sin(t - thp)
        k = h**3 / (12 * mu)
        k_r, k_t = 3 * h**2 * h_r / (12 * mu), 3 * h**2 * h_t / (12 * mu)
        div = k * (p_rr + p_r / r + p_tt / r**2) + k_r * p_r + k_t * p_t / r**2
        return div - 0.5 * omega * h_t

    mesh = StructuredMesh.sector(
        ri, ro, beta, n, n, grading=grading, quadrature=quadrature
    )
    bc = dict.fromkeys(("inner", "outer", "leading", "trailing"), P1)
    problem = ReynoldsProblem(mesh, omega, boundary=bc, cavitation_pressure=None)
    sol = problem.solve(
        film(mesh.s1_nodes, mesh.s2_nodes),
        mu,
        hdot=squeeze(mesh.s1_gauss, mesh.s2_gauss),
    )
    pe = exact(mesh.s1_nodes, mesh.s2_nodes) - P1
    err = sol.p - P1 - pe
    return np.sqrt(err @ mesh.mass_matvec(err) / (pe @ mesh.mass_matvec(pe)))


@pytest.mark.parametrize("quadrature", ["gauss", "centroid"])
@pytest.mark.parametrize("grading", [0.0, 0.5])
def test_V3_manufactured_solution_order(quadrature, grading):
    e = np.array([_mms_error(n, quadrature, grading) for n in (11, 21, 41)])
    orders = np.log2(e[:-1] / e[1:])
    assert np.all(np.abs(orders - 2.0) < 0.1), orders
    assert e[-1] < 1e-3


@pytest.mark.parametrize(
    "film",
    [
        ("tilted", lambda Phi: Phi @ np.array([40e-6, -3e-4, 2e-5])),
        ("crowned", lambda Phi: CAVITATION_CASES["crowned"](Phi[:, 1], Phi[:, 2])),
    ],
    ids=["tilted", "crowned_cavitating"],
)
def test_V4_stiffness_matches_central_differences(pad_mesh, film):
    mesh, Phi, S = pad_mesh
    name, hfun = film
    problem = ReynoldsProblem(mesh, OMEGA)
    h0 = hfun(Phi)
    sol = problem.solve(h0, MU)
    assert sol.converged
    if name == "crowned":
        assert sol.cavitated.sum() > 10
    K3 = perturbation(problem, sol, Phi, S).stiffness
    steps = [h0.mean() * 1e-5, 1e-8, 1e-8]
    Kfd = np.zeros((3, 3))
    for j, d in enumerate(steps):
        e = np.zeros(3)
        e[j] = d
        sp = problem.solve(h0 + Phi @ e, MU, initial_cavitated=sol.cavitated)
        sm = problem.solve(h0 - Phi @ e, MU, initial_cavitated=sol.cavitated)
        # the active set must not change across the difference stencil
        assert np.array_equal(sp.cavitated, sol.cavitated)
        assert np.array_equal(sm.cavitated, sol.cavitated)
        Kfd[:, j] = -(generalized_forces(S, sp.p) - generalized_forces(S, sm.p)) / (
            2 * d
        )
    assert np.all(np.abs(K3 - Kfd) <= 1e-7 * np.abs(Kfd)), np.abs(K3 - Kfd) / np.abs(
        Kfd
    )


def test_V4_newton_pad_equilibrium_is_quadratic(pad_mesh):
    mesh, Phi, S = pad_mesh
    problem = ReynoldsProblem(mesh, OMEGA)
    W = 2e6 * mesh.area

    def fun(c):
        sol = problem.solve(Phi @ c, MU)
        pert = perturbation(problem, sol, Phi, S)
        return generalized_forces(S, sol.p) - [W, 0.0, 0.0], pert.jacobian, sol

    def admissible(c_new, c_old):
        return (Phi @ c_new).min() > 0.2 * (Phi @ c_old).min() and abs(
            c_new[0] - c_old[0]
        ) < 0.5 * c_old[0]

    scale = [W, W * RP * BETA, W * RP * BETA]
    res = damped_newton(fun, [50e-6, -2e-4, 0.0], scale, admissible, rtol=1e-10)
    rec = res.record
    assert rec.converged and rec.iterations <= 8
    hist = np.array(rec.residual_history)
    assert hist[-1] < 1e-10
    # quadratic tail: e_{k+1} <= C e_k^2 with a moderate constant
    assert hist[-1] < 10 * hist[-2] ** 2
    # pitch converging, centre of pressure at the pivot
    assert res.x[1] < 0 and res.x[0] > 0


@pytest.mark.parametrize("case", ["tilted", "crowned"])
def test_V5_damping_symmetry_and_complex_perturbation(pad_mesh, case):
    mesh, Phi, S = pad_mesh
    problem = ReynoldsProblem(mesh, OMEGA)
    if case == "tilted":
        h = Phi @ np.array([40e-6, -3e-4, 2e-5])
    else:
        h = CAVITATION_CASES["crowned"](Phi[:, 1], Phi[:, 2])
    sol = problem.solve(h, MU)
    pert = perturbation(problem, sol, Phi, S)
    C3 = pert.damping
    assert np.abs(C3 - C3.T).max() <= 1e-10 * np.abs(C3).max()
    assert np.all(np.linalg.eigvalsh(0.5 * (C3 + C3.T)) > 0)

    # complex perturbation c_j = eps exp(i w t): one complex solve of the restricted
    # system per frequency, right-hand side b_j + i w m_j assembled densely here
    coef = sol.coefficients
    free = sol.inactive
    A = dense(sol.band)[np.ix_(free, free)]
    rhs_k = np.zeros((mesh.n_nodes, 3))
    for j in range(3):
        phi_g = mesh.to_gauss(np.ascontiguousarray(Phi[:, j]), coefficient=True)
        dA = dense(
            _kernels.assemble_band(
                mesh.conn,
                mesh.stiffness_kernel,
                coef.dflow_dh * phi_g,
                mesh.half_bandwidth,
                mesh.n_nodes,
            )
        )
        df = OMEGA * _kernels.assemble_vector(
            mesh.conn, mesh.couette_kernel, coef.dcouette_dh * phi_g, mesh.n_nodes
        )
        rhs_k[:, j] = df - dA @ sol.p
    for w in (0.0, 0.3 * OMEGA, OMEGA, 10 * OMEGA):
        dp = np.linalg.solve(A.astype(complex), rhs_k[free] - 1j * w * S[free])
        Z = -S[free].T @ dp
        Z_split = pert.stiffness + 1j * w * pert.damping
        assert np.abs(Z - Z_split).max() <= 1e-12 * np.abs(Z_split).max()


@pytest.mark.parametrize("case", sorted(CAVITATION_CASES))
@pytest.mark.parametrize("p_cav", [0.0, -2e4])
def test_V8_active_set_matches_projected_sor(pad_mesh, case, p_cav):
    mesh, Phi, S = pad_mesh
    problem = ReynoldsProblem(mesh, OMEGA, cavitation_pressure=p_cav)
    h = CAVITATION_CASES[case](Phi[:, 1], Phi[:, 2])
    sol = problem.solve(h, MU)
    assert sol.converged and sol.iterations <= 10
    assert sol.cavitated.mean() > 0.05
    p_ref, sweeps = projected_sor(
        sol.band,
        sol.rhs,
        problem.dirichlet,
        problem.dirichlet_values,
        p_cav,
        1.85,
        1e-15,
        200_000,
    )
    assert np.abs(sol.p - p_ref).max() <= 1e-10 * np.abs(sol.p).max()
    # complementarity
    assert np.all(sol.p[~problem.dirichlet] >= p_cav - 1e-12 * np.abs(sol.p).max())
    assert np.all(sol.multiplier[sol.cavitated] >= 0.0)
    assert_allclose(sol.p[sol.cavitated], p_cav)
    # warm start from the previous active set: one or two factorisations
    warm = problem.solve(1.01 * h, MU, initial_cavitated=sol.cavitated)
    assert warm.converged and warm.iterations <= 2


def test_reynolds_boundaries_and_reference_pressure(pad_mesh):
    mesh, Phi, S = pad_mesh
    p_amb = 1e5
    bc = {"inner": p_amb, "outer": p_amb, "leading": p_amb, "trailing": p_amb}
    problem = ReynoldsProblem(mesh, 0.0, boundary=bc)
    sol = problem.solve(Phi @ np.array([40e-6, -1e-4, 0.0]), MU)
    assert_allclose(sol.p, p_amb, rtol=1e-12)
    # ambient pressure carries no load (B14)
    assert np.abs(generalized_forces(S, sol.p, p_amb)).max() < 1e-12 * p_amb * mesh.area
    # Dirichlet values are honoured
    problem = ReynoldsProblem(
        mesh, OMEGA, boundary={"leading": 2e5}, cavitation_pressure=0.0
    )
    sol = problem.solve(Phi @ np.array([40e-6, -3e-4, 0.0]), MU)
    assert_allclose(sol.p[mesh.edges["leading"]], 2e5)
    assert_allclose(sol.p[mesh.edges["inner"] & ~mesh.edges["leading"]], 0.0, atol=1e-9)
    with pytest.raises(ValueError, match="cavitation_pressure"):
        ReynoldsProblem(mesh, OMEGA, cavitation_pressure=1.0)
    with pytest.raises(ValueError, match="Dirichlet"):
        ReynoldsProblem(
            mesh,
            OMEGA,
            boundary=dict.fromkeys(("inner", "outer", "leading", "trailing")),
        )
    with pytest.raises(ValueError, match="unknown edges"):
        ReynoldsProblem(mesh, OMEGA, boundary={"top": 0.0})
    with pytest.raises(ValueError, match="film thickness"):
        ReynoldsProblem(mesh, OMEGA).solve(Phi @ np.array([1e-6, -3e-4, 0.0]), MU)


def test_lcp_iteration_cap_is_recorded(pad_mesh):
    mesh, Phi, S = pad_mesh
    problem = ReynoldsProblem(mesh, OMEGA, max_iterations=1)
    sol = problem.solve(
        CAVITATION_CASES["diverging_converging"](Phi[:, 1], Phi[:, 2]), MU
    )
    assert not sol.converged and sol.record.reason == "max_iterations"
    assert sol.iterations == 1


def test_frozen_and_frozen_partial_condensation():
    K = np.array([[2.0, -2.0, 0.0], [-2.0, 3.0, 0.5], [0.0, 0.5, 1.0]])
    C = np.array([[4.0, -1.0, 0.0], [-1.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    Kf, Cf = frozen([K, 2 * K], [C, C], 1)
    assert_allclose(Kf, [[6.0]])
    assert_allclose(Cf, [[8.0]])
    Kp, Cp = frozen_partial([K], [np.zeros((3, 3))], None, 1, [2], 0.0)
    assert_allclose(Kp, [[2.0 / 3.0]], rtol=1e-12)
    assert_allclose(Cp, [[0.0]], atol=1e-15)
    with pytest.raises(ValueError, match="smaller than n_u"):
        frozen_partial([K], [C], None, 2, [1], 0.0)


def test_importing_fe_kernels_compiles_nothing(film_import_signature_counts):
    assert film_import_signature_counts["fe_kernels"] == 0


def test_damped_newton_cap_nan_and_warning():
    def fun(x):  # no real root: x^2 + 1 = 0
        return np.array([x[0] ** 2 + 1.0]), np.array([[2.0 * x[0]]]), None

    with pytest.warns(ConvergenceWarning):
        res = damped_newton(fun, [1.0], [1.0], max_iterations=5)
    assert not res.record.converged
    assert res.record.reason in ("line_search", "singular_jacobian")

    def double_root(x):  # x^2 = 0: Newton converges only linearly
        return np.array([x[0] ** 2]), np.array([[2.0 * x[0]]]), None

    with pytest.warns(ConvergenceWarning, match="newton stopped after 5"):
        res = damped_newton(double_root, [1.0], [1.0], max_iterations=5)
    assert res.record.reason == "max_iterations" and res.record.iterations == 5
    assert len(res.record.residual_history) == 6

    def nan_fun(x):
        return np.array([np.nan]), np.array([[1.0]]), None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = damped_newton(nan_fun, [1.0], [1.0])
    assert res.record.reason == "nan" and not res.record.converged

    rec = ConvergenceRecord("x", 3, [1.0, 0.5], False, "max_iterations")
    with pytest.warns(ConvergenceWarning, match="x stopped after 3"):
        rec.warn()
    assert issubclass(ConvergenceWarning, RuntimeWarning)
    tol = Tolerances()
    assert tol.newton_rtol == 1e-8 and tol.newton_max_iterations == 50
    assert tol.thermal_atol == 0.01 and tol.newton_max_halvings == 8
    with pytest.raises(ValueError):
        Tolerances(newton_rtol=0.0)


from ross.bearings.film import columns as film_columns  # noqa: E402
from ross.bearings.film.reynolds import laminar_coefficients  # noqa: E402


@pytest.mark.parametrize("n_points", [4, 8, 32])
def test_turbulence_column_uniform_viscosity_is_laminar(n_points):
    """A uniform viscosity reproduces h^3/(12 mu), h/2 and mu U/h to 1e-12."""
    eta, w = film_columns.column_points(n_points)
    for h, mu, U in [(1e-4, 0.02, 10.0), (37e-6, 0.0039, 55.0), (2e-3, 1.3, 0.1)]:
        F0, F1, F2 = film_columns.column_integrals(h, eta, w, np.full(eta.shape, mu))
        assert_allclose(F2, h**3 / (12.0 * mu), rtol=1e-12)
        assert_allclose(h - F1 / F0, h / 2.0, rtol=1e-12)
        assert_allclose(F0, h / mu, rtol=1e-12)
        G = (3e8, -7e8)  # (across, along) the motion, Pa/m
        pad, collar = film_columns.wall_shear(h, F0, F1, U, *G)
        assert_allclose(pad, [-G[0] * h / 2, mu * U / h - G[1] * h / 2], rtol=1e-12)
        assert_allclose(collar, [G[0] * h / 2, mu * U / h + G[1] * h / 2], rtol=1e-12)
        # pure Couette: mu U / h on both walls
        pad, collar = film_columns.wall_shear(h, F0, F1, U, 0.0, 0.0)
        assert_allclose([pad[1], collar[1]], [mu * U / h] * 2, rtol=1e-12)
    # the laminar closed form of a column below re_laminar
    col = film_columns.solve_column(300.0, (4.0, 1.0), blend=0.0)
    assert (col["g0"], col["couette"], col["g2"]) == (1.0, 0.5, 1.0)


def test_turbulence_column_reichardt_hand_values_and_journal_constants():
    from ross.bearings.fluid_film import thermal as journal_thermal
    from ross.bearings.fluid_film_bearing import FluidFilmBearing

    # eps/nu = kappa (y+ - delta tanh(y+/delta)), kappa 0.4, delta 8.8
    hand = {
        0.0: 0.0,
        1.0: 0.4 * (1.0 - 8.8 * 0.11314973979462131),  # tanh(1/8.8)
        8.8: 0.8391885710357079,  # 3.52 (1 - tanh 1)
        30.0: 0.4 * (30.0 - 8.8 * 0.997814974429232),  # tanh(30/8.8)
        100.0: 0.4 * (100.0 - 8.8 * 0.9999999997304118),  # tanh(100/8.8)
    }
    for y, value in hand.items():
        assert_allclose(film_columns.reichardt(y), value, rtol=1e-12, atol=1e-15)
    # near the wall eps/nu ~ kappa y+^3 / (3 delta^2)
    assert_allclose(film_columns.reichardt(1e-3), 0.4 * 1e-9 / (3 * 8.8**2), rtol=1e-6)
    # far from the wall the log-law slope kappa
    assert_allclose(
        film_columns.reichardt(201.0) - film_columns.reichardt(200.0), 0.4, rtol=1e-12
    )

    # the journal engine passes the shared constants to its kernels
    # (FluidFilmBearing._engine_inputs) and uses the shared Prandtl number
    class _Stub:
        lubricant_properties = {}
        initial_position = (0.0, 0.0)
        probes = []
        excitation_ratio = 1.0

        def __getattr__(self, name):
            return 0

    inputs = FluidFilmBearing._engine_inputs(_Stub(), 100.0)
    assert inputs["reichardt_kappa"] == film_columns.REICHARDT_KAPPA == 0.4
    assert inputs["reichardt_delta"] == film_columns.REICHARDT_DELTA == 8.8
    assert journal_thermal.PR_TURB == film_columns.TURBULENT_PRANDTL


def test_turbulence_column_re_laminar_is_laminar():
    """B15: a node at Re == re_laminar is laminar (same code path, exact)."""
    assert film_columns.blend_factor(500.0, 500.0, 1000.0) == 0.0
    assert film_columns.blend_factor(500.0 * (1 + 1e-15), 500.0, 1000.0) > 0.0
    assert film_columns.blend_factor(1000.0, 500.0, 1000.0) == 1.0
    with pytest.raises(ValueError, match="re_laminar"):
        film_columns.blend_factor(1.0, 1000.0, 500.0)
    mesh = StructuredMesh.sector(0.1, 0.2, 0.8, 9, 11)
    rho, mu, omega = 860.0, 0.004, 400.0
    # film that puts the largest Re exactly at re_laminar
    h = np.full(mesh.n_nodes, 60e-6) * (1.0 + 0.3 * np.sin(mesh.s2_nodes))
    p = (
        1e6
        * np.sin(np.pi * (mesh.s1_nodes - 0.1) / 0.1)
        * np.sin(np.pi * mesh.s2_nodes / 0.8)
    )
    re = rho * (omega * mesh.s1_nodes) * h / mu
    film = film_columns.turbulent_film(
        mesh, h, p, mu, rho, omega, re.max(), 2 * re.max()
    )
    assert film.is_laminar and film.converged
    lam = laminar_coefficients(mesh, h, mu)
    tur = film.coefficients(mesh, h)
    for name in ("h", "flow", "couette", "dflow_dh", "dcouette_dh", "F0"):
        assert np.array_equal(getattr(tur, name), getattr(lam, name)), name
    # just below: the node at the maximum is turbulent, the others laminar
    film = film_columns.turbulent_film(
        mesh, h, p, mu, rho, omega, re.max() * (1 - 1e-12), 2 * re.max()
    )
    assert film.turbulent.sum() >= 1 and film.turbulent[np.argmax(re)]
    lam_nodes = ~film.turbulent
    assert np.all(film.g2[lam_nodes] == 1.0) and np.all(film.couette[lam_nodes] == 0.5)


def test_turbulence_column_frozen_derivatives_match_central_differences(pad_mesh):
    """dF2/dh = 3 F2/h and d(h - F1/F0)/dh = (h - F1/F0)/h at frozen mu_e(y/h)."""
    eta, w = film_columns.column_points()
    rng = np.random.default_rng(6)
    for _ in range(5):
        mu_e = 0.01 * (1.0 + 30.0 * rng.random(eta.size))  # any frozen profile in y/h
        h, d = 80e-6, 80e-6 * 1e-6
        F0, F1, F2 = film_columns.column_integrals(h, eta, w, mu_e)
        Fp = film_columns.column_integrals(h + d, eta, w, mu_e)
        Fm = film_columns.column_integrals(h - d, eta, w, mu_e)
        assert_allclose((Fp[2] - Fm[2]) / (2 * d), 3 * F2 / h, rtol=1e-7)
        cp = (h + d) - Fp[1] / Fp[0]
        cm = (h - d) - Fm[1] / Fm[0]
        assert_allclose((cp - cm) / (2 * d), (h - F1 / F0) / h, rtol=1e-7)
    # the Gauss-point coefficients of a turbulent film: same derivatives
    mesh, Phi, S = pad_mesh
    h0 = Phi @ np.array([40e-6, -3e-4, 2e-5])
    p = (
        2e6
        * np.sin(np.pi * (mesh.s1_nodes - RI) / (RO - RI))
        * np.sin(np.pi * mesh.s2_nodes / BETA)
    )
    film = film_columns.turbulent_film(mesh, h0, p, 0.004, 860.0, 1500.0, 500.0, 1000.0)
    assert film.turbulent.mean() > 0.5
    c0 = film.coefficients(mesh, h0)
    dh = 1e-6 * h0
    cp, cm = film.coefficients(mesh, h0 + dh), film.coefficients(mesh, h0 - dh)
    dhg = mesh.to_gauss(dh, coefficient=True)
    assert_allclose((cp.flow - cm.flow) / (2 * dhg), c0.dflow_dh, rtol=1e-7)
    assert_allclose((cp.couette - cm.couette) / (2 * dhg), c0.dcouette_dh, rtol=1e-7)


def test_turbulence_column_jacobian_matches_central_differences(pad_mesh):
    """V4 with a turbulent film frozen: -K3 is the exact Jacobian of Q."""
    mesh, Phi, S = pad_mesh
    omega = 1500.0
    problem = ReynoldsProblem(mesh, omega)
    h0 = Phi @ np.array([40e-6, -3e-4, 2e-5])
    sol = problem.solve(h0, 0.004)
    film = film_columns.turbulent_film(
        mesh, h0, sol.p, 0.004, 860.0, omega, 500.0, 1000.0
    )
    assert film.turbulent.mean() > 0.5 and film.converged
    sol = problem.solve(h0, film)
    assert sol.converged
    K3 = perturbation(problem, sol, Phi, S).stiffness
    # the turbulent film carries more load than the laminar one at the same h
    Q_lam = generalized_forces(S, problem.solve(h0, 0.004).p)
    assert generalized_forces(S, sol.p)[0] > 1.05 * Q_lam[0]
    Kfd = np.zeros((3, 3))
    for j, d in enumerate([h0.mean() * 1e-5, 1e-8, 1e-8]):
        e = np.zeros(3)
        e[j] = d
        sp = problem.solve(h0 + Phi @ e, film, initial_cavitated=sol.cavitated)
        sm = problem.solve(h0 - Phi @ e, film, initial_cavitated=sol.cavitated)
        Kfd[:, j] = -(generalized_forces(S, sp.p) - generalized_forces(S, sm.p)) / (
            2 * d
        )
    assert np.all(np.abs(K3 - Kfd) <= 1e-7 * np.abs(Kfd)), np.abs(K3 - Kfd) / np.abs(
        Kfd
    )
    # C3 stays symmetric
    C3 = perturbation(problem, sol, Phi, S).damping
    assert_allclose(C3, C3.T, rtol=1e-12, atol=0)


def test_turbulence_column_is_unique_continuous_and_converges():
    """Columns converge over Re and pressure gradients, without branch jumps."""
    G = np.linspace(-12.0, 12.0, 241)
    for re in (501.0, 1000.0, 5000.0, 20000.0, 1e5):
        cold = [film_columns.solve_column(re, (g, 0.0)) for g in G]
        assert all(c["converged"] for c in cold)
        g0 = np.array([c["g0"] for c in cold])
        g2 = np.array([c["g2"] for c in cold])
        assert np.max(np.abs(np.diff(g0))) < 0.01 and np.max(np.abs(np.diff(g2))) < 0.01
        # symmetric across the film: the Couette thickness stays h/2
        assert_allclose([c["couette"] for c in cold], 0.5, atol=1e-12)
        # turbulence lowers both factors below the laminar 1
        assert np.all(g0 < 1.0) and np.all(g2 < 1.0)
        for gr in (5.0, -50.0, 200.0):
            assert film_columns.solve_column(re, (3.0, gr))["converged"]
    # the Couette factors fall with Re
    couette = [film_columns.solve_column(re) for re in (600.0, 1000.0, 2000.0, 5000.0)]
    assert np.all(np.diff([c["g0"] for c in couette]) < 0)
    assert np.all(np.diff([c["g2"] for c in couette]) < 0)
    # warm and cold starts give the same column on a film (no hysteresis)
    mesh = StructuredMesh.sector(0.1, 0.2, 0.8, 9, 11)
    h = np.full(mesh.n_nodes, 100e-6)
    p = (
        3e6
        * np.sin(np.pi * (mesh.s1_nodes - 0.1) / 0.1)
        * np.sin(np.pi * mesh.s2_nodes / 0.8)
    )
    cold = film_columns.turbulent_film(mesh, h, p, 0.005, 860.0, 600.0, 500.0, 1000.0)
    other = film_columns.turbulent_film(mesh, h, -p, 0.005, 860.0, 600.0, 500.0, 1000.0)
    warm = film_columns.turbulent_film(
        mesh, h, p, 0.005, 860.0, 600.0, 500.0, 1000.0, initial=other
    )
    assert_allclose(warm.state, cold.state, rtol=0, atol=1e-8)


def test_turbulence_column_quadrature_convergence():
    """32 points (16 per side) against 800 points: 1e-4 up to Re = 5000."""
    for re in (600.0, 2000.0, 5000.0):
        for g in (0.0, 4.0, -8.0):
            a = film_columns.solve_column(re, (g, 1.0))
            b = film_columns.solve_column(re, (g, 1.0), n_points=800)
            assert_allclose([a["g0"], a["g2"]], [b["g0"], b["g2"]], rtol=1e-4)


# theta-marched film energy with cross-film resolution.
# The test names contain "march".
from ross.bearings.film import energy as film_energy  # noqa: E402
from ross.bearings.film.energy import WallCondition  # noqa: E402

MARCH_RHO_C = 855.0 * 2090.0
MARCH_K = 0.13


def _couette_mesh(length=0.5, n_length=41):
    mesh = StructuredMesh.rectangle(0.01, length, 3, n_length)
    return mesh, mesh.n_nodes


@pytest.mark.parametrize("n_points, grading", [(5, 0.0), (21, 0.5), (41, 0.8)])
def test_march_couette_wall_temperatures_analytic(n_points, grading):
    """Plane Couette film, walls at fixed temperatures: the developed profile is analytic.

    ``T = T0 + (T1 - T0) eta + mu U^2/(2 k) eta (1 - eta)`` (constant mu, k),
    reached from a uniform inlet temperature; the vertex finite volumes are
    exact for this quadratic, so the march reproduces it far below the 1e-3
    of the spec; the wall heat fluxes are ``-/+ k dT/dy`` of the profile.
    """
    mesh, n = _couette_mesh()
    h, U, mu, T0, T1 = 50e-6, 1.0, 0.03, 313.15, 333.15
    eta = film_energy.cross_film_points(n_points, grading)
    film = film_energy.solve_marched(
        mesh,
        np.full(n, h),
        np.zeros(n),
        U,
        mu,
        MARCH_RHO_C,
        MARCH_K,
        320.0,
        eta=eta,
        pad=WallCondition.temperature(T0),
        collar=WallCondition.temperature(T1),
    )
    exact = T0 + (T1 - T0) * eta + mu * U**2 / (2 * MARCH_K) * eta * (1 - eta)
    span = exact.max() - exact.min()
    outlet = mesh.edges["trailing"]
    assert np.abs(film.temperature[outlet] - exact).max() < 1e-3 * span
    assert (
        np.abs(film.temperature[outlet] - exact).max() < 1e-8 * span
    )  # observed ~1e-12
    q_pad = -MARCH_K * ((T1 - T0) / h + mu * U**2 / (2 * MARCH_K * h))
    q_col = MARCH_K * ((T1 - T0) / h - mu * U**2 / (2 * MARCH_K * h))
    assert_allclose(film.heat_flux_pad[outlet], q_pad, rtol=1e-6)
    assert_allclose(film.heat_flux_collar[outlet], q_col, rtol=1e-6)
    # the leading-edge inflow carries the inlet temperature, the walls theirs
    lead = mesh.edges["leading"]
    assert_allclose(film.temperature[lead][:, 1:-1], 320.0, rtol=0, atol=0)
    assert_allclose(film.temperature[:, 0], T0, rtol=0, atol=0)
    assert film.record.converged and film.record.iterations == 1


def test_march_couette_flux_and_convection_walls_analytic():
    """Pad heat flux / collar convection: the developed Couette profile is analytic."""
    mesh, n = _couette_mesh(length=1.0, n_length=61)
    h, U, mu = 50e-6, 1.0, 0.03
    q, H, T_ext = 2000.0, 4000.0, 340.0
    film = film_energy.solve_marched(
        mesh,
        np.full(n, h),
        np.zeros(n),
        U,
        mu,
        MARCH_RHO_C,
        MARCH_K,
        330.0,
        pad=WallCondition.flux(q),
        collar=WallCondition.convection(H, T_ext),
    )
    eta = film.eta
    # -k T'(0) = q, k T'(h) = H (T_ext - T(h)), k T'' = -mu U^2/h^2
    S = mu * U**2 / h**2
    T_h = T_ext + (q + S * h) / H  # heat leaves through the collar
    exact = (
        T_h + S / (2 * MARCH_K) * (h**2 - (eta * h) ** 2) + q / MARCH_K * (h - eta * h)
    )
    outlet = mesh.edges["trailing"]
    assert np.abs(film.temperature[outlet] - exact).max() < 1e-6 * (
        exact.max() - exact.min()
    )
    assert_allclose(film.heat_flux_pad, q, rtol=1e-9)
    assert_allclose(film.heat_flux_collar[outlet], -(q + S * h), rtol=1e-6)


def test_march_turbulent_prandtl_in_the_conductivity():
    """``k_e = k + c_p mu_t / Pr_t`` and ``mu_e = mu + mu_t`` in a turbulent Couette film."""
    mesh, n = _couette_mesh()
    h, U, mu, mu_t, cp = 50e-6, 1.0, 0.03, 0.05, 2090.0
    T0, T1 = 313.15, 323.15
    film = film_energy.solve_marched(
        mesh,
        np.full(n, h),
        np.zeros(n),
        U,
        mu,
        MARCH_RHO_C,
        MARCH_K,
        318.0,
        pad=WallCondition.temperature(T0),
        collar=WallCondition.temperature(T1),
        eddy_viscosity=mu_t,
        specific_heat=cp,
    )
    k_e = MARCH_K + cp * mu_t / film_columns.TURBULENT_PRANDTL
    assert film_columns.TURBULENT_PRANDTL == 0.769
    assert_allclose(film.conductivity, k_e, rtol=1e-15)
    eta = film.eta
    exact = T0 + (T1 - T0) * eta + (mu + mu_t) * U**2 / (2 * k_e) * eta * (1 - eta)
    outlet = mesh.edges["trailing"]
    assert np.abs(film.temperature[outlet] - exact).max() < 1e-8 * (exact.max() - T0)
    # the eddy viscosity enters the velocity profile and the dissipation
    assert_allclose(film.flow.dissipation, (mu + mu_t) * U**2 / h**2, rtol=1e-12)
    with pytest.raises(ValueError, match="specific_heat"):
        film_energy.solve_marched(
            mesh,
            np.full(n, h),
            np.zeros(n),
            U,
            mu,
            MARCH_RHO_C,
            MARCH_K,
            318.0,
            eddy_viscosity=mu_t,
        )


def test_march_cross_film_profiles_and_integrals(pad_mesh):
    """Velocity profiles of a cross-film viscosity: integrals exact, fluxes consistent.

    With the fluidity linear between the points, ``F0``, ``F1``, ``F2`` and the
    cell fluxes are exact; the flow per unit width equals
    ``-F2 grad p + U (h - F1/F0)`` and the velocity meets no slip on both walls.
    """
    mesh, Phi, _ = pad_mesh
    h = Phi @ np.array([40e-6, -3e-4, 1e-5])
    p = (
        4e6
        * np.sin(np.pi * (mesh.s1_nodes - RI) / (RO - RI))
        * np.sin(np.pi * mesh.s2_nodes / BETA)
    )
    eta = film_energy.cross_film_points(15, 0.6)
    mu = MU * np.exp(-1.5 * eta)[None, :] * (1.0 + 0.2 * mesh.s1_nodes[:, None] / RO)
    flow = film_energy.cross_film_flow(mesh, h, p, OMEGA, mu, eta)
    # reference integrals of the piecewise-linear fluidity on a fine grid
    fine = np.linspace(0.0, 1.0, 20001)
    k = 123
    f = np.interp(fine, eta, 1.0 / mu[k])
    I0 = np.trapezoid(f, fine)
    I1 = np.trapezoid(fine * f, fine)
    I2 = np.trapezoid(fine**2 * f, fine)
    F0, F1, F2 = flow.integrals[k]
    assert_allclose(
        [F0, F1, F2],
        [h[k] * I0, h[k] ** 2 * I1, h[k] ** 3 * (I2 - I1**2 / I0)],
        rtol=1e-7,
    )
    # flow per unit width
    G = film_energy._grid_gradient(mesh, p, mesh.s1_nodes)
    F = flow.integrals
    U = OMEGA * mesh.s1_nodes
    q_along = -F[:, 2] * G[:, 1] + U * (h - F[:, 1] / F[:, 0])
    q_across = -F[:, 2] * G[:, 0]
    assert_allclose(flow.flux[:, 1], q_along, rtol=1e-11, atol=1e-15)
    assert_allclose(flow.flux[:, 0], q_across, rtol=1e-11, atol=1e-15)
    assert_allclose(flow.cell_flux.sum(axis=1), flow.flux, rtol=1e-12, atol=1e-18)
    assert_allclose(flow.velocity[:, 0, :], 0.0, atol=0)
    assert_allclose(flow.velocity[:, -1, 1], U, rtol=1e-12)
    # uniform viscosity: the laminar coefficients and the parabolic profile
    lam = film_energy.cross_film_flow(mesh, h, p, OMEGA, MU, eta)
    assert_allclose(lam.integrals[:, 2], h**3 / (12 * MU), rtol=1e-12)
    assert_allclose(lam.integrals[:, 1] / lam.integrals[:, 0], h / 2, rtol=1e-12)
    u_exact = G[:, 1:2] * h[:, None] ** 2 * (eta**2 - eta) / (2 * MU) + U[:, None] * eta
    assert_allclose(lam.velocity[:, :, 1], u_exact, rtol=1e-10, atol=1e-12 * U.max())


def test_march_eddy_viscosity_profile_reproduces_the_turbulent_columns(pad_mesh):
    """M6 columns evaluated on the march points give the same ``F0``, ``F2`` (2nd order)."""
    mesh, Phi, _ = pad_mesh
    h = Phi @ np.array([40e-6, -3e-4, 0.0])
    mu, rho, omega = 0.004, 860.0, 1500.0
    problem = ReynoldsProblem(mesh, omega)
    film = film_columns.TurbulentFilm.laminar(mu, mesh.n_nodes)
    for _ in range(30):
        sol = problem.solve(h, film)
        new = film_columns.turbulent_film(
            mesh, h, sol.p, mu, rho, omega, 500.0, 1000.0, initial=film
        )
        change = np.abs(new.state - film.state).max()
        film = new
        if change < 1e-10:
            break
    assert film.turbulent.all()
    errors = []
    for n_points in (21, 41):
        eta = film_energy.cross_film_points(n_points, 0.5)
        mu_t = film_columns.eddy_viscosity_profile(
            film, mesh, h, sol.p, rho, omega, 500.0, 1000.0, eta
        )
        assert np.all(mu_t[:, [0, -1]] == 0.0) and np.all(mu_t[:, n_points // 2] > 0.0)
        F = film_energy.cross_film_flow(mesh, h, sol.p, omega, mu + mu_t, eta).integrals
        errors.append(
            max(
                np.abs(F[:, 0] / (film.g0 * h / mu) - 1).max(),
                np.abs(F[:, 2] / (film.g2 * h**3 / (12 * mu)) - 1).max(),
            )
        )
        assert_allclose((h - F[:, 1] / F[:, 0]) / h, film.couette, atol=1e-12)
    assert errors[0] < 5e-3 and errors[1] < 0.3 * errors[0]  # 4.3e-3, 1.1e-3
    # the eddy conductivity flattens the cross-film temperature profile
    eta = film_energy.cross_film_points(21, 0.5)
    mu_t = film_columns.eddy_viscosity_profile(
        film, mesh, h, sol.p, rho, omega, 500.0, 1000.0, eta
    )
    hot = film_energy.solve_marched(
        mesh, h, sol.p, omega, mu + mu_t, rho * 2090.0, MARCH_K, 313.15, eta=eta
    )
    turb = film_energy.solve_marched(
        mesh,
        h,
        sol.p,
        omega,
        mu,
        rho * 2090.0,
        MARCH_K,
        313.15,
        eta=eta,
        eddy_viscosity=mu_t,
        specific_heat=2090.0,
    )
    spread = lambda f: np.max(f.temperature.max(axis=1) - f.temperature.min(axis=1))  # noqa: E731
    assert spread(turb) < 0.1 * spread(hot)
    laminar = film_columns.TurbulentFilm.laminar(mu, mesh.n_nodes)
    assert not film_columns.eddy_viscosity_profile(
        laminar, mesh, h, sol.p, rho, omega, 500.0, 1000.0, eta
    ).any()


@pytest.fixture(scope="module")
def march_case_g():
    """Case G tilted sector pad at an adiabatic laminar film state."""
    from ross.bearings.film import energy

    oil = Lubricant.create(
        {
            "liquid_viscosity1": 0.039,
            "temperature1": 313.15,
            "liquid_viscosity2": 0.0054,
            "temperature2": 373.15,
            "liquid_density": 855.0,
            "liquid_specific_heat": 2090.0,
            "liquid_thermal_conductivity": 0.13,
        }
    )
    mesh = StructuredMesh.sector(RI, RO, BETA, 17, 21, grading=0.5)
    Phi = mesh.basis((RP, THP))
    # Tilted pad film thickness close to Case G adiabatic equilibrium (h_min ~ 19 um)
    h = Phi @ np.array([34.5e-6, -5.2e-4, 9.0e-5])
    speed = 1500.0 * np.pi / 30.0
    t_in = 323.65
    problem = ReynoldsProblem(mesh, speed)
    T5 = np.full(mesh.n_nodes, t_in)
    for _ in range(15):
        mu = oil.viscosity(T5)
        rc = oil.volumetric_heat_capacity(T5)
        sol = problem.solve(h, mu)
        flow = energy.film_flow(problem, sol)
        lead = flow.inflow & mesh.edges["leading"]
        T_new = energy.solve_adiabatic(
            mesh, flow, rc, lead, np.full(mesh.n_nodes, t_in)
        )
        if np.max(np.abs(T_new - T5)) < 1e-8:
            T5 = T_new
            break
        T5 = T_new
    mu = oil.viscosity(T5)
    rc = oil.volumetric_heat_capacity(T5)
    sol = problem.solve(h, mu)
    flow = energy.film_flow(problem, sol)
    return dict(
        mesh=mesh,
        h=h,
        p=sol.p,
        mu=mu,
        rc=rc,
        T5=T5,
        t_in=t_in,
        flow=flow,
        speed=speed,
        power=float(np.sum(flow.dissipation * mesh.gauss_area)),
    )


def test_march_adiabatic_walls_match_film_averaged_case_g(march_case_g):
    """Adiabatic walls: the marched film against the film-averaged adiabatic solution on case G.

    (a) With the cross-film conduction raised 1e4 times the temperature is
    uniform across the film and the film-averaged model is exact: the
    mixing-cup and the cross-film-mean temperatures equal the film-averaged solution within 1 % of the
    rise at every node (observed 0.36 %, 0.12 % at 33 x 41). (b) At the
    physical conductivity the film is 7.4 K hotter at the pad than at the
    collar; the mixing-cup temperature along the motion differs from the film-averaged solution by
    0.82 % of the rise on average and by up to 4.8 % at the outer trailing
    corner, independent of the mesh (side leakage, a Poiseuille profile, carries
    the hotter mid-film oil, which the single film temperature cannot
    represent). Both conserve the energy.
    """
    c = march_case_g
    mesh = c["mesh"]
    rise = c["T5"].max() - c["t_in"]
    args = (mesh, c["h"], c["p"], c["speed"], c["mu"], c["rc"])
    uniform = film_energy.solve_marched(*args, MARCH_K * 1e4, c["t_in"])
    assert (
        np.max(uniform.temperature.max(axis=1) - uniform.temperature.min(axis=1)) < 2e-3
    )
    for T in (uniform.bulk_temperature, uniform.mean_temperature):
        assert np.max(np.abs(T - c["T5"])) < 0.01 * rise
    physical = film_energy.solve_marched(*args, MARCH_K, c["t_in"])
    assert physical.record.iterations == 1  # no reversed flow on case G
    d = np.abs(physical.bulk_temperature - c["T5"]) / rise
    assert np.mean(d) < 0.01
    assert np.max(d) < 0.06  # recorded band (4.8 %), see the docstring
    spread = physical.temperature.max(axis=1) - physical.temperature.min(axis=1)
    assert 5.0 < spread.max() < 10.0
    # the hottest oil sits on the adiabatic pad
    assert physical.T_max == pytest.approx(physical.pad_temperature.max())
    # both models put the dissipation into the outflow
    for film in (uniform, physical):
        out = film.enthalpy_outflow(c["flow"].node_flow)
        assert abs(out / c["power"] - 1.0) < 5e-3


WALL_CASES = {
    "adiabatic": (None, None),
    "pad_and_collar_temperatures": (
        WallCondition.temperature(330.0),
        WallCondition.temperature(334.15),
    ),
    "pad_convection_collar_temperature": (
        WallCondition.convection(2000.0, 320.0),
        WallCondition.temperature(334.15),
    ),
    "pad_flux_collar_convection": (
        WallCondition.flux(-3000.0),
        WallCondition.convection(5000.0, 334.15),
    ),
}


@pytest.mark.parametrize("walls", sorted(WALL_CASES))
def test_march_energy_balance_of_the_film(march_case_g, walls):
    """Enthalpy outflow = dissipation + wall heat: exact for the march, 0.5 % independently.

    The march conserves its own enthalpy to round-off (finite volumes on
    divergence-free face fluxes). Independently, the consistent boundary
    flows of the Reynolds solution at the mixing-cup temperatures of the
    edge columns balance the dissipation of the Reynolds solution plus the
    wall heat within 0.5 % (observed 0.22 %), including a collar at 61 degC
    against a 50.5 degC inlet (a singular leading-edge corner).
    """
    c = march_case_g
    pad, collar = WALL_CASES[walls]
    film = film_energy.solve_marched(
        c["mesh"],
        c["h"],
        c["p"],
        c["speed"],
        c["mu"],
        c["rc"],
        MARCH_K,
        c["t_in"],
        pad=pad,
        collar=collar,
    )
    q_pad, q_col = film.wall_heat()
    own = sum(film.edge_enthalpy.values())
    assert_allclose(own, film.dissipation_power() + q_pad + q_col, rtol=1e-10)
    assert abs(sum(film.edge_flow.values())) < 1e-12 * film.edge_flow["trailing"]
    assert abs(film.dissipation_power() / c["power"] - 1.0) < 5e-3
    out = film.enthalpy_outflow(c["flow"].node_flow)
    assert abs(out - c["power"] - q_pad - q_col) < 5e-3 * c["power"]
    if walls == "adiabatic":
        assert abs(q_pad) + abs(q_col) < 1e-12 * c["power"]
    else:
        assert abs(q_pad) + abs(q_col) > 0.05 * c["power"]


def _strip(h1, h2, n_theta=81, initial=None):
    """V1 polar strip (r = 100 m, natural radial edges) with a linear film."""
    R, width, L, U, mu = 100.0, 0.002, 0.05, 10.0, 0.03
    mesh = StructuredMesh.sector(R - width / 2, R + width / 2, L / R, 3, n_theta)
    problem = ReynoldsProblem(mesh, U / R, boundary={"inner": None, "outer": None})
    h = h1 + (h2 - h1) * mesh.s2_nodes * R / L
    sol = problem.solve(h, mu)
    film = film_energy.solve_marched(
        mesh,
        h,
        sol.p,
        U / R,
        mu,
        1.7e6,
        MARCH_K,
        313.15,
        initial=initial,
    )
    return mesh, problem, sol, film


def test_march_slider_mixing_cup_temperature_without_backflow():
    """Infinite slider, no reversed flow: the mixing-cup rise is the 1-D quadrature.

    Without side leakage or backflow ``rho c q dT_b/dx = int Phi dy`` holds
    for the mixing-cup temperature whatever the cross-film profile.
    """
    from scipy.integrate import cumulative_trapezoid

    mesh, problem, sol, film = _strip(100e-6, 50e-6)
    assert not film.reversed_flow.any()
    L, U, mu = 0.05, 10.0, 0.03
    xs = np.linspace(0.0, L, 200001)
    hs = 100e-6 - 50e-6 * xs / L
    h_star = np.trapezoid(hs**-2, xs) / np.trapezoid(hs**-3, xs)
    dpdx = 6.0 * mu * U * (hs - h_star) / hs**3
    phi = mu * U**2 / hs + hs**3 / (12.0 * mu) * dpdx**2
    T_ref = 313.15 + cumulative_trapezoid(phi, xs, initial=0.0) / (
        1.7e6 * U * h_star / 2
    )
    mid = mesh.i_nodes == 1
    x = mesh.s2_nodes[mid] * 100.0
    rise = T_ref[-1] - 313.15
    assert (
        np.max(np.abs(film.bulk_temperature[mid] - np.interp(x, xs, T_ref)))
        < 2e-3 * rise
    )
    # and the film is far from uniform across: hotter at the stationary pad
    outlet = mid & mesh.edges["trailing"]
    assert film.pad_temperature[outlet] - film.collar_temperature[outlet] > 0.5 * rise


def test_march_reversed_flow_converges_and_conserves():
    """Strongly converging slider (h1/h2 = 4): backflow near the pad at the inlet.

    The reversed faces take the downstream cells of the previous sweep;
    symmetric sweeps with Anderson mixing converge in a few iterations to a
    field that does not depend on the starting temperatures; the energy
    balance holds with the heat the backflow carries out of the leading edge.
    """
    mesh, problem, sol, film = _strip(200e-6, 50e-6)
    assert film.reversed_flow.any()
    rec = film.record
    assert rec.converged and 2 <= rec.iterations <= 12
    rng = np.random.default_rng(3)
    other = _strip(
        200e-6, 50e-6, initial=313.15 + 20.0 * rng.random((mesh.n_nodes, 21))
    )[3]
    assert_allclose(other.temperature, film.temperature, rtol=0, atol=1e-5)
    flow = film_energy.film_flow(problem, sol)
    power = float(np.sum(flow.dissipation * mesh.gauss_area))
    # exact at the fixed point; the sweeps stop 1e-6 K from it
    assert_allclose(
        sum(film.edge_enthalpy.values()), film.dissipation_power(), rtol=1e-7
    )
    assert abs(film.enthalpy_outflow(flow.node_flow) / power - 1.0) < 5e-3
    # the backflow leaves the leading edge hotter than the inlet
    lead = mesh.edges["leading"]
    back = film.reversed_flow[lead]
    assert np.all(film.temperature[lead][back] > 313.15)
    assert np.all(
        film.temperature[lead][~back & (film.flow.velocity[lead][:, :, 1] > 0)]
        == 313.15
    )


def test_march_input_validation():
    mesh, n = _couette_mesh(n_length=5)
    args = (mesh, np.full(n, 50e-6), np.zeros(n))
    with pytest.raises(ValueError, match="positive speed"):
        film_energy.solve_marched(*args, -1.0, 0.03, MARCH_RHO_C, MARCH_K, 313.15)
    with pytest.raises(ValueError, match="eta"):
        film_energy.solve_marched(
            *args, 1.0, 0.03, MARCH_RHO_C, MARCH_K, 313.15, eta=[0.0, 0.5, 0.9]
        )
    with pytest.raises(ValueError, match="inlet_temperature"):
        film_energy.solve_marched(
            *args, 1.0, 0.03, MARCH_RHO_C, MARCH_K, np.ones(7) * 313.15
        )
    with pytest.raises(ValueError, match="viscosity"):
        film_energy.solve_marched(*args, 1.0, np.zeros(n), MARCH_RHO_C, MARCH_K, 313.15)
    with pytest.raises(TypeError, match="WallCondition"):
        film_energy.solve_marched(
            *args, 1.0, 0.03, MARCH_RHO_C, MARCH_K, 313.15, pad=330.0
        )
    with pytest.raises(ValueError, match="wall kind"):
        WallCondition("robin", 330.0)
    with pytest.raises(ValueError, match="coefficient"):
        WallCondition("convection", 330.0)
    with pytest.raises(ValueError, match="positive"):
        WallCondition.temperature(-1.0)
    with pytest.raises(ValueError, match="at least 3"):
        film_energy.cross_film_points(2)


def test_march_column_film_moments_and_coefficients(pad_mesh):
    """ColumnFilm: exact fluidity moments, laminar limit, cross_film_flow integrals."""
    from ross.bearings.film.columns import ColumnFilm, fluidity_moments
    from ross.bearings.film.energy import cross_film_flow, cross_film_points

    mesh, Phi, S = pad_mesh
    eta = cross_film_points(21)
    # uniform viscosity: h/mu, h/2, h^3/(12 mu), as laminar_coefficients
    h0 = Phi @ np.array([40e-6, -3e-4, 2e-5])
    film = ColumnFilm.from_viscosity(eta, np.full((mesh.n_nodes, eta.size), MU))
    c = film.coefficients(mesh, h0)
    from ross.bearings.film.reynolds import laminar_coefficients

    ref = laminar_coefficients(mesh, h0, MU)
    for name in ("flow", "couette", "F0", "dflow_dh", "dcouette_dh"):
        assert_allclose(getattr(c, name), getattr(ref, name), rtol=1e-13, err_msg=name)
    # a viscosity falling 4.5x from the pad to the collar: the moments are the
    # exact integrals of the piecewise-linear fluidity (cross_film_flow), and
    # h - F1/F0 is no longer h/2
    mu = MU * np.exp(-np.log(4.5) * eta)[None, :] * np.ones((mesh.n_nodes, 1))
    film = ColumnFilm.from_viscosity(eta, mu)
    flow = cross_film_flow(mesh, h0, np.zeros(mesh.n_nodes), OMEGA, mu, eta)
    F0, F1, F2 = flow.integrals.T
    assert_allclose(film.fluidity * h0, F0, rtol=1e-13)
    assert_allclose(film.couette * h0, h0 - F1 / F0, rtol=1e-13)
    assert_allclose(film.flow * h0**3, F2, rtol=1e-12)
    # the fluid is thinner at the moving surface, so the Couette profile is
    # concentrated there and carries less than half the surface speed
    assert np.all(film.couette < 0.5)
    # m0 of f = 1 + 2 eta (linear: exact): 2, m1: 1/2 + 2/3, m2: 1/3 + 1/2
    m = fluidity_moments(
        np.array([0.0, 0.3, 1.0]), 1.0 / (1.0 + 2.0 * np.array([[0.0, 0.3, 1.0]]))
    )
    assert_allclose(m[0], [2.0, 0.5 + 2.0 / 3.0, 1.0 / 3.0 + 0.5], rtol=1e-14)


def test_march_column_film_jacobian_matches_central_differences(pad_mesh):
    """V4 with a frozen cross-film viscosity: -K3 is the exact Jacobian of Q."""
    from ross.bearings.film.columns import ColumnFilm
    from ross.bearings.film.energy import cross_film_points

    mesh, Phi, S = pad_mesh
    problem = ReynoldsProblem(mesh, OMEGA)
    h0 = Phi @ np.array([40e-6, -3e-4, 2e-5])
    eta = cross_film_points(21)
    mu = MU * (1.0 + 0.8 * eta[None, :] * (mesh.s2_nodes[:, None] / BETA)) ** -2
    film = ColumnFilm.from_viscosity(eta, mu)
    sol = problem.solve(h0, film)
    assert sol.converged
    K3 = perturbation(problem, sol, Phi, S).stiffness
    Kfd = np.zeros((3, 3))
    for j, d in enumerate([h0.mean() * 1e-5, 1e-8, 1e-8]):
        e = np.zeros(3)
        e[j] = d
        sp = problem.solve(h0 + Phi @ e, film, initial_cavitated=sol.cavitated)
        sm = problem.solve(h0 - Phi @ e, film, initial_cavitated=sol.cavitated)
        Kfd[:, j] = -(generalized_forces(S, sp.p) - generalized_forces(S, sm.p)) / (
            2 * d
        )
    assert np.all(np.abs(K3 - Kfd) <= 1e-7 * np.abs(Kfd)), np.abs(K3 - Kfd) / np.abs(
        Kfd
    )
    C3 = perturbation(problem, sol, Phi, S).damping
    assert_allclose(C3, C3.T, rtol=1e-12, atol=0)


def test_march_system_superposition_and_factor_reuse(march_case_g):
    """MarchedSystem: repeated solves equal solve_marched; the march is affine."""
    from ross.bearings.film import energy

    c = march_case_g
    args = (c["mesh"], c["h"], c["p"], c["speed"], c["mu"], c["rc"], MARCH_K)
    pad = energy.WallCondition.convection(900.0, 330.0)
    collar = energy.WallCondition.temperature(334.15)
    system = energy.MarchedSystem(*args, pad=pad, collar=collar)
    a = system.solve(c["t_in"])
    ref = energy.solve_marched(*args, c["t_in"], pad=pad, collar=collar)
    assert np.array_equal(a.temperature, ref.temperature)
    assert np.array_equal(a.heat_flux_pad, ref.heat_flux_pad)
    lu = list(system._lu)
    # affine in every boundary datum: a combination of responses is a solve
    n = c["mesh"].n_nodes
    t_star = 330.0 + 5.0 * np.sin(c["mesh"].s2_nodes)
    b = system.solve(c["t_in"] + 1.0, 315.0, pad_value=t_star, collar_value=335.15)
    d_in = system.solve(c["t_in"] + 2.0, 315.0, pad_value=t_star, collar_value=335.15)
    d_c = system.solve(c["t_in"] + 1.0, 315.0, pad_value=t_star, collar_value=336.15)
    target = system.solve(c["t_in"] + 3.5, 315.0, pad_value=t_star, collar_value=333.15)
    combo = (
        b.temperature
        + 2.5 * (d_in.temperature - b.temperature)
        - 2.0 * (d_c.temperature - b.temperature)
    )
    assert_allclose(target.temperature, combo, rtol=0, atol=1e-8)
    for name in ("heat_flux_pad", "heat_flux_collar"):
        x = (
            getattr(b, name)
            + 2.5 * (getattr(d_in, name) - getattr(b, name))
            - 2.0 * (getattr(d_c, name) - getattr(b, name))
        )
        assert_allclose(getattr(target, name), x, rtol=0, atol=1e-6 * np.abs(x).max())
    # the station factors are made once
    assert all(x is y for x, y in zip(system._lu, lu, strict=True))
    assert target.trailing_bulk_temperature > c["t_in"]
    # a flux wall takes its value exactly (the pad side of the full model)
    flux = energy.MarchedSystem(
        *args, pad=energy.WallCondition.flux(0.0), collar=collar
    )
    q = -2e4 * np.ones(n)
    f = flux.solve(c["t_in"], pad_value=q)
    assert_allclose(f.heat_flux_pad, q, rtol=1e-9)
    # enthalpy is conserved with any wall data
    out = sum(f.edge_enthalpy.values())
    assert_allclose(out, f.dissipation_power() + sum(f.wall_heat()), rtol=1e-10)


def test_march_parabolic_inlet_profile(march_case_g):
    """Heinrichson's eq. 2.26 inflow: collar value, mixing-cup mean, one dT, affine."""
    from ross.bearings.film import energy

    c = march_case_g
    args = (c["mesh"], c["h"], c["p"], c["speed"], c["mu"], c["rc"], MARCH_K)
    collar = energy.WallCondition.temperature(334.15)
    system = energy.MarchedSystem(
        *args, pad=energy.WallCondition.flux(0.0), collar=collar
    )
    t_m, t_c = 327.0, 334.15
    t = system.parabolic_inlet(t_m, t_c)
    n1, m = c["mesh"].n1, system.eta.size
    assert t.shape == (n1, m)
    # rho c_p-weighted mixing cup over the inflow faces of the leading edge
    weight = system._rcg[0] * np.maximum(system._fluxes[0][0], 0.0)
    assert_allclose(np.sum(weight * t) / weight.sum(), t_m, rtol=0, atol=1e-10)
    # collar value on the moving surface, one pad-side value, T_c - dT (1 - eta^2)
    assert_allclose(t[:, -1], t_c, rtol=0, atol=1e-12)
    assert np.ptp(t[:, 0]) < 1e-12 and t[0, 0] < t_m < t_c
    dT = t_c - t[0, 0]
    assert_allclose(
        t,
        np.broadcast_to(t_c - dT * (1.0 - system.eta**2), t.shape),
        rtol=0,
        atol=1e-10,
    )
    # affine in both temperatures (superposition of the full model)
    a, b = (
        system.parabolic_inlet(t_m + 1.0, t_c),
        system.parabolic_inlet(t_m, t_c + 1.0),
    )
    assert_allclose(
        system.parabolic_inlet(t_m + 2.0, t_c - 1.5),
        t + 2.0 * (a - t) - 1.5 * (b - t),
        rtol=0,
        atol=1e-9,
    )
    # a floor lifts the pad side by blending with the uniform inflow, same mean
    floor = t[0, 0] + 2.0
    tf = system.parabolic_inlet(t_m, t_c, floor=floor)
    assert_allclose(np.sum(weight * tf) / weight.sum(), t_m, rtol=0, atol=1e-10)
    assert_allclose(tf[:, 0], floor, rtol=0, atol=1e-10)
    assert np.all(tf >= floor - 1e-10) and np.all(tf[:, -1] < t_c)
    assert np.array_equal(system.parabolic_inlet(t_m, t_c, floor=t[0, 0] - 1.0), t)
    assert_allclose(
        system.parabolic_inlet(t_m, t_c, floor=t_m + 1.0), t_m, rtol=0, atol=0
    )
    # the march takes it on the inflow faces and conserves enthalpy
    f = system.solve(t, 320.0, pad_value=np.zeros(c["mesh"].n_nodes), collar_value=t_c)
    lead = system._idx[0]
    inflow = system._fluxes[0][0] > 0.0
    assert_allclose(f.temperature[lead][inflow], t[inflow], rtol=0, atol=1e-12)
    assert_allclose(
        sum(f.edge_enthalpy.values()),
        f.dissipation_power() + sum(f.wall_heat()),
        rtol=1e-10,
    )
    # inflow enthalpy equals that of the uniform inflow at the mean
    u = system.solve(
        t_m, 320.0, pad_value=np.zeros(c["mesh"].n_nodes), collar_value=t_c
    )
    q_in = np.sum(weight * t), np.sum(weight * t_m)
    assert_allclose(*q_in, rtol=1e-14)
    assert u.trailing_bulk_temperature != f.trailing_bulk_temperature


def test_march_anderson_restart_after_a_failed_evaluation():
    """``restart_on_failure`` replaces a failed (extrapolated) evaluation by a relaxed step."""
    from ross.bearings.film.loops import anderson_fixed_point

    # a failure with no good evaluation before it still stops
    with pytest.warns(ConvergenceWarning, match="map_failed"):
        res = anderson_fixed_point(
            lambda x: (x, None, False), np.zeros(1), atol=1e-9, restart_on_failure=3
        )
    assert res.record.reason == "map_failed" and res.restarts == 0
    # a forced failure after a good evaluation restarts from the relaxed step
    state = {"n": 0}

    def flaky(x):
        state["n"] += 1
        if state["n"] == 2:
            return x, None, False
        return 0.5 * x + 1.0, None, True

    res = anderson_fixed_point(
        flaky, np.zeros(1), atol=1e-12, restart_on_failure=1, relaxation=0.7
    )
    assert res.record.converged and res.restarts == 1
    assert_allclose(res.x, 2.0, atol=1e-11)
    # the second call (the failure) was at the image of the first, the third
    # at the relaxed step from the first good one
    state["n"] = 0
    seen = []

    def flaky_logged(x):
        seen.append(float(x[0]))
        return flaky(x)

    anderson_fixed_point(
        flaky_logged, np.zeros(1), atol=1e-12, restart_on_failure=1, relaxation=0.7
    )
    assert seen[:3] == [0.0, 1.0, 0.7]
    # without restarts the same failure stops the loop
    state["n"] = 0
    res = anderson_fixed_point(flaky, np.zeros(1), atol=1e-12, warn=False)
    assert res.record.reason == "map_failed"


def test_merged_column_film_is_continuous_at_the_laminar_switch():
    # with the blend, a node that turns
    # turbulent (s -> 0, factors -> laminar) keeps its variable-viscosity
    # column values (no jump of the film coefficients); from s =
    # COLUMN_TRANSITION it takes the uniform-viscosity turbulent values, as
    # without the blend
    from ross.bearings.film.columns import COLUMN_TRANSITION, ColumnFilm, TurbulentFilm

    eta = np.linspace(0.0, 1.0, 11)
    mu = np.outer(np.ones(4), 0.03 * np.exp(-1.5 * eta))  # hot collar side
    column = ColumnFilm.from_viscosity(eta, mu)
    assert not np.isclose(column.couette[0], 0.5)
    laminar = TurbulentFilm.laminar(1.0 / column.fluidity, 4)
    nearly = laminar.with_state(
        np.concatenate([[1.0 - 1e-9, 1, 1, 1], [0.5] * 4, [1.0 - 1e-9, 1, 1, 1]])
    )
    assert nearly.turbulent.tolist() == [True, False, False, False]
    merged = column.merged(nearly, blend=np.array([1e-9, 0, 0, 0]))
    for name in ("fluidity", "couette", "flow"):
        assert_allclose(getattr(merged, name), getattr(column, name), rtol=1e-7)
    # without the blend the node jumps to the uniform-viscosity values
    jump = column.merged(nearly)
    assert abs(jump.couette[0] - column.couette[0]) > 1e-3
    # past the transition band the blend changes nothing
    turbulent = laminar.with_state(
        np.concatenate([[0.8, 1, 1, 1], [0.5] * 4, [0.6, 1, 1, 1]])
    )
    full = column.merged(turbulent, blend=np.array([COLUMN_TRANSITION, 0, 0, 0]))
    ref = column.merged(turbulent)
    for name in ("fluidity", "couette", "flow"):
        assert_allclose(getattr(full, name), getattr(ref, name), rtol=1e-14)
    assert_allclose(full.flow[0], 0.6 * column.fluidity[0] / 12.0)
    # half way through the band: half the column correction
    half = column.merged(turbulent, blend=np.array([0.5 * COLUMN_TRANSITION, 0, 0, 0]))
    assert_allclose(half.couette[0], 0.5 + 0.5 * (column.couette[0] - 0.5))


@pytest.mark.parametrize("walls", sorted(WALL_CASES))
def test_march_rhs_only_assembly_matches_full_station_assembly(march_case_g, walls):
    """RHS-only station assembly matches full ``_assemble_station`` entry-for-entry."""
    c = march_case_g
    pad, collar = WALL_CASES[walls]
    system = film_energy.MarchedSystem(
        c["mesh"],
        c["h"],
        c["p"],
        c["speed"],
        c["mu"],
        c["rc"],
        MARCH_K,
        pad=pad,
        collar=collar,
    )
    _, n1, n2, m = system._n
    bw, N = system._bw, system._N
    s1h, c1, s2h, c2 = system._s
    Fth, Fr, Fe = system._fluxes
    rng = np.random.default_rng(19)
    T = 315.0 + 25.0 * rng.random((n2, n1, m))
    t_in = 318.0 + 5.0 * rng.random((n1, m))
    t_fresh = 310.0
    pad_val = system._wall_values(None, system.pad)
    col_val = system._wall_values(None, system.collar)
    ab = np.zeros((3 * bw + 1, N), order="F")
    b_full = np.zeros(N)
    b_rhs = np.zeros(N)
    for j in (0, 1, n2 // 2, n2 - 1):
        film_energy._assemble_station(
            j,
            True,
            Fth,
            Fr,
            Fe,
            system._rcg,
            system._keg,
            system._source,
            system._area,
            system._hg,
            system._deta,
            system.eta,
            c1,
            s1h,
            c2,
            s2h,
            T,
            t_in,
            t_fresh,
            system._pad_code,
            pad_val,
            system._pad_coef,
            system._col_code,
            col_val,
            system._col_coef,
            bw,
            ab,
            b_full,
        )
        film_energy._assemble_station_rhs(
            j,
            Fth,
            Fr,
            system._rcg,
            system._source,
            system._area,
            c2,
            s2h,
            T,
            t_in,
            t_fresh,
            system._pad_code,
            pad_val,
            system._pad_coef,
            system._col_code,
            col_val,
            system._col_coef,
            b_rhs,
        )
        assert_allclose(b_rhs, b_full, rtol=0, atol=0)


@pytest.mark.parametrize("walls", sorted(WALL_CASES))
def test_march_reversed_flow_cached_lu_matches_full_reassembly(walls):
    """Multi-sweep reversed-flow solve with cached LU and direct wall heat matches full reassembly."""
    from scipy.linalg import lapack

    R, width, L, U, mu = 100.0, 0.002, 0.05, 10.0, 0.03
    mesh = StructuredMesh.sector(R - width / 2, R + width / 2, L / R, 5, 25)
    problem = ReynoldsProblem(mesh, U / R, boundary={"inner": None, "outer": None})
    h = 200e-6 - 150e-6 * mesh.s2_nodes * R / L
    sol = problem.solve(h, mu)
    pad, collar = WALL_CASES[walls]
    system = film_energy.MarchedSystem(
        mesh,
        h,
        sol.p,
        U / R,
        mu,
        1.7e6,
        MARCH_K,
        pad=pad,
        collar=collar,
    )
    assert system.reversed_flow

    # First solve builds _lu; second solve exercises cached _lu from station 0 onward
    first = system.solve(313.15, fresh_temperature=310.0)
    second = system.solve(316.15, fresh_temperature=312.0)
    assert first.record.converged and first.record.iterations >= 2
    assert second.record.converged and second.record.iterations >= 2

    # Independent reference: full station reassembly and _wall_residuals on every sweep
    _, n1, n2, m = system._n
    bw, N = system._bw, system._N
    s1h, c1, s2h, c2 = system._s
    Fth, Fr, Fe = system._fluxes
    t_in = np.full((n1, m), 316.15)
    t_fresh = 312.0
    pad_val = system._wall_values(None, system.pad)
    col_val = system._wall_values(None, system.collar)
    T = np.ascontiguousarray(np.broadcast_to(t_in, (n2, n1, m)), dtype=float)
    ab = np.zeros((3 * bw + 1, N), order="F")
    b = np.zeros(N)
    args = (
        Fth,
        Fr,
        Fe,
        system._rcg,
        system._keg,
        system._source,
        system._area,
        system._hg,
        system._deta,
        system.eta,
        c1,
        s1h,
        c2,
        s2h,
    )
    wall_args = (
        system._pad_code,
        pad_val,
        system._pad_coef,
        system._col_code,
        col_val,
        system._col_coef,
    )

    def full_sweep(stations=range(n2)):
        for j in stations:
            film_energy._assemble_station(
                j, True, *args, T, t_in, t_fresh, *wall_args, bw, ab, b
            )
            lu, piv, info = lapack.dgbtrf(ab, bw, bw)
            assert info == 0
            x, info = lapack.dgbtrs(lu, bw, bw, b, piv)
            assert info == 0
            T[j] = x.reshape(m, n1).T

    from ross.bearings.film.loops import anderson_fixed_point

    lagged = system._lagged
    backward = range(n2 - 1, -1, -1)

    def g_ref(x):
        T[lagged] = x
        full_sweep()
        full_sweep(backward)
        return T[lagged].copy(), None, bool(np.all(np.isfinite(T)))

    anderson_fixed_point(
        g_ref,
        T[lagged].copy(),
        atol=system.atol,
        depth=10,
        max_iterations=system.max_sweeps,
        relaxation=1.0,
        name="march_ref",
        warn=False,
    )
    q_pad_ref = np.zeros((n2, n1))
    q_col_ref = np.zeros((n2, n1))
    for j in range(n2):
        film_energy._assemble_station(
            j, False, *args, T, t_in, t_fresh, *wall_args, bw, ab, b
        )
        film_energy._wall_residuals(
            ab, bw, b, T[j], system._area[j], q_pad_ref[j], q_col_ref[j]
        )

    T_rep = film_energy._centroids_to_nodes(
        T, c2, np.asarray(mesh.s2, dtype=float), axis=0
    )
    T_rep = film_energy._centroids_to_nodes(
        T_rep, c1, np.asarray(mesh.s1, dtype=float), axis=1
    )
    T_rep[0] = np.where(Fth[0] > 0.0, t_in, T_rep[0])
    if system._pad_code == 0:
        T_rep[:, :, 0] = pad_val
    if system._col_code == 0:
        T_rep[:, :, -1] = col_val
    nodal_ref = np.empty((mesh.n_nodes, m))
    nodal_ref[system._idx] = T_rep
    qp_ref = np.empty(mesh.n_nodes)
    qp_ref[system._idx] = q_pad_ref
    qc_ref = np.empty(mesh.n_nodes)
    qc_ref[system._idx] = q_col_ref

    # Cancellation scale of A x - b on an adiabatic wall: O(eps * k * T / dy)
    q_cond = (
        MARCH_K
        * float(np.max(second.temperature))
        / float(np.min(h) * np.min(np.diff(system.eta)))
    )
    q_atol = 100.0 * np.finfo(float).eps * q_cond
    assert_allclose(second.temperature, nodal_ref, rtol=0, atol=1e-13)
    assert_allclose(second.heat_flux_pad, qp_ref, rtol=1e-13, atol=q_atol)
    assert_allclose(second.heat_flux_collar, qc_ref, rtol=1e-13, atol=q_atol)
