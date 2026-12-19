# -*- coding: utf-8 -*-
"""Generate the Python script that reproduces, outside the interface, what the
screen shows.

The script is born from the same sources that build the rotor -- node
numbering, the unit map and the ROSS class names -- so the chart and the
exported script cannot come out of two paths that drift apart.

The reference scripts in tests/golden/export_scripts.json are compared output
against output. The intentional differences from them are listed in
DEVIATIONS.
"""

import re
from decimal import Decimal

from ross.units import Q_

from .element_registry import (
    VIEW_FIELDS,
    resolve_constructor,
    ross_class_name,
    ross_constructor,
    ross_converts,
    takes_units,
)
from .legacy import migrate_element
from .material_names import material_key, ross_material_name, validate_materials
from .node_resolver import effective_nodes, listed_nodes
import textwrap

from .schema import unit_map_by_class
from .seal_stages import folded
from .units import DROPPED_UNITS, typed_unit

# Deliberate differences from the reference scripts:
#   1. material names go into the script as an escaped literal. Unescaped, a
#      material named O'Brien produces a .py file that will not even open.
#   2. values coming from a <select> are escaped too. For any normal value
#      the output is byte for byte the same.
#   3. an explicitly null field counts as absent, rather than becoming the
#      word `null` in the middle of the script -- a NameError on first run.
#   4. a material's name loses its spaces (domain/material_names.py): ROSS
#      refuses them, so a script with them raises on its first `rs.Material`.
#      It changes the one reference case with a space in a name,
#      `material_com_apostrofo`.
DEVIATIONS = (
    "material_name_escaping",
    "select_value_escaping",
    "null_as_missing",
    "material_name_without_spaces",
)

_DECIMAL = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_RADIX = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[oO][0-7]+|0[bB][01]+)$")


def _js_is_nan(text):
    """Mirror JavaScript's isNaN(text), which converts before testing.

    Number() trims whitespace and accepts '', hexadecimal and Infinity.
    Python's float() accepts 'nan', 'inf' and '1_0', which JavaScript refuses.
    Without this function, '1_0' would become a number here and a string in the
    old generator.
    """
    rendered = text.strip()
    if rendered == "":
        return False
    if rendered in ("Infinity", "+Infinity", "-Infinity"):
        return False
    if _RADIX.match(rendered):
        return False
    return not _DECIMAL.match(rendered)


def _js_number(value):
    """Format a float the way JavaScript's String(number) would.

    Both use the shortest digits that round-trip to the same float, but they
    switch to exponential notation at different points: Python from 1e-5 and
    1e16, JavaScript only below 1e-6 and from 1e21 up. And the exponent comes
    out without a leading zero: 1e-7, not 1e-07.
    """
    if value != value:
        return "NaN"
    if value == float("inf"):
        return "Infinity"
    if value == float("-inf"):
        return "-Infinity"
    if value == int(value) and abs(value) < 1e21:
        return str(int(value))

    number = Decimal(repr(float(value)))
    if -7 < number.adjusted() < 21:
        return format(number, "f")

    sign, digits, exponent = number.normalize().as_tuple()
    body = "".join(str(d) for d in digits)
    power = len(body) - 1 + exponent
    mantissa = body[0] + ("." + body[1:] if len(body) > 1 else "")
    return "%s%se%s%d" % (
        "-" if sign else "",
        mantissa,
        "+" if power >= 0 else "-",
        abs(power),
    )


def _js_str(value):
    """Convert the way JavaScript's `${value}` interpolation would."""
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "null"
    if isinstance(value, float):
        return _js_number(value)
    if isinstance(value, (list, tuple)):
        return ",".join("" if item is None else _js_str(item) for item in value)
    if isinstance(value, dict):
        return "[object Object]"
    return str(value)


def _js_truthy(value):
    """Mirror JavaScript's `if (value)`: '0' is truthy, 0 is not."""
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return value != ""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == value and value != 0
    return True


def _or(value, default):
    """The equivalent of JavaScript's `value || fallback`."""
    return value if _js_truthy(value) else default


STEPS_UNREADABLE = "Field '%s' has to be a number of steps; got '%s'."


def _steps(params, key, default):
    """A step count for `np.linspace`, as an integer literal.

    The analysis reads the field with `int(float(...))` and refuses what that
    refuses (`services/analysis/base.py`); the export does the same, instead of
    writing the text into the script, where `np.linspace(0, 100, abc)` would be
    a `NameError` on the user's machine and `50.5` a `TypeError`. A refusal is
    a `ValueError`, which reaches the screen as a 400 carrying the sentence.
    """
    raw = _or(params.get(key), default)
    try:
        return str(int(float(str(raw).strip())))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(STEPS_UNREADABLE % (key, raw)) from error


def _py_string(value):
    """Escape text into a valid Python string literal."""
    return "'" + _js_str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _format_kwargs(obj, exclude_keys=(), class_name="", in_si=None):
    """Build `key=value, ...` from what the form returned.

    The unit map comes from the schema, inherited units already resolved: a
    BallBearingElement's cxx is declared on BearingElement.

    `in_si` is for a call ROSS does not convert units for
    (`element_registry.takes_units`): the quantity is still written in the
    unit it was typed in, and handed over as its number in SI --
    `Q_(70, 'mm').m_as('meter')`. Left as None, it is decided per argument,
    as the builder decides it (`rotor_builder.ross_ready`): in a call ROSS
    converts units for, an argument whose name ROSS's table does not cover --
    a ball bearing's `fs` -- is handed over in SI too.
    """
    known = bool(class_name) and resolve_constructor(class_name) is not None
    items = []
    unit_map = unit_map_by_class().get(class_name or "", {})
    for key, val in obj.items():
        if key in exclude_keys or key in VIEW_FIELDS or key.endswith("_unit"):
            continue
        if val is None or (isinstance(val, str) and val == ""):
            continue

        unit = _or(typed_unit(class_name, obj, key), unit_map.get(key))
        if key in DROPPED_UNITS.get(class_name, ()):
            unit = None
        is_text = isinstance(val, str)
        rendered = val.strip() if is_text else val
        # '(' is on the list: without it, initial_position=(0.1, -0.1) became a
        # string and ROSS got text where it expects a tuple.
        is_literal = is_text and rendered[:1] in ("[", "{", "(")

        if is_text and _js_is_nan(val) and not is_literal:
            lowered = rendered.lower()
            if lowered == "true":
                items.append("%s=True" % key)
            elif lowered == "false":
                items.append("%s=False" % key)
            else:
                items.append("%s=%s" % (key, _py_string(val)))
        else:
            final = _js_str(val)
            if is_text and rendered.startswith("[") and _js_truthy(unit):
                final = "np.array(%s)" % _js_str(val)
            si_here = (
                in_si
                if in_si is not None
                else known and not ross_converts(class_name, key)
            )
            if _js_truthy(unit) and si_here:
                items.append(
                    "%s=Q_(%s, '%s').m_as('%s')" % (key, final, unit, _base_unit(unit))
                )
            elif _js_truthy(unit):
                items.append("%s=Q_(%s, '%s')" % (key, final, unit))
            else:
                items.append("%s=%s" % (key, final))
    return ", ".join(items)


def _base_unit(unit):
    """The SI unit a quantity typed in `unit` is handed over in: 'meter' for mm."""
    return str(Q_(1, unit).to_base_units().units)


def _with_node_arg(element, args, effective_node):
    """Prefix n= when the element has no explicit node.

    It looks for an `n=` argument of its own: testing for the text 'n=' would
    match any key ending in 'n' -- cavitation=, gas_composition=, orientation=
    -- and the element would come out without a node.
    """
    raw = element.get("n")
    has_explicit_node = raw is not None and str(raw).strip() != ""
    if has_explicit_node:
        return args
    return "n=%s%s" % (effective_node, (", " + args) if args else "")


def _material_expression(element, suffix):
    """Translate the form's material choice into a Python expression."""
    chosen = element.get("material")
    if not chosen or chosen == "Default (Steel)":
        return "rs.materials.steel"
    return "materials_dict%s.get(%s, default_mat%s)" % (
        suffix,
        _py_string(material_key(chosen)),
        suffix,
    )


def _build_rotor_block(r_data, suffix):
    """Build the block that assembles a complete rotor."""
    r_data = r_data or {}
    py = "\n# --- Rotor Component %s ---\n" % suffix.upper()

    py += "materials_dict%s = {}\n" % suffix
    for material in r_data.get("materials") or []:
        copy_of = dict(material)
        if "poisson" in copy_of:
            copy_of["Poisson"] = copy_of.pop("poisson")
        args = _format_kwargs(copy_of, ["name", "element_type"], "Material")
        # The same name the rotor is built with (domain/material_names.py):
        # a space in it and the exported script fails where the screen did not.
        name = ross_material_name(_or(copy_of.get("name"), "MaterialCustom"))
        py += "materials_dict%s[%s] = rs.Material(name=%s, %s)\n" % (
            suffix,
            _py_string(material_key(name)),
            _py_string(name),
            args,
        )
    py += (
        "default_mat{s} = list(materials_dict{s}.values())[0] "
        "if materials_dict{s} else rs.materials.steel\n"
    ).format(s=suffix)

    # Shafts
    py += "shafts_data%s = [\n" % suffix
    nodes = effective_nodes(r_data.get("shafts") or [])
    for position, shaft in enumerate(r_data.get("shafts") or []):
        args = _format_kwargs(shaft, ["material", "element_type"], "ShaftElement")
        args = _with_node_arg(shaft, args, nodes[position])
        py += "    dict(%s, material=%s),\n" % (
            args,
            _material_expression(shaft, suffix),
        )
    py += "]\nshafts{s} = [rs.ShaftElement(**kwargs) for kwargs in shafts_data{s}]\n".format(
        s=suffix
    )

    # Disks: rs.DiskElement from m, Ip and Id, or rs.DiskElement.from_geometry
    # from the dimensions and a material -- the call the rotor was built with.
    py += "disks_data%s = [\n" % suffix
    nodes = effective_nodes(r_data.get("disks") or [])
    for position, disk in enumerate(r_data.get("disks") or []):
        make = ross_constructor("disks", disk.get("element_type"))
        from_geometry = "." in make
        args = _format_kwargs(
            disk,
            ["element_type"] + (["material"] if from_geometry else []),
            make,
            in_si=not takes_units(make),
        )
        args = _with_node_arg(disk, args, nodes[position])
        if from_geometry:
            args += ", material=%s" % _material_expression(disk, suffix)
        py += "    (rs.%s, dict(%s)),\n" % (make, args)
    py += "]\ndisks{s} = [make(**kwargs) for make, kwargs in disks_data{s}]\n".format(
        s=suffix
    )

    # Gears
    py += "gears_data%s = [\n" % suffix
    nodes = effective_nodes(r_data.get("gears") or [])
    for position, gear in enumerate(r_data.get("gears") or []):
        klass = ross_constructor("gears", gear.get("element_type"))
        args = _format_kwargs(
            gear, ["element_type", "material"], klass, in_si=not takes_units(klass)
        )
        args = _with_node_arg(gear, args, nodes[position])
        material = _material_expression(gear, suffix)
        full_args = (
            ("%s, material=%s" % (args, material))
            if args
            else ("material=%s" % material)
        )
        py += "    (rs.%s, dict(%s)),\n" % (klass, full_args)
    py += "]\ngears{s} = [cls(**kwargs) for cls, kwargs in gears_data{s}]\n".format(
        s=suffix
    )

    # Bearings
    py += "bearings_data%s = [\n" % suffix
    nodes = effective_nodes(r_data.get("bearings") or [])
    for position, bearing in enumerate(r_data.get("bearings") or []):
        klass = ross_class_name("bearings", bearing.get("element_type"))
        bearing = migrate_element(bearing, klass)
        args = _format_kwargs(bearing, ["element_type"], klass)
        args = _with_node_arg(bearing, args, nodes[position])
        py += "    (rs.%s, dict(%s)),\n" % (klass, args)
    py += (
        "]\nbearings{s} = [cls(**kwargs) for cls, kwargs in bearings_data{s}]\n".format(
            s=suffix
        )
    )

    # Seals
    py += "seals_data%s = [\n" % suffix
    nodes = effective_nodes(r_data.get("seals") or [])
    for position, seal in enumerate(r_data.get("seals") or []):
        klass = ross_class_name("seals", seal.get("element_type"))
        # A hybrid seal's stage fields, folded into ROSS's two dictionaries
        # as the builder folds them (domain/seal_stages.py).
        if klass == "HybridSeal":
            seal = folded(seal)
        seal = migrate_element(seal, klass)
        args = _format_kwargs(seal, ["element_type"], klass)
        args = _with_node_arg(seal, args, nodes[position])
        py += "    (rs.%s, dict(%s)),\n" % (klass, args)
    py += "]\nseals{s} = [cls(**kwargs) for cls, kwargs in seals_data{s}]\n".format(
        s=suffix
    )

    # Couplings
    py += "couplings_data%s = [\n" % suffix
    nodes = listed_nodes(r_data.get("couplings") or [])
    for position, coupling in enumerate(r_data.get("couplings") or []):
        args = _format_kwargs(coupling, ["element_type"], "CouplingElement")
        py += "    dict(%s),\n" % _with_node_arg(coupling, args, nodes[position])
    py += (
        "]\ncouplings{s} = [rs.CouplingElement(**kwargs) "
        "for kwargs in couplings_data{s}]\n"
    ).format(s=suffix)

    # PointMasses
    py += "point_masses_data%s = [\n" % suffix
    nodes = effective_nodes(r_data.get("pointmasses") or [])
    for position, mass in enumerate(r_data.get("pointmasses") or []):
        args = _format_kwargs(mass, ["element_type"], "PointMass")
        args = _with_node_arg(mass, args, nodes[position])
        py += "    dict(%s),\n" % args
    py += (
        "]\npoint_masses{s} = [rs.PointMass(**kwargs) "
        "for kwargs in point_masses_data{s}]\n"
    ).format(s=suffix)

    py += (
        "\nrotor{s} = rs.Rotor(\n"
        "    shaft_elements=shafts{s} + couplings{s},\n"
        "    disk_elements=disks{s} + gears{s},\n"
        "    bearing_elements=bearings{s} + seals{s},\n"
        "    point_mass_elements=point_masses{s}\n)\n"
    ).format(s=suffix)
    return py


def _multi_rotor_block(multi_params):
    """Build the coupling between the two rotors of a MultiRotor."""
    p = multi_params or {}
    nodes = _or(p.get("coupled_nodes"), "0, 0")
    args = "rotor_driving, rotor_driven, coupled_nodes=(%s), position=%s" % (
        _js_str(nodes),
        _py_string(_or(p.get("position"), "above")),
    )

    if _js_truthy(p.get("gear_mesh_stiffness")):
        args += ", gear_mesh_stiffness=%s" % _js_str(p["gear_mesh_stiffness"])
    if p.get("update_mesh_stiffness") == "true":
        args += ", update_mesh_stiffness=True"

    svs = p.get("square_varying_stiffness")
    if _js_truthy(svs):
        args += ', square_varying_stiffness={"enable": %s, "amplitude_ratio": %s}' % (
            "True" if _js_truthy(svs.get("enable")) else "False",
            _js_str(svs.get("amplitude_ratio")),
        )

    backlash = p.get("backlash")
    if _js_truthy(backlash):
        args += (
            ', backlash={"enable": %s, "initial_value": %s, "error_amp": %s, '
            '"smooth_operator": %s, "sigma": %s}'
        ) % (
            "True" if _js_truthy(backlash.get("enable")) else "False",
            _js_str(backlash.get("initial_value")),
            _js_str(backlash.get("error_amp")),
            "True" if _js_truthy(backlash.get("smooth_operator")) else "False",
            _js_str(backlash.get("sigma")),
        )

    damping_ratio = str(_or(p.get("mesh_damping_ratio"), "")).strip()
    if damping_ratio:
        args += ", mesh_damping_ratio=%s" % _js_number(float(damping_ratio))

    if _js_truthy(p.get("orientation_angle")):
        args += ", orientation_angle=%s" % _js_str(p["orientation_angle"])

    return "\n# MultiRotor Coupling\nrotor = rs.MultiRotor(%s)\n" % args


def _py_val(params, key, target_unit=None):
    """Read a dashboard field already converted to the unit ROSS expects."""
    literal = params.get(key)
    if literal is None or literal == "":
        return "0"
    unit = params.get(key + "_unit")
    if _js_truthy(unit) and target_unit:
        return "float(Q_(%s, '%s').to('%s').m)" % (_js_str(literal), unit, target_unit)
    return _js_str(literal)


# The frequency response at a radial probe of the model, written into the
# script where an output names one: the same function as
# services/analysis/freq_response.py `probe_output` (the packaged executable
# has no sources to copy it from), and tests/test_freq_response_probes.py
# holds the two to the same numbers.
PROBE_OUTPUT = """
def probe_output(result, node, angle, dofs_per_node):
    \"\"\"The response a radial probe reads: x cos(angle) + y sin(angle) of its
    node, as output 0 of results ROSS can plot (ROSS plots one degree of
    freedom as the output).\"\"\"
    from ross.results import FrequencyResponseResults

    x = node * dofs_per_node
    c, s = np.cos(angle), np.sin(angle)

    def along(response):
        return (c * response[x, :, :] + s * response[x + 1, :, :])[None, :, :]

    return FrequencyResponseResults(
        along(result.freq_resp),
        along(result.velc_resp),
        along(result.accl_resp),
        result.speed_range,
        result.number_dof,
    )

"""


def _probe_expression(row):
    """One row of a probe table as `rs.Probe(...)`.

    A row that named a probe of the model has been filled in from it before
    the script is written (api/export.py, domain/probe_refs.py): its node, its
    angle in radians -- none for an axial probe -- its direction and its name.
    """
    if not str(row.get("probe", "") or "").strip():
        return "rs.Probe(%s, %s)" % (
            _js_str(row.get("node")),
            _js_str(row.get("angle")),
        )
    angle = row.get("angle")
    args = [str(int(row["node"])), "None" if angle is None else repr(float(angle))]
    if row.get("direction") == "axial":
        args.append("direction='axial'")
    if row.get("tag"):
        args.append("tag=%s" % _py_string(row["tag"]))
    return "rs.Probe(%s)" % ", ".join(args)


def _probes_expression(params):
    probes = params.get("probes") or []
    if not probes:
        return "rs.Probe(0, 0)"
    return ", ".join(_probe_expression(row) for row in probes)


def _unbalance_columns(params, mag_default="0.01", phase_default="0.0"):
    """Return (nodes, magnitudes, phases) as text, with the generator's defaults.

    The defaults are arguments because the two callers disagree on them, exactly
    as the runners do: the unbalance response starts at 0.01 kg.m and the
    clearance analysis at 0.05. Hard-coding one of them here would make the
    exported script differ from what the interface just computed.
    """
    unbalances = params.get("unbalances") or []
    if not unbalances:
        return "0", mag_default, phase_default

    def joined(kwarg):
        return ", ".join(_js_str(u.get(kwarg)) for u in unbalances)

    return joined("node"), joined("mag"), joined("phase")


def _flag(params, key, default="False"):
    """Read a boolean <select>. Anything but 'True'/'False' gives the default."""
    expected = "True" if default == "False" else "False"
    return expected if params.get(key) == expected else default


def _opt_args(params, keys):
    """Optional plotting arguments, in the order the old generator put them.

    `keys` is a list of (name, 'str'|'raw'). The argument only appears when the
    field has a value -- that is how ROSS gets to use its own default.
    """
    args = []
    for name, shape in keys:
        literal = params.get(name)
        if not _js_truthy(literal):
            continue
        args.append(
            "%s=%s"
            % (name, _py_string(literal) if shape == "str" else _js_str(literal))
        )
    return args


def _time_window_args(params):
    """The transient plot's time window (ROSS #1416), as the runner passes it.

    In seconds, as `Q_`: a plain number would be read in `time_units` by
    `plot_1d` and in seconds by the other two plots.
    """
    args = []
    for field, keyword in (("window_start", "t_initial"), ("window_end", "t_final")):
        value = params.get(field)
        # Filled, as the runner reads it: zero is a time like any other.
        if value is not None and str(value).strip() != "":
            args.append("%s=Q_(%s, 's')" % (keyword, _js_str(params[field])))
    if _flag(params, "one_revolution") == "True":
        args.append("one_revolution=True")
    return args


def _whirl_args(params, flag_key=None, fixed=None):
    """The ROSS 3 options that decouple the whirl frequency from the speed.

    Emitted only when the user set them, like `_opt_args`: the synchronous
    default is ROSS's and the script should not repeat it. `fixed` names the
    (field, unit) of the fixed frequency or speed; `flag_key` the boolean.
    """
    extras = ""
    if fixed is not None:
        key, unit = fixed
        if _js_truthy(params.get(key)):
            extras += ", %s=%s" % (key, _py_val(params, key, unit))
    if flag_key is not None and _flag(params, flag_key) == "True":
        extras += ", %s=True" % flag_key
    return extras


# The rotor without its seals, as the stability card computes it
# (services/analysis/stability.py, `_bare`), written into the script.
STABILITY_WITHOUT_SEALS = """def without_seals_%(n)d(rotor):
    from copy import deepcopy as copy

    if isinstance(rotor, rs.MultiRotor):
        return rs.MultiRotor(
            without_seals_%(n)d(rotor.rotors['driving']),
            without_seals_%(n)d(rotor.rotors['driven']),
            coupled_nodes=rotor.coupled_nodes,
            gear_mesh_stiffness=rotor.gear_mesh_stiffness,
            update_mesh_stiffness=rotor.update_mesh_stiffness,
            square_varying_stiffness=rotor.square_varying_stiffness,
            backlash=rotor.backlash,
            mesh_damping_ratio=rotor.mesh_damping_ratio,
            orientation_angle=rotor.orientation_angle,
            position=rotor.position,
            min_w=rotor.min_w,
            max_w=rotor.max_w,
            rated_w=rotor.rated_w,
            tag=rotor.tag,
        )
    bare = rs.Rotor(
        rotor.shaft_elements,
        rotor.disk_elements,
        [b for b in rotor.bearing_elements if not isinstance(b, rs.SealElement)],
        point_mass_elements=rotor.point_mass_elements,
        min_w=rotor.min_w,
        max_w=rotor.max_w,
        rated_w=rotor.rated_w,
        tag=rotor.tag,
    )
    bare.motor = copy(rotor.motor)
    return bare


"""


def _analysis_block(position, analysis):
    kind = analysis.get("type")
    p = analysis.get("params") or {}
    py = "\n# Analysis %d: %s\n" % (position + 1, str(kind).upper())

    if kind == "campbell":
        py += "speed_rads = np.linspace(%s, %s, %s)\n" % (
            _py_val(p, "speed_min", "rad/s"),
            _py_val(p, "speed_max", "rad/s"),
            _steps(p, "speed_steps", 50),
        )
        py += (
            "camp_%d = rotor.run_campbell(speed_rads, frequencies=%s, frequency_type=%s, torsional_analysis=%s%s)\n"
            % (
                position,
                _js_str(_or(p.get("frequencies"), 6)),
                _py_string(_or(p.get("frequency_type"), "wd")),
                _flag(p, "torsional_analysis"),
                _whirl_args(p, "matched_whirl"),
            )
        )

        args = _opt_args(
            p,
            [
                ("frequency_units", "str"),
                ("speed_units", "str"),
                ("damping_parameter", "str"),
                ("harmonics", "raw"),
            ],
        )
        if p.get("plot_type") == "Mode Shape":
            if _js_truthy(p.get("animation")):
                args.append("animation=%s" % _flag(p, "animation"))
            py += "camp_%d.plot_with_mode_shape(%s).show()\n" % (
                position,
                ", ".join(args),
            )
        else:
            py += "camp_%d.plot(%s).show()\n" % (position, ", ".join(args))

    elif kind == "ucs":
        # Two fields on screen, one argument in the script -- and the script is
        # the copy that LEAVES the program. When the field came back as a pair,
        # this block still read the old single `bearing_speed_range` and
        # would have quietly stopped emitting the argument: the interface would
        # compute one thing and the exported script another, with nobody told.
        # Half a range is not handled here because it cannot arrive: the runner
        # refuses one end without the other, so no analysis of this version can
        # be saved holding it, and no analysis of an older version has these
        # fields at all. Emitting nothing is the honest reading of a pair that
        # is not there.
        #
        # `bearing_speed_range`, and not the `bearing_frequency_range` the field
        # ids still echo: ROSS 3 renamed the argument to say which axis the
        # bearing tables are swept on, and `run_ucs` swallows the old name in
        # its `**kwargs` without a word.
        low, high = p.get("bearing_freq_min"), p.get("bearing_freq_max")
        range_arg = (
            ", bearing_speed_range=[%s, %s]" % (_js_str(low), _js_str(high))
            if str(low).strip() not in ("", "None")
            and str(high).strip() not in ("", "None")
            else ""
        )
        py += (
            "ucs_%d = rotor.run_ucs(stiffness_range=(%s, %s), num=50, num_modes=%s, synchronous=%s%s)\n"
            % (
                position,
                _js_str(p.get("k_min")),
                _js_str(p.get("k_max")),
                _js_str(p.get("num_modes")),
                _flag(p, "synchronous"),
                range_arg,
            )
        )
        args = _opt_args(p, [("stiffness_units", "str"), ("frequency_units", "str")])
        py += "ucs_%d.plot(%s).show()\n" % (position, ", ".join(args))

    elif kind == "freq_response":
        py += "speed_rads = np.linspace(%s, %s, %s)\n" % (
            _py_val(p, "speed_min", "rad/s"),
            _py_val(p, "speed_max", "rad/s"),
            _steps(p, "speed_steps", 50),
        )
        modes = ", modes=%s" % _js_str(p["modes"]) if _js_truthy(p.get("modes")) else ""
        py += "freq_%d = rotor.run_freq_response(speed_rads%s, free_free=%s%s)\n" % (
            position,
            modes,
            _flag(p, "free_free"),
            _whirl_args(p, fixed=("speed", "rad/s")),
        )
        py += "dofs_per_node = rotor.number_dof\n"

        method = {
            "Magnitude": "plot_magnitude",
            "Phase": "plot_phase",
            "Polar Bode": "plot_polar_bode",
        }.get(p.get("plot_type"), "plot")

        args = _opt_args(p, [("frequency_units", "str"), ("amplitude_units", "str")])
        if p.get("plot_type") in ("Default", "Phase", "Polar Bode"):
            args += _opt_args(p, [("phase_units", "str")])
        if p.get("plot_type") == "Magnitude":
            args += _opt_args(p, [("line_shape", "str")])

        entries = p.get("inps") or [{"node": 0, "dof": 0}]
        outputs = p.get("outs") or [{"node": 0, "dof": 0}]
        if any(
            output.get("probe") and output.get("direction") != "axial"
            for output in outputs
        ):
            py += PROBE_OUTPUT
        py += "fig_freq_%d = None\n" % position
        py += "colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']\n"
        for j in range(max(len(entries), len(outputs))):
            entry = entries[min(j, len(entries) - 1)]
            output = outputs[min(j, len(outputs) - 1)]
            py += "g_inp = %s * dofs_per_node + %s\n" % (
                _js_str(entry.get("node")),
                _js_str(entry.get("dof")),
            )
            # An output that named a probe of the model has been filled in
            # from it (api/export.py): an axial one reads z of its node, a
            # radial one its direction, through `probe_output`.
            source = "freq_%d" % position
            if not output.get("probe"):
                py += "g_out = %s * dofs_per_node + %s\n" % (
                    _js_str(output.get("node")),
                    _js_str(output.get("dof")),
                )
                read_at = "N%s D%s" % (
                    _js_str(output.get("node")),
                    _js_str(output.get("dof")),
                )
            elif output.get("direction") == "axial":
                py += "g_out = %d * dofs_per_node + 2\n" % int(output["node"])
                read_at = output.get("tag") or "probe at node %d" % int(output["node"])
            else:
                py += "g_out = 0\n"
                source = "probe_output(freq_%d, %d, %r, dofs_per_node)" % (
                    position,
                    int(output["node"]),
                    float(output.get("angle") or 0.0),
                )
                read_at = output.get("tag") or "probe at node %d" % int(output["node"])
            py += "fig_temp = %s.%s(inp=g_inp, out=g_out, %s)\n" % (
                source,
                method,
                ", ".join(args),
            )
            py += "for k, trace in enumerate(fig_temp.data):\n"
            label = "In(N%s D%s) | Out(%s)" % (
                _js_str(entry.get("node")),
                _js_str(entry.get("dof")),
                read_at,
            )
            # A typed row keeps the f-string it always had; a probe's name is
            # whatever was typed, braces and quotes included, so it goes in as
            # a plain literal.
            py += (
                '    trace.name = f"%s"\n' % label
                if not output.get("probe")
                else "    trace.name = %s\n" % _py_string(label)
            )
            py += '    trace.legendgroup = f"group_%d"\n' % j
            py += "    trace.showlegend = (k == 0)\n"
            py += (
                "    if hasattr(trace, 'line') and trace.line is not None: "
                "trace.line.color = colors[%d %% len(colors)]\n" % j
            )
            py += "if fig_freq_%d is None: fig_freq_%d = fig_temp\n" % (
                position,
                position,
            )
            py += "else: fig_freq_%d.add_traces(fig_temp.data)\n" % position
        py += "fig_freq_%d.show()\n" % position

    elif kind == "modes":
        py += (
            "modal_%d = rotor.run_modal(speed=%s, num_modes=%s, sparse=%s, synchronous=%s%s)\n"
            % (
                position,
                _py_val(p, "speed", "rad/s"),
                _js_str(p.get("num_modes")),
                _flag(p, "sparse", default="True"),
                _flag(p, "synchronous"),
                _whirl_args(p, "matched_whirl", fixed=("frequency", "rad/s")),
            )
        )

        if p.get("plot_type") == "3D":
            args = _opt_args(
                p,
                [
                    ("frequency_type", "str"),
                    ("length_units", "str"),
                    ("phase_units", "str"),
                    ("frequency_units", "str"),
                    ("damping_parameter", "str"),
                ],
            )
            if _js_truthy(p.get("animation")):
                args.append("animation=%s" % _flag(p, "animation"))
            py += "modal_%d.plot_mode_3d(%s, %s).show()\n" % (
                position,
                _js_str(p.get("plot_idx")),
                ", ".join(args),
            )
        elif p.get("plot_type") == "Orbit":
            nodes = (
                "nodes=%s" % _js_str(p["nodes"]) if _js_truthy(p.get("nodes")) else ""
            )
            py += "modal_%d.plot_orbit(%s, %s).show()\n" % (
                position,
                _js_str(p.get("plot_idx")),
                nodes,
            )
        else:
            args = _opt_args(
                p,
                [
                    ("orientation", "str"),
                    ("frequency_type", "str"),
                    ("frequency_units", "str"),
                    ("damping_parameter", "str"),
                ],
            )
            py += "modal_%d.plot_mode_2d(%s, %s).show()\n" % (
                position,
                _js_str(p.get("plot_idx")),
                ", ".join(args),
            )

    elif kind == "unbalance":
        py += "speed_rads = np.linspace(%s, %s, %s)\n" % (
            _py_val(p, "speed_min", "rad/s"),
            _py_val(p, "speed_max", "rad/s"),
            _steps(p, "speed_steps", 50),
        )
        nodes, mags, phases = _unbalance_columns(p)
        modes = ", modes=%s" % _js_str(p["modes"]) if _js_truthy(p.get("modes")) else ""
        py += (
            "unb_%d = rotor.run_unbalance_response(node=[%s], unbalance_magnitude=[%s], "
            "unbalance_phase=[%s], speed_range=speed_rads%s)\n"
        ) % (position, nodes, mags, phases, modes)

        method = {
            "Magnitude": "plot_magnitude",
            "Phase": "plot_phase",
            "Bode": "plot_bode",
            "Polar Bode": "plot_polar_bode",
        }.get(p.get("plot_type"), "plot")
        args = _opt_args(
            p,
            [
                ("frequency_units", "str"),
                ("amplitude_units", "str"),
            ],
        )
        if p.get("plot_type") in ("Default", "Phase", "Bode", "Polar Bode"):
            args += _opt_args(p, [("phase_units", "str")])
        if p.get("plot_type") == "Magnitude":
            args += _opt_args(p, [("line_shape", "str")])
        py += "unb_%d.%s(probe=[%s], %s).show()\n" % (
            position,
            method,
            _probes_expression(p),
            ", ".join(args),
        )

    elif kind in ("time_response", "misalignment", "rubbing", "crack"):
        py += _transient_block(position, kind, p)

    elif kind == "static":
        py += "static_%d = rotor.run_static()\n" % position
        args = _opt_args(p, [("rotor_length_units", "str")])
        chart = p.get("plot_type")
        if chart == "Deformation":
            args += _opt_args(p, [("deformation_units", "str")])
            py += "static_%d.plot_deformation(%s).show()\n" % (
                position,
                ", ".join(args),
            )
        elif chart == "Shearing Force":
            args += _opt_args(p, [("force_units", "str")])
            py += "static_%d.plot_shearing_force(%s).show()\n" % (
                position,
                ", ".join(args),
            )
        elif chart == "Bending Moment":
            args += _opt_args(p, [("moment_units", "str")])
            py += "static_%d.plot_bending_moment(%s).show()\n" % (
                position,
                ", ".join(args),
            )
        else:
            args += _opt_args(p, [("force_units", "str")])
            py += "static_%d.plot_free_body_diagram(%s).show()\n" % (
                position,
                ", ".join(args),
            )

    elif kind == "harmonic_balance":
        py += "t_hb = np.linspace(%s, %s, %s)\n" % (
            _js_str(_or(p.get("t_initial"), 0)),
            _js_str(_or(p.get("t_final"), 0.5)),
            _steps(p, "t_steps", 1001),
        )
        py += "harmonic_forces = [{\n"
        py += "    'node': %s,\n" % _js_str(_or(p.get("hb_node"), 0))
        py += "    'magnitudes': %s,\n" % _js_str(_or(p.get("hb_magnitudes"), "[2000]"))
        py += "    'phases': %s,\n" % _js_str(_or(p.get("hb_phases"), "[0]"))
        py += "    'harmonics': %s\n" % _js_str(_or(p.get("hb_harmonics"), "[1]"))
        py += "}]\n"
        py += (
            "hb_%d = rotor.run_harmonic_balance_response(speed=%s, t=t_hb, "
            "harmonic_forces=harmonic_forces, gravity=%s, n_harmonics=%s)\n"
        ) % (
            position,
            _py_val(p, "speed", "rad/s"),
            _flag(p, "gravity"),
            _js_str(_or(p.get("n_harmonics"), 1)),
        )
        args = _opt_args(p, [("amplitude_units", "str"), ("frequency_units", "str")])
        py += "hb_%d.plot(probe=[%s], %s).show()\n" % (
            position,
            _probes_expression(p),
            ", ".join(args),
        )

    elif kind == "clearance":
        # petrobras/ross#1377 rewrote the analysis after API 617: a speed range
        # from zero to trip, the two operating speeds, the probes Amax is read
        # off, and an unbalance that is optional -- with no row ROSS places the
        # API 617 unbalance from the mode shape, so the script says `mode=`
        # instead of inventing three columns the user never typed. When the
        # table has rows the three columns leave together, from the same rows,
        # for the reason the unbalance response's block gives above.
        py += "speed_range_%d = np.linspace(%s, %s, %s)\n" % (
            position,
            _py_val(p, "speed_min", "rad/s"),
            _py_val(p, "speed_max", "rad/s"),
            _steps(p, "speed_steps", 101),
        )
        args = [
            "speed_range=speed_range_%d" % position,
            "minimum_allowable_speed=%s"
            % _py_val(p, "minimum_allowable_speed", "rad/s"),
            "maximum_continuous_speed=%s"
            % _py_val(p, "maximum_continuous_speed", "rad/s"),
            "probes=[%s]" % _probes_expression(p),
        ]
        if p.get("unbalances"):
            nodes, mags, phases = _unbalance_columns(p, "0.05", "0.0")
            args += [
                "node=[%s]" % nodes,
                "unbalance_magnitude=[%s]" % mags,
                "unbalance_phase=[%s]" % phases,
            ]
        else:
            args.append("mode=%s" % _js_str(_or(p.get("mode"), 0)))
        if _js_truthy(p.get("scale_factor_cap")):
            args.append("scale_factor_cap=%s" % _js_str(p["scale_factor_cap"]))
        args.append("num_modes=%s" % _js_str(_or(p.get("num_modes"), 12)))
        py += "clearance_%d = rotor.run_clearance_analysis(%s)\n" % (
            position,
            ", ".join(args),
        )
        method = {
            "Response": "plot_response",
            "Probe Response": "plot_probe_response",
        }.get(p.get("plot_type"), "plot")
        plot_args = _opt_args(p, [("length_units", "str")])
        if method != "plot":
            plot_args += _opt_args(p, [("speed_units", "str"), ("line_shape", "str")])
        py += "clearance_%d.%s(%s).show()\n" % (
            position,
            method,
            ", ".join(plot_args),
        )

    elif kind == "stability":
        # The rotor without seals is rebuilt from the same elements and given
        # the conversion `rotor` received; a MultiRotor, half by half and
        # coupled again (services/analysis/stability.py).
        py += STABILITY_WITHOUT_SEALS % {"n": position}
        py += (
            "rotor_no_seals_%d = {4: rs.utils.convert_6dof_to_4dof, "
            "1: rs.utils.convert_6dof_to_torsional}.get(rotor.number_dof, "
            "lambda r: r)(without_seals_%d(rotor))\n"
        ) % (position, position)
        py += (
            "for title, model in [('Rotor + Bearings', rotor_no_seals_%d), "
            "('Rotor + Bearings + Seals', rotor)]:\n"
        ) % position
        py += "    modal = model.run_modal(speed=%s, num_modes=%s)\n" % (
            _py_val(p, "speed", "rad/s"),
            _js_str(_or(p.get("num_modes"), 12)),
        )
        py += "    print(title)\n"
        py += "    print('Mode  Whirl  Frequency [Hz]  Logarithmic decrement')\n"
        py += (
            "    for i, (whirl, wd, log_dec) in enumerate(zip(modal.whirl_direction(), "
            "Q_(modal.wd, 'rad/s').to('Hz').m, modal.log_dec)):\n"
        )
        py += "        print(i + 1, whirl, '%.4f' % wd, '%.4f' % log_dec)\n"

    return py


def _transient_block(position, kind, p):
    """Time-domain analyses: forced response and the three ROSS faults."""
    py = ""
    if kind == "time_response":
        py += "speed = %s\n" % _py_val(p, "speed", "rad/s")
        py += "t = np.linspace(0, %s, %s)\n" % (
            _js_str(_or(p.get("t_max"), 1.0)),
            _steps(p, "steps", 1000),
        )
        py += "dofs_per_node = rotor.number_dof\n"
        py += "F_%d = np.zeros((len(t), rotor.ndof))\n" % position
        for force in p.get("forces") or []:
            py += "n_force = min(%s, len(rotor.nodes) - 1)\n" % _js_str(
                force.get("node")
            )
            py += "g_dof = n_force * dofs_per_node + %s\n" % _js_str(force.get("dof"))
            # func is an expression written by the user: it goes in as typed.
            py += "F_%d[:, g_dof] += %s\n" % (position, _js_str(force.get("func")))
        py += "resp_%d = rotor.run_time_response(speed, F_%d, t, method=%s)\n" % (
            position,
            position,
            _py_string(_or(p.get("method"), "default")),
        )
    else:
        py += "t_sim = np.linspace(%s, %s, %s)\n" % (
            _js_str(_or(p.get("t_initial"), 0)),
            _js_str(_or(p.get("t_final"), 0.5)),
            _steps(p, "t_steps", 5000),
        )
        nodes, mags, phases = _unbalance_columns(p)
        common = (
            "node=[%s], unbalance_magnitude=[%s], unbalance_phase=[%s], speed=%s, t=t_sim"
            % (nodes, mags, phases, _py_val(p, "speed", "rad/s"))
        )

        if kind == "misalignment":
            kw = ["coupling=%s" % _py_string(_or(p.get("coupling"), "flex"))]
            if p.get("n") is not None and p.get("n") != "":
                kw.append("n=%s" % _js_str(p["n"]))
            for name in ("input_torque", "load_torque"):
                if _js_truthy(p.get(name)):
                    kw.append("%s=%s" % (name, _js_str(p[name])))
            if p.get("coupling") == "flex":
                if _js_truthy(p.get("mis_type")):
                    kw.append("mis_type=%s" % _py_string(p["mis_type"]))
                for name in (
                    "mis_distance_x",
                    "mis_distance_y",
                    "mis_angle",
                    "radial_stiffness",
                    "bending_stiffness",
                ):
                    if _js_truthy(p.get(name)):
                        kw.append("%s=%s" % (name, _js_str(p[name])))
            elif _js_truthy(p.get("mis_distance")):
                kw.append("mis_distance=%s" % _js_str(p["mis_distance"]))
            py += "resp_%d = rotor.run_misalignment(%s, %s)\n" % (
                position,
                common,
                ", ".join(kw),
            )

        elif kind == "rubbing":
            py += (
                "resp_%d = rotor.run_rubbing(n=%s, distance=%s, contact_stiffness=%s, "
                "contact_damping=%s, friction_coeff=%s, %s, torque=%s)\n"
            ) % (
                position,
                _js_str(_or(p.get("n"), 0)),
                _js_str(_or(p.get("distance"), 0)),
                _js_str(_or(p.get("contact_stiffness"), 0)),
                _js_str(_or(p.get("contact_damping"), 0)),
                _js_str(_or(p.get("friction_coeff"), 0)),
                common,
                _flag(p, "torque"),
            )

        elif kind == "crack":
            extra = (
                ", cross_divisions=%s" % _js_str(p["cross_divisions"])
                if _js_truthy(p.get("cross_divisions"))
                else ""
            )
            py += (
                "resp_%d = rotor.run_crack(n=%s, depth_ratio=%s, %s, "
                "crack_model=%s%s)\n"
            ) % (
                position,
                _js_str(_or(p.get("n"), 0)),
                _js_str(_or(p.get("depth_ratio"), 0)),
                common,
                _py_string(_or(p.get("crack_model"), "Mayes")),
                extra,
            )

    probes = _probes_expression(p)
    first_node = p["probes"][0].get("node") if (p.get("probes") or []) else 0
    args = _opt_args(p, [("displacement_units", "str")])
    chart = p.get("plot_type")
    window = _time_window_args(p) if chart != "Frequency (DFFT)" else []

    if chart == "Frequency (DFFT)":
        args += _opt_args(p, [("frequency_units", "str")])
        py += "resp_%d.plot_dfft(probe=[%s], %s).show()\n" % (
            position,
            probes,
            ", ".join(args),
        )
    elif chart == "2D":
        py += "resp_%d.plot_2d(node=%s, %s).show()\n" % (
            position,
            _js_str(first_node),
            ", ".join(args + window),
        )
    elif chart == "3D":
        args += _opt_args(p, [("rotor_length_units", "str")])
        py += "resp_%d.plot_3d(%s).show()\n" % (position, ", ".join(args + window))
    else:
        args += _opt_args(p, [("time_units", "str")])
        py += "resp_%d.plot_1d(probe=[%s], %s).show()\n" % (
            position,
            probes,
            ", ".join(args + window),
        )

    return py


def _compatibility_warning(analyses, conversion_type):
    """The warning header, when the script carries a combination the screen refuses.

    The interface blocks the combination before computing, but the exported
    script is the user's code: refusing to export would be deciding for them.
    What is owed is that they know, in the file, what the interface knew --
    otherwise the script fails in their hands with ROSS's raw error, or worse,
    runs and returns full-model numbers with the converted rotor right above.

    It only appears when there is something to warn about: a constant header
    would change every script and say nothing in most of them.
    """
    from ross.interface.domain.compatibility import MODEL_NAMES, reason

    found_items = []
    for analysis in analyses or ():
        kind = (analysis or {}).get("type")
        why = reason(kind, conversion_type) if kind else None
        if why and not any(kind == t for t, _ in found_items):
            found_items.append((kind, why))
    if not found_items:
        return ""

    model = MODEL_NAMES.get(conversion_type, conversion_type)
    lines = [
        "# " + "=" * 42,
        "# WARNING",
        "# " + "=" * 42,
        "# The interface does not run the analyses below on the %s model," % model,
        "# and this script does. Read why before trusting the numbers:",
        "#",
    ]
    for kind, why in found_items:
        lines.append("#   %s" % kind)
        for line in textwrap.wrap(why, 72):
            lines.append("#     %s" % line)
        lines.append("#")
    return "\n".join(lines) + "\n\n"


def build_script(project, analyses=(), conversion_type=""):
    """Build the complete Python script: modelling, conversion and analyses.

    `project` is the interface's projectData; `analyses` is the list of open
    cards, each with its analysis type and the parameters its dashboard used.
    """
    project = project or {}
    # The same refusal the builder makes (domain/material_names.py). The
    # generated script asks the dictionary with `.get(name, default_mat)`, so a
    # name nothing carries would come out as a script that runs, draws a rotor
    # and is made of the wrong metal -- and this one leaves the screen on a
    # file, where nobody would see it happen.
    if project.get("isMultiRotor"):
        validate_materials(project.get("driving_rotor") or {})
        validate_materials(project.get("driven_rotor") or {})
    else:
        validate_materials(project)

    py = _compatibility_warning(analyses, conversion_type)
    py += "import ross as rs\nimport numpy as np\nfrom ross.units import Q_\n"
    py += "\n# ==========================================\n# Modeling \n# ==========================================\n"

    if project.get("isMultiRotor"):
        py += _build_rotor_block(project.get("driving_rotor"), "_driving")
        py += _build_rotor_block(project.get("driven_rotor"), "_driven")
        py += _multi_rotor_block(project.get("multi_params"))
    else:
        py += _build_rotor_block(project, "")
        if conversion_type == "4dof":
            py += 'rotor = rs.utils.convert_6dof_to_4dof(rotor)\nprint("Rotor converted to 4 DoF!")\n'
        elif conversion_type == "torsional":
            py += 'rotor = rs.utils.convert_6dof_to_torsional(rotor)\nprint("Rotor converted to Torsional!")\n'

    py += 'print("Rotor Successfully Modeled!")\nrotor.plot_rotor().show()\n\n'

    complete = [a for a in (analyses or []) if a and a.get("type") and a.get("params")]
    if complete:
        py += "# ==========================================\n"
        py += "# Analysis \n"
        py += "# ==========================================\n"
        for position, analysis in enumerate(complete):
            py += _analysis_block(position, analysis)
    return py
