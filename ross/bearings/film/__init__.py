"""Geometry-agnostic parts of the fluid-film bearing solvers.

The journal engine (``ross.bearings.fluid_film``) takes from this subpackage
the lubricant resolution and the viscosity laws (``lubricant``), the hot-oil
carry-over mixing (``mixing``), the turbulence constants (``turbulence``), the
pad condensation (``condense``) and the mass-conserving cavitation solver
(``cavitation``). The finite-element modules (``mesh``, ``reynolds``,
``perturb``, ``columns``, ``energy``) provide the sector/Cartesian Reynolds
and thermal film core. The subpackage does not import
``ross.bearings.fluid_film``.

==============  ==============================================================
Module          Responsibility
==============  ==============================================================
``cavitation``  Mass-conserving (Elrod-Adams) cavitation: ``p``-``theta``
                finite volumes on a structured node grid
                (``CavitationGrid``), Fischer-Burmeister Newton solver
                (``solve_elrod_adams``, ``CavitationSolution``).
``mesh``        Structured polar or Cartesian Q4 mesh: graded node lines,
                forced lines, named edges, band ordering, Gauss data, mass
                matrix ``M``, nodal basis ``Phi`` and load vectors
                ``S = M Phi``.
``reynolds``    Reynolds assembly in band storage, banded Cholesky,
                cavitation LCP (primal-dual active set), generalised forces.
``perturb``     Discrete-consistent stiffness and squeeze solves; ``K3``,
                ``C3`` in any basis.
``condense``    Condensation of pad coordinates at any whirl frequency, with
                the closed-form ``w = 0`` and ``w -> infinity`` limits and
                frozen-coordinate helpers.
``lubricant``   Viscosity-temperature laws (Walther / ASTM D341, two-point
                exponential); density, specific heat, conductivity; lubricant
                name / dictionary resolution.
``columns``     Cross-film columns: generalised Reynolds coefficients
                ``F0``, ``F1``, ``F2``, Reichardt eddy viscosity, per-node
                laminar-turbulent blend, wall shear; ``ColumnFilm``.
``energy``      Film flow, shear power, dissipation, consistent boundary
                flows; adiabatic (film-averaged) energy equation, SUPG;
                cross-film energy marched along the motion
                (``MarchedSystem``, ``solve_marched``).
``mixing``      Hot-oil carry-over mixing at the pad inlets (upstream pad,
                hot-oil fractions and flows, inlet temperatures).
``loops``       ``ConvergenceRecord``, ``ConvergenceWarning``, ``Tolerances``,
                damped Newton, Anderson fixed point, ``blas_single_thread``,
                and ``FactorizationCounter``.
``turbulence``  Reichardt constants and turbulent Prandtl number.
==============  ==============================================================

Everything is SI with temperatures in K.
"""

from ross.bearings.film.cavitation import (
    CavitationGrid,
    CavitationSolution,
    solve_elrod_adams,
)
from ross.bearings.film.columns import (
    ColumnFilm,
    TurbulentFilm,
    blend_factor,
    column_integrals,
    column_points,
    fluidity_moments,
    reichardt,
    solve_column,
    turbulent_film,
)
from ross.bearings.film.condense import (
    condense,
    condense_limit,
    condense_static,
    dynamic_matrix,
    frozen,
)
from ross.bearings.film.energy import (
    FilmFlow,
    MarchedSystem,
    WallCondition,
    adiabatic_responses,
    cross_film_points,
    dissipation,
    edge_flows,
    film_flow,
    solve_adiabatic,
    solve_marched,
)
from ross.bearings.film.loops import (
    ConvergenceRecord,
    ConvergenceWarning,
    FactorizationCounter,
    FixedPointResult,
    NewtonResult,
    Tolerances,
    anderson_fixed_point,
    blas_single_thread,
    damped_newton,
)
from ross.bearings.film.lubricant import (
    Lubricant,
    exponential_viscosity,
    lubricant_data,
)
from ross.bearings.film.mesh import StructuredMesh, graded_nodes
from ross.bearings.film.mixing import (
    carryover_flows,
    carryover_weights,
    temp_mixing_carryover,
    upstream_pads,
)
from ross.bearings.film.perturb import Perturbation, perturbation
from ross.bearings.film.reynolds import (
    BandedCholesky,
    FilmCoefficients,
    ReynoldsProblem,
    ReynoldsSolution,
    generalized_forces,
    laminar_coefficients,
    projected_sor,
    solve_lcp,
)

__all__ = [
    "BandedCholesky",
    "CavitationGrid",
    "CavitationSolution",
    "ColumnFilm",
    "ConvergenceRecord",
    "ConvergenceWarning",
    "FactorizationCounter",
    "FilmCoefficients",
    "FilmFlow",
    "FixedPointResult",
    "Lubricant",
    "MarchedSystem",
    "NewtonResult",
    "Perturbation",
    "ReynoldsProblem",
    "ReynoldsSolution",
    "StructuredMesh",
    "Tolerances",
    "TurbulentFilm",
    "WallCondition",
    "adiabatic_responses",
    "anderson_fixed_point",
    "blas_single_thread",
    "blend_factor",
    "carryover_flows",
    "carryover_weights",
    "column_integrals",
    "column_points",
    "condense",
    "condense_limit",
    "condense_static",
    "cross_film_points",
    "damped_newton",
    "dissipation",
    "dynamic_matrix",
    "edge_flows",
    "exponential_viscosity",
    "film_flow",
    "fluidity_moments",
    "frozen",
    "generalized_forces",
    "graded_nodes",
    "laminar_coefficients",
    "lubricant_data",
    "perturbation",
    "projected_sor",
    "reichardt",
    "solve_adiabatic",
    "solve_column",
    "solve_elrod_adams",
    "solve_lcp",
    "solve_marched",
    "temp_mixing_carryover",
    "turbulent_film",
    "upstream_pads",
]
