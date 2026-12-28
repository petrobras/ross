"""Geometry and kinematics of a thrust-bearing pad set.

Pad ``k`` occupies ``theta in [0, beta]`` from its leading edge and
``r in [r_i, r_o]``; its leading edge sits at the global angle
``psi_k = psi_0 + 2 pi k / n_pads`` in the rotor x-y plane, positive in the
direction of rotation (the collar surface moves from the leading to the
trailing edge for a positive speed). Pad-local Cartesian coordinates have the
pivot ``(r_p, theta_p)`` as origin::

    x = r sin(theta - theta_p)          (along the motion)
    y = r cos(theta - theta_p) - r_p    (radial)

The film thickness of a flat pad is a combination of the basis
``phi = {1, x, y}``::

    h = c_0 + c_x x + c_y y

``c_0`` is the film at the pivot, ``c_x`` the pitch and ``c_y`` the roll slope
(``c_x < 0`` is a converging film). In the legacy ``ThrustPad`` notation
``h = h0 + a_s (r_p - r cos) + a_r r sin``, so ``c_x = a_r`` and ``c_y = -a_s``.

Collar kinematics. The collar degrees of freedom are ``u = (z, alpha, beta)``
of the rotor node (``alpha`` about x, ``beta`` about y, right-handed, so that
the shaft slopes are ``alpha = -dy/dz`` and ``beta = dx/dz``). A rigid collar
face perpendicular to the shaft axis moves axially at the global point
``(X, Y)`` by::

    w = z + s_a alpha Y + s_b beta X,      s_a = +1, s_b = -1

(the axial component of the rotation vector ``(alpha, beta, 0)`` crossed with
``(X, Y, 0)``; checked against the shaft element in the tests). The film
changes by ``-s_f w`` (``s_f = load_direction``): for ``s_f = +1`` the pads
sit on the ``+z`` side of the collar, which carries a rotor thrust in ``+z``.
With the pivot of pad ``k`` at the global angle ``Psi_k = psi_k + theta_p``,
``X = (y + r_p) cos(Psi) - x sin(Psi)``, ``Y = x cos(Psi) + (y + r_p) sin(Psi)``,
so ``dc_k = G_k [z, alpha, beta, eta_k]`` with the collar columns::

    z:      -s_f       (1, 0, 0)
    alpha:  -s_f s_a   (r_p sin(Psi), cos(Psi), sin(Psi))
    beta:   -s_f s_b   (r_p cos(Psi), -sin(Psi), cos(Psi))

and unit columns for the pad coordinates ``eta_k``: the tilts (pitch on
``c_x``, roll on ``c_y``) and, with a flexible pivot, the pivot compression
``z_pk`` on ``c_0`` (first, so ``eta_k = (z_pk, a_k, b_k)``; positive when the
pad moves away from the collar). The generalised film forces on the collar are
``sum_k G_k^T Q_k``.

Pad types and profiles. A tilting pad on a point pivot has the tilts
``eta_k = (a_k, b_k)`` on ``(c_x, c_y)``; on a radial line pivot it pitches
only (``eta_k = (a_k,)``; the line support carries the roll moment). A fixed
pad has no tilt; ``(r_p, theta_p)`` is then only the reference point of the
basis (default: mid radius, mid arc). Any pad may carry a machined profile
``h_prof(r, theta)`` (:class:`FilmProfile`: taper-land, step, crown, user)::

    h = c_0 + c_x x + c_y y + h_prof(r, theta) + delta(r, theta)

The profile is fixed, so it does not enter the perturbation basis; the elastic
deflection ``delta`` of the pad (TEHD, :mod:`ross.bearings.thrust.plate`) is a
nodal field passed to the film methods as ``deflection``.
"""

import numpy as np

from ross.bearings.film.mesh import StructuredMesh
from ross.units import check_units

__all__ = [
    "ThrustPadGeometry",
    "FilmProfile",
    "S_ALPHA",
    "S_BETA",
    "COLLAR_DOFS",
    "PAD_TYPES",
    "RAYLEIGH_STEP_FRACTION",
]

#: Sign of ``alpha`` in the collar displacement ``w = z + s_a alpha Y + s_b beta X``.
S_ALPHA = 1.0
#: Sign of ``beta`` in the collar displacement ``w = z + s_a alpha Y + s_b beta X``.
S_BETA = -1.0
#: Names of the collar coordinates of the condensed coefficients.
COLLAR_DOFS = ("z", "alpha", "beta")
#: Legal pad types.
PAD_TYPES = ("tilting", "fixed")
#: Inlet (deep) fraction of the optimum infinite Rayleigh step,
#: ``L1 / (L1 + L2) = 2.588 / 3.588`` (``h1 / h2 = 1.866``; Hamrock, Schmid and
#: Jacobson, Fundamentals of Fluid Film Lubrication, 2004, ch. 8).
RAYLEIGH_STEP_FRACTION = 2.588 / 3.588

PROFILE_KINDS = ("flat", "taper_land", "step", "crown", "user")


class FilmProfile:
    """Machined film profile ``h_prof(r, theta)`` of a sector pad, m.

    The profile is added to the rigid film ``c_0 + c_x x + c_y y`` of every pad
    (tilting or fixed). Build it with one of the constructors:

    ==================================  =========================================
    ``FilmProfile.flat()``              no profile (a flat land on a fixed pad)
    ``FilmProfile.taper_land(...)``     taper from the leading edge, then a land
    ``FilmProfile.step(...)``           Rayleigh step: deep inlet, then a land
    ``FilmProfile.crown(depth)``        spherical crown (convex pad)
    ``FilmProfile.user(f)``             callable ``f(r, theta)`` or nodal grid
    ==================================  =========================================

    ``theta`` is measured from the leading edge. Lands and the land part of a
    taper or step have zero profile, so for an aligned collar ``c_0`` is the
    land film. Discontinuities and slope breaks (the step, the taper-land
    junction) are forced mesh lines; a step film is element-constant in the
    Reynolds solve, so the step is exact on the mesh.

    Parameters
    ----------
    kind : str
        One of ``"flat"``, ``"taper_land"``, ``"step"``, ``"crown"``,
        ``"user"``. Use the constructors rather than this initialiser.
    **params
        Parameters of the kind (see the constructors).

    Examples
    --------
    >>> import numpy as np
    >>> prof = FilmProfile.taper_land(50e-6, land_fraction=0.25)
    >>> prof.kind, prof.forced_lines(1.0, 2.0, 0.8)[1]
    ('taper_land', (0.6000000000000001,))
    >>> float(prof.evaluate(np.array([1.5]), np.array([0.0]), 1.0, 2.0, 0.8)[0])
    5e-05
    """

    def __init__(self, kind, **params):
        if kind not in PROFILE_KINDS:
            raise ValueError(
                f"profile kind must be one of {list(PROFILE_KINDS)}, got {kind!r}"
            )
        self.kind = kind
        self.params = dict(params)

    def __repr__(self):
        args = ", ".join(
            f"{k}={v!r}"
            for k, v in self.params.items()
            if not callable(v) and not isinstance(v, np.ndarray)
        )
        return f"FilmProfile.{self.kind}({args})"

    @classmethod
    def flat(cls):
        """No profile: a flat pad (on a fixed pad, a flat land).

        Returns
        -------
        FilmProfile
        """
        return cls("flat")

    @classmethod
    @check_units
    def taper_land(cls, taper_depth, land_fraction=0.2, radial_taper=False):
        """Taper from the leading edge followed by a flat land.

        The taper covers ``theta < theta_t = (1 - land_fraction) beta`` and
        ends on the radial line ``theta_t`` (a forced mesh line), where it
        meets the land without a step.

        - ``radial_taper=False`` (default): the depth depends on the angle only,
          ``taper_depth (1 - theta / theta_t)``, the same at every radius
          (the tapered-land sector of Pinkus 1958).
        - ``radial_taper=True``: the taper is a plane through the junction line
          (a machined flat), so its depth also grows with the radius:
          ``taper_depth r sin(theta_t - theta) / (r_m sin(theta_t))``, with
          ``taper_depth`` reached at the leading edge on the mean radius
          ``r_m = (r_i + r_o) / 2``. With ``land_fraction=0`` this pad is a
          plane inclined pad (V11).

        Parameters
        ----------
        taper_depth : float, pint.Quantity
            Taper depth at the leading edge, m, positive.
        land_fraction : float, optional
            Fraction of the pad arc occupied by the land, in ``[0, 1)``.
            Default is 0.2.
        radial_taper : bool, optional
            Planar taper whose depth grows with the radius (see above).
            Default is False.

        Returns
        -------
        FilmProfile
        """
        if taper_depth is None or not float(taper_depth) > 0.0:
            raise ValueError(f"taper_depth must be positive (m), got {taper_depth}")
        if not 0.0 <= float(land_fraction) < 1.0:
            raise ValueError(f"land_fraction must be in [0, 1), got {land_fraction}")
        return cls(
            "taper_land",
            taper_depth=float(taper_depth),
            land_fraction=float(land_fraction),
            radial_taper=bool(radial_taper),
        )

    @classmethod
    @check_units
    def step(cls, step_depth, step_fraction=None):
        """Rayleigh step: a deep inlet zone followed by a land.

        ``h_prof = step_depth`` for ``theta < theta_s = step_fraction beta``
        and 0 on the land. The step line ``theta_s`` is a forced mesh line and
        the film is element-constant in the Reynolds solve.

        Parameters
        ----------
        step_depth : float, pint.Quantity
            Step height ``h1 - h2``, m, positive.
        step_fraction : float, optional
            Fraction of the arc on the deep side, ``L1 / (L1 + L2)``, in
            ``(0, 1)``. Default is the optimum infinite Rayleigh step,
            ``RAYLEIGH_STEP_FRACTION`` (0.7213).

        Returns
        -------
        FilmProfile
        """
        if step_depth is None or not float(step_depth) > 0.0:
            raise ValueError(f"step_depth must be positive (m), got {step_depth}")
        frac = RAYLEIGH_STEP_FRACTION if step_fraction is None else float(step_fraction)
        if not 0.0 < frac < 1.0:
            raise ValueError(f"step_fraction must be in (0, 1), got {step_fraction}")
        return cls("step", step_depth=float(step_depth), step_fraction=frac)

    @classmethod
    @check_units
    def crown(cls, depth, centre_radius=None, centre_angle=None):
        """Spherical crown (convex pad), paraboloid form.

        ``h_prof = depth rho^2 / rho_max^2`` with ``rho`` the distance from the
        crown centre in the pad plane and ``rho_max`` the distance from the
        centre to the farthest pad corner, so ``depth`` is the film increase at
        that corner (sphere radius ``rho_max^2 / (2 depth)``).

        Parameters
        ----------
        depth : float, pint.Quantity
            Crown height at the farthest corner, m, positive.
        centre_radius : float, pint.Quantity, optional
            Radius of the crown centre, m. Default is the mid radius.
        centre_angle : float, pint.Quantity, optional
            Angle of the crown centre from the leading edge, rad. Default is
            the mid arc.

        Returns
        -------
        FilmProfile
        """
        if depth is None or not float(depth) > 0.0:
            raise ValueError(f"crown depth must be positive (m), got {depth}")
        return cls(
            "crown",
            depth=float(depth),
            centre_radius=None if centre_radius is None else float(centre_radius),
            centre_angle=None if centre_angle is None else float(centre_angle),
        )

    @classmethod
    def user(cls, profile, forced_radii=(), forced_angles=(), piecewise_constant=False):
        """User profile: a callable ``profile(r, theta)`` or a nodal grid.

        Parameters
        ----------
        profile : callable or array_like
            ``profile(r, theta) -> h_prof`` (m) evaluated on arrays of node
            coordinates (``theta`` from the leading edge), or an
            ``(n_radial, n_theta)`` array of nodal values on the film mesh.
        forced_radii, forced_angles : sequence of float, optional
            Radii (m) and angles (rad) that must be mesh lines (slope breaks
            or steps of the profile). Default none.
        piecewise_constant : bool, optional
            Evaluate a callable at the element centroids and hold it constant
            over each element in the Reynolds solve (for steps and pockets
            whose edges are forced mesh lines). Default is False (nodal
            values, interpolated).

        Returns
        -------
        FilmProfile
        """
        if not callable(profile):
            profile = np.array(profile, dtype=float)
            if profile.ndim != 2:
                raise ValueError(
                    "a nodal user profile must be an (n_radial, n_theta) array"
                )
            if piecewise_constant:
                raise ValueError("piecewise_constant needs a callable profile")
        return cls(
            "user",
            profile=profile,
            forced_radii=tuple(float(v) for v in forced_radii),
            forced_angles=tuple(float(v) for v in forced_angles),
            piecewise_constant=bool(piecewise_constant),
        )

    @classmethod
    def create(cls, profile):
        """A :class:`FilmProfile` from the ``profile`` argument of a bearing.

        Parameters
        ----------
        profile : None, str, FilmProfile, callable or array_like
            None or ``"flat"``: no profile; a :class:`FilmProfile`; a callable
            or a nodal array (user profile). The other kinds need parameters:
            build them with their constructor (or use ``FixedPadThrust``).

        Returns
        -------
        FilmProfile or None
            None when the pad is flat.
        """
        if profile is None:
            return None
        if isinstance(profile, FilmProfile):
            return None if profile.is_flat else profile
        if isinstance(profile, str):
            if profile in ("flat", "flat_land"):
                return None
            if profile in PROFILE_KINDS:
                raise ValueError(
                    f"profile={profile!r} needs parameters: pass "
                    f"FilmProfile.{profile}(...) (or use FixedPadThrust)"
                )
            raise ValueError(
                f"profile must be None, 'flat', a FilmProfile, a callable or a nodal "
                f"array, got {profile!r}"
            )
        return cls.user(profile)

    @property
    def is_flat(self):
        """Whether the profile is identically zero."""
        return self.kind == "flat"

    @property
    def piecewise_constant(self):
        """Whether the film is element-constant in the Reynolds solve."""
        return self.kind == "step" or bool(self.params.get("piecewise_constant", False))

    def forced_lines(self, inner_radius, outer_radius, pad_arc):
        """Radii and angles that must be mesh lines.

        Parameters
        ----------
        inner_radius, outer_radius : float
            Pad radii, m.
        pad_arc : float
            Pad arc, rad.

        Returns
        -------
        radii, angles : tuple of float
        """
        if self.kind == "taper_land":
            frac = self.params["land_fraction"]
            return (), (() if frac == 0.0 else ((1.0 - frac) * pad_arc,))
        if self.kind == "step":
            return (), (self.params["step_fraction"] * pad_arc,)
        if self.kind == "user":
            return self.params["forced_radii"], self.params["forced_angles"]
        return (), ()

    def characteristic_depth(self, inner_radius, outer_radius, pad_arc):
        """Depth scale of the profile (for initial guesses), m.

        Parameters
        ----------
        inner_radius, outer_radius : float
            Pad radii, m.
        pad_arc : float
            Pad arc, rad.

        Returns
        -------
        float
            Taper, step or crown depth; the range of a user profile over a
            21 x 21 sampling; 0 for a flat pad.
        """
        if self.kind == "taper_land":
            return self.params["taper_depth"]
        if self.kind == "step":
            return self.params["step_depth"]
        if self.kind == "crown":
            return self.params["depth"]
        if self.kind == "user":
            prof = self.params["profile"]
            if callable(prof):
                r, t = np.meshgrid(
                    np.linspace(inner_radius, outer_radius, 21),
                    np.linspace(0.0, pad_arc, 21),
                )
                v = np.asarray(prof(r.ravel(), t.ravel()), dtype=float)
            else:
                v = prof
            return float(np.max(v) - np.min(v))
        return 0.0

    def evaluate(self, r, theta, inner_radius, outer_radius, pad_arc):
        """Profile at points ``(r, theta)`` of the pad, m.

        On the step line and the taper-land junction the land value (0) is
        returned. A nodal user array cannot be evaluated at arbitrary points
        (see :meth:`nodal`).

        Parameters
        ----------
        r, theta : numpy.ndarray
            Radii (m) and angles from the leading edge (rad).
        inner_radius, outer_radius : float
            Pad radii, m.
        pad_arc : float
            Pad arc, rad.

        Returns
        -------
        numpy.ndarray
            ``h_prof``, same shape as ``r``.
        """
        r = np.asarray(r, dtype=float)
        theta = np.asarray(theta, dtype=float)
        tol = 1e-12 * pad_arc
        if self.kind == "flat":
            return np.zeros(np.broadcast(r, theta).shape)
        if self.kind == "taper_land":
            d = self.params["taper_depth"]
            th_t = (1.0 - self.params["land_fraction"]) * pad_arc
            taper = theta < th_t - tol
            if self.params["radial_taper"]:
                r_m = 0.5 * (inner_radius + outer_radius)
                depth = d * r * np.sin(th_t - theta) / (r_m * np.sin(th_t))
            else:
                depth = d * (1.0 - theta / th_t) * np.ones_like(r)
            return np.where(taper, depth, 0.0)
        if self.kind == "step":
            th_s = self.params["step_fraction"] * pad_arc
            return np.where(
                theta < th_s - tol, self.params["step_depth"], 0.0
            ) * np.ones_like(r)
        if self.kind == "crown":
            rc = self.params["centre_radius"]
            tc = self.params["centre_angle"]
            rc = 0.5 * (inner_radius + outer_radius) if rc is None else rc
            tc = 0.5 * pad_arc if tc is None else tc

            def rho2(rr, tt):
                return rr**2 + rc**2 - 2.0 * rr * rc * np.cos(tt - tc)

            rho2_max = max(
                rho2(rr, tt)
                for rr in (inner_radius, outer_radius)
                for tt in (0.0, pad_arc)
            )
            return self.params["depth"] * rho2(r, theta) / rho2_max
        prof = self.params["profile"]
        if not callable(prof):
            raise ValueError("a nodal user profile has values on the mesh nodes only")
        return np.asarray(prof(r, theta), dtype=float) * np.ones(
            np.broadcast(r, theta).shape
        )

    def nodal(self, mesh, inner_radius, outer_radius, pad_arc):
        """Profile at the nodes of a sector mesh, ``(n_nodes,)``, m.

        Parameters
        ----------
        mesh : StructuredMesh
            Polar film mesh of the pad.
        inner_radius, outer_radius : float
            Pad radii, m.
        pad_arc : float
            Pad arc, rad.

        Returns
        -------
        numpy.ndarray
        """
        if self.kind == "user" and not callable(self.params["profile"]):
            grid = self.params["profile"]
            if grid.shape != (mesh.n1, mesh.n2):
                raise ValueError(
                    f"the nodal user profile has shape {grid.shape}; the film mesh is "
                    f"({mesh.n1}, {mesh.n2}) (n_radial, n_theta)"
                )
            return mesh.from_grid(grid).astype(float)
        return self.evaluate(
            mesh.s1_nodes, mesh.s2_nodes, inner_radius, outer_radius, pad_arc
        )

    def element_values(self, mesh, inner_radius, outer_radius, pad_arc):
        """Element-constant profile at the coefficient points, ``(n_elements, 4)``.

        Used for piecewise-constant profiles (the step), evaluated at the
        element centroids.

        Parameters
        ----------
        mesh : StructuredMesh
            Polar film mesh of the pad.
        inner_radius, outer_radius : float
            Pad radii, m.
        pad_arc : float
            Pad arc, rad.

        Returns
        -------
        numpy.ndarray
        """
        conn = mesh.conn
        rc = 0.25 * mesh.s1_nodes[conn].sum(axis=1)
        tc = 0.25 * mesh.s2_nodes[conn].sum(axis=1)
        v = self.evaluate(rc, tc, inner_radius, outer_radius, pad_arc)
        return np.ascontiguousarray(np.repeat(v[:, None], 4, axis=1))


class ThrustPadGeometry:
    """Immutable geometry of a set of identical sector pads.

    Tilting pads (point or line pivot) or fixed pads, flat or with a machined
    :class:`FilmProfile`.

    Parameters
    ----------
    inner_radius, outer_radius : float
        Pad radii ``r_i < r_o``, m.
    pad_arc : float
        Pad angle ``beta``, rad.
    n_pads : int
        Number of pads; ``n_pads * pad_arc`` must not exceed ``2 pi``.
    pivot_radius : float, optional
        Pivot radius ``r_p``, m, strictly between the pad radii (for a fixed
        pad, the reference point of the basis). Default is the mid radius.
    pivot_angle : float, optional
        Pivot angle ``theta_p`` from the leading edge, rad, strictly inside the
        arc. Default is ``0.6 * pad_arc`` for a tilting pad and
        ``0.5 * pad_arc`` (reference point) for a fixed pad.
    first_pad_angle : float, optional
        Global angle ``psi_0`` of the leading edge of pad 0, rad. Default 0.
    load_direction : int, optional
        ``+1`` carries the load in ``+z``, ``-1`` in ``-z`` (``s_f``). Default
        is +1.
    pivot_type : str, optional
        Tilting pads: ``"point"`` (default): the pad pitches and rolls
        (``eta = (a, b)``); ``"line"``: a radial pivot line at ``theta_p``, the
        pad pitches only (``eta = (a,)``; its roll follows the collar). Ignored
        for fixed pads.
    pad_type : str, optional
        ``"tilting"`` (default) or ``"fixed"`` (no pad tilts, ``eta`` empty).
    pivot_flexible : bool, optional
        Tilting pads: the pivot has an axial coordinate ``z_pk`` (a flexible
        pivot, :mod:`ross.bearings.thrust.pivot`), the first pad coordinate.
        Default is False (rigid pivot).
    profile : FilmProfile, optional
        Machined film profile of every pad (see :meth:`FilmProfile.create`
        for the accepted forms). Default None (flat pads).
    n_radial, n_theta : int, optional
        Film mesh nodes along the radius and the angle. Defaults 17 and 21.
    mesh_grading : float, optional
        Grading blend factor of the film mesh (cosine in ``r``, toward the
        trailing edge in ``theta``), in ``[0, 1)``. Default is 0.5.
    quadrature : str, optional
        ``"gauss"`` (default) or ``"centroid"``, see
        :class:`~ross.bearings.film.mesh.StructuredMesh`.

    Attributes
    ----------
    mesh : StructuredMesh
        Film mesh of one pad.
    basis : numpy.ndarray
        ``(n_nodes, 3)`` nodal values ``Phi`` of ``{1, x, y}`` (read-only).
    load_vectors : numpy.ndarray
        ``(n_nodes, 3)`` ``S = M Phi`` (read-only).
    pad_angles : numpy.ndarray
        Leading-edge angles ``psi_k`` of the pads, rad.
    pivot_angles : numpy.ndarray
        Global angles ``Psi_k = psi_k + theta_p`` of the pivots, rad.
    pad_length : float
        Arc length at the pivot radius, ``r_p * beta``, m.
    tilt_indices : tuple of int
        Basis coefficients moved by the pad tilts: ``(1, 2)`` for a point
        pivot, ``(1,)`` for a line pivot, ``()`` for a fixed pad.
    eta_indices : tuple of int
        Basis coefficient moved by each pad coordinate ``eta_k``:
        ``tilt_indices``, preceded by 0 (the pivot compression on ``c_0``) for
        a flexible pivot.
    profile : FilmProfile or None
        The profile (None for flat pads).
    profile_nodal : numpy.ndarray
        ``(n_nodes,)`` profile at the nodes, m (zeros for flat pads;
        read-only).
    profile_elements : numpy.ndarray or None
        ``(n_elements, 4)`` element-constant profile used by the Reynolds solve
        of a piecewise-constant profile (the step); None otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=5, n_theta=7)
    >>> round(geo.pivot_radius, 6), round(float(np.rad2deg(geo.pivot_angle)), 6)
    (0.085725, 30.0)
    >>> float(geo.film_thickness([50e-6, 0.0, 0.0]).max())
    5e-05
    """

    def __init__(
        self,
        inner_radius,
        outer_radius,
        pad_arc,
        n_pads,
        pivot_radius=None,
        pivot_angle=None,
        first_pad_angle=0.0,
        load_direction=1,
        pivot_type="point",
        pad_type="tilting",
        profile=None,
        pivot_flexible=False,
        n_radial=17,
        n_theta=21,
        mesh_grading=0.5,
        quadrature="gauss",
    ):
        ri, ro, beta = float(inner_radius), float(outer_radius), float(pad_arc)
        if not 0.0 < ri < ro:
            raise ValueError(
                f"pad radii must satisfy 0 < inner < outer, got {ri} and {ro}"
            )
        n_pads_int = int(n_pads)
        if n_pads_int != n_pads or n_pads_int < 1:
            raise ValueError(f"n_pads must be a positive integer, got {n_pads}")
        if not 0.0 < beta:
            raise ValueError(f"pad_arc must be positive, got {beta}")
        if n_pads_int * beta > 2.0 * np.pi * (1.0 + 1e-12):
            raise ValueError(
                f"{n_pads_int} pads of {np.rad2deg(beta):.4g} deg do not fit in 360 deg"
            )
        if pad_type not in PAD_TYPES:
            raise ValueError(
                f"pad_type must be one of {list(PAD_TYPES)}, got {pad_type!r}"
            )
        rp = 0.5 * (ri + ro) if pivot_radius is None else float(pivot_radius)
        if pivot_angle is None:
            thp = (0.6 if pad_type == "tilting" else 0.5) * beta
        else:
            thp = float(pivot_angle)
        if not ri < rp < ro:
            raise ValueError(
                f"pivot_radius ({rp}) must lie strictly between the pad radii ({ri}, {ro})"
            )
        if not 0.0 < thp < beta:
            raise ValueError(
                f"pivot_angle ({thp}) must lie strictly inside the pad arc (0, {beta})"
            )
        if load_direction not in (1, -1):
            raise ValueError(f"load_direction must be +1 or -1, got {load_direction}")
        if pivot_type not in ("point", "line"):
            raise ValueError(
                f"pivot_type must be 'point' or 'line', got {pivot_type!r}"
            )
        if int(n_radial) < 3 or int(n_theta) < 3:
            raise ValueError("the film mesh needs at least 3 nodes in each direction")

        self.inner_radius, self.outer_radius, self.pad_arc = ri, ro, beta
        self.n_pads = n_pads_int
        self.pivot_radius, self.pivot_angle = rp, thp
        self.first_pad_angle = float(first_pad_angle)
        self.load_direction = int(load_direction)
        self.pivot_type = pivot_type
        self.pad_type = pad_type
        if pivot_flexible not in (True, False):
            raise ValueError(
                f"pivot_flexible must be True or False, got {pivot_flexible!r}"
            )
        if pivot_flexible and pad_type == "fixed":
            raise ValueError(
                "fixed pads have no pivot (pivot_flexible applies to tilting pads)"
            )
        self.pivot_flexible = bool(pivot_flexible)
        self.profile = FilmProfile.create(profile)
        self.n_radial, self.n_theta = int(n_radial), int(n_theta)
        self.mesh_grading = float(mesh_grading)
        self.quadrature = quadrature
        self.pad_length = rp * beta
        self.pad_area = 0.5 * (ro**2 - ri**2) * beta

        forced_r, forced_t = (
            ((), ())
            if self.profile is None
            else self.profile.forced_lines(ri, ro, beta)
        )
        self.mesh = StructuredMesh.sector(
            ri,
            ro,
            beta,
            self.n_radial,
            self.n_theta,
            grading=self.mesh_grading,
            forced_radii=forced_r,
            forced_angles=forced_t,
            quadrature=quadrature,
        )
        if self.profile is None:
            self.profile_nodal = np.zeros(self.mesh.n_nodes)
            self.profile_elements = None
        else:
            self.profile_nodal = np.asarray(
                self.profile.nodal(self.mesh, ri, ro, beta), dtype=float
            )
            self.profile_elements = (
                self.profile.element_values(self.mesh, ri, ro, beta)
                if self.profile.piecewise_constant
                else None
            )
        self.basis = self.mesh.basis((rp, thp))
        self.load_vectors = self.mesh.load_vectors(self.basis)
        self.pad_angles = (
            self.first_pad_angle + 2.0 * np.pi * np.arange(n_pads_int) / n_pads_int
        )
        self.pivot_angles = self.pad_angles + thp
        # corners and arc ends in pad-local coordinates, for the analytic h_min
        r_edges = np.array([ri, ro])
        self._corner_xy = np.array(
            [
                [r * np.sin(t - thp), r * np.cos(t - thp) - rp]
                for r in r_edges
                for t in (0.0, beta)
            ]
        )
        self._corner_rt = [(r, t) for r in r_edges for t in (0.0, beta)]
        self._collar_maps = np.array([self._collar_map(k) for k in range(n_pads_int)])
        for arr in (
            self.basis,
            self.load_vectors,
            self.pad_angles,
            self.pivot_angles,
            self._corner_xy,
            self._collar_maps,
            self.profile_nodal,
        ):
            arr.flags.writeable = False
        if self.profile_elements is not None:
            self.profile_elements.flags.writeable = False

    def with_pivot_angle(self, pivot_angle):
        """The same pads with the pivot at another angle from the leading edge.

        Parameters
        ----------
        pivot_angle : float
            Pivot angle, rad, inside ``(0, pad_arc)``.

        Returns
        -------
        ThrustPadGeometry

        Examples
        --------
        >>> import numpy as np
        >>> geo = ThrustPadGeometry(1.0, 2.0, 0.5, 4, n_radial=3, n_theta=3)
        >>> round(geo.with_pivot_angle(0.25).pivot_angle, 6), geo.with_pivot_angle(0.25).n_pads
        (0.25, 4)
        """
        return ThrustPadGeometry(
            self.inner_radius,
            self.outer_radius,
            self.pad_arc,
            self.n_pads,
            pivot_radius=self.pivot_radius,
            pivot_angle=float(pivot_angle),
            first_pad_angle=self.first_pad_angle,
            load_direction=self.load_direction,
            pivot_type=self.pivot_type,
            pad_type=self.pad_type,
            profile=self.profile,
            pivot_flexible=self.pivot_flexible,
            n_radial=self.n_radial,
            n_theta=self.n_theta,
            mesh_grading=self.mesh_grading,
            quadrature=self.quadrature,
        )

    @property
    def profiled(self):
        """Whether the pads carry a (non-flat) profile."""
        return self.profile is not None

    def film_thickness(self, c, deflection=None):
        """Nodal film thickness ``h = Phi c + h_prof + delta``.

        Parameters
        ----------
        c : array_like
            ``(c_0, c_x, c_y)``: pivot film (m), pitch and roll slopes (rad).
        deflection : array_like, optional
            ``(n_nodes,)`` elastic deflection of the pad ``delta`` in node order,
            m, positive away from the collar. Default None (rigid pad).

        Returns
        -------
        numpy.ndarray
            ``(n_nodes,)`` film thickness, m.
        """
        h = self.basis @ np.asarray(c, dtype=float)
        if self.profile is not None:
            h = h + self.profile_nodal
        if deflection is not None:
            h = h + self._deflection(deflection)
        return h

    def _deflection(self, deflection):
        d = np.asarray(deflection, dtype=float)
        if d.shape != (self.mesh.n_nodes,):
            raise ValueError(
                f"deflection must be ({self.mesh.n_nodes},) in node order, got {d.shape}"
            )
        return d

    def reynolds_film(self, c, deflection=None):
        """Film thickness in the form the Reynolds solve takes.

        Nodal values (:meth:`film_thickness`), or for a piecewise-constant
        profile (the step) values at the coefficient points with the profile
        constant over each element; the rigid film and the deflection are
        interpolated from the nodes.

        Parameters
        ----------
        c : array_like
            ``(c_0, c_x, c_y)``.
        deflection : array_like, optional
            ``(n_nodes,)`` elastic deflection, m. Default None.

        Returns
        -------
        numpy.ndarray
            ``(n_nodes,)`` or ``(n_elements, 4)`` film thickness, m.
        """
        if self.profile_elements is None:
            return self.film_thickness(c, deflection)
        rigid = self.basis @ np.asarray(c, dtype=float)
        if deflection is not None:
            rigid = rigid + self._deflection(deflection)
        return self.mesh.to_gauss(rigid, coefficient=True) + self.profile_elements

    def _minimum(self, c, deflection=None):
        """``(h_min, r, theta)`` of the film; see :meth:`minimum_film`."""
        c0, cx, cy = (float(v) for v in c)
        if self.profile is not None or deflection is not None:
            h = self.film_thickness(c, deflection)
            i = int(np.argmin(h))
            return (
                float(h[i]),
                float(self.mesh.s1_nodes[i]),
                float(self.mesh.s2_nodes[i]),
            )
        h = c0 + cx * self._corner_xy[:, 0] + cy * self._corner_xy[:, 1]
        i = int(np.argmin(h))
        best = (float(h[i]), self._corner_rt[i][0], self._corner_rt[i][1])
        amp = np.hypot(cx, cy)
        if amp > 0.0:
            # c_x sin(phi) + c_y cos(phi) = amp cos(phi - phi0) is minimal at phi0 + pi
            phi = np.arctan2(cx, cy) + np.pi
            phi = (phi + np.pi) % (2.0 * np.pi) - np.pi
            if -self.pivot_angle < phi < self.pad_arc - self.pivot_angle:
                for r in (self.inner_radius, self.outer_radius):
                    h_r = c0 - cy * self.pivot_radius - r * amp
                    if h_r < best[0]:
                        best = (h_r, r, phi + self.pivot_angle)
        return best

    def minimum_film(self, c, deflection=None):
        """Minimum film thickness over the pad.

        Flat rigid pads: exact. ``h = c_0 - c_y r_p + r (c_x sin(phi) + c_y cos(phi))``
        with ``phi = theta - theta_p`` is linear in ``r``, so its minimum lies on
        the inner or outer arc, at a corner or at the stationary angle
        ``tan(phi) = c_x / c_y`` when that angle is inside the arc. Profiled or
        deflected pads: the minimum over the film nodes (the corners are nodes;
        on a step line or a taper-land junction the land value counts).

        Parameters
        ----------
        c : array_like
            ``(c_0, c_x, c_y)``.
        deflection : array_like, optional
            ``(n_nodes,)`` elastic deflection, m. Default None.

        Returns
        -------
        float
            Minimum film thickness over the pad, m.

        Examples
        --------
        >>> import numpy as np
        >>> geo = ThrustPadGeometry(1.0, 2.0, 0.5, 4, n_radial=3, n_theta=3)
        >>> c = np.array([1e-4, -1e-4, 0.0])
        >>> bool(np.isclose(geo.minimum_film(c), geo.film_thickness(c).min()))
        True
        """
        return self._minimum(c, deflection)[0]

    def minimum_film_location(self, c, deflection=None):
        """Where the film is thinnest: ``(r, theta)``, m and rad from the leading edge.

        Parameters
        ----------
        c : array_like
            ``(c_0, c_x, c_y)``.
        deflection : array_like, optional
            ``(n_nodes,)`` elastic deflection, m. Default None.

        Returns
        -------
        tuple of float
            Radius and angle of the minimum of :meth:`minimum_film`.

        Examples
        --------
        >>> import numpy as np
        >>> geo = ThrustPadGeometry(1.0, 2.0, 0.5, 4, n_radial=3, n_theta=3)
        >>> tuple(round(v, 12) for v in geo.minimum_film_location([1e-4, -1e-4, 0.0]))
        (2.0, 0.5)
        """
        return self._minimum(c, deflection)[1:]

    @property
    def tilt_indices(self):
        """Basis coefficients moved by the pad tilts (see class docstring)."""
        if self.pad_type == "fixed":
            return ()
        return (1, 2) if self.pivot_type == "point" else (1,)

    @property
    def eta_indices(self):
        """Basis coefficient moved by each pad coordinate (see class docstring)."""
        return ((0,) if self.pivot_flexible else ()) + self.tilt_indices

    @property
    def n_eta(self):
        """Number of pad coordinates (tilts: 2 point pivot, 1 line pivot, 0 fixed;
        one more with a flexible pivot)."""
        return len(self.eta_indices)

    def _collar_map(self, k):
        idx = self.eta_indices
        sf = float(self.load_direction)
        psi = float(self.pivot_angles[k])
        s, c = np.sin(psi), np.cos(psi)
        rp = self.pivot_radius
        G = np.zeros((3, 3 + len(idx)))
        G[:, 0] = -sf * np.array([1.0, 0.0, 0.0])
        G[:, 1] = -sf * S_ALPHA * np.array([rp * s, c, s])
        G[:, 2] = -sf * S_BETA * np.array([rp * c, -s, c])
        for j, i in enumerate(idx):
            G[i, 3 + j] = 1.0
        return G

    def collar_map(self, k=0):
        """Map ``G_k`` from ``[z, alpha, beta, eta_k]`` to the film coefficients ``dc_k``.

        See the module docstring for the collar kinematics. The pad
        coordinates ``eta_k`` are the pitch (and, for a point pivot, the roll)
        slopes, preceded by the pivot compression for a flexible pivot.

        Parameters
        ----------
        k : int, optional
            Pad index. Default is 0.

        Returns
        -------
        numpy.ndarray
            ``(3, 3 + n_eta)`` matrix (read-only), ``dc_k = G_k [u; eta_k]``.

        Examples
        --------
        >>> import numpy as np
        >>> geo = ThrustPadGeometry(1.0, 2.0, 0.5, 4, first_pad_angle=-0.3, n_radial=3, n_theta=3)
        >>> (np.round(geo.collar_map(0), 12) + 0.0).tolist()
        [[-1.0, 0.0, 1.5, 0.0, 0.0], [0.0, -1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0, 1.0]]
        """
        return self._collar_maps[k]

    def collar_maps(self):
        """Maps ``G_k`` of all pads, ``(n_pads, 3, 3 + n_eta)`` (read-only)."""
        return self._collar_maps

    def global_coordinates(self, k=0):
        """Global collar-plane coordinates of the film nodes of pad ``k``.

        Parameters
        ----------
        k : int, optional
            Pad index. Default is 0.

        Returns
        -------
        X, Y : numpy.ndarray
            ``(n_nodes,)`` coordinates in the rotor x-y plane, m.
        """
        r = self.mesh.s1_nodes
        theta = self.mesh.s2_nodes
        ang = self.pad_angles[k] + theta
        return r * np.cos(ang), r * np.sin(ang)

    @staticmethod
    def collar_displacement(u, X, Y):
        """Axial displacement ``w = z + s_a alpha Y + s_b beta X`` of the collar face.

        Parameters
        ----------
        u : array_like
            Collar coordinates ``(z, alpha, beta)``, m and rad.
        X, Y : array_like
            Global coordinates in the rotor x-y plane, m.

        Returns
        -------
        numpy.ndarray
            Axial displacement, m.

        Examples
        --------
        >>> float(ThrustPadGeometry.collar_displacement([0.0, 1e-3, 0.0], 0.0, 0.1))
        0.0001
        """
        z, alpha, beta = (float(v) for v in u)
        return z + S_ALPHA * alpha * np.asarray(Y) + S_BETA * beta * np.asarray(X)
