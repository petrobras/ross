"""Pivot laws and pad inertia of a tilting-pad thrust bearing.

Flexible pivot
--------------
With a flexible pivot each tilting pad gets an axial coordinate ``z_pk``: the
pivot compression, positive when the pad moves away from the collar, so it
adds to the pivot film (``dc_0 = dz_pk``, the column of
:meth:`~ross.bearings.thrust.geometry.ThrustPadGeometry.collar_map`). The pad
is in equilibrium when the film load equals the pivot force::

    Q_0,k = F_p(z_pk)

Two laws:

- :class:`LinearPivot`, ``F_p = k_p z_p``;
- :class:`HertzPivot`, a sphere of radius ``R1`` on a flat seat or in a
  conformal (concave) seat of radius ``R2 > R1`` (Johnson 1985, ch. 4)::

      E*    = [(1 - nu_1^2)/E_1 + (1 - nu_2^2)/E_2]^-1
      R_eff = R1  (flat)   or   R1 R2 / (R2 - R1)  (conformal)
      delta(F) = (9 F^2 / (16 R_eff E*^2))^(1/3),   F(delta) = 4/3 E* R_eff^(1/2) delta^(3/2)
      k_p(F)   = dF/d delta = 1.5 F / delta = 2 E* (R_eff delta)^(1/2)

  The law is nonlinear in the equilibrium (per pad, from that pad's own load)
  and its tangent ``k_p`` enters the condensation. Zero load or zero radius
  gives a zero tangent and is rejected (B10).

The pivot spring adds ``k_p`` to the ``z_pk`` diagonal of the pad stiffness
``K5_k``; a rigid pivot has no ``z_pk``.

Pad inertia
-----------
The pad is a rigid body that rotates about its pivot contact point, on the
back face of the pad below the pivot (pad-local ``x = y = 0``, height
``zeta = 0``; the film surface is at ``zeta = t``). A rigid motion with the
pivot displacement ``z_p`` and the tilts ``(a, b)`` (the slopes ``c_x``,
``c_y`` they give the film) moves a pad point ``(x, y, zeta)`` axially by
``z_p + a x + b y`` and in-plane by ``-a zeta``, ``-b zeta``, so the kinetic
energy gives the mass matrix on ``(z_p, a, b)``::

    M_pad = rho int_V [[1, x, y], [x, x^2 + zeta^2, x y], [y, x y, y^2 + zeta^2]] dV

It holds the parallel-axis terms by construction (B16: not the inertia about
the centroid). ``M_eta`` is its ``(a, b)`` block for a rigid point pivot (with
the product of inertia ``I_xy``, since the pivot is off the sector's axes),
the full matrix with a flexible point pivot, ``(z_p, a)`` for a flexible line
pivot and ``(a,)`` for a rigid line pivot: :func:`pad_inertia`.

References
----------
Johnson, K. L. (1985). Contact Mechanics. Cambridge University Press.
doi:10.1017/CBO9781139171731
"""

from dataclasses import dataclass

import numpy as np

from ross.bearings.thrust.plate import hertz_contact_radius

__all__ = [
    "PivotLaw",
    "LinearPivot",
    "HertzPivot",
    "effective_modulus",
    "effective_radius",
    "pad_mass_matrix",
    "pad_inertia",
    "pivot_law",
]


def effective_modulus(E1, nu1, E2, nu2):
    """Hertz contact modulus ``E* = [(1 - nu_1^2)/E_1 + (1 - nu_2^2)/E_2]^-1``.

    Parameters
    ----------
    E1, E2 : float
        Young's moduli of the two bodies, Pa, positive.
    nu1, nu2 : float
        Poisson ratios, in ``(-1, 0.5]``.

    Returns
    -------
    float
        ``E*``, Pa.

    Examples
    --------
    >>> round(effective_modulus(206.8e9, 0.3, 206.8e9, 0.3) / 1e9, 4)
    113.6264
    """
    E1, E2, nu1, nu2 = float(E1), float(E2), float(nu1), float(nu2)
    if not (E1 > 0.0 and E2 > 0.0):
        raise ValueError("the Young's moduli of the pivot and the pad must be positive")
    if not (-1.0 < nu1 <= 0.5 and -1.0 < nu2 <= 0.5):
        raise ValueError("the Poisson ratios must be in (-1, 0.5]")
    return 1.0 / ((1.0 - nu1**2) / E1 + (1.0 - nu2**2) / E2)


def effective_radius(sphere_radius, seat_radius=None):
    """Hertz effective radius of a sphere on a flat or conformal seat.

    Parameters
    ----------
    sphere_radius : float
        Sphere radius ``R1``, m, positive.
    seat_radius : float, optional
        Radius ``R2`` of a concave (conformal) seat, m, larger than ``R1``.
        Default None: flat seat.

    Returns
    -------
    float
        ``R1`` (flat) or ``R1 R2 / (R2 - R1)`` (conformal), m.

    Examples
    --------
    >>> effective_radius(0.02), round(effective_radius(0.02, 0.025), 12)
    (0.02, 0.1)
    """
    R1 = float(sphere_radius)
    if not R1 > 0.0:
        raise ValueError("pivot_sphere_radius must be positive")
    if seat_radius is None:
        return R1
    R2 = float(seat_radius)
    if not R2 > R1:
        raise ValueError("pivot_seat_radius must exceed pivot_sphere_radius")
    return R1 * R2 / (R2 - R1)


class PivotLaw:
    """Axial force-deflection law of a flexible pivot (base class).

    ``force(delta)`` is the pivot force at the compression ``delta`` (m),
    ``deflection(force)`` its inverse, ``stiffness(delta)`` the tangent
    ``dF/d delta``.
    """

    #: Whether the law is linear (a constant stiffness).
    linear = True

    def force(self, delta):  # pragma: no cover - abstract
        """Return the pivot reaction force at compression ``delta`` (m), N."""
        raise NotImplementedError

    def deflection(self, force):  # pragma: no cover - abstract
        """Return the pivot compression at ``force`` (N), m."""
        raise NotImplementedError

    def stiffness(self, delta):  # pragma: no cover - abstract
        """Return the tangent pivot stiffness ``dF/d delta`` at ``delta`` (m), N/m."""
        raise NotImplementedError

    def stiffness_at_force(self, force):
        """Tangent stiffness at the compression that carries ``force``, N/m."""
        return self.stiffness(self.deflection(force))


@dataclass(frozen=True)
class LinearPivot(PivotLaw):
    """Linear pivot spring ``F = k_p delta``.

    Parameters
    ----------
    stiffness_value : float
        ``k_p``, N/m, positive.

    Examples
    --------
    >>> law = LinearPivot(2e9)
    >>> law.deflection(1e4), law.stiffness(0.0)
    (5e-06, 2000000000.0)
    """

    stiffness_value: float

    def __post_init__(self):
        if not float(self.stiffness_value) > 0.0:
            raise ValueError("pivot_stiffness must be positive")
        object.__setattr__(self, "stiffness_value", float(self.stiffness_value))

    def force(self, delta):
        """Pivot force at the compression ``delta``, N."""
        return self.stiffness_value * np.asarray(delta, dtype=float)

    def deflection(self, force):
        """Compression under ``force``, m."""
        return np.asarray(force, dtype=float) / self.stiffness_value

    def stiffness(self, delta):
        """Tangent stiffness, N/m (constant)."""
        return (
            np.full(np.shape(delta), self.stiffness_value)
            if np.ndim(delta)
            else self.stiffness_value
        )


@dataclass(frozen=True)
class HertzPivot(PivotLaw):
    """Hertz sphere pivot on a flat or conformal seat.

    Parameters
    ----------
    sphere_radius : float
        Sphere radius ``R1``, m.
    seat_radius : float, optional
        Concave seat radius ``R2 > R1``, m. Default None (flat seat).
    elastic_modulus, poisson : float
        Pivot (sphere) material, Pa and -.
    seat_modulus, seat_poisson : float
        Seat (pad) material, Pa and -.

    Examples
    --------
    >>> law = HertzPivot(0.02, None, 206.8e9, 0.3, 206.8e9, 0.3)
    >>> d = law.deflection(8711.0)
    >>> round(d * 1e6, 4), round(law.stiffness(d) / (1.5 * 8711.0 / d), 12)
    (54.8812, 1.0)
    """

    sphere_radius: float
    seat_radius: object
    elastic_modulus: float
    poisson: float
    seat_modulus: float
    seat_poisson: float

    linear = False

    @property
    def effective_radius(self):
        """``R_eff``, m."""
        return effective_radius(self.sphere_radius, self.seat_radius)

    @property
    def effective_modulus(self):
        """``E*``, Pa."""
        return effective_modulus(
            self.elastic_modulus, self.poisson, self.seat_modulus, self.seat_poisson
        )

    def __post_init__(self):
        # validate once
        self.effective_radius  # noqa: B018
        self.effective_modulus  # noqa: B018

    def force(self, delta):
        """Pivot force ``4/3 E* R_eff^(1/2) delta^(3/2)`` (zero for ``delta <= 0``), N."""
        d = np.maximum(np.asarray(delta, dtype=float), 0.0)
        return (
            4.0 / 3.0 * self.effective_modulus * np.sqrt(self.effective_radius) * d**1.5
        )

    def deflection(self, force):
        """Compression ``(9 F^2 / (16 R_eff E*^2))^(1/3)``, m."""
        F = np.asarray(force, dtype=float)
        return np.cbrt(
            9.0 * F**2 / (16.0 * self.effective_radius * self.effective_modulus**2)
        )

    def stiffness(self, delta):
        """Tangent ``2 E* (R_eff delta)^(1/2)`` (``= 1.5 F / delta``), N/m."""
        d = np.maximum(np.asarray(delta, dtype=float), 0.0)
        return 2.0 * self.effective_modulus * np.sqrt(self.effective_radius * d)

    def contact_radius(self, force):
        """Hertz contact radius ``(3 F R_eff / (4 E*))^(1/3)`` at ``force``, m."""
        return hertz_contact_radius(
            force, self.effective_radius, self.effective_modulus
        )


def pivot_law(
    pivot_stiffness,
    sphere_radius=None,
    seat_radius=None,
    elastic_modulus=None,
    poisson=None,
    pad_modulus=206.8e9,
    pad_poisson=0.3,
):
    """The pivot law of the element inputs.

    Parameters
    ----------
    pivot_stiffness : None, float or str
        None (rigid pivot), a stiffness in N/m (linear) or ``"hertz"``.
    sphere_radius, seat_radius : float, optional
        Hertz radii ``R1`` and ``R2`` (``"hertz"``), m.
    elastic_modulus, poisson : float, optional
        Pivot material (``"hertz"``); None takes the pad values.
    pad_modulus, pad_poisson : float, optional
        Pad (seat) material. Defaults are steel.

    Returns
    -------
    PivotLaw or None
        None for a rigid pivot.

    Examples
    --------
    >>> pivot_law(None) is None, type(pivot_law(1e9)).__name__
    (True, 'LinearPivot')
    >>> pivot_law("hertz", sphere_radius=0.02).effective_radius
    0.02
    """
    if pivot_stiffness is None:
        return None
    if isinstance(pivot_stiffness, str):
        if pivot_stiffness != "hertz":
            raise ValueError(
                f"pivot_stiffness must be None, a stiffness in N/m or 'hertz', got {pivot_stiffness!r}"
            )
        if sphere_radius is None:
            raise ValueError('pivot_stiffness="hertz" requires pivot_sphere_radius')
        return HertzPivot(
            float(sphere_radius),
            None if seat_radius is None else float(seat_radius),
            float(pad_modulus if elastic_modulus is None else elastic_modulus),
            float(pad_poisson if poisson is None else poisson),
            float(pad_modulus),
            float(pad_poisson),
        )
    return LinearPivot(float(pivot_stiffness))


def _sector_moments(geometry):
    """Area moments of the pad sector in the pivot frame.

    Returns ``(A, Sx, Sy, Ixx, Iyy, Ixy)`` with ``Sx = int x dA``,
    ``Ixx = int x^2 dA``, ``Ixy = int x y dA`` (closed form; ``x = r sin(phi)``,
    ``y = r cos(phi) - r_p``, ``phi = theta - theta_p``).
    """
    ri, ro = geometry.inner_radius, geometry.outer_radius
    rp, thp, beta = geometry.pivot_radius, geometry.pivot_angle, geometry.pad_arc
    p0, p1 = -thp, beta - thp
    R2 = 0.5 * (ro**2 - ri**2)
    R3 = (ro**3 - ri**3) / 3.0
    R4 = 0.25 * (ro**4 - ri**4)
    i_cos = np.sin(p1) - np.sin(p0)
    i_sin = np.cos(p0) - np.cos(p1)
    i_cos2 = 0.5 * (p1 - p0) + 0.25 * (np.sin(2 * p1) - np.sin(2 * p0))
    i_sin2 = 0.5 * (p1 - p0) - 0.25 * (np.sin(2 * p1) - np.sin(2 * p0))
    i_sc = 0.5 * (np.sin(p1) ** 2 - np.sin(p0) ** 2)
    A = R2 * beta
    Sx = R3 * i_sin
    Sy = R3 * i_cos - rp * A
    Ixx = R4 * i_sin2
    Iyy = R4 * i_cos2 - 2.0 * rp * R3 * i_cos + rp**2 * A
    Ixy = R4 * i_sc - rp * R3 * i_sin
    return A, Sx, Sy, Ixx, Iyy, Ixy


def pad_mass_matrix(geometry, thickness, density):
    """Mass matrix of a rigid sector pad about its pivot contact point.

    ``M_pad = rho int_V [[1, x, y], [x, x^2 + zeta^2, x y],
    [y, x y, y^2 + zeta^2]] dV`` on ``(z_p, a, b)``, the pad extruded from
    the contact point (``zeta = 0``, back face) to the film surface
    (``zeta = t``); closed-form sector integrals.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry (radii, arc, pivot).
    thickness : float
        Pad thickness ``t``, m.
    density : float
        Pad density, kg/m^3.

    Returns
    -------
    numpy.ndarray
        ``(3, 3)``: kg, kg m, kg m^2 entries.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.thrust.geometry import ThrustPadGeometry
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=5, n_theta=7)
    >>> M = pad_mass_matrix(geo, 0.02858, 7850.0)
    >>> round(float(M[0, 0]), 4)  # pad mass, kg
    0.9592
    """
    t, rho = float(thickness), float(density)
    if not t > 0.0:
        raise ValueError("pad_thickness must be positive")
    if not rho >= 0.0:
        raise ValueError("pad_density must be non-negative")
    A, Sx, Sy, Ixx, Iyy, Ixy = _sector_moments(geometry)
    z2 = A * t**3 / 3.0
    return rho * np.array(
        [
            [A * t, Sx * t, Sy * t],
            [Sx * t, Ixx * t + z2, Ixy * t],
            [Sy * t, Ixy * t, Iyy * t + z2],
        ]
    )


def pad_inertia(geometry, thickness, density):
    """Pad inertia ``M_eta`` on the pad coordinates of a geometry.

    The rows and columns of :func:`pad_mass_matrix` that belong to the pad
    coordinates ``eta_k`` of the geometry
    (:attr:`~ross.bearings.thrust.geometry.ThrustPadGeometry.eta_indices`):
    ``(a, b)`` for a rigid point pivot, ``(z_p, a, b)`` for a flexible one,
    ``(a,)`` or ``(z_p, a)`` for a line pivot, nothing for a fixed pad.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry.
    thickness : float
        Pad thickness, m.
    density : float
        Pad density, kg/m^3.

    Returns
    -------
    numpy.ndarray
        ``(n_eta, n_eta)``.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.thrust.geometry import ThrustPadGeometry
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=5, n_theta=7)
    >>> pad_inertia(geo, 0.02858, 7850.0).shape
    (2, 2)
    """
    M = pad_mass_matrix(geometry, thickness, density)
    idx = np.array(geometry.eta_indices, dtype=int)
    return M[np.ix_(idx, idx)]
