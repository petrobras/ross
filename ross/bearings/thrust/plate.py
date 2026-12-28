"""Elastic bending of a thrust pad: Mindlin-Reissner plate (TEHD).

The pad is a Mindlin-Reissner plate on its mid-surface, meshed with the film
mesh (:class:`~ross.bearings.film.mesh.StructuredMesh`): isoparametric
bilinear (Q4) elements on the film nodes in the pad-local Cartesian frame
``(x, y)`` (``x`` along the motion, ``y`` radial, origin at the pivot), three
unknowns per node: the deflection ``w`` and the rotations ``beta_x``,
``beta_y`` of the normal. Kinematics (``z'`` across the pad, positive in the
direction of ``w``)::

    u = z' beta_x,  v = z' beta_y,
    kappa = (d beta_x/dx, d beta_y/dy, d beta_x/dy + d beta_y/dx),
    gamma = (dw/dx + beta_x, dw/dy + beta_y)          (Kirchhoff: gamma = 0)

with bending rigidity ``D = E t^3 / (12 (1 - nu^2))`` and transverse shear
rigidity ``k G t`` (``k = 5/6``). The transverse shear strains are the MITC4
assumed strains (Bathe and Dvorkin 1985: covariant shear tied at the edge
mid-points), which pass the patch tests and have no spurious zero-energy
modes; ``shear="reduced"`` selects the one-point (selective reduced)
integration of the shear energy instead, kept for comparison.

``w`` is positive away from the collar, so it adds to the film thickness:
``delta = w``. Loads:

- the film pressure above the ambient (gauge) pressure, ``p - p_ref``, which
  pushes the pad surface away from the collar; the nodal forces are
  ``M_film (p - p_ref)`` with the consistent mass matrix of the film mesh
  (the same matrix as the generalised film forces ``Q = S^T (p - p_ref)``, so
  the plate carries exactly the film load);
- the thermal moment ``M_T = E alpha / (1 - nu) int (T - T_ref) z' dz'`` of the
  pad temperature field (``z' = depth - t/2``); a uniform temperature gives no
  moment, a pad hotter at the film surface bows toward the collar at the
  pivot and away from it at the edges (crowning), with the free-plate
  curvature ``alpha dT / t`` for a linear through-thickness difference ``dT``.

Supports (:class:`PadPlate`), defined so that the answer converges with the
mesh (a point clamp of a Mindlin plate is log-singular): a stiff distributed
spring ``k_s = SUPPORT_STIFFNESS_FACTOR * E / t`` per unit area on ``w``

- point pivot: over a disk of radius ``patch_radius`` centred at the pivot,
  integrated over the exact disk-element intersections (the patch area does
  not depend on the mesh);
- line pivot: over the strip ``|x| <= patch_radius`` along the pivot line;
- fixed pad: over the whole back face (Winkler foundation).

The rigid motion of a tilting pad is carried by its tilts (and pivot
displacement), so the least-squares rigid motion ``a + b x + c y`` of the
plate over the support region is subtracted: the deflection ``delta`` is the
elastic bending only, with zero mean and zero rotation over the support.
Two compliance matrices per geometry are built with one factorisation::

    delta = C_p (p - p_ref) + C_T T_pad + delta_0

(``C_T`` on the layered pad temperature field of the conduction model,
``delta_0`` an initial crown). ``delta`` adds to the film thickness
(``h = ... + delta``); it is a fixed-point unknown of the operating point
(:class:`DeflectionCoupling`): each outer evaluation solves the equilibrium at
a frozen deflection and returns the deflection of the new pressure (and pad
temperature); the outer loop under-relaxes it by ``DEFLECTION_RAMP`` (0.25,
0.5, then 1) over its first iterations.

References
----------
Bathe, K. J., Dvorkin, E. N. (1985). A four-node plate bending element based
on Mindlin/Reissner plate theory and a mixed interpolation. Int. J. Numer.
Methods Eng. 21, 367-383. doi:10.1002/nme.1620210213
"""

import weakref
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.sparse.linalg import spsolve

from ross.bearings.film.loops import count_factorization

__all__ = [
    "MindlinPlate",
    "PadPlate",
    "PlateOptions",
    "pad_plate",
    "default_patch_radius",
    "hertz_contact_radius",
    "check_patch_radius",
    "DeflectionCoupling",
    "DEFLECTION_RAMP",
    "thermal_depth_weights",
    "thickness_depth_weights",
    "SUPPORT_STIFFNESS_FACTOR",
    "PATCH_RADIUS_FRACTION",
    "SHEAR_CORRECTION",
]

#: Support spring per unit area, in units of ``E / t`` (a stiff Winkler foundation).
SUPPORT_STIFFNESS_FACTOR = 1e3
#: Default patch radius (no Hertz pivot), in units of ``r_o - r_i``.
PATCH_RADIUS_FRACTION = 0.1
#: Transverse shear correction factor of the Mindlin plate.
SHEAR_CORRECTION = 5.0 / 6.0
#: Support kinds of :class:`PadPlate`.
SUPPORTS = ("point", "line", "winkler")

# Local node a of an element (film mesh order (i, j), (i, j+1), (i+1, j+1),
# (i+1, j)): xi along s2 (the motion, x), eta along s1 (radial, y).
_XI_A = np.array([-1.0, 1.0, 1.0, -1.0])
_ETA_A = np.array([-1.0, -1.0, 1.0, 1.0])
_G2 = np.array([-1.0, 1.0]) / np.sqrt(3.0)
_G3, _W3 = np.polynomial.legendre.leggauss(3)
_GQ, _WQ = np.polynomial.legendre.leggauss(
    32
)  # sub-cell quadrature (per half interval)
_GE, _WE = np.polynomial.legendre.leggauss(
    4
)  # inside interval along eta (exact: degree <= 5)


def _shape(xi, eta):
    """Q4 shape functions and natural derivatives at points ``(xi, eta)``.

    Returns ``N, dN/dxi, dN/deta`` with shape ``(..., 4)``.
    """
    xi = np.asarray(xi, dtype=float)[..., None]
    eta = np.asarray(eta, dtype=float)[..., None]
    N = 0.25 * (1.0 + _XI_A * xi) * (1.0 + _ETA_A * eta)
    dxi = 0.25 * _XI_A * (1.0 + _ETA_A * eta)
    deta = 0.25 * _ETA_A * (1.0 + _XI_A * xi)
    return N, dxi + 0.0 * N, deta + 0.0 * N


def _band_lower(A):
    """Lower band storage of a symmetric sparse matrix."""
    A = A.tocoo()
    lower = A.row >= A.col
    bw = int(np.max(A.row[lower] - A.col[lower]))
    ab = np.zeros((bw + 1, A.shape[0]))
    np.add.at(ab, (A.row[lower] - A.col[lower], A.col[lower]), A.data[lower])
    return ab


class MindlinPlate:
    """Mindlin-Reissner Q4 plate on a film mesh.

    Parameters
    ----------
    mesh : StructuredMesh
        Film mesh (polar or Cartesian); its nodes are the plate nodes.
    origin : tuple of float
        ``(s1, s2)`` of the origin of the local Cartesian frame (the pivot:
        ``(r_p, theta_p)`` for a polar mesh).
    thickness : float
        Plate thickness, m.
    elastic_modulus : float
        Young's modulus, Pa.
    poisson : float
        Poisson's ratio, in ``(-1, 0.5)``.
    shear : str, optional
        ``"mitc4"`` (default): assumed transverse shear strains tied at the
        edge mid-points; ``"reduced"``: one-point integration of the shear
        energy (selective reduced integration; has a spurious hourglass mode).

    Attributes
    ----------
    x, y : numpy.ndarray
        ``(n_nodes,)`` local Cartesian coordinates of the nodes, m.
    n_nodes, n_dofs : int
        Number of nodes and of unknowns (``3 n_nodes``, node ``a`` owns
        ``3 a`` (w), ``3 a + 1`` (beta_x), ``3 a + 2`` (beta_y)).
    bending_rigidity : float
        ``D = E t^3 / (12 (1 - nu^2))``, N m.
    stiffness : scipy.sparse.csr_matrix
        ``(n_dofs, n_dofs)`` stiffness matrix (singular: rigid motions).

    Examples
    --------
    Uniform pressure on a simply supported square plate (w = 0 on the edges):
    the centre deflection is close to Navier's ``0.00406 q a^4 / D``.

    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.rectangle(1.0, 1.0, 11, 11)
    >>> plate = MindlinPlate(mesh, (0.5, 0.5), 0.01, 2e11, 0.3)
    >>> edge = np.flatnonzero(np.isclose(np.abs(plate.x), 0.5) | np.isclose(np.abs(plate.y), 0.5))
    >>> w = plate.solve(plate.pressure_load(np.ones(mesh.n_nodes)), fixed=3 * edge)[0]
    >>> centre = int(np.argmin(plate.x**2 + plate.y**2))
    >>> bool(abs(w[centre] * plate.bending_rigidity / 0.00406235 - 1.0) < 0.02)
    True
    """

    def __init__(
        self, mesh, origin, thickness, elastic_modulus, poisson, shear="mitc4"
    ):
        t, E, nu = float(thickness), float(elastic_modulus), float(poisson)
        if not t > 0.0:
            raise ValueError(f"plate thickness must be positive, got {t}")
        if not E > 0.0:
            raise ValueError(f"elastic modulus must be positive, got {E}")
        if not -1.0 < nu < 0.5:
            raise ValueError(f"Poisson's ratio must be in (-1, 0.5), got {nu}")
        if shear not in ("mitc4", "reduced"):
            raise ValueError(f"shear must be 'mitc4' or 'reduced', got {shear!r}")
        self.mesh = mesh
        self.origin = (float(origin[0]), float(origin[1]))
        self.thickness, self.elastic_modulus, self.poisson = t, E, nu
        self.shear = shear
        x, y = mesh.local_coordinates(mesh.s1_nodes, mesh.s2_nodes, self.origin)
        self.x, self.y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        self.n_nodes = mesh.n_nodes
        self.n_dofs = 3 * self.n_nodes
        self.conn = np.asarray(mesh.conn)
        self.xe = self.x[self.conn]  # (n_e, 4)
        self.ye = self.y[self.conn]
        self.bending_rigidity = E * t**3 / (12.0 * (1.0 - nu**2))
        self.shear_rigidity = SHEAR_CORRECTION * E / (2.0 * (1.0 + nu)) * t
        self.dofs = np.stack([3 * self.conn + d for d in range(3)], axis=2).reshape(
            -1, 12
        )
        self.stiffness = self._assemble(self._element_stiffness())

    def _jacobian(self, xi, eta):
        """``J`` (n_e, n_p, 2, 2), rows d/dxi, d/deta of (x, y); and dN natural."""
        N, dxi, deta = _shape(xi, eta)  # (n_p, 4)
        J = np.empty((self.xe.shape[0], N.shape[0], 2, 2))
        J[:, :, 0, 0] = self.xe @ dxi.T
        J[:, :, 0, 1] = self.ye @ dxi.T
        J[:, :, 1, 0] = self.xe @ deta.T
        J[:, :, 1, 1] = self.ye @ deta.T
        return J, N, dxi, deta

    def _gradients(self, xi, eta):
        """Cartesian shape derivatives ``(n_e, n_p, 2, 4)`` and ``det J``."""
        J, N, dxi, deta = self._jacobian(xi, eta)
        det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
        if np.any(det <= 0.0):
            raise ValueError("plate element with a non-positive Jacobian (folded mesh)")
        inv = np.empty_like(J)
        inv[..., 0, 0] = J[..., 1, 1] / det
        inv[..., 0, 1] = -J[..., 0, 1] / det
        inv[..., 1, 0] = -J[..., 1, 0] / det
        inv[..., 1, 1] = J[..., 0, 0] / det
        nat = np.stack(
            [
                np.broadcast_to(dxi, (det.shape[1], 4)),
                np.broadcast_to(deta, (det.shape[1], 4)),
            ],
            axis=0,
        )
        grad = np.einsum("epij,jpa->epia", inv, nat)
        return grad, det, inv, J, N

    def _covariant_shear_rows(self, xi, eta):
        """Covariant shear rows ``(n_e, n_p, 2, 12)`` at points: ``(gamma_xi, gamma_eta)``.

        ``gamma_xi = dw/dxi + beta . dX/dxi`` from the nodal interpolation.
        """
        J, N, dxi, deta = self._jacobian(xi, eta)
        n_e, n_p = J.shape[:2]
        B = np.zeros((n_e, n_p, 2, 12))
        for r, dn in ((0, dxi), (1, deta)):
            B[:, :, r, 0::3] = dn[None]
            B[:, :, r, 1::3] = N[None] * J[:, :, r, 0][..., None]
            B[:, :, r, 2::3] = N[None] * J[:, :, r, 1][..., None]
        return B

    def _bending_rows(self, grad):
        """Bending strain rows ``(n_e, n_p, 3, 12)`` from Cartesian derivatives."""
        n_e, n_p = grad.shape[:2]
        B = np.zeros((n_e, n_p, 3, 12))
        dx, dy = grad[:, :, 0, :], grad[:, :, 1, :]
        B[:, :, 0, 1::3] = dx
        B[:, :, 1, 2::3] = dy
        B[:, :, 2, 1::3] = dy
        B[:, :, 2, 2::3] = dx
        return B

    def _shear_rows(self, xi, eta, inv):
        """Cartesian shear rows ``(n_e, n_p, 2, 12)`` at the points."""
        xi, eta = np.asarray(xi, float), np.asarray(eta, float)
        if self.shear == "reduced":
            Bc = self._covariant_shear_rows(np.zeros_like(xi), np.zeros_like(eta))
        else:
            # tying points: gamma_xi at (0, -1) and (0, 1); gamma_eta at (-1, 0) and (1, 0)
            tie_xi = self._covariant_shear_rows(
                np.array([0.0, 0.0]), np.array([-1.0, 1.0])
            )[:, :, 0, :]
            tie_eta = self._covariant_shear_rows(
                np.array([-1.0, 1.0]), np.array([0.0, 0.0])
            )[:, :, 1, :]
            Bc = np.empty((tie_xi.shape[0], xi.size, 2, 12))
            Bc[:, :, 0, :] = (
                0.5 * (1.0 - eta)[None, :, None] * tie_xi[:, None, 0, :]
                + 0.5 * (1.0 + eta)[None, :, None] * tie_xi[:, None, 1, :]
            )
            Bc[:, :, 1, :] = (
                0.5 * (1.0 - xi)[None, :, None] * tie_eta[:, None, 0, :]
                + 0.5 * (1.0 + xi)[None, :, None] * tie_eta[:, None, 1, :]
            )
        # [gamma_xi; gamma_eta] = J [gamma_x; gamma_y]
        return np.einsum("epij,epjk->epik", inv, Bc)

    def _element_stiffness(self):
        nu = self.poisson
        Db = self.bending_rigidity * np.array(
            [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]]
        )
        xi, eta = np.meshgrid(_G2, _G2, indexing="ij")
        xi, eta = xi.ravel(), eta.ravel()
        grad, det, inv, _, _ = self._gradients(xi, eta)
        Bb = self._bending_rows(grad)
        Ke = np.einsum("ep,epik,kl,eplj->eij", det, Bb.transpose(0, 1, 3, 2), Db, Bb)
        if self.shear == "reduced":
            g1, d1, inv1, _, _ = self._gradients(np.zeros(1), np.zeros(1))
            Bs = self._shear_rows(np.zeros(1), np.zeros(1), inv1)
            Ke += 4.0 * self.shear_rigidity * np.einsum("ep,epki,epkj->eij", d1, Bs, Bs)
        else:
            Bs = self._shear_rows(xi, eta, inv)
            Ke += self.shear_rigidity * np.einsum("ep,epki,epkj->eij", det, Bs, Bs)
        return Ke

    def _assemble(self, Ke):
        rows = np.repeat(self.dofs, 12, axis=1).ravel()
        cols = np.tile(self.dofs, (1, 12)).ravel()
        return sparse.csr_matrix(
            (Ke.ravel(), (rows, cols)), shape=(self.n_dofs, self.n_dofs)
        )

    def expand(self, nodal, component=0):
        """Place a nodal vector (or matrix columns) on one component of the unknowns.

        Parameters
        ----------
        nodal : array_like
            ``(n_nodes,)`` or ``(n_nodes, k)`` values.
        component : int, optional
            0 (``w``), 1 (``beta_x``) or 2 (``beta_y``). Default 0.

        Returns
        -------
        numpy.ndarray
            ``(n_dofs,)`` or ``(n_dofs, k)``.
        """
        nodal = np.asarray(nodal, dtype=float)
        out = np.zeros((self.n_dofs,) + nodal.shape[1:])
        out[component::3] = nodal
        return out

    def pressure_load(self, pressure):
        """Nodal forces of a pressure pushing the plate in ``+w``.

        Parameters
        ----------
        pressure : array_like
            ``(n_nodes,)`` nodal pressure, Pa (``p - p_ref``).

        Returns
        -------
        numpy.ndarray
            ``(n_dofs,)`` load vector ``M_film p`` on the ``w`` unknowns, N.
        """
        return self.expand(self.mesh.mass_matvec(np.asarray(pressure, dtype=float)))

    def moment_operator(self):
        """Load of a nodal thermal moment field, ``F = B_m M_T``.

        ``B_m = int B_b^T (1, 1, 0) N dA`` with ``M_T`` interpolated
        bilinearly between the nodes.

        Returns
        -------
        scipy.sparse.csr_matrix
            ``(n_dofs, n_nodes)``; ``B_m @ M_T`` is the load (N, N m) of the
            nodal thermal moment ``M_T`` (N m / m).
        """
        xi, eta = np.meshgrid(_G2, _G2, indexing="ij")
        xi, eta = xi.ravel(), eta.ravel()
        grad, det, _, _, N = self._gradients(xi, eta)
        Bb = self._bending_rows(grad)
        m = Bb[:, :, 0, :] + Bb[:, :, 1, :]  # (n_e, n_p, 12): B^T (1, 1, 0)
        Fe = np.einsum("ep,epi,pa->eia", det, m, N)  # (n_e, 12, 4)
        rows = np.repeat(self.dofs, 4, axis=1).ravel()
        cols = np.tile(self.conn, (1, 12)).ravel()
        return sparse.csr_matrix(
            (Fe.ravel(), (rows, cols)), shape=(self.n_dofs, self.n_nodes)
        )

    def region_mass(self, region="all", center=(0.0, 0.0), radius=None):
        """Mass matrix ``int_R N_a N_b dA`` over a support region.

        The region is the whole plate, a disk or a strip, intersected with
        each element exactly up to quadrature: along Gauss lines of ``xi`` the
        inside interval in ``eta`` is found from the roots of the region's
        quadratic, integrated exactly in ``eta``; in ``xi`` the element is
        split where the boundary crosses an element edge or turns, and each
        piece is integrated with Gauss points clustered (``s^2`` substitution)
        toward its ends, where the inside length has square-root behaviour.

        Parameters
        ----------
        region : str, optional
            ``"all"`` (default), ``"disk"`` (``|X - center| <= radius``) or
            ``"strip"`` (``|x - center_x| <= radius``, a strip along ``y``).
        center : tuple of float, optional
            ``(x, y)`` of the disk centre or the strip line, m. Default
            ``(0, 0)`` (the pivot).
        radius : float, optional
            Disk radius or strip half-width, m.

        Returns
        -------
        scipy.sparse.csr_matrix
            ``(n_nodes, n_nodes)``.
        """
        if region == "all":
            xi, eta = np.meshgrid(_G3, _G3, indexing="ij")
            w = np.outer(_W3, _W3).ravel()
            J, N, _, _ = self._jacobian(xi.ravel(), eta.ravel())
            det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
            Me = np.einsum("ep,p,pa,pb->eab", det, w, N, N)
            return self._assemble_nodal(Me)
        if region not in ("disk", "strip"):
            raise ValueError(f"region must be 'all', 'disk' or 'strip', got {region!r}")
        if radius is None or not float(radius) > 0.0:
            raise ValueError("the support region needs a positive radius")
        a = float(radius)
        cx, cy = float(center[0]), float(center[1])
        Me = np.zeros((self.conn.shape[0], 4, 4))
        # coarse screening of the elements that meet the region
        if region == "disk":
            dx = np.clip(cx, self.xe.min(1), self.xe.max(1)) - cx
            dy = np.clip(cy, self.ye.min(1), self.ye.max(1)) - cy
            near = dx**2 + dy**2 <= a**2 * (1.0 + 1e-9)
        else:
            near = (self.xe.min(1) <= cx + a) & (self.xe.max(1) >= cx - a)
        for e in np.flatnonzero(near):
            Me[e] = self._region_element(e, region, cx, cy, a)
        return self._assemble_nodal(Me)

    def _assemble_nodal(self, Me):
        rows = np.repeat(self.conn, 4, axis=1).ravel()
        cols = np.tile(self.conn, (1, 4)).ravel()
        return sparse.csr_matrix(
            (Me.ravel(), (rows, cols)), shape=(self.n_nodes, self.n_nodes)
        )

    def _region_element(self, e, region, cx, cy, a):
        """``int N_a N_b dA`` over the part of element ``e`` inside the region."""
        X = np.stack([self.xe[e], self.ye[e]], axis=1)  # (4, 2)

        # X(xi, eta) = P(xi) + Q(xi) eta, P and Q linear in xi
        def line(xi):
            N0, _, dN = _shape(xi, 0.0)
            return N0 @ X, dN @ X  # P (value at eta = 0), Q (d/deta, constant in eta)

        def quad_coefficients(xi):
            P, Q = line(xi)
            if region == "disk":
                d = P - np.array([cx, cy])
                return (
                    np.sum(Q * Q, -1),
                    2.0 * np.sum(d * Q, -1),
                    np.sum(d * d, -1) - a**2,
                )
            d = P[..., 0] - cx
            return Q[..., 0] ** 2, 2.0 * d * Q[..., 0], d**2 - a**2

        def inside(xi):
            q2, q1, q0 = (np.asarray(v, float) for v in quad_coefficients(xi))
            lo = np.full(np.shape(xi), 1.0)
            hi = np.full(np.shape(xi), -1.0)
            scale = np.abs(q2) + np.abs(q1) + np.abs(q0) + 1e-300
            lin = np.abs(q2) <= 1e-14 * scale
            # convex quadratic: inside between the roots
            disc = q1**2 - 4.0 * q2 * q0
            ok = ~lin & (disc > 0.0)
            sq = np.sqrt(np.where(ok, disc, 0.0))
            # numerically stable roots
            qq = -0.5 * (q1 + np.copysign(sq, q1))
            with np.errstate(divide="ignore", invalid="ignore"):
                r1 = np.where(ok, qq / np.where(ok, q2, 1.0), 0.0)
                r2 = np.where(ok & (qq != 0.0), q0 / np.where(qq != 0.0, qq, 1.0), r1)
            lo = np.where(ok, np.minimum(r1, r2), lo)
            hi = np.where(ok, np.maximum(r1, r2), hi)
            # (near-)linear or constant in eta
            if np.any(lin):
                with np.errstate(divide="ignore", invalid="ignore"):
                    root = np.where(q1 != 0.0, -q0 / np.where(q1 != 0.0, q1, 1.0), 0.0)
                const_in = lin & (q1 == 0.0) & (q0 <= 0.0)
                lo = np.where(const_in, -1.0, lo)
                hi = np.where(const_in, 1.0, hi)
                pos = lin & (q1 > 0.0)
                neg = lin & (q1 < 0.0)
                lo = np.where(pos, -np.inf, np.where(neg, root, lo))
                hi = np.where(pos, root, np.where(neg, np.inf, hi))
            return np.clip(lo, -1.0, 1.0), np.clip(hi, -1.0, 1.0)

        # breakpoints in xi: the boundary crosses eta = -1 or 1, or turns
        breaks = [-1.0, 1.0]
        for eta_edge in (-1.0, 1.0):
            # q(xi, eta_edge) is quadratic in xi: fit through 3 points (exact)
            s = np.array([-1.0, 0.0, 1.0])
            q2, q1, q0 = quad_coefficients(s)
            vals = q2 * eta_edge**2 + q1 * eta_edge + q0
            coef = np.polyfit(s, vals, 2)
            breaks.extend(np.real(r) for r in np.roots(coef) if abs(np.imag(r)) < 1e-12)
        s5 = np.linspace(-1.0, 1.0, 5)
        q2, q1, q0 = quad_coefficients(s5)
        disc = np.polyfit(s5, q1**2 - 4.0 * q2 * q0, 4)  # degree 4 in xi, exact
        disc = np.trim_zeros(disc, "f")
        if disc.size > 1:
            breaks.extend(np.real(r) for r in np.roots(disc) if abs(np.imag(r)) < 1e-6)
            # a tangency is a double root of the discriminant: a simple root of
            # its derivative, found accurately
            breaks.extend(
                np.real(r)
                for r in np.roots(np.polyder(disc))
                if abs(np.imag(r)) < 1e-12
            )
        breaks = np.unique(np.clip([b for b in breaks if -1.0 <= b <= 1.0], -1.0, 1.0))

        Me = np.zeros((4, 4))
        for left, right in zip(breaks[:-1], breaks[1:], strict=True):
            if right - left <= 1e-14:
                continue
            mid = 0.5 * (left + right)
            for end, other in ((left, mid), (right, mid)):
                # s^2 substitution clustering the points toward `end`
                s = 0.5 * (_GQ + 1.0)  # (0, 1)
                xi = end + (other - end) * s**2
                jac = np.abs(other - end) * 2.0 * s * 0.5 * _WQ
                lo, hi = inside(xi)
                length = np.clip(hi - lo, 0.0, None)
                use = length > 0.0
                if not np.any(use):
                    continue
                xi_u, lo_u, len_u, w_u = xi[use], lo[use], length[use], jac[use]
                eta = lo_u[:, None] + 0.5 * len_u[:, None] * (_GE[None, :] + 1.0)
                weight = w_u[:, None] * 0.5 * len_u[:, None] * _WE[None, :]
                xi_b = np.broadcast_to(xi_u[:, None], eta.shape)
                N, dxi, deta = _shape(xi_b, eta)
                jx = np.einsum("pqa,a->pq", dxi, X[:, 0])
                jy = np.einsum("pqa,a->pq", dxi, X[:, 1])
                kx = np.einsum("pqa,a->pq", deta, X[:, 0])
                ky = np.einsum("pqa,a->pq", deta, X[:, 1])
                det = jx * ky - jy * kx
                Me += np.einsum("pq,pqa,pqb->ab", weight * det, N, N)
        return Me

    def solve(self, load, support=None, fixed=(), fixed_values=None):
        """Solve ``(K + S) u = F`` with optional prescribed unknowns.

        Parameters
        ----------
        load : array_like
            ``(n_dofs,)`` load vector.
        support : scipy.sparse matrix, optional
            ``(n_nodes, n_nodes)`` spring matrix on the ``w`` unknowns (N/m).
        fixed : array_like of int, optional
            Prescribed unknowns (indices into the ``n_dofs`` vector).
        fixed_values : array_like, optional
            Their values. Default zeros.

        Returns
        -------
        w, beta_x, beta_y : numpy.ndarray
            ``(n_nodes,)`` each.
        """
        A = self.system_matrix(support)
        F = np.asarray(load, dtype=float).copy()
        u = np.zeros(self.n_dofs)
        fixed = np.asarray(fixed, dtype=int).reshape(-1)
        if fixed.size:
            vals = (
                np.zeros(fixed.size)
                if fixed_values is None
                else np.asarray(fixed_values, float)
            )
            u[fixed] = vals
            free = np.setdiff1d(np.arange(self.n_dofs), fixed)
            F = F[free] - A[free][:, fixed] @ vals
            u[free] = spsolve(A[free][:, free].tocsc(), F)
        else:
            u = spsolve(A.tocsc(), F)
        return u[0::3], u[1::3], u[2::3]

    def system_matrix(self, support=None):
        """``K + S`` with a spring matrix ``S`` on the ``w`` unknowns.

        Parameters
        ----------
        support : scipy.sparse matrix, optional
            ``(n_nodes, n_nodes)`` spring matrix (N/m). Default None.

        Returns
        -------
        scipy.sparse.csr_matrix
        """
        if support is None:
            return self.stiffness
        S = sparse.coo_matrix(support)
        Sw = sparse.csr_matrix(
            (S.data, (3 * S.row, 3 * S.col)), shape=(self.n_dofs, self.n_dofs)
        )
        return (self.stiffness + Sw).tocsr()


def thermal_depth_weights(depth, thickness):
    """Weights ``w_l`` with ``int_0^t T (z - t/2) dz = sum_l w_l T_l``.

    ``T`` is linear between the depths ``z_l`` (the pad conduction layers), so
    the integral is exact.

    Parameters
    ----------
    depth : array_like
        ``(n_layers + 1,)`` increasing depths from 0 (film surface) to the
        thickness, m.
    thickness : float
        Pad thickness, m.

    Returns
    -------
    numpy.ndarray
        ``(n_layers + 1,)`` weights, m^2; they sum to zero.

    Examples
    --------
    >>> import numpy as np
    >>> w = thermal_depth_weights([0.0, 0.5, 1.0], 1.0)
    >>> bool(abs(w.sum()) < 1e-15), round(float(w @ [1.0, 0.5, 0.0]), 12)
    (True, -0.083333333333)
    """
    z = np.asarray(depth, dtype=float)
    t = float(thickness)
    if z.ndim != 1 or z.size < 2 or np.any(np.diff(z) <= 0.0):
        raise ValueError("depth must be at least 2 increasing values")
    if abs(z[0]) > 1e-12 * t or abs(z[-1] - t) > 1e-9 * t:
        raise ValueError(
            f"depth must run from 0 to the thickness {t} m, got {z[0]} to {z[-1]}"
        )
    zc = z - 0.5 * t
    h = np.diff(z)
    w = np.zeros(z.size)
    w[:-1] += h * (zc[:-1] / 3.0 + zc[1:] / 6.0)
    w[1:] += h * (zc[:-1] / 6.0 + zc[1:] / 3.0)
    return w


def thickness_depth_weights(depth):
    """Weights ``v_l`` with ``int_0^t T dz = sum_l v_l T_l`` (``T`` linear between depths).

    Parameters
    ----------
    depth : array_like
        ``(n_layers + 1,)`` increasing depths from 0 (film surface) to the
        thickness, m.

    Returns
    -------
    numpy.ndarray
        ``(n_layers + 1,)`` trapezoidal weights, m; they sum to the thickness.

    Examples
    --------
    >>> thickness_depth_weights([0.0, 0.5, 1.0]).tolist()
    [0.25, 0.5, 0.25]
    """
    z = np.asarray(depth, dtype=float)
    if z.ndim != 1 or z.size < 2 or np.any(np.diff(z) <= 0.0):
        raise ValueError("depth must be at least 2 increasing values")
    h = np.diff(z)
    v = np.zeros(z.size)
    v[:-1] += 0.5 * h
    v[1:] += 0.5 * h
    return v


@dataclass(frozen=True)
class PlateOptions:
    """Material and support options of the pad plate.

    Parameters
    ----------
    thickness : float
        Pad thickness, m.
    elastic_modulus : float, optional
        Pad Young's modulus, Pa. Default 206.8e9 (steel).
    poisson : float, optional
        Pad Poisson's ratio. Default 0.3.
    expansion : float, optional
        Pad thermal expansion coefficient, 1/K. Default 1.17e-5.
    patch_radius : float, optional
        Support patch radius (point pivot) or strip half-width (line pivot),
        m. Default None: :func:`default_patch_radius`.
    support_stiffness : float, optional
        Support spring per unit area, N/m^3. Default None:
        ``SUPPORT_STIFFNESS_FACTOR * E / t``.
    shear : str, optional
        Shear treatment of :class:`MindlinPlate`. Default ``"mitc4"``.
    thermal_growth : bool, optional
        Add the thermal growth of the pad thickness, ``alpha int_0^t T dz``,
        to the thermal deflection (the film surface moves toward the collar
        where the pad is hotter). Default True.
    """

    thickness: float
    elastic_modulus: float = 206.8e9
    poisson: float = 0.3
    expansion: float = 1.17e-5
    patch_radius: object = None
    support_stiffness: object = None
    shear: str = "mitc4"
    thermal_growth: bool = True

    def __post_init__(self):
        if not float(self.thickness) > 0.0:
            raise ValueError("pad_thickness must be positive")
        if not float(self.elastic_modulus) > 0.0:
            raise ValueError("pad_E must be positive")
        if not -1.0 < float(self.poisson) < 0.5:
            raise ValueError(f"pad_poisson must be in (-1, 0.5), got {self.poisson}")
        if not float(self.expansion) >= 0.0:
            raise ValueError("pad_expansion must be non-negative")
        if self.patch_radius is not None and not float(self.patch_radius) > 0.0:
            raise ValueError("pivot_patch_radius must be positive")
        if (
            self.support_stiffness is not None
            and not float(self.support_stiffness) > 0.0
        ):
            raise ValueError("support_stiffness must be positive")
        if self.shear not in ("mitc4", "reduced"):
            raise ValueError(f"shear must be 'mitc4' or 'reduced', got {self.shear!r}")


def hertz_contact_radius(force, effective_radius, effective_modulus):
    """Hertz contact radius of a sphere on a flat or conformal seat.

    ``a = (3 F R_eff / (4 E*))^(1/3)``.

    Parameters
    ----------
    force : float
        Contact force, N, positive.
    effective_radius : float
        ``R_eff``, m, positive.
    effective_modulus : float
        ``E*``, Pa, positive.

    Returns
    -------
    float
        Contact radius, m.

    Examples
    --------
    >>> round(hertz_contact_radius(1e4, 0.02, 113.6e9) * 1e3, 6)
    1.097078
    """
    F, R, E = float(force), float(effective_radius), float(effective_modulus)
    if not (F > 0.0 and R > 0.0 and E > 0.0):
        raise ValueError("Hertz contact needs a positive force, radius and modulus")
    return (3.0 * F * R / (4.0 * E)) ** (1.0 / 3.0)


def default_patch_radius(geometry, contact_radius=None):
    """Support patch radius of the plate model.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry.
    contact_radius : float, optional
        Hertz contact radius at the mean pad load of the first speed (pivots
        with ``pivot_stiffness="hertz"``). Default None.

    Returns
    -------
    float
        ``contact_radius`` when given, otherwise
        ``PATCH_RADIUS_FRACTION * (r_o - r_i)``, m.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.thrust.geometry import ThrustPadGeometry
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=5, n_theta=7)
    >>> round(default_patch_radius(geo), 9)
    0.005715
    """
    if contact_radius is not None:
        return float(contact_radius)
    return PATCH_RADIUS_FRACTION * (geometry.outer_radius - geometry.inner_radius)


def check_patch_radius(geometry, radius):
    """Check that a support patch (or strip) fits inside the pad.

    The disk of a point pivot must stay inside the pad (radial edges at
    ``r_i``, ``r_o``; leading and trailing edges at a distance
    ``r sin(theta)`` from the pivot); the strip of a line pivot must stay
    between the leading and trailing edges at the inner radius.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry.
    radius : float
        Patch radius or strip half-width, m.

    Returns
    -------
    float
        The radius, m.

    Raises
    ------
    ValueError
        When the patch does not fit (with the largest radius that does).
    """
    a = float(radius)
    if not a > 0.0:
        raise ValueError("pivot_patch_radius must be positive")
    ri, ro, rp = geometry.inner_radius, geometry.outer_radius, geometry.pivot_radius
    thp, beta = geometry.pivot_angle, geometry.pad_arc
    if geometry.pad_type == "fixed":
        return a
    if geometry.pivot_type == "point":
        # distance to the radial edges, to the side edges (lines through the
        # centre) and to the chords of the plate mesh (sagitta margin)
        sag = rp * (1.0 - np.cos(0.5 * beta / max(geometry.n_theta - 1, 1)))
        limit = min(rp - ri, ro - rp - sag, rp * np.sin(min(thp, beta - thp)))
    else:
        limit = ri * np.sin(min(thp, beta - thp))
    if not a < limit:
        raise ValueError(
            f"pivot_patch_radius {a} m does not fit inside the pad (must be below {limit:.6g} m)"
        )
    return a


class PadPlate:
    """Elastic bending of one pad: compliance matrices on the film nodes.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry; the plate mesh is its film mesh, the local frame has the
        pivot as origin. Tilting pads on a point pivot are supported on a disk
        at the pivot, on a line pivot by a strip along the pivot line, fixed
        pads by a Winkler foundation over the back face.
    options : PlateOptions
        Thickness, material and support.

    Attributes
    ----------
    plate : MindlinPlate
        The plate model.
    support : str
        ``"point"``, ``"line"`` or ``"winkler"``.
    patch_radius : float or None
        Patch radius or strip half-width, m (None for the Winkler support).
    support_mass : scipy.sparse.csr_matrix
        ``int_R N_a N_b dA`` over the support region.
    support_area : float
        Area of the support region, m^2.
    support_stiffness : float
        Spring per unit area, N/m^3.
    compliance_pressure : numpy.ndarray
        ``C_p``, ``(n_nodes, n_nodes)``: deflection per nodal gauge pressure,
        m/Pa.
    compliance_moment : numpy.ndarray
        ``(n_nodes, n_nodes)``: deflection per nodal thermal moment, m/(N).
    rigid_projection : numpy.ndarray
        ``(n_nodes, n_nodes)`` projection that removes the least-squares rigid
        motion over the support region.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.thrust.geometry import ThrustPadGeometry
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=9, n_theta=11)
    >>> pad = PadPlate(geo, PlateOptions(thickness=0.02858))
    >>> bool(np.isclose(pad.support_area, np.pi * pad.patch_radius**2, rtol=1e-9))
    True
    >>> delta = pad.deflection(pressure=np.full(geo.mesh.n_nodes, 1e6))
    >>> bool(delta.max() > 0.0)  # the unsupported corners move away from the collar
    True
    """

    def __init__(self, geometry, options):
        if not isinstance(options, PlateOptions):
            raise TypeError("options must be a PlateOptions")
        self.geometry = geometry
        self.options = options
        mesh = geometry.mesh
        t, E = float(options.thickness), float(options.elastic_modulus)
        self.expansion = float(options.expansion)
        self.plate = MindlinPlate(
            mesh,
            (geometry.pivot_radius, geometry.pivot_angle),
            t,
            E,
            options.poisson,
            shear=options.shear,
        )
        if geometry.pad_type == "fixed":
            self.support = "winkler"
            self.patch_radius = None
            self.support_mass = self.plate.region_mass("all")
        else:
            self.support = geometry.pivot_type
            a = check_patch_radius(
                geometry,
                default_patch_radius(geometry)
                if options.patch_radius is None
                else options.patch_radius,
            )
            self.patch_radius = a
            region = "disk" if self.support == "point" else "strip"
            self.support_mass = self.plate.region_mass(region, (0.0, 0.0), a)
        self.support_area = float(self.support_mass.sum())
        if self.support == "point" and not np.isclose(
            self.support_area, np.pi * self.patch_radius**2, rtol=1e-7
        ):  # pragma: no cover - guarded by check_patch_radius
            raise ValueError("the support patch is not inside the pad")
        self.support_stiffness = (
            SUPPORT_STIFFNESS_FACTOR * E / t
            if options.support_stiffness is None
            else float(options.support_stiffness)
        )
        self.rigid_projection = self._rigid_projection()
        self.growth_projection = self._growth_projection()
        # one factorisation, two compliance matrices
        A = self.plate.system_matrix(self.support_stiffness * self.support_mass)
        factor = cholesky_banded(_band_lower(A), lower=True, check_finite=False)
        count_factorization("plate")
        n = mesh.n_nodes
        rhs = np.zeros((self.plate.n_dofs, 2 * n))
        rhs[0::3, :n] = self._film_mass()
        rhs[:, n:] = self.plate.moment_operator().toarray()
        u = cho_solve_banded((factor, True), rhs, check_finite=False)
        P = self.rigid_projection
        self.compliance_pressure = P @ u[0::3, :n]
        self.compliance_moment = P @ u[0::3, n:]
        self.factorizations = 1
        for arr in (
            self.compliance_pressure,
            self.compliance_moment,
            self.rigid_projection,
            self.growth_projection,
        ):
            arr.flags.writeable = False

    def _film_mass(self):
        mesh = self.geometry.mesh
        return mesh.mass_matvec(np.eye(mesh.n_nodes))

    def _growth_projection(self):
        # a tilting pad takes up the plane part of its thickness growth over
        # the support region (as of its bending); a fixed pad cannot tilt and
        # only the mean (a shift of the collar position) is removed
        if self.support != "winkler":
            return self.rigid_projection
        m = np.asarray(self.support_mass.sum(axis=0)).ravel()
        return np.eye(self.plate.n_nodes) - np.outer(np.ones(m.size), m / m.sum())

    def thermal_growth(self, temperature, depth):
        """Film-surface displacement from the growth of the pad thickness.

        ``-P alpha int_0^t T dz``: positive away from the collar (as the
        deflection), so a hotter column of the pad moves its surface toward the
        collar. ``P`` removes the rigid motion the pad takes up: the plane over
        the support region for a tilting pad, the mean for a fixed pad (the
        collar position). The free thin plate grows by ``alpha int T dz``
        whatever the through-thickness profile (its in-plane strain is linear
        in ``z`` with the same mean and first moment as ``alpha T``).

        Parameters
        ----------
        temperature : array_like
            ``(n_layers + 1, n_nodes)`` pad temperature, K (row 0 on the film
            surface).
        depth : array_like
            ``(n_layers + 1,)`` depths of the rows, from 0 to the thickness, m.

        Returns
        -------
        numpy.ndarray
            ``(n_nodes,)`` displacement, m (zeros with
            ``thermal_growth=False``).
        """
        T = np.asarray(temperature, dtype=float)
        v = thickness_depth_weights(depth)
        if T.shape != (v.size, self.plate.n_nodes):
            raise ValueError(
                f"temperature must be ({v.size}, {self.plate.n_nodes}), got {T.shape}"
            )
        if not self.options.thermal_growth:
            return np.zeros(self.plate.n_nodes)
        return -self.expansion * (self.growth_projection @ (v @ T))

    def _rigid_projection(self):
        R = np.column_stack([np.ones(self.plate.n_nodes), self.plate.x, self.plate.y])
        MR = self.support_mass @ R
        G = R.T @ MR
        return np.eye(self.plate.n_nodes) - R @ np.linalg.solve(G, MR.T)

    def remove_rigid_motion(self, w):
        """Subtract the least-squares rigid motion over the support region.

        Parameters
        ----------
        w : array_like
            ``(n_nodes,)`` deflection, m.

        Returns
        -------
        numpy.ndarray
            ``w - (a + b x + c y)`` with ``int_R w N dA``, ``int_R w x N dA``
            and ``int_R w y N dA`` zero (``R`` the support region).
        """
        return self.rigid_projection @ np.asarray(w, dtype=float)

    def support_moments(self, w):
        """Zeroth and first moments of a deflection over the support region.

        Parameters
        ----------
        w : array_like
            ``(n_nodes,)`` deflection, m.

        Returns
        -------
        numpy.ndarray
            ``(int_R w, int_R w x, int_R w y)`` (nodal interpolant), m^3, m^4,
            m^4.
        """
        R = np.column_stack([np.ones(self.plate.n_nodes), self.plate.x, self.plate.y])
        return R.T @ (self.support_mass @ np.asarray(w, dtype=float))

    def thermal_moment(self, temperature, depth):
        """Nodal thermal moment ``M_T = E alpha / (1 - nu) int T (z - t/2) dz``.

        Parameters
        ----------
        temperature : array_like
            ``(n_layers + 1, n_nodes)`` pad temperature, K (row 0 on the film
            surface).
        depth : array_like
            ``(n_layers + 1,)`` depths of the rows, from 0 to the thickness, m.

        Returns
        -------
        numpy.ndarray
            ``(n_nodes,)`` thermal moment, N m/m (negative when the film
            surface is hotter than the back).
        """
        T = np.asarray(temperature, dtype=float)
        w = thermal_depth_weights(depth, self.plate.thickness)
        if T.shape != (w.size, self.plate.n_nodes):
            raise ValueError(
                f"temperature must be ({w.size}, {self.plate.n_nodes}), got {T.shape}"
            )
        E, nu = self.plate.elastic_modulus, self.plate.poisson
        return E * self.expansion / (1.0 - nu) * (w @ T)

    def thermal_compliance(self, depth):
        """``C_T``: deflection per pad temperature on the conduction layers.

        Parameters
        ----------
        depth : array_like
            ``(n_layers + 1,)`` depths of the temperature rows, m.

        Returns
        -------
        numpy.ndarray
            ``(n_nodes, (n_layers + 1) n_nodes)``, m/K, acting on the
            temperature ``(n_layers + 1, n_nodes)`` flattened row by row. A
            uniform temperature gives no deflection (the bending weights sum
            to zero and the projection of the growth removes a uniform
            shift), so ``C_T (T - T_ref) = C_T T``. Bending and thickness
            growth (:meth:`thermal_growth`).
        """
        w = thermal_depth_weights(depth, self.plate.thickness)
        E, nu = self.plate.elastic_modulus, self.plate.poisson
        coef = E * self.expansion / (1.0 - nu)
        blocks = [coef * wl * self.compliance_moment for wl in w]
        if self.options.thermal_growth:
            v = thickness_depth_weights(depth)
            blocks = [
                B - self.expansion * vl * self.growth_projection
                for B, vl in zip(blocks, v, strict=True)
            ]
        return np.concatenate(blocks, axis=1)

    def deflection(
        self,
        pressure=None,
        pad_temperature=None,
        depth=None,
        reference_pressure=0.0,
        initial=None,
    ):
        """Elastic deflection ``delta = C_p (p - p_ref) + C_T T + delta_0``.

        The thermal part ``C_T T`` is the bending under the thermal moment
        plus the thickness growth (:meth:`thermal_growth`).

        Parameters
        ----------
        pressure : array_like, optional
            ``(n_nodes,)`` gauge film pressure in node order, Pa (an
            ``(n1, n2)`` grid array is rejected; flatten it with
            ``mesh.from_grid``). Default None (no pressure load).
        pad_temperature : array_like, optional
            ``(n_layers + 1, n_nodes)`` pad temperature, K. Default None.
        depth : array_like, optional
            Depths of the temperature rows, m (with ``pad_temperature``).
        reference_pressure : float, optional
            Ambient (housing) gauge pressure ``p_ref``, Pa. Default 0.
        initial : array_like, optional
            Scalar or ``(n_nodes,)`` initial crown ``delta_0`` in node order, m,
            added as given. Default None.

        Returns
        -------
        numpy.ndarray
            ``(n_nodes,)`` deflection, m, positive away from the collar (it
            adds to the film thickness).
        """
        n = self.plate.n_nodes
        delta = np.zeros(n)
        if pressure is not None:
            p = np.asarray(pressure, dtype=float)
            if p.shape != (n,):
                raise ValueError(
                    f"pressure must be ({n},) in node order, got {p.shape}; "
                    "convert an (n1, n2) grid array with mesh.from_grid"
                )
            delta += self.compliance_pressure @ (p - float(reference_pressure))
        if pad_temperature is not None:
            if depth is None:
                raise ValueError("pad_temperature needs its depth axis")
            delta += self.compliance_moment @ self.thermal_moment(
                pad_temperature, depth
            )
            delta += self.thermal_growth(pad_temperature, depth)
        if initial is not None:
            d0 = np.asarray(initial, dtype=float)
            if d0.ndim > 1:
                raise ValueError(
                    f"initial must be a scalar or ({n},) in node order, got {d0.shape}; "
                    "convert an (n1, n2) grid array with mesh.from_grid"
                )
            delta += np.broadcast_to(d0, (n,))
        return delta


_PLATE_CACHE = weakref.WeakKeyDictionary()


def pad_plate(geometry, options):
    """The :class:`PadPlate` of a geometry and options, built once and cached.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry.
    options : PlateOptions
        Thickness, material and support.

    Returns
    -------
    PadPlate
    """
    cache = _PLATE_CACHE.setdefault(geometry, {})
    if options not in cache:
        cache[options] = PadPlate(geometry, options)
    return cache[options]


#: Under-relaxation of the deflection returned by the first outer evaluations
#: of an operating point (a ramp 0.25, 0.5, 1).
DEFLECTION_RAMP = (0.25, 0.5, 1.0)
#: Deflection entries of a fixed-point vector are ``DEFLECTION_UNIT * delta / h_ref``
#: (1 % of the reference film is one unit, comparable with 1 K of the thermal
#: entries in the Anderson least squares).
DEFLECTION_UNIT = 100.0


class DeflectionCoupling:
    """The pad deflection as a part of an operating point's fixed-point vector.

    The deflections of the solved pads are packed as
    ``x = DEFLECTION_UNIT * delta / h_ref`` (``h_ref`` a reference film, the
    pivot film of the initial guess); one outer evaluation takes ``delta`` from
    ``x``, solves the equilibrium with it frozen, and returns the entries of the
    deflection of the new pressure (and, for ``"mechanical_thermal"``, of the
    new pad temperature). The loop relaxes these entries by ``DEFLECTION_RAMP``
    over its first iterations (``anderson_fixed_point(ramp=DEFLECTION_RAMP,
    ramp_mask=...)``). The convergence scale of the entries makes
    ``|delta change| < deformation_rtol * h_ref`` equivalent to the loop
    tolerance ``atol``.

    Parameters
    ----------
    geometry : ThrustPadGeometry
        Pad geometry.
    options : PlateOptions
        Plate options (the :class:`PadPlate` is built once and cached).
    n_solved : int
        Number of solved pads.
    film_scale : float
        Reference film ``h_ref``, m, positive.
    atol : float
        Absolute tolerance of the fixed-point loop on its (scaled) entries.
    rtol : float
        Deflection tolerance relative to ``h_ref``.
    thermal : bool, optional
        Include the thermal bending of the pad temperature
        (``"mechanical_thermal"``). Default is False.
    reference_pressure : float, optional
        Ambient pressure ``p_ref``, Pa. Default 0.

    Examples
    --------
    >>> import numpy as np
    >>> from ross.bearings.thrust.geometry import ThrustPadGeometry
    >>> geo = ThrustPadGeometry(0.05715, 0.1143, np.deg2rad(50.0), 6, n_radial=7, n_theta=9)
    >>> dc = DeflectionCoupling(geo, PlateOptions(0.02858), 1, 40e-6, 0.01, 1e-6)
    >>> x = dc.pack([np.full(geo.mesh.n_nodes, 4e-7)])
    >>> float(x[0]), dc.size, float(dc.unpack(x)[0][0])
    (1.0, 63, 4e-07)
    """

    def __init__(
        self,
        geometry,
        options,
        n_solved,
        film_scale,
        atol,
        rtol,
        thermal=False,
        reference_pressure=0.0,
    ):
        if not float(film_scale) > 0.0:
            raise ValueError("film_scale must be positive")
        self.plate = pad_plate(geometry, options)
        self.n_nodes = geometry.mesh.n_nodes
        self.n_solved = int(n_solved)
        self.film_scale = float(film_scale)
        self.factor = DEFLECTION_UNIT / self.film_scale
        self.entry_scale = float(rtol) * DEFLECTION_UNIT / float(atol)
        self.thermal = bool(thermal)
        self.reference_pressure = float(reference_pressure)

    @property
    def size(self):
        """Number of entries in the fixed-point vector."""
        return self.n_solved * self.n_nodes

    def scale(self):
        """Convergence scales of the entries (``anderson_fixed_point(scale=...)``)."""
        return np.full(self.size, self.entry_scale)

    def pack(self, deflections):
        """Entries of the deflections (one ``(n_nodes,)`` array per solved pad)."""
        return self.factor * np.concatenate(
            [
                np.broadcast_to(np.asarray(d, dtype=float), (self.n_nodes,))
                for d in deflections
            ]
        )

    def unpack(self, x):
        """Deflections of the solved pads from their entries, m."""
        x = np.asarray(x, dtype=float)
        return [
            x[k * self.n_nodes : (k + 1) * self.n_nodes] / self.factor
            for k in range(self.n_solved)
        ]

    def deflections(self, pressures, pad_temperatures=None, depth=None):
        """Deflection of every solved pad under its pressure (and temperature).

        Parameters
        ----------
        pressures : list of numpy.ndarray
            Nodal gauge pressure per solved pad, Pa.
        pad_temperatures : list of numpy.ndarray, optional
            ``(n_layers + 1, n_nodes)`` pad temperature per solved pad, K
            (``thermal=True``).
        depth : array_like, optional
            Depths of the temperature rows, m.

        Returns
        -------
        list of numpy.ndarray
        """
        out = []
        for k, p in enumerate(pressures):
            T = None
            if self.thermal:
                if pad_temperatures is None:
                    raise ValueError(
                        "the thermal deflection needs the pad temperatures"
                    )
                T = pad_temperatures[k]
            out.append(
                self.plate.deflection(
                    pressure=p,
                    pad_temperature=T,
                    depth=depth if T is not None else None,
                    reference_pressure=self.reference_pressure,
                )
            )
        return out

    def image(self, x, deflections):
        """Entries of the new deflections (the image of the fixed-point map).

        Parameters
        ----------
        x : array_like
            Current deflection entries (unused; kept for symmetry with the
            thermal entries).
        deflections : list of numpy.ndarray
            New deflections of the solved pads, m.

        Returns
        -------
        numpy.ndarray
        """
        return self.pack(deflections)

    def ramp_mask(self, n_before):
        """Mask of the deflection entries after ``n_before`` other entries (``anderson_fixed_point(ramp_mask=...)``)."""
        return np.concatenate(
            [np.zeros(int(n_before), dtype=bool), np.ones(self.size, dtype=bool)]
        )
