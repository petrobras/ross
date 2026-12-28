"""Steady heat conduction in a thrust pad (full thermal model).

The pad is the film mesh of :class:`~ross.bearings.thrust.geometry.ThrustPadGeometry`
extruded through the pad thickness: ``n_layers`` layers of trilinear hexahedra in
``(r, theta, depth)``, graded toward the film surface, with the film nodes on the
surface (``depth = 0``). The conductivity is constant, so the steady equation

    div(k grad T) = 0

is linear. The free faces lose heat to the oil bath by convection,
``-k dT/dn = H (T - T_bath)``, with one coefficient per face (back face,
leading and trailing faces, inner and outer radial faces; each may vary with
the radius as ``r^0.7``, the Ettles-Anderson back-face law). The film surface
takes a heat input per node (the heat that the marched film energy equation
conducts into the pad, :func:`ross.bearings.film.energy.solve_marched`). With
``theta = T - T_bath`` the system

    (K + sum_f H_f R_f) theta = q

has a constant solution only for zero heat, so ``T = T_bath + theta``. The
conduction matrix ``K`` and the face matrices ``R_f`` are assembled once per
geometry; the banded Cholesky factors of the system are kept until the
convection coefficients change.

Node numbering (internal): node ``a * (n_layers + 1) + l`` is film node ``a``
at depth layer ``l`` (``l = 0`` on the film surface), so the system is banded
(half-bandwidth about ``(n_layers + 1)`` times the film one) and is factorised
by banded Cholesky (LAPACK ``pbtrf``). Fields are returned as
``(n_layers + 1, n_surface)`` arrays.
"""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve_banded, cholesky_banded

from ross.bearings.film.loops import count_factorization
from ross.bearings.film.mesh import graded_nodes

__all__ = ["PadConduction", "PAD_FACES", "RADIAL_EXPONENT"]

#: Free faces of the pad, in the order of the face heat balance.
PAD_FACES = ("back", "leading", "trailing", "inner", "outer")
#: Radius exponent of the Ettles-Anderson back-face law ``H ~ (omega r)^0.7``.
RADIAL_EXPONENT = 0.7

_G = np.array([-1.0, 1.0]) / np.sqrt(3.0)


def _lagrange(xi):
    """Linear shape functions and their derivatives at ``xi`` on ``[-1, 1]``."""
    xi = np.asarray(xi, dtype=float)
    L = np.stack([0.5 * (1.0 - xi), 0.5 * (1.0 + xi)], axis=-1)
    dL = np.broadcast_to(np.array([-0.5, 0.5]), L.shape)
    return L, dL


class PadConduction:
    """Linear 3-D conduction in a sector pad, factorised for repeated solves.

    Parameters
    ----------
    mesh : StructuredMesh
        Polar film mesh of the pad (``s1 = r``, ``s2 = theta``).
    thickness : float
        Pad thickness, m.
    conductivity : float
        Pad thermal conductivity, W/(m K).
    n_layers : int, optional
        Element layers through the thickness. Default is 8.
    grading : float, optional
        Clustering of the layers toward the film surface, in ``[0, 1)``
        (:func:`~ross.bearings.film.mesh.graded_nodes`, ``"start"``).
        Default is 0.5.

    Attributes
    ----------
    depth : numpy.ndarray
        ``(n_layers + 1,)`` depths of the node layers below the film surface, m.
    n_nodes : int
        Number of pad nodes, ``(n_layers + 1) * mesh.n_nodes``.

    Examples
    --------
    A uniform heat input into the surface and convection on the back face only
    gives the 1-D slab solution ``T_back = T_a + q/H``,
    ``T_top = T_back + q t / k``:

    >>> import numpy as np
    >>> from ross.bearings.film.mesh import StructuredMesh
    >>> mesh = StructuredMesh.sector(0.05, 0.1, 0.8, 5, 6)
    >>> pad = PadConduction(mesh, 0.02, 50.0, n_layers=4)
    >>> conv = {"back": (1000.0, "unit")}
    >>> T = pad.solve(pad.surface_load(np.full(mesh.n_nodes, 2e4)), 313.15, conv)
    >>> bool(np.allclose(T[0], 313.15 + 20.0 + 2e4 * 0.02 / 50.0, rtol=0, atol=1e-9))
    True
    """

    def __init__(self, mesh, thickness, conductivity, n_layers=8, grading=0.5):
        if mesh.coordinates != "polar":
            raise ValueError("pad conduction needs a polar film mesh")
        if not float(thickness) > 0.0:
            raise ValueError("pad thickness must be positive")
        if not float(conductivity) > 0.0:
            raise ValueError("pad conductivity must be positive")
        if int(n_layers) < 1:
            raise ValueError("at least one layer is needed")
        self.mesh = mesh
        self.thickness = float(thickness)
        self.conductivity = float(conductivity)
        self.n_layers = int(n_layers)
        self.depth = graded_nodes(
            0.0, self.thickness, self.n_layers + 1, float(grading), "start"
        )
        self.n_surface = mesh.n_nodes
        self.n_nodes = (self.n_layers + 1) * self.n_surface
        self._factor = {}
        self._factor_key = None
        self._band = None
        #: Number of factorisations made. Factors are kept per surface Robin
        #: vector (at most ``max_factors``) while the convection coefficients
        #: do not change.
        self.factorizations = 0
        self.max_factors = 32
        self.K = self._stiffness()
        self.faces = {
            name: {family: self._face(name, family) for family in ("unit", "power")}
            for name in PAD_FACES
        }
        self.top = self._face("top", "unit")

    def _node(self, i, j, layer):
        return self.mesh.node_index[i, j] * (self.n_layers + 1) + layer

    def _to_internal(self, field):
        """``(n_layers + 1, n_surface)`` field to the internal node order."""
        return (
            np.asarray(field, dtype=float)
            .reshape(self.n_layers + 1, self.n_surface)
            .T.ravel()
        )

    def _from_internal(self, vector):
        return np.asarray(vector).reshape(self.n_surface, self.n_layers + 1).T.copy()

    def _stiffness(self):
        mesh = self.mesh
        r, th, d = np.asarray(mesh.s1), np.asarray(mesh.s2), self.depth
        n1, n2, nz = r.size, th.size, d.size
        ie, je, le = np.meshgrid(
            np.arange(n1 - 1), np.arange(n2 - 1), np.arange(nz - 1), indexing="ij"
        )
        ie, je, le = ie.ravel(), je.ravel(), le.ravel()
        dr, dt, dd = np.diff(r)[ie], np.diff(th)[je], np.diff(d)[le]
        L, dL = _lagrange(_G)  # (2 gauss, 2 nodes)
        # local nodes a = (ar, at, az), Gauss points g = (gr, gt, gz)
        idx = [(ar, at, az) for ar in (0, 1) for at in (0, 1) for az in (0, 1)]
        gp = [(gr, gt, gz) for gr in (0, 1) for gt in (0, 1) for gz in (0, 1)]
        Nr = np.array([[L[g[0], a[0]] for a in idx] for g in gp])
        Nt = np.array([[L[g[1], a[1]] for a in idx] for g in gp])
        Nz = np.array([[L[g[2], a[2]] for a in idx] for g in gp])
        dNr = np.array([[dL[g[0], a[0]] for a in idx] for g in gp])
        dNt = np.array([[dL[g[1], a[1]] for a in idx] for g in gp])
        dNz = np.array([[dL[g[2], a[2]] for a in idx] for g in gp])
        # physical gradients per element: (n_e, 8 gauss, 8 nodes)
        gr = (2.0 / dr)[:, None, None] * (dNr * Nt * Nz)[None]
        gz = (2.0 / dd)[:, None, None] * (Nr * Nt * dNz)[None]
        rg = (
            r[ie][:, None] + 0.5 * dr[:, None] * (1.0 + _G[[g[0] for g in gp]])[None, :]
        )
        gt = (2.0 / dt)[:, None, None] * (Nr * dNt * Nz)[None] / rg[:, :, None]
        w = (
            rg * (0.125 * dr * dt * dd)[:, None]
        )  # r dr dtheta dd weights (unit Gauss weights)
        Ke = self.conductivity * (
            np.einsum("eg,ega,egb->eab", w, gr, gr)
            + np.einsum("eg,ega,egb->eab", w, gt, gt)
            + np.einsum("eg,ega,egb->eab", w, gz, gz)
        )
        nodes = np.stack(
            [self._node(ie + a[0], je + a[1], le + a[2]) for a in idx], axis=1
        )  # (n_e, 8)
        rows = np.repeat(nodes, 8, axis=1).ravel()
        cols = np.tile(nodes, (1, 8)).ravel()
        return sparse.csr_matrix(
            (Ke.ravel(), (rows, cols)), shape=(self.n_nodes, self.n_nodes)
        )

    def _face(self, name, family):
        """Face mass matrix ``int w N_a N_b dA`` (``w = 1`` or ``r^0.7``)."""
        mesh = self.mesh
        r, th, d = np.asarray(mesh.s1), np.asarray(mesh.s2), self.depth
        n1, n2, nz = r.size, th.size, d.size
        L, _ = _lagrange(_G)
        if name in ("top", "back"):
            layer = 0 if name == "top" else nz - 1
            a1, a2 = np.meshgrid(np.arange(n1 - 1), np.arange(n2 - 1), indexing="ij")
            a1, a2 = a1.ravel(), a2.ravel()
            d1, d2 = np.diff(r)[a1], np.diff(th)[a2]
            x1 = (
                r[a1][:, None] + 0.5 * d1[:, None] * (1.0 + _G)[None, :]
            )  # radius at the points
            jac = 0.25 * d1 * d2
            nodes = [self._node(a1 + p, a2 + q, layer) for p in (0, 1) for q in (0, 1)]
            radius = x1  # (n_e, 2) along the first direction
            area = radius  # dA = r dr dtheta
        elif name in ("leading", "trailing"):
            j = 0 if name == "leading" else n2 - 1
            a1, a2 = np.meshgrid(np.arange(n1 - 1), np.arange(nz - 1), indexing="ij")
            a1, a2 = a1.ravel(), a2.ravel()
            d1, d2 = np.diff(r)[a1], np.diff(d)[a2]
            radius = r[a1][:, None] + 0.5 * d1[:, None] * (1.0 + _G)[None, :]
            jac = 0.25 * d1 * d2
            nodes = [self._node(a1 + p, j, a2 + q) for p in (0, 1) for q in (0, 1)]
            area = np.ones_like(radius)  # dA = dr dz
        elif name in ("inner", "outer"):
            i = 0 if name == "inner" else n1 - 1
            a1, a2 = np.meshgrid(np.arange(n2 - 1), np.arange(nz - 1), indexing="ij")
            a1, a2 = a1.ravel(), a2.ravel()
            d1, d2 = np.diff(th)[a1], np.diff(d)[a2]
            radius = np.full((a1.size, 2), r[i])
            jac = 0.25 * d1 * d2
            nodes = [self._node(i, a1 + p, a2 + q) for p in (0, 1) for q in (0, 1)]
            area = radius  # dA = r dtheta dz
        else:  # pragma: no cover - internal
            raise ValueError(name)
        weight = np.ones_like(radius) if family == "unit" else radius**RADIAL_EXPONENT
        # 2 x 2 points (first direction p, second q): the radius varies along the first
        f = area * weight  # (n_e, 2) at the first-direction points
        Me = np.zeros((a1.size, 4, 4))
        for g1 in (0, 1):
            for g2 in (0, 1):
                Nl = np.array([L[g1, p] * L[g2, q] for p in (0, 1) for q in (0, 1)])
                Me += (f[:, g1] * jac)[:, None, None] * np.outer(Nl, Nl)[None]
        nodes = np.stack(nodes, axis=1)
        rows = np.repeat(nodes, 4, axis=1).ravel()
        cols = np.tile(nodes, (1, 4)).ravel()
        return sparse.csr_matrix(
            (Me.ravel(), (rows, cols)), shape=(self.n_nodes, self.n_nodes)
        )

    def _robin(self, robin):
        if robin is None:
            return None
        robin = np.asarray(robin, dtype=float).reshape(-1)
        if robin.size != self.n_surface or not np.all(robin >= 0.0):
            raise ValueError(
                f"robin must be {self.n_surface} non-negative surface values"
            )
        return robin

    @staticmethod
    def _key(convection):
        key = []
        for name in PAD_FACES:
            scale, family = convection.get(name, (0.0, "unit"))
            if family not in ("unit", "power"):
                raise ValueError(
                    f"convection family must be 'unit' or 'power', got {family!r}"
                )
            if not float(scale) >= 0.0:
                raise ValueError(
                    f"convection coefficient of the {name} face must be >= 0"
                )
            key.append((float(scale), family))
        if not any(s > 0.0 for s, _ in key):
            raise ValueError(
                "at least one pad face needs a positive convection coefficient"
            )
        return tuple(key)

    def system_matrix(self, convection):
        """Conduction plus convection matrix (sparse).

        Parameters
        ----------
        convection : dict
            Face name (``"back"``, ``"leading"``, ``"trailing"``, ``"inner"``,
            ``"outer"``) to ``(coefficient, family)``: ``H = coefficient`` for
            ``"unit"``, ``H = coefficient r^0.7`` for ``"power"``, W/(m^2 K).
            Missing faces are adiabatic.

        Returns
        -------
        scipy.sparse.csr_matrix
            In the internal node order (module notes).
        """
        key = self._key(convection)
        A = self.K.copy()
        for name, (scale, family) in zip(PAD_FACES, key, strict=True):
            if scale > 0.0:
                A = A + scale * self.faces[name][family]
        return A.tocsr()

    def factor(self, convection, robin=None):
        """Banded Cholesky factor of the system for the given convection (cached).

        Parameters
        ----------
        convection : dict
            Face coefficients (see :meth:`system_matrix`).
        robin : array_like, optional
            ``(n_surface,)`` lumped surface conductances, W/K, added to the
            diagonal of the surface nodes (a Robin condition on the film side,
            see :meth:`solve`). Default None.

        Returns
        -------
        numpy.ndarray
            Lower band storage of the factor (``scipy.linalg.cho_solve_banded``).
        """
        key = self._key(convection)
        robin = self._robin(robin)
        if self._factor_key != key:
            # new convection: rebuild the band of K + sum H R and drop the factors
            A = self.system_matrix(convection).tocoo()
            lower = A.row >= A.col
            bw = int(np.max(A.row[lower] - A.col[lower]))
            ab = np.zeros((bw + 1, self.n_nodes))
            np.add.at(ab, (A.row[lower] - A.col[lower], A.col[lower]), A.data[lower])
            self._band = ab
            self._factor = {}
            self._factor_key = key
        robin_key = None if robin is None else robin.tobytes()
        if robin_key not in self._factor:
            if len(self._factor) >= self.max_factors:
                self._factor.pop(next(iter(self._factor)))
            ab = self._band.copy()
            if robin is not None:
                ab[0, :: self.n_layers + 1] += robin
            self._factor[robin_key] = cholesky_banded(
                ab, lower=True, check_finite=False
            )
            count_factorization("conduction")
            self.factorizations += 1
        return self._factor[robin_key]

    def surface_load(self, flux):
        """Consistent nodal heat of a surface heat flux into the pad.

        Parameters
        ----------
        flux : array_like
            ``(n_surface,)`` nodal heat flux into the pad, W/m^2.

        Returns
        -------
        numpy.ndarray
            ``(n_surface,)`` nodal heat, W.
        """
        q = np.zeros(self.n_nodes)
        q[:: self.n_layers + 1] = np.broadcast_to(
            np.asarray(flux, dtype=float), (self.n_surface,)
        )
        return (self.top @ q)[:: self.n_layers + 1]

    def solve(self, heat, ambient, convection, robin=None, robin_temperature=None):
        """Pad temperature for a surface heat input.

        Parameters
        ----------
        heat : array_like
            ``(n_surface,)`` heat into the pad at the surface nodes, W.
        ambient : float
            Bath temperature of the convection, K.
        convection : dict
            Face coefficients (see :meth:`system_matrix`).
        robin : array_like, optional
            ``(n_surface,)`` lumped conductances ``G_a``, W/K: the surface node
            ``a`` also takes the heat ``G_a (T*_a - T_a)``. Default None.
        robin_temperature : array_like, optional
            ``(n_surface,)`` temperatures ``T*``, K (with ``robin``).

        Returns
        -------
        numpy.ndarray
            ``(n_layers + 1, n_surface)`` temperature, K (row 0 on the film
            surface).
        """
        heat = np.asarray(heat, dtype=float).reshape(-1)
        if heat.size != self.n_surface:
            raise ValueError(f"heat must have {self.n_surface} surface values")
        rhs = np.zeros(self.n_nodes)
        rhs[:: self.n_layers + 1] = heat
        robin = self._robin(robin)
        if robin is not None:
            t_star = np.broadcast_to(
                np.asarray(robin_temperature, dtype=float), (self.n_surface,)
            )
            rhs[:: self.n_layers + 1] += robin * (t_star - float(ambient))
        factor = self.factor(convection, robin)
        theta = cho_solve_banded((factor, True), rhs, check_finite=False)
        return float(ambient) + self._from_internal(theta)

    def face_heat(self, temperature, ambient, convection):
        """Heat convected out of each free face, W.

        Parameters
        ----------
        temperature : array_like
            ``(n_layers + 1, n_surface)`` pad temperature, K.
        ambient : float
            Bath temperature, K.
        convection : dict
            Face coefficients (see :meth:`system_matrix`).

        Returns
        -------
        dict
            Face name to heat leaving through it, W.
        """
        theta = self._to_internal(temperature) - float(ambient)
        out = {}
        for name, (scale, family) in zip(PAD_FACES, self._key(convection), strict=True):
            out[name] = (
                float(scale * np.sum(self.faces[name][family] @ theta))
                if scale > 0.0
                else 0.0
            )
        return out

    def temperature_at(self, temperature, radius, theta, depth):
        """Trilinear interpolation of the pad temperature at points.

        Parameters
        ----------
        temperature : array_like
            ``(n_layers + 1, n_surface)`` pad temperature, K.
        radius, theta, depth : array_like
            Point coordinates: radius (m), angle from the leading edge (rad)
            and depth below the film surface (m), broadcast together.

        Returns
        -------
        numpy.ndarray
            Temperatures, K.
        """
        mesh = self.mesh
        T = np.asarray(temperature, dtype=float).reshape(
            self.n_layers + 1, self.n_surface
        )
        grid = np.stack([mesh.to_grid(t) for t in T])  # (nz, n1, n2)
        r, th, d = np.broadcast_arrays(
            np.asarray(radius, float),
            np.asarray(theta, float),
            np.asarray(depth, float),
        )
        axes = (self.depth, np.asarray(mesh.s1), np.asarray(mesh.s2))
        pts = (d, r, th)
        lo, w = [], []
        for x, p in zip(axes, pts, strict=True):
            if np.any(p < x[0] - 1e-12) or np.any(p > x[-1] + 1e-12):
                raise ValueError("point outside the pad")
            k = np.clip(np.searchsorted(x, p, side="right") - 1, 0, x.size - 2)
            lo.append(k)
            w.append((p - x[k]) / (x[k + 1] - x[k]))
        out = np.zeros(r.shape)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    wt = (
                        (w[0] if a else 1 - w[0])
                        * (w[1] if b else 1 - w[1])
                        * (w[2] if c else 1 - w[2])
                    )
                    out = out + wt * grid[lo[0] + a, lo[1] + b, lo[2] + c]
        return out
