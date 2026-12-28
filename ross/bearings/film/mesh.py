"""Structured Q4 film mesh in polar or Cartesian coordinates.

The film lies on a rectangle of the parametric coordinates ``(s1, s2)``:

=============  ===========================  ==========================
coordinates    ``s1`` (across the motion)   ``s2`` (along the motion)
=============  ===========================  ==========================
``"polar"``    radius ``r`` (m)             angle ``theta`` (rad)
``"cartesian"`` width coordinate (m)        length coordinate (m)
=============  ===========================  ==========================

The moving surface slides along ``s2``: with speed ``omega`` (rad/s) in polar
coordinates, so that the surface velocity is ``omega r``, and with speed ``U``
(m/s) in Cartesian coordinates. The four edges are named ``inner`` (``s1``
minimum), ``outer`` (``s1`` maximum), ``leading`` (``s2`` minimum, where the
moving surface enters) and ``trailing`` (``s2`` maximum).

Elements are bilinear (Q4) on the node grid; the metric factors (``r`` in the
area element and ``1/r`` in the circumferential gradient) are evaluated at
the 2x2 Gauss points (``quadrature="gauss"``), or at the element centroid
(``quadrature="centroid"``, the closed-form element-centre stencil of the
journal engine, kept for its verification). Nodes are numbered with the
shorter grid direction fastest, so the symmetric matrices have the
half-bandwidth ``n_short + 1`` and are stored as bands.
"""

import numpy as np

from ross.bearings.film import _kernels

__all__ = ["StructuredMesh", "graded_nodes"]

_GP = 1.0 / np.sqrt(3.0)
# Gauss points g = 0..3 as (eta, xi): (-,-), (-,+), (+,-), (+,+);
# eta runs along s1, xi along s2.
_ETA_G = np.array([-_GP, -_GP, _GP, _GP])
_XI_G = np.array([-_GP, _GP, -_GP, _GP])
# Local nodes a = 0..3: (i, j), (i, j+1), (i+1, j+1), (i+1, j) for s1 index i, s2 index j.
_ETA_A = np.array([-1.0, -1.0, 1.0, 1.0])
_XI_A = np.array([-1.0, 1.0, 1.0, -1.0])

EDGES = ("inner", "outer", "leading", "trailing")


def graded_nodes(start, stop, n, grading=0.0, cluster="both"):
    """Node coordinates on ``[start, stop]`` clustered toward one or both ends.

    Parameters
    ----------
    start, stop : float
        End coordinates, ``start < stop``.
    n : int
        Number of nodes, at least 2.
    grading : float, optional
        Blend factor in ``[0, 1)`` between a uniform distribution (0) and the
        clustered one. Default is 0 (uniform).
    cluster : str, optional
        ``"both"``: cosine clustering toward both ends; ``"end"``: quadratic
        clustering toward ``stop``; ``"start"``: quadratic clustering toward
        ``start``. Default is ``"both"``.

    Returns
    -------
    numpy.ndarray
        ``n`` strictly increasing coordinates from ``start`` to ``stop``.

    Examples
    --------
    >>> graded_nodes(0.0, 1.0, 5).tolist()
    [0.0, 0.25, 0.5, 0.75, 1.0]
    >>> x = graded_nodes(0.0, 1.0, 5, grading=0.5, cluster="end")
    >>> bool(x[-1] - x[-2] < x[1] - x[0])
    True
    """
    if n < 2:
        raise ValueError(f"at least 2 nodes are needed, got {n}")
    if not 0.0 <= grading < 1.0:
        raise ValueError(f"grading must be in [0, 1), got {grading}")
    if not stop > start:
        raise ValueError(f"stop ({stop}) must be larger than start ({start})")
    u = np.linspace(0.0, 1.0, n)
    if cluster == "both":
        c = 0.5 * (1.0 - np.cos(np.pi * u))
    elif cluster == "end":
        c = 1.0 - (1.0 - u) ** 2
    elif cluster == "start":
        c = u**2
    else:
        raise ValueError(f"cluster must be 'both', 'end' or 'start', got {cluster!r}")
    x = (1.0 - grading) * u + grading * c
    x[0], x[-1] = 0.0, 1.0
    return start + (stop - start) * x


def _force_lines(nodes, values):
    """Move the nearest interior node line onto each forced coordinate."""
    nodes = np.array(nodes, dtype=float)
    moved = set()
    for v in np.atleast_1d(np.asarray(values, dtype=float)):
        if not nodes[0] < v < nodes[-1]:
            raise ValueError(
                f"forced mesh line {v} is not inside ({nodes[0]}, {nodes[-1]})"
            )
        if np.any(np.isclose(nodes, v, rtol=0.0, atol=1e-12 * abs(nodes[-1]))):
            continue
        candidates = [k for k in range(1, nodes.size - 1) if k not in moved]
        if not candidates:
            raise ValueError("too few interior nodes for the forced mesh lines")
        k = min(candidates, key=lambda k: abs(nodes[k] - v))
        nodes[k] = v
        moved.add(k)
    if np.any(np.diff(nodes) <= 0.0):
        raise ValueError(
            "forced mesh lines are too close for this mesh; refine it or "
            "move the lines apart"
        )
    return nodes


class StructuredMesh:
    """Q4 finite-element mesh of one film on a structured ``(s1, s2)`` grid.

    The object is immutable after construction (its arrays are read-only).

    Parameters
    ----------
    s1 : array_like
        Strictly increasing node coordinates across the motion: radii (m)
        for ``"polar"``, width coordinates (m) for ``"cartesian"``.
    s2 : array_like
        Strictly increasing node coordinates along the motion: angles (rad)
        from the leading edge for ``"polar"``, length coordinates (m) for
        ``"cartesian"``.
    coordinates : str, optional
        ``"polar"`` (default) or ``"cartesian"``.
    quadrature : str, optional
        ``"gauss"`` (default): metric and film coefficients at the 2x2 Gauss
        points. ``"centroid"``: metric and film coefficients at the element
        centroid, with the shape-function products integrated exactly.

    Attributes
    ----------
    n1, n2 : int
        Number of nodes along ``s1`` and ``s2``.
    n_nodes, n_elements : int
        Number of nodes and elements.
    half_bandwidth : int
        Number of sub-diagonals of the assembled matrices, ``n_short + 1``.
    node_index : numpy.ndarray
        ``(n1, n2)`` node number of grid point ``(i, j)``.
    s1_nodes, s2_nodes : numpy.ndarray
        Coordinates of every node, in node order.
    conn : numpy.ndarray
        ``(n_elements, 4)`` node numbers of each element.
    gradient_s1, gradient_s2 : numpy.ndarray
        ``(n_elements, 4, 4)`` shape-function derivatives ``dN_a/ds1`` and
        ``dN_a/ds2`` at the Gauss points.
    metric_s2 : numpy.ndarray
        ``(n_elements, 4)`` metric factor ``g`` of the along-motion derivative
        (``1/r`` for polar meshes, 1 for Cartesian), so that
        ``|grad f|^2 = (df/ds1)^2 + (g df/ds2)^2``; evaluated where the metric
        is (Gauss points or centroid).
    surface_factor : numpy.ndarray
        ``(n_elements, 4)`` surface velocity per unit speed (``r`` for polar
        meshes, 1 for Cartesian), consistent with ``metric_s2``.
    stiffness_kernel : numpy.ndarray
        ``(n_elements, 4, 4, 4)`` integrand of the diffusion term per Gauss
        point: ``(dN_a/ds1 dN_b/ds1 + dN_a/ds2 dN_b/ds2 / r^2) dA`` (polar).
    couette_kernel : numpy.ndarray
        ``(n_elements, 4, 4)`` integrand of the Couette term per Gauss point
        for unit speed: ``dN_a/ds2 dA`` (polar, times omega) or
        ``dN_a/ds2 dA`` (Cartesian, times U).
    source_kernel : numpy.ndarray
        ``(n_elements, 4, 4)`` ``N_a dA`` per Gauss point.
    shape_at_gauss : numpy.ndarray
        ``(4, 4)`` shape functions ``N_a`` at the Gauss points.
    coefficient_interpolation : numpy.ndarray
        ``(4, 4)`` interpolation of nodal film data to the points where the
        film coefficients are evaluated (``shape_at_gauss`` for ``"gauss"``,
        the centroid value for ``"centroid"``).
    mass_band : numpy.ndarray
        Consistent mass matrix ``M = int N_a N_b dA`` in lower band storage.
    edges : dict
        Boolean node masks of the edges ``inner``, ``outer``, ``leading`` and
        ``trailing``.
    area : float
        Film area, ``sum(M)``.

    Examples
    --------
    >>> import numpy as np
    >>> mesh = StructuredMesh.sector(0.05, 0.1, np.deg2rad(50.0), 5, 7)
    >>> mesh.n_nodes, mesh.n_elements, mesh.half_bandwidth
    (35, 24, 6)
    >>> bool(np.isclose(mesh.area, 0.5 * (0.1**2 - 0.05**2) * np.deg2rad(50.0)))
    True
    """

    def __init__(self, s1, s2, coordinates="polar", quadrature="gauss"):
        s1 = np.array(s1, dtype=float)
        s2 = np.array(s2, dtype=float)
        if s1.ndim != 1 or s2.ndim != 1 or s1.size < 2 or s2.size < 2:
            raise ValueError("s1 and s2 must be 1-D with at least 2 nodes each")
        if np.any(np.diff(s1) <= 0.0) or np.any(np.diff(s2) <= 0.0):
            raise ValueError("node coordinates must be strictly increasing")
        if coordinates not in ("polar", "cartesian"):
            raise ValueError(
                f"coordinates must be 'polar' or 'cartesian', got {coordinates!r}"
            )
        if quadrature not in ("gauss", "centroid"):
            raise ValueError(
                f"quadrature must be 'gauss' or 'centroid', got {quadrature!r}"
            )
        if coordinates == "polar" and s1[0] <= 0.0:
            raise ValueError("polar radii must be positive")
        self.coordinates = coordinates
        self.quadrature = quadrature
        self.s1, self.s2 = s1, s2
        n1, n2 = s1.size, s2.size
        self.n1, self.n2 = n1, n2
        self.n_nodes = n1 * n2
        self.n_elements = (n1 - 1) * (n2 - 1)

        # node numbering: shorter direction fastest
        ii, jj = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
        if n1 <= n2:
            node_index = jj * n1 + ii
            self.half_bandwidth = n1 + 1
        else:
            node_index = ii * n2 + jj
            self.half_bandwidth = n2 + 1
        self.node_index = node_index
        order = np.argsort(node_index.ravel())
        self.s1_nodes = s1[ii.ravel()[order]]
        self.s2_nodes = s2[jj.ravel()[order]]
        self.i_nodes = ii.ravel()[order]
        self.j_nodes = jj.ravel()[order]

        # elements
        ie, je = np.meshgrid(np.arange(n1 - 1), np.arange(n2 - 1), indexing="ij")
        ie, je = ie.ravel(), je.ravel()
        conn = np.stack(
            [
                node_index[ie, je],
                node_index[ie, je + 1],
                node_index[ie + 1, je + 1],
                node_index[ie + 1, je],
            ],
            axis=1,
        ).astype(np.int64)
        self.conn = np.ascontiguousarray(conn)

        # shape functions and derivatives at the Gauss points
        N = (
            0.25
            * (1 + _XI_A[None, :] * _XI_G[:, None])
            * (1 + _ETA_A[None, :] * _ETA_G[:, None])
        )
        dN_dxi = 0.25 * _XI_A[None, :] * (1 + _ETA_A[None, :] * _ETA_G[:, None])
        dN_deta = 0.25 * _ETA_A[None, :] * (1 + _XI_A[None, :] * _XI_G[:, None])
        self.shape_at_gauss = N
        if quadrature == "gauss":
            self.coefficient_interpolation = N.copy()
        else:
            self.coefficient_interpolation = np.full((4, 4), 0.25)

        d1 = (s1[ie + 1] - s1[ie])[:, None]  # (e, 1)
        d2 = (s2[je + 1] - s2[je])[:, None]
        dN_ds1 = dN_deta[None, :, :] * (2.0 / d1)[:, :, None]  # (e, g, a)
        dN_ds2 = dN_dxi[None, :, :] * (2.0 / d2)[:, :, None]
        weight = d1 * d2 / 4.0 * np.ones((1, 4))  # (e, g), unit Gauss weights
        self.s1_gauss = s1[ie][:, None] + 0.5 * (1.0 + _ETA_G)[None, :] * d1
        self.s2_gauss = s2[je][:, None] + 0.5 * (1.0 + _XI_G)[None, :] * d2
        if coordinates == "polar":
            if quadrature == "gauss":
                r_metric = self.s1_gauss
            else:
                r_metric = np.broadcast_to(
                    0.5 * (s1[ie] + s1[ie + 1])[:, None], (ie.size, 4)
                )
            jac = r_metric
            g22 = 1.0 / r_metric**2
        else:
            jac = np.ones_like(weight)
            g22 = np.ones_like(weight)
        dA = jac * weight  # (e, g)
        self.gauss_area = dA
        # parametric shape-function derivatives, the metric factor of the
        # along-motion derivative (|grad f|^2 = f_1^2 + (g f_2)^2) and the
        # surface-speed factor (velocity = speed * surface_factor), at the
        # points where the film coefficients and the metric are evaluated
        self.gradient_s1 = np.ascontiguousarray(dN_ds1)
        self.gradient_s2 = np.ascontiguousarray(dN_ds2)
        self.metric_s2 = np.ascontiguousarray(np.sqrt(g22))
        self.surface_factor = np.ascontiguousarray(
            np.array(jac, dtype=float)
            if coordinates == "polar"
            else np.ones_like(weight)
        )
        self.stiffness_kernel = np.ascontiguousarray(
            (
                dN_ds1[:, :, :, None] * dN_ds1[:, :, None, :]
                + g22[:, :, None, None] * dN_ds2[:, :, :, None] * dN_ds2[:, :, None, :]
            )
            * dA[:, :, None, None]
        )
        self.couette_kernel = np.ascontiguousarray(dN_ds2 * dA[:, :, None])
        self.source_kernel = np.ascontiguousarray(N[None, :, :] * dA[:, :, None])
        mass_kernel = np.ascontiguousarray(
            N[None, :, :, None] * N[None, :, None, :] * dA[:, :, None, None]
        )
        self.mass_band = _kernels.assemble_band(
            self.conn,
            mass_kernel,
            np.ones((self.n_elements, 4)),
            self.half_bandwidth,
            self.n_nodes,
        )
        self.area = float(self.mass_matvec(np.ones(self.n_nodes)).sum())

        self.edges = {
            "inner": self.i_nodes == 0,
            "outer": self.i_nodes == n1 - 1,
            "leading": self.j_nodes == 0,
            "trailing": self.j_nodes == n2 - 1,
        }
        for name in (
            "s1",
            "s2",
            "node_index",
            "s1_nodes",
            "s2_nodes",
            "i_nodes",
            "j_nodes",
            "conn",
            "shape_at_gauss",
            "coefficient_interpolation",
            "s1_gauss",
            "s2_gauss",
            "gauss_area",
            "gradient_s1",
            "gradient_s2",
            "metric_s2",
            "surface_factor",
            "stiffness_kernel",
            "couette_kernel",
            "source_kernel",
            "mass_band",
        ):
            getattr(self, name).flags.writeable = False
        for mask in self.edges.values():
            mask.flags.writeable = False

    @classmethod
    def sector(
        cls,
        inner_radius,
        outer_radius,
        arc,
        n_radial=17,
        n_theta=21,
        grading=0.0,
        forced_radii=(),
        forced_angles=(),
        quadrature="gauss",
    ):
        """Polar mesh of an annular sector ``[r_i, r_o] x [0, arc]``.

        Grading clusters the radial lines toward both radial edges (cosine
        blend) and the angular lines toward the trailing edge (quadratic), with
        the same blend factor for both.

        Parameters
        ----------
        inner_radius, outer_radius : float
            Sector radii, m.
        arc : float
            Sector angle, rad.
        n_radial, n_theta : int, optional
            Number of nodes along the radius and the angle. Defaults are 17
            and 21.
        grading : float, optional
            Blend factor in ``[0, 1)``. Default is 0 (uniform); the thrust
            bearing default is 0.5.
        forced_radii, forced_angles : sequence of float, optional
            Coordinates that must be mesh lines (a step, a pivot); the nearest
            graded line is moved onto each.
        quadrature : str, optional
            ``"gauss"`` (default) or ``"centroid"``.

        Returns
        -------
        StructuredMesh
            The sector mesh.

        Examples
        --------
        >>> mesh = StructuredMesh.sector(1.0, 2.0, 0.5, 3, 5, forced_angles=[0.2])
        >>> bool(abs(mesh.s2 - 0.2).min() < 1e-15)
        True
        """
        r = graded_nodes(inner_radius, outer_radius, n_radial, grading, "both")
        t = graded_nodes(0.0, arc, n_theta, grading, "end")
        if len(forced_radii):
            r = _force_lines(r, forced_radii)
        if len(forced_angles):
            t = _force_lines(t, forced_angles)
        return cls(r, t, coordinates="polar", quadrature=quadrature)

    @classmethod
    def rectangle(cls, width, length, n_width, n_length, quadrature="gauss"):
        """Uniform Cartesian mesh of a ``width x length`` rectangle.

        Parameters
        ----------
        width : float
            Extent across the motion (``s1``), m.
        length : float
            Extent along the motion (``s2``), m.
        n_width, n_length : int
            Number of nodes across and along the motion.
        quadrature : str, optional
            ``"gauss"`` (default) or ``"centroid"``.

        Returns
        -------
        StructuredMesh
            The rectangular mesh, with ``s1`` in ``[0, width]`` and ``s2`` in
            ``[0, length]``.

        Examples
        --------
        >>> mesh = StructuredMesh.rectangle(0.1, 0.2, 3, 4)
        >>> round(mesh.area, 12)
        0.02
        """
        return cls(
            np.linspace(0.0, width, n_width),
            np.linspace(0.0, length, n_length),
            coordinates="cartesian",
            quadrature=quadrature,
        )

    def basis(self, origin=(0.0, 0.0)):
        """Nodal values ``Phi`` of the rigid-motion basis ``phi = {1, x, y}``.

        For polar meshes, with the origin at ``(r_p, theta_p)``,
        ``x = r sin(theta - theta_p)`` (along the motion) and
        ``y = r cos(theta - theta_p) - r_p`` (radial). For Cartesian meshes
        ``x = s2 - s2_p`` and ``y = s1 - s1_p``.

        Parameters
        ----------
        origin : tuple of float, optional
            ``(s1, s2)`` of the origin (the pivot): ``(r_p, theta_p)`` in m and
            rad, or ``(y_p, x_p)`` in m. Default is ``(0, 0)``.

        Returns
        -------
        numpy.ndarray
            ``(n_nodes, 3)`` array, columns ``1, x, y``.

        Examples
        --------
        >>> mesh = StructuredMesh.rectangle(1.0, 2.0, 2, 3)
        >>> mesh.basis((0.5, 1.0))[0].tolist()
        [1.0, -1.0, -0.5]
        """
        x, y = self.local_coordinates(self.s1_nodes, self.s2_nodes, origin)
        return np.column_stack([np.ones(self.n_nodes), x, y])

    def local_coordinates(self, s1, s2, origin=(0.0, 0.0)):
        """Pad-local Cartesian coordinates ``(x, y)`` of points ``(s1, s2)``.

        Parameters
        ----------
        s1, s2 : array_like
            Point coordinates (``r, theta`` or ``y, x``).
        origin : tuple of float, optional
            ``(s1, s2)`` of the origin. Default is ``(0, 0)``.

        Returns
        -------
        x, y : numpy.ndarray
            Coordinate along and across the motion, m.

        Examples
        --------
        >>> import numpy as np
        >>> mesh = StructuredMesh.sector(1.0, 2.0, 1.0, 3, 3)
        >>> [round(float(v), 12) for v in mesh.local_coordinates(1.5, 0.5, (1.5, 0.5))]
        [0.0, 0.0]
        """
        s1 = np.asarray(s1, dtype=float)
        s2 = np.asarray(s2, dtype=float)
        o1, o2 = origin
        if self.coordinates == "polar":
            return s1 * np.sin(s2 - o2), s1 * np.cos(s2 - o2) - o1
        return s2 - o2, s1 - o1

    def mass_matvec(self, x):
        """Product ``M x`` with the consistent mass matrix.

        Parameters
        ----------
        x : array_like
            ``(n_nodes,)`` or ``(n_nodes, k)`` nodal values.

        Returns
        -------
        numpy.ndarray
            ``M x``, same shape as ``x``.

        Examples
        --------
        >>> import numpy as np
        >>> mesh = StructuredMesh.rectangle(1.0, 2.0, 3, 3)
        >>> round(float(mesh.mass_matvec(np.ones(mesh.n_nodes)).sum()), 12)
        2.0
        """
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            return _kernels.band_matvec(self.mass_band, np.ascontiguousarray(x))
        return np.column_stack(
            [_kernels.band_matvec(self.mass_band, np.ascontiguousarray(c)) for c in x.T]
        )

    def load_vectors(self, basis):
        """Generalised-force vectors ``S = M Phi``.

        ``S[:, i] @ p`` is the integral of ``p phi_i`` over the film with the
        nodal interpolant of ``phi_i``.

        Parameters
        ----------
        basis : array_like
            ``(n_nodes, m)`` nodal basis values ``Phi``.

        Returns
        -------
        numpy.ndarray
            ``(n_nodes, m)`` array ``M Phi``.

        Examples
        --------
        >>> import numpy as np
        >>> mesh = StructuredMesh.rectangle(1.0, 2.0, 3, 3)
        >>> S = mesh.load_vectors(mesh.basis((0.5, 1.0)))
        >>> np.abs(S.sum(axis=0)).round(12).tolist()
        [2.0, 0.0, 0.0]
        """
        return self.mass_matvec(
            np.asarray(basis, dtype=float).reshape(self.n_nodes, -1)
        )

    def to_gauss(self, nodal, coefficient=False):
        """Interpolate a nodal field to the Gauss points.

        Parameters
        ----------
        nodal : array_like
            ``(n_nodes,)`` nodal values.
        coefficient : bool, optional
            If True, use the film-coefficient interpolation (centroid value
            for ``quadrature="centroid"``). Default is False (bilinear).

        Returns
        -------
        numpy.ndarray
            ``(n_elements, 4)`` values.

        Examples
        --------
        >>> import numpy as np
        >>> mesh = StructuredMesh.rectangle(1.0, 1.0, 2, 2)
        >>> mesh.to_gauss(mesh.s2_nodes)[0].round(6).tolist()
        [0.211325, 0.788675, 0.211325, 0.788675]
        """
        interp = self.coefficient_interpolation if coefficient else self.shape_at_gauss
        nodal = np.ascontiguousarray(nodal, dtype=float)
        if nodal.shape != (self.n_nodes,):
            raise ValueError(f"expected {self.n_nodes} nodal values, got {nodal.shape}")
        return _kernels.gauss_values(self.conn, interp, nodal)

    def to_grid(self, nodal):
        """Reshape a nodal vector to the ``(n1, n2)`` grid.

        Parameters
        ----------
        nodal : array_like
            ``(n_nodes,)`` nodal values.

        Returns
        -------
        numpy.ndarray
            ``(n1, n2)`` array, ``[i, j]`` at ``(s1[i], s2[j])``.

        Examples
        --------
        >>> import numpy as np
        >>> mesh = StructuredMesh.rectangle(1.0, 1.0, 2, 3)
        >>> mesh.to_grid(mesh.s2_nodes).tolist()
        [[0.0, 0.5, 1.0], [0.0, 0.5, 1.0]]
        """
        return np.asarray(nodal)[self.node_index]

    def from_grid(self, grid):
        """Flatten an ``(n1, n2)`` grid array to node order.

        Parameters
        ----------
        grid : array_like
            ``(n1, n2)`` values.

        Returns
        -------
        numpy.ndarray
            ``(n_nodes,)`` nodal vector.

        Examples
        --------
        >>> import numpy as np
        >>> mesh = StructuredMesh.rectangle(1.0, 1.0, 2, 3)
        >>> bool(np.array_equal(mesh.from_grid(mesh.to_grid(mesh.s1_nodes)), mesh.s1_nodes))
        True
        """
        grid = np.asarray(grid)
        out = np.empty(self.n_nodes, dtype=grid.dtype)
        out[self.node_index.ravel()] = grid.ravel()
        return out

    def corner_coordinates(self):
        """The four corners ``(s1, s2)`` of the film rectangle.

        Returns
        -------
        numpy.ndarray
            ``(4, 2)`` array: inner-leading, inner-trailing, outer-trailing,
            outer-leading.

        Examples
        --------
        >>> StructuredMesh.rectangle(1.0, 2.0, 2, 2).corner_coordinates().tolist()
        [[0.0, 0.0], [0.0, 2.0], [1.0, 2.0], [1.0, 0.0]]
        """
        a, b = self.s1[[0, -1]]
        c, d = self.s2[[0, -1]]
        return np.array([[a, c], [a, d], [b, d], [b, c]])
