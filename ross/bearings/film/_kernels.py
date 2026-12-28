"""Compiled inner loops of the film core.

Every kernel works on the element data of a
:class:`~ross.bearings.film.mesh.StructuredMesh`: the connectivity ``conn``
(``n_elements x 4`` node numbers) and per-element, per-Gauss-point kernels
(``n_elements x 4 x 4 [x 4]``) that already hold the shape-function
derivatives, the metric factors and the quadrature weights. A coefficient
field ``coef`` (``n_elements x 4``, one value per Gauss point) multiplies the
kernel, so the same loops assemble the Reynolds matrix, the mass matrix, the
Couette vector and the perturbation right-hand sides.

Symmetric band storage (lower, LAPACK ``dpbtrf(lower=1)`` convention): a
C-ordered array ``band`` of shape ``(n, kd + 1)`` with
``band[j, i - j] = A[i, j]`` for ``j <= i <= j + kd``. Its transpose is the
Fortran-ordered ``(kd + 1, n)`` array LAPACK expects, so it is handed over
without a copy.

The kernels are compiled on first call (``cache=True``), never at import.
"""

import numpy as np
from numba import njit

__all__ = []


@njit(cache=True)
def assemble_band(conn, kernel, coef, kd, n):
    """Symmetric matrix ``sum_e sum_g coef[e, g] kernel[e, g]`` in lower band storage."""
    band = np.zeros((n, kd + 1))
    for e in range(conn.shape[0]):
        for a in range(4):
            i = conn[e, a]
            for b in range(4):
                j = conn[e, b]
                if i >= j:
                    s = 0.0
                    for g in range(4):
                        s += coef[e, g] * kernel[e, g, a, b]
                    band[j, i - j] += s
    return band


@njit(cache=True)
def assemble_vector(conn, kernel, coef, n):
    """Vector ``f[conn[e, a]] += sum_g coef[e, g] kernel[e, g, a]``."""
    f = np.zeros(n)
    for e in range(conn.shape[0]):
        for a in range(4):
            s = 0.0
            for g in range(4):
                s += coef[e, g] * kernel[e, g, a]
            f[conn[e, a]] += s
    return f


@njit(cache=True)
def apply_elements(conn, kernel, coef, x):
    """Matrix-free product ``A(coef) x`` with ``A`` assembled from ``kernel``."""
    y = np.zeros(x.shape[0])
    for e in range(conn.shape[0]):
        for a in range(4):
            s = 0.0
            for b in range(4):
                kab = 0.0
                for g in range(4):
                    kab += coef[e, g] * kernel[e, g, a, b]
                s += kab * x[conn[e, b]]
            y[conn[e, a]] += s
    return y


@njit(cache=True)
def band_matvec(band, x):
    """Product ``A x`` of a symmetric matrix in lower band storage."""
    n, w = band.shape
    y = np.zeros(n)
    for j in range(n):
        y[j] += band[j, 0] * x[j]
        for d in range(1, w):
            i = j + d
            if i >= n:
                break
            a = band[j, d]
            y[i] += a * x[j]
            y[j] += a * x[i]
    return y


@njit(cache=True)
def restrict_band(band, fixed):
    """Copy of ``band`` with the rows and columns of ``fixed`` nodes replaced by identity."""
    n, w = band.shape
    out = band.copy()
    for j in range(n):
        if fixed[j]:
            out[j, 0] = 1.0
            for d in range(1, w):
                out[j, d] = 0.0
        else:
            for d in range(1, w):
                i = j + d
                if i >= n:
                    break
                if fixed[i]:
                    out[j, d] = 0.0
    return out


@njit(cache=True)
def gauss_values(conn, interp, nodal):
    """Values at the Gauss points, ``out[e, g] = sum_a interp[g, a] nodal[conn[e, a]]``."""
    ne = conn.shape[0]
    out = np.empty((ne, 4))
    for e in range(ne):
        for g in range(4):
            s = 0.0
            for a in range(4):
                s += interp[g, a] * nodal[conn[e, a]]
            out[e, g] = s
    return out


@njit(cache=True)
def projected_sor(band, f, fixed, lower, x0, relaxation, tol, max_sweeps):
    """Projected SOR for ``A x >= f``, ``x >= lower``, complementarity (reference solver).

    Nodes flagged ``fixed`` keep their value from ``x0``. Stops when the
    largest update of a sweep is below ``tol`` times the largest ``|x|``.
    """
    n, w = band.shape
    x = x0.copy()
    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        dmax = 0.0
        xmax = 1e-300
        for i in range(n):
            if fixed[i]:
                continue
            s = f[i]
            # row i of the symmetric band: A[i, j] for j < i is band[j, i - j]
            for d in range(1, w):
                j = i - d
                if j < 0:
                    break
                s -= band[j, d] * x[j]
            for d in range(1, w):
                j = i + d
                if j >= n:
                    break
                s -= band[i, d] * x[j]
            new = x[i] + relaxation * (s / band[i, 0] - x[i])
            if new < lower:
                new = lower
            dx = abs(new - x[i])
            if dx > dmax:
                dmax = dx
            x[i] = new
            if abs(new) > xmax:
                xmax = abs(new)
        if dmax < tol * xmax:
            break
    return x, sweeps


@njit(cache=True)
def gauss_gradient(conn, d1, d2, nodal):
    """Parametric gradient of a nodal field at the Gauss points, ``(n_e, 4, 2)``."""
    ne = conn.shape[0]
    out = np.zeros((ne, 4, 2))
    for e in range(ne):
        for g in range(4):
            s1 = 0.0
            s2 = 0.0
            for a in range(4):
                v = nodal[conn[e, a]]
                s1 += d1[e, g, a] * v
                s2 += d2[e, g, a] * v
            out[e, g, 0] = s1
            out[e, g, 1] = s2
    return out


@njit(cache=True)
def assemble_advection(conn, shape, d1, d2, area, b1, b2, rho_c, source, kd, n):
    """SUPG Q4 advection operator ``rho_c b . grad T = source`` in general band storage.

    ``b`` is the parametric advective velocity at the Gauss points, so that
    ``b . grad_s N`` is the physical ``q . grad N``. The test function of node
    ``a`` is ``N_a + tau b . grad_s N_a`` with ``tau = 1 / sum_a |b . grad_s N_a|``
    (the streamline element length over twice the speed, Tezduyar). Returns the
    band ``ab`` in the LAPACK general layout ``ab[kd + i - j, j] = A[i, j]`` and the
    right-hand side.
    """
    ab = np.zeros((2 * kd + 1, n))
    f = np.zeros(n)
    bg = np.zeros(4)
    for e in range(conn.shape[0]):
        for g in range(4):
            s = 0.0
            for a in range(4):
                bg[a] = b1[e, g] * d1[e, g, a] + b2[e, g] * d2[e, g, a]
                s += abs(bg[a])
            tau = 1.0 / s if s > 0.0 else 0.0
            dA = area[e, g]
            for a in range(4):
                wa = (shape[g, a] + tau * bg[a]) * dA
                i = conn[e, a]
                f[i] += wa * source[e, g]
                for b in range(4):
                    j = conn[e, b]
                    ab[kd + i - j, j] += wa * rho_c[e, g] * bg[b]
    return ab, f


@njit(cache=True)
def band_dirichlet_rows(ab, f, fixed, values, kd):
    """Replace the rows of ``fixed`` nodes of a general band by identity rows."""
    n = f.shape[0]
    for i in range(n):
        if fixed[i]:
            lo = i - kd if i - kd > 0 else 0
            hi = i + kd + 1 if i + kd + 1 < n else n
            for j in range(lo, hi):
                ab[kd + i - j, j] = 0.0
            ab[kd, i] = 1.0
            f[i] = values[i]


@njit(cache=True)
def film_operator(
    conn, couette_kernel, stiffness_kernel, interp, dcouette, dflow, p, speed, n
):
    """Dense ``L = df/dh - (dA/dh) p`` on nodal film perturbations.

    Column ``b`` is the right-hand side of the stiffness perturbation for a
    unit film change at node ``b`` (interpolated to the coefficient points by
    ``interp``), the operator :func:`ross.bearings.film.perturb.perturbation`
    applies to the basis functions.
    """
    L = np.zeros((n, n))
    for e in range(conn.shape[0]):
        # (dA/dh_g) p at the element nodes, per Gauss point
        ap = np.zeros((4, 4))
        for g in range(4):
            for a in range(4):
                s = 0.0
                for c in range(4):
                    s += stiffness_kernel[e, g, a, c] * p[conn[e, c]]
                ap[g, a] = dflow[e, g] * s
        for a in range(4):
            i = conn[e, a]
            for b in range(4):
                s = 0.0
                for g in range(4):
                    s += interp[g, b] * (
                        speed * dcouette[e, g] * couette_kernel[e, g, a] - ap[g, a]
                    )
                L[i, conn[e, b]] += s
    return L
