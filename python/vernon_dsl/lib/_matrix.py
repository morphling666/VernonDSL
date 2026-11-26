"""Small dense matrices in device code: the 3x3 symmetric eigensolve, PSD projection, rotation-variant SVD and polar
decomposition. Generic helpers over the element type of their argument, so one source serves f32 and f64."""

from __future__ import annotations

import vernon_dsl as vd

# Cyclic Jacobi converges quadratically: 4 sweeps leave a relative off-diagonal under 1e-22 in f64 on random,
# clustered and badly scaled inputs; the fifth is margin.
JACOBI_SWEEPS = 5
# One-sided Jacobi sweeps that polish `svd3`'s basis; it starts nearly orthogonal and converges quadratically.
POLISH_SWEEPS = 2
# Below this ratio of `a_pq` to `a_qq - a_pp`, `t = a_pq / (a_qq - a_pp)` is exact to rounding, and theta would
# overflow.
_SMALL_ROTATION = 1e-8
# A squared column norm below this, after `svd3` scales its input to a largest entry of 1, has no direction left.
_DEGENERATE = 1e-24


@vd.func
def _identity_like(a):
    zero = a[0, 0] * 0.0
    one = zero + 1.0
    return vd.Matrix([[one, zero, zero], [zero, one, zero], [zero, zero, one]])


@vd.func
def _transposed(a):
    return vd.Matrix(
        [
            [a[0, 0], a[1, 0], a[2, 0]],
            [a[0, 1], a[1, 1], a[2, 1]],
            [a[0, 2], a[1, 2], a[2, 2]],
        ]
    )


@vd.func
def _from_columns(c0, c1, c2):
    return vd.Matrix([[c0[0], c1[0], c2[0]], [c0[1], c1[1], c2[1]], [c0[2], c1[2], c2[2]]])


@vd.func
def _column(a, k):
    return vd.Vector([a[0, k], a[1, k], a[2, k]])


@vd.func
def _scaled_gram(v, d):
    """`v diag(d) v^T`."""
    r0 = v[0] * d
    r1 = v[1] * d
    r2 = v[2] * d
    return vd.Matrix(
        [
            [vd.dot(r0, v[0]), vd.dot(r0, v[1]), vd.dot(r0, v[2])],
            [vd.dot(r1, v[0]), vd.dot(r1, v[1]), vd.dot(r1, v[2])],
            [vd.dot(r2, v[0]), vd.dot(r2, v[1]), vd.dot(r2, v[2])],
        ]
    )


@vd.func
def _rotation_tangent(app, aqq, apq):
    """The tangent of the Numerical Recipes rotation zeroing `apq` of the symmetric pair block; `apq` is nonzero."""
    h = aqq - app
    t = 0.0 * apq
    if vd.abs(apq) < _SMALL_ROTATION * vd.abs(h):
        t = apq / h
    else:
        theta = 0.5 * h / apq
        t = 1.0 / (vd.abs(theta) + vd.sqrt(theta * theta + 1.0))
        if theta < 0.0:
            t = -t
    return t


@vd.func
def _rotate_columns(m, p, q, c, s):
    for k in vd.static(range(3)):
        mkp = m[k, p]
        mkq = m[k, q]
        m = m.at[k, p].set(c * mkp - s * mkq)
        m = m.at[k, q].set(s * mkp + c * mkq)
    return m


@vd.func
def _jacobi_rotate(a, v, p, q, r):
    """One Numerical Recipes rotation zeroing `a[p, q]`, with `r` the third index; `v` collects the rotations."""
    apq = a[p, q]
    if apq != 0.0:
        t = _rotation_tangent(a[p, p], a[q, q], apq)
        c = 1.0 / vd.sqrt(t * t + 1.0)
        s = t * c
        arp = a[r, p]
        arq = a[r, q]
        a = a.at[p, p].set(a[p, p] - t * apq)
        a = a.at[q, q].set(a[q, q] + t * apq)
        a = a.at[p, q].set(0.0 * apq)
        a = a.at[q, p].set(0.0 * apq)
        a = a.at[r, p].set(c * arp - s * arq)
        a = a.at[p, r].set(c * arp - s * arq)
        a = a.at[r, q].set(s * arp + c * arq)
        a = a.at[q, r].set(s * arp + c * arq)
        v = _rotate_columns(v, p, q, c, s)
    return a, v


@vd.func
def _orthogonalize_columns(b, v, p, q):
    """One-sided Jacobi: the rotation of columns `p` and `q` of `b = a v` that makes them orthogonal, applied to both
    `b` and `v`."""
    bp = _column(b, p)
    bq = _column(b, q)
    gamma = vd.dot(bp, bq)
    if gamma != 0.0:
        t = _rotation_tangent(vd.dot(bp, bp), vd.dot(bq, bq), gamma)
        c = 1.0 / vd.sqrt(t * t + 1.0)
        s = t * c
        b = _rotate_columns(b, p, q, c, s)
        v = _rotate_columns(v, p, q, c, s)
    return b, v


@vd.func
def _order_columns(b, v, i, j):
    """Swaps columns `i < j` of `b = a v` and of `v` when `b`'s are out of descending length, negating one of each so
    `det(v)` stays."""
    bi = _column(b, i)
    bj = _column(b, j)
    if vd.dot(bi, bi) < vd.dot(bj, bj):
        for k in vd.static(range(3)):
            bki = b[k, i]
            b = b.at[k, i].set(b[k, j])
            b = b.at[k, j].set(-bki)
            vki = v[k, i]
            v = v.at[k, i].set(v[k, j])
            v = v.at[k, j].set(-vki)
    return b, v


@vd.func
def _order_pair(values, vectors, i, j):
    """Swaps eigenpairs `i < j` when out of ascending order. The swap negates one column, so `det(vectors)` stays."""
    if values[j] < values[i]:
        low = values[j]
        values = values.at[j].set(values[i])
        values = values.at[i].set(low)
        for k in vd.static(range(3)):
            vki = vectors[k, i]
            vectors = vectors.at[k, i].set(vectors[k, j])
            vectors = vectors.at[k, j].set(-vki)
    return values, vectors


@vd.func
def symmetric_eigen3(a):
    """The eigenvalues of the symmetric 3x3 `a`, ascending, and its eigenvectors as the columns of a rotation; reads
    `a`'s upper triangle."""
    a = vd.Matrix([[a[0, 0], a[0, 1], a[0, 2]], [a[0, 1], a[1, 1], a[1, 2]], [a[0, 2], a[1, 2], a[2, 2]]])
    v = _identity_like(a)
    for _ in vd.static(range(JACOBI_SWEEPS)):
        a, v = _jacobi_rotate(a, v, 0, 1, 2)
        a, v = _jacobi_rotate(a, v, 0, 2, 1)
        a, v = _jacobi_rotate(a, v, 1, 2, 0)
    values = vd.Vector([a[0, 0], a[1, 1], a[2, 2]])
    values, v = _order_pair(values, v, 0, 1)
    values, v = _order_pair(values, v, 1, 2)
    values, v = _order_pair(values, v, 0, 1)
    return values, v


@vd.func
def project_psd3(a):
    """The nearest positive semidefinite matrix to the symmetric 3x3 `a` in the Frobenius norm, `V max(L, 0) V^T`;
    `a` itself when it is already PSD."""
    values, vectors = symmetric_eigen3(a)
    result = a
    if values[0] < 0.0:
        result = _scaled_gram(vectors, vd.max(values, 0.0 * values))
    return result


@vd.func
def _unit_or(w, fallback):
    """`w` normalized, or `fallback` when `w` has no direction left."""
    length = vd.dot(w, w)
    result = fallback
    if length > _DEGENERATE:
        result = w / vd.sqrt(length)
    return result


@vd.func
def _perpendicular(u):
    """A unit vector perpendicular to the unit `u`."""
    zero = u[0] * 0.0
    t = vd.Vector([zero + 1.0, zero, zero])
    if vd.abs(u[0]) > 0.5:
        t = vd.Vector([zero, zero + 1.0, zero])
    return vd.normalize(t - vd.dot(t, u) * u)


@vd.func
def svd3(a):
    """`a = U diag(sigma) V^T` with `U` and `V` rotations and `sigma1 >= sigma2 >= |sigma3|`; `sigma3` is negative
    exactly when `det(a) < 0` (Irving, Teran and Fedkiw 2004, polished by one-sided Jacobi)."""
    rows = vd.max(vd.max(vd.abs(a[0]), vd.abs(a[1])), vd.abs(a[2]))
    largest = vd.max(vd.max(rows[0], rows[1]), rows[2])
    inverse = largest * 0.0 + 1.0
    if largest > 0.0:
        inverse = 1.0 / largest
    m = a * inverse
    mt = _transposed(m)
    _, ascending = symmetric_eigen3(mt @ m)
    # Reversing the columns of a rotation is one swap, so the descending basis needs its third column negated.
    v = _from_columns(_column(ascending, 2), _column(ascending, 1), -_column(ascending, 0))
    b = m @ v
    # Forming a^T a squares the condition number, so in f32 its eigenvectors lose the singular values below about
    # sqrt(eps) sigma1. One-sided Jacobi on `b` works on `a` itself and restores them from this nearly orthogonal
    # start.
    for _ in vd.static(range(POLISH_SWEEPS)):
        b, v = _orthogonalize_columns(b, v, 0, 1)
        b, v = _orthogonalize_columns(b, v, 0, 2)
        b, v = _orthogonalize_columns(b, v, 1, 2)
    b, v = _order_columns(b, v, 0, 1)
    b, v = _order_columns(b, v, 1, 2)
    b, v = _order_columns(b, v, 0, 1)
    b1 = _column(b, 0)
    b2 = _column(b, 1)
    b3 = _column(b, 2)
    zero = largest * 0.0
    u1 = _unit_or(b1, vd.Vector([zero + 1.0, zero, zero]))
    # Gram-Schmidt twice, so a `b2` that is rounding noise still leaves a `u2` orthogonal to `u1`.
    w = b2 - vd.dot(u1, b2) * u1
    w = w - vd.dot(u1, w) * u1
    u2 = _unit_or(w, _perpendicular(u1))
    u3 = vd.cross(u1, u2)
    s2 = vd.dot(u2, b2)
    s3 = vd.dot(u3, b3)
    if s2 < 0.0:
        u2 = -u2
        u3 = -u3
        s2 = -s2
        s3 = -s3
    sigma = vd.Vector([vd.dot(u1, b1), s2, s3]) * largest
    return _from_columns(u1, u2, u3), sigma, v


@vd.func
def polar3(a):
    """`a = R S` with `R = U V^T` a rotation and `S = V diag(sigma) V^T` symmetric, from `svd3`; `S` is indefinite
    when `a` inverts."""
    u, sigma, v = svd3(a)
    r = u @ _transposed(v)
    return r, _scaled_gram(v, sigma)
