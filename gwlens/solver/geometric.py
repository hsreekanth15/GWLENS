"""
The code has vectorised bracketed root finding that works for
general lens objects in solver1d and solver2d. The image algoritm here is
tested with lenstronomy and sucessfully found all images.

This code here is used by solver1d and solver2d optionally to switch 
to Geometric Optics at high frequency if the user requires. Geomrtric Optics
switching is found to benefit reducing the computational time and saves memory at
high dimensionless frequency where it is not necessary. Closer to caustics WO's is used
to avoid potential errors


"""
import warnings
import numpy as np
from scipy.optimize import elementwise                 

#The following keywords are used in the solver for switching process
GEOMETRIC_KEYS = ("geometric", "w_switch", "geometric_tol", "geometric_blend", "n_probe")


# Options to that determines how GO is used.
def _mode(geometric):
    if geometric is None or geometric is False:
        return None
    if geometric is True:
        return "auto"
    g = str(geometric).strip().lower()
    if g in ("", "none", "off", "false", "no", "wave"):
        return None
    if g in ("auto", "fixed", "only"):
        return g
    raise ValueError(f"geometric must be None, 'auto', 'fixed' or 'only', not {geometric!r}")


def _origin(time_origin):
    """
    Subtracting the minimum of the arrival time of the first image is made optional in GWLENS.
    By default the minimum is always subtracted in solver1d and solver2d.

    Time_origin as None, 'first_image' or a float: the solvers' own parser (one definition).
    """
    try:
        from .solver2d import _time_origin_mode
    except ImportError:                                
        from solver2d import _time_origin_mode
    return _time_origin_mode(time_origin)


def pop_options(kw):
    """
    Take the switch keywords out of a solver keyword dict kw (in place): dict(geometric, w_switch, tol,
    blend, n_probe), or None if geometric is off.
    """
    geo = {k: kw.pop(k) for k in GEOMETRIC_KEYS if k in kw}
    if _mode(geo.get("geometric")) is None:
        return None
    return dict(geometric=geo["geometric"], w_switch=geo.get("w_switch"), tol=geo.get("geometric_tol", 1e-3),
                blend=geo.get("geometric_blend", 0.0), n_probe=geo.get("n_probe", 32))


def _dim(lens):
    if hasattr(lens, "grad") and hasattr(lens, "singular"):
        return 2
    if hasattr(lens, "dpsi") and hasattr(lens, "real"):
        return 1
    raise TypeError("lens must be a solver1d potential or a solver2d Lens")


def _smoothstep(t):
    """C2 step from 0 (t <= 0) to 1 (t >= 1)."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


#Images
class Images:
    """
    Images of many source positions, flat: image k belongs to source position idx[k].
        x      image positions: (n,) signed position on the lens axis (1D), or (n, 2)
        T      Fermat potential |x - y|^2 / 2 - psi(x) at the image
        mu     signed magnification 1 / det(Hessian)
        n      Morse index 0, 1/2, 1 (minimum, saddle, maximum)
        valid  per source position: images found and none on a critical curve (finite mu)
    """

    def __init__(self, idx, x, T, mu, n, n_src):

        self.idx, self.x, self.T, self.mu, self.n = idx, x, T, mu, n
        self.n_src = n_src
        cnt = np.bincount(idx, minlength=n_src)
        bad = np.bincount(idx, weights=(~np.isfinite(mu)) | (~np.isfinite(T)), minlength=n_src) > 0
        self.count = cnt
        self.valid = (cnt > 0) & ~bad

    def resolved(self, w, min_phase=10.0):
        """
        Valid and, for several images, w x (smallest delay between images) >= min_phase: near a caustic
        merging images have tiny delays and GO is meaningless there, whatever the mode.
        """
        lo, _ = self.delays()
        return self.valid & ((self.count == 1) | (float(w) * lo >= min_phase))

    def envelope(self):
        """sum_j sqrt|mu_j| per source position: the GO amplitude scale used for the tolerance."""
        return np.bincount(self.idx, weights=np.sqrt(np.abs(self.mu)), minlength=self.n_src)

    def t_first(self):
        t = np.full(self.n_src, np.inf)
        with np.errstate(invalid="ignore"):
            np.minimum.at(t, self.idx, self.T)
        return t

    def delays(self):
        """(smallest nonzero, largest) time delay between images, per source position (0 for one image)."""
        lo, hi = np.zeros(self.n_src), np.zeros(self.n_src)
        order = np.lexsort((self.T, self.idx))
        idx, T = self.idx[order], self.T[order]
        same = idx[1:] == idx[:-1]
        d = np.diff(T)[same]
        di = idx[1:][same]
        if d.size:
            dd = np.where(d > 0, d, np.inf)
            m = np.full(self.n_src, np.inf)
            np.minimum.at(m, di, dd)
            lo = np.where(np.isfinite(m), m, 0.0)
        tmin = self.t_first()
        tmax = np.full(self.n_src, -np.inf)
        np.maximum.at(tmax, self.idx, self.T)
        hi = np.where(self.count > 1, tmax - tmin, 0.0)
        return lo, hi

    def subset(self, i):
        """The images of source position i as an Images object of one source."""
        k = np.nonzero(self.idx == i)[0]
        return Images(np.zeros(k.size, int), self.x[k], self.T[k], self.mu[k], self.n[k], 1)

    def of(self, i):
        """The images of source position i as a dict of arrays, earliest first."""
        k = np.nonzero(self.idx == i)[0]
        k = k[np.argsort(self.T[k])]
        typ = [{0.0: "I (minimum)", 0.5: "II (saddle)", 1.0: "III (maximum)"}[float(v)] for v in self.n[k]]
        return dict(x=self.x[k], T=self.T[k], mu=self.mu[k], n=self.n[k], type=typ)


# 1D (axisymmetric)
def _d2psi_1d(lens, r, h=1e-5):
    """
    Computing the second derivative of the lensing potential

    Parameters
    ----------
    lens : object
        A ``solver1d`` potential (with ``dpsi``) or a ``solver2d`` lens (with
        ``grad`` and ``singular``). The kind is detected automatically.
    r : float or array_like
        ``solver1d`` lens: positions on the lens axis, of any shape (only
        |x| is used)

    Returns
    -------

    ndarray

    
    """
    return (lens.dpsi(r * (1 + h)) - lens.dpsi(r * (1 - h))) / (2 * r * h)


def _images_1d(lens, ys, n_grid=1500, r_min=1e-9):
    """
    Images of an axisymmetric lens for many source positions.

    For an axisymmetric potential psi(r), the images of a source at
    distance y >= 0 from the lens centre lie on the lens axis, at x = s r
    with s = +1 (the source's side) or s = -1 (the opposite side), where

        r - psi'(r) = s y.

    Each image gets its Fermat potential, magnification and Morse index:

        T  = (x - y)^2 / 2 - psi(r)
        lambda_t = 1 - psi'(r) / r,   lambda_r = 1 - psi''(r)
        mu = 1 / (lambda_t lambda_r)
        n  = ([lambda_t < 0] + [lambda_r < 0]) / 2

    The search works in four steps:

    1. g(r) = r - psi'(r) is evaluated once on a logarithmic grid of r,
       shared by every source. The grid's upper end starts at
       10 (1 + max y) and is multiplied by 10, up to 6 times, until
       g(r_max) > max y and g is still increasing there, so that every
       root lies inside the grid.
    2. For each side s and each source, a sign change of g(r) - s y between
       neighbouring grid points (or an exact zero at the left point)
       brackets a root. Sources are processed in chunks, so the
       (sources x grid) array stays near 2 million elements.
    3. All brackets are refined at once with
       ``scipy.optimize.elementwise.find_root`` (Chandrupatla's method).
    4. Duplicate images (the same root found twice) and images where T is
       not finite (for example a root on a point mass) are removed.

    Parameters
    ----------
    lens : object
        Axisymmetric lens potential (a ``solver1d`` potential). It must have
        ``dpsi(r)``, returning psi'(r), and ``real(r)``, returning psi(r);
        both must accept NumPy arrays.
    ys : float or array_like
        Source positions. Any shape; flattened, and only |y| is used.
    n_grid : int, optional
        Number of points of the logarithmic r grid used to bracket the
        roots. Default is 1500.
    r_min : float, optional
        Smallest radius searched. Default is 1e-9.

    Returns
    -------
    Images
        The images of all source positions, stored flat. Image k belongs to
        source ``idx[k]`` (the index in the flattened `ys`), and the images
        are sorted by source, then by position x. ``x`` is the signed
        position on the lens axis, with shape (n,). ``mu`` is ``inf`` for an
        image on a critical curve (|det| <= 1e-12), which marks that source
        as invalid.

    Warns
    -----
    UserWarning
        If g(r) = r - psi'(r) still does not exceed max y at the largest
        grid radius after 6 extensions (for example with an external
        convergence >= 1). Images beyond that radius are not searched.

    See Also
    --------
    _d2psi_1d : Finite-difference psi''(r), used for lambda_r.
    _images_2d : The same search for a general 2D lens.
    Images : Container returned by this function.
    images : Public wrapper for one or many source positions.

    Notes
    -----
    Two images closer together than the grid spacing (a factor of
    (r_max / r_min)^(1 / (n_grid - 1)) in r) give no sign change, so they
    can be missed. This happens only very close to a caustic, where GO is
    not used anyway.

    Floating-point warnings are suppressed. Grid points where g is not
    finite never form a bracket.

    Examples
    --------
    Point mass, psi = ln r, source at y = 0.3: a saddle inside the Einstein
    ring on the far side, and a minimum outside it on the source's side.

    >>> lens = solver1d.point_mass(1.0)
    >>> im = _images_1d(lens, [0.3])
    >>> im.x, im.mu, im.n
    (array([-0.8612...,  1.1611...]), array([-1.2224...,  2.2224...]), array([0.5, 0. ]))
    >>> im.T
    array([0.8236..., 0.2214...])
    """
    ys = np.abs(np.asarray(ys, dtype=float)).ravel()
    ymax = float(ys.max()) if ys.size else 0.0
    r_max = 10.0 * (1.0 + ymax)
    for _ in range(6):                                  # extend until r - psi'(r) > ymax at the end
        r = np.geomspace(r_min, r_max, n_grid)
        with np.errstate(all="ignore"):
            g = r - lens.dpsi(r)
        if np.isfinite(g[-1]) and g[-1] > ymax and g[-1] > g[-2]:
            break
        r_max *= 10.0
    else:
        warnings.warn("geometric: r - psi'(r) does not exceed y at large r (an external convergence >= 1?); "
                      "images beyond r = %.3g are not searched" % r_max)
    g = np.where(np.isfinite(g), g, np.nan)

    I, X, Tl, MU, NM, OK = [], [], [], [], [], []
    step = max(1, 2_000_000 // n_grid)
    for side in (1.0, -1.0):
        for a in range(0, ys.size, step):
            yc = ys[a:a + step]
            D = g[None, :] - side * yc[:, None]
            with np.errstate(invalid="ignore"):
                ch = (D[:, :-1] * D[:, 1:] < 0) | ((D[:, :-1] == 0) & np.isfinite(D[:, 1:]))
            k, j = np.nonzero(ch)
            if k.size == 0:
                continue
            with np.errstate(all="ignore"):
                res = elementwise.find_root(lambda x, t: x - lens.dpsi(x) - t, (r[j], r[j + 1]),
                                            args=(side * yc[k],))
            rr = np.where(res.success, res.x, np.nan)   # a failed root gives a NaN image: position invalid
            with np.errstate(all="ignore"):
                lam_t = 1.0 - lens.dpsi(rr) / rr
                lam_r = 1.0 - _d2psi_1d(lens, rr)
                det = lam_t * lam_r
                x = side * rr
                T = 0.5 * (x - yc[k]) ** 2 - np.real(lens.real(rr))
                mu = np.where(np.abs(det) > 1e-12, 1.0 / det, np.inf)
            I.append(a + k); X.append(x); Tl.append(T); MU.append(mu); OK.append(res.success)
            NM.append(0.5 * ((lam_t < 0).astype(float) + (lam_r < 0).astype(float)))
    if not I:
        return Images(np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), ys.size)
    idx, x, T, mu, n, ok = (np.concatenate(v) for v in (I, X, Tl, MU, NM, OK))
    # an exact grid hit can be bracketed twice: drop duplicates
    order = np.lexsort((x, idx))
    idx, x, T, mu, n, ok = idx[order], x[order], T[order], mu[order], n[order], ok[order]
    keep = np.ones(idx.size, bool)
    keep[1:] = ~((idx[1:] == idx[:-1]) & (np.abs(x[1:] - x[:-1]) <= 1e-10 * (1 + np.abs(x[1:]))))

    keep &= np.isfinite(T) | ~ok                           # a root where psi is not finite is no image
    return Images(idx[keep], x[keep], T[keep], mu[keep], n[keep], ys.size)


#  2D
def _hessian_2d(lens, x1, x2, h):
    """Hessian of psi by central differences of the (complex-step, exact) gradient."""
    a1, a2 = lens.grad(x1 + h, x2)
    b1, b2 = lens.grad(x1 - h, x2)
    c1, c2 = lens.grad(x1, x2 + h)
    d1, d2 = lens.grad(x1, x2 - h)
    hxx = (a1 - b1) / (2 * h)
    hyy = (c2 - d2) / (2 * h)
    hxy = 0.5 * ((a2 - b2) + (c1 - d1)) / (2 * h)
    return hxx, hxy, hyy


def _dist_singular(S, x1, x2):
    if S.shape[0] == 0:
        return np.full(np.shape(x1), np.inf)
    d = np.full(np.shape(x1), np.inf)
    for p in S:
        d = np.minimum(d, np.hypot(x1 - p[0], x2 - p[1]))
    return d


def _fd_step(S, x1, x2, rel):
    """
    Finite-difference step for the Hessian: rel x (distance to the nearest listed singular point, at most
    1), so it stays well inside the neighbourhood of a point mass; at a listed point itself (an image at the
    centre of a cored lens, whose centre is listed but not singular) rel.
    """
    d = _dist_singular(S, x1, x2)
    return rel * np.where(d > 1e-9, np.minimum(d, 1.0), 1.0)


def _newton_2d(lens, S, x1, x2, y1, y2, iters=60):
    """
    Damped Newton iteration for grad T = x - y - grad psi = 0 (vectorised). Returns x1, x2, converged.
    Only the starts still moving are iterated: a start leaves when |grad T| is at rounding level, or when
    no step along the Newton direction lowers |grad T| (a local minimum of |grad T|^2 that is no image).
    """
    x1, x2 = np.array(x1, float).ravel(), np.array(x2, float).ravel()
    y1, y2 = np.broadcast_to(y1, x1.shape).astype(float), np.broadcast_to(y2, x1.shape).astype(float)
    act = np.arange(x1.size)
    with np.errstate(all="ignore"):
        for _ in range(iters):
            if act.size == 0:
                break
            a1, a2, b1, b2 = x1[act], x2[act], y1[act], y2[act]
            g1, g2 = lens.grad(a1, a2)
            F1, F2 = a1 - b1 - g1, a2 - b2 - g2
            res = np.hypot(F1, F2)
            done = ~np.isfinite(res) | (res <= 1e-12 * (1 + np.hypot(a1, a2)))
            keep = ~done
            act, a1, a2, b1, b2, F1, F2, res = (v[keep] for v in (act, a1, a2, b1, b2, F1, F2, res))
            if act.size == 0:
                break
            ds = _dist_singular(S, a1, a2)
            hxx, hxy, hyy = _hessian_2d(lens, a1, a2, _fd_step(S, a1, a2, 1e-6))
            a, b, d = 1 - hxx, -hxy, 1 - hyy
            det = a * d - b * b
            s1 = -(d * F1 - b * F2) / det
            s2 = -(-b * F1 + a * F2) / det
            sn = np.hypot(s1, s2)
            cap = np.where(np.isfinite(ds), 0.5 * ds, np.inf)          # do not jump over a singular point
            fac = np.where(sn > cap, cap / np.where(sn > 0, sn, 1), 1.0)
            fac = np.where(np.isfinite(sn), fac, 0.0)
            ok = fac > 0
            for _ in range(12):                                        # backtracking
                n1, n2 = a1 + fac * s1, a2 + fac * s2
                q1, q2 = lens.grad(n1, n2)
                rn = np.hypot(n1 - b1 - q1, n2 - b2 - q2)
                bad = ~(rn < res) & ok
                if not bad.any():
                    break
                fac = np.where(bad, 0.5 * fac, fac)
            else:
                ok &= ~bad                                             # no decrease: stalled, drop it
            x1[act] = np.where(ok, a1 + fac * s1, a1)
            x2[act] = np.where(ok, a2 + fac * s2, a2)
            act = act[ok]
        g1, g2 = lens.grad(x1, x2)
        res = np.hypot(x1 - y1 - g1, x2 - y2 - g2)
    # converged: |grad T| ~ 0 (a point mass is never reached: its pull diverges; the listed centre of a cored
    # lens can be an image)
    conv = np.isfinite(res) & (res <= 1e-9 * (1 + np.hypot(x1, x2)))
    return x1, x2, conv


def _triangles(n1, n2, periodic):
    """
    Vertex indices (nt, 3) of the triangles of an n1 x n2 grid (axis 1 periodic if asked).
    
    """
    idx = np.arange(n1 * n2).reshape(n1, n2)
    j = np.arange(n2) if periodic else np.arange(n2 - 1)
    j2 = (j + 1) % n2
    v00, v10 = idx[:-1][:, j], idx[1:][:, j]
    v01, v11 = idx[:-1][:, j2], idx[1:][:, j2]
    t1 = np.stack([v00, v10, v11], axis=-1).reshape(-1, 3)
    t2 = np.stack([v00, v11, v01], axis=-1).reshape(-1, 3)
    return np.concatenate([t1, t2])


def _triangle_starts(pre, Y, slack=0.25, max_bins=128):
    """
    Newton starts for source positions Y (N, 2) from the grids pre = [(X1, X2, L1, L2, periodic, covered),
    ...] (positions, the lens map L = x - grad psi on them, and a mask of vertices covered by a finer grid, or
    None; triangles with every vertex covered are skipped): every triangle whose mapped triangle holds y,
    with barycentric coordinates >= -slack (slack > 0 also catches the pair of images near a fold that
    share one triangle, where the linear map cannot fold). The start is the barycentric point (clipped to
    the triangle). Triangles are binned in the source plane, so many positions cost little more than one.
    Returns (source index, x1, x2).
    """
    VX1, VX2, VL1, VL2, TRI, off = [], [], [], [], [], 0
    for X1, X2, L1, L2, per, cov in pre:
        VX1.append(X1.ravel()); VX2.append(X2.ravel()); VL1.append(L1.ravel()); VL2.append(L2.ravel())
        t = _triangles(X1.shape[0], X1.shape[1], per)
        if cov is not None:                              # wholly inside a polar disc: left to the disc
            t = t[~cov.ravel()[t].all(axis=1)]
        TRI.append(t + off)
        off += X1.size
    VX1, VX2, VL1, VL2, TRI = (np.concatenate(v) for v in (VX1, VX2, VL1, VL2, TRI))
    A1, A2 = VL1[TRI], VL2[TRI]                          # mapped vertices (nt, 3)
    fin = np.isfinite(A1).all(axis=1) & np.isfinite(A2).all(axis=1)
    lo1, hi1, lo2, hi2 = A1.min(axis=1), A1.max(axis=1), A2.min(axis=1), A2.max(axis=1)
    # slack: grow each mapped triangle's box by slack x its size
    e1, e2 = slack * (hi1 - lo1), slack * (hi2 - lo2)
    lo1, hi1, lo2, hi2 = lo1 - e1, hi1 + e1, lo2 - e2, hi2 + e2
    q1, q2 = Y[:, 0].min(), Y[:, 1].min()
    Q1, Q2 = Y[:, 0].max(), Y[:, 1].max()
    sel = np.nonzero(fin & (hi1 >= q1) & (lo1 <= Q1) & (hi2 >= q2) & (lo2 <= Q2))[0]
    if sel.size == 0:
        return np.zeros(0, int), np.zeros(0), np.zeros(0)
    nb = int(np.clip(np.sqrt(Y.shape[0]), 1, max_bins))
    w1 = max((Q1 - q1) / nb, 1e-12)
    w2 = max((Q2 - q2) / nb, 1e-12)
    i0 = np.clip(np.floor((lo1[sel] - q1) / w1), 0, nb - 1).astype(np.int64)
    i1 = np.clip(np.floor((hi1[sel] - q1) / w1), 0, nb - 1).astype(np.int64)
    j0 = np.clip(np.floor((lo2[sel] - q2) / w2), 0, nb - 1).astype(np.int64)
    j1 = np.clip(np.floor((hi2[sel] - q2) / w2), 0, nb - 1).astype(np.int64)
    cnt = (i1 - i0 + 1) * (j1 - j0 + 1)
    big = cnt > max(16, nb * nb // 4)                    # huge mapped triangles: tested against every y
    small = ~big
    s_tri, s_i0, s_j0, s_cnt = sel[small], i0[small], j0[small], cnt[small]
    s_wj = (j1 - j0 + 1)[small]
    rep_t = np.repeat(np.arange(s_tri.size), s_cnt)
    within = np.arange(rep_t.size) - np.repeat(np.cumsum(s_cnt) - s_cnt, s_cnt)
    b_of_pair = (s_i0[rep_t] + within // s_wj[rep_t]) * nb + (s_j0[rep_t] + within % s_wj[rep_t])
    t_of_pair = s_tri[rep_t]
    order = np.argsort(b_of_pair, kind="stable")
    b_of_pair, t_of_pair = b_of_pair[order], t_of_pair[order]
    yb = (np.clip(np.floor((Y[:, 0] - q1) / w1), 0, nb - 1).astype(np.int64) * nb
          + np.clip(np.floor((Y[:, 1] - q2) / w2), 0, nb - 1).astype(np.int64))
    # candidate (y, triangle) pairs: same bin, plus every y with every big triangle
    ub, first = np.unique(b_of_pair, return_index=True)
    last = np.r_[first[1:], b_of_pair.size]
    pos = np.searchsorted(ub, yb)
    has = (pos < ub.size) & (ub[np.minimum(pos, ub.size - 1)] == yb)
    ky, kt = [], []
    yi = np.nonzero(has)[0]
    if yi.size:
        n_c = last[pos[yi]] - first[pos[yi]]
        ry = np.repeat(yi, n_c)
        within = np.arange(ry.size) - np.repeat(np.cumsum(n_c) - n_c, n_c)
        ky.append(ry); kt.append(t_of_pair[np.repeat(first[pos[yi]], n_c) + within])
    btri = sel[big]
    if btri.size:
        ky.append(np.repeat(np.arange(Y.shape[0]), btri.size)); kt.append(np.tile(btri, Y.shape[0]))
    if not ky:
        return np.zeros(0, int), np.zeros(0), np.zeros(0)
    ky, kt = np.concatenate(ky), np.concatenate(kt)
    # barycentric coordinates of y in the mapped triangle
    a1, a2 = A1[kt], A2[kt]
    d11, d12 = a1[:, 1] - a1[:, 0], a1[:, 2] - a1[:, 0]
    d21, d22 = a2[:, 1] - a2[:, 0], a2[:, 2] - a2[:, 0]
    r1, r2 = Y[ky, 0] - a1[:, 0], Y[ky, 1] - a2[:, 0]
    with np.errstate(all="ignore"):
        det = d11 * d22 - d12 * d21
        l1 = (r1 * d22 - r2 * d12) / det
        l2 = (d11 * r2 - d21 * r1) / det
    l0 = 1 - l1 - l2
    inside = np.isfinite(det) & (det != 0) & (l0 >= -slack) & (l1 >= -slack) & (l2 >= -slack)
    ky, kt, l0, l1, l2 = ky[inside], kt[inside], l0[inside], l1[inside], l2[inside]
    L = np.clip(np.stack([l0, l1, l2], axis=-1), 0.0, None)
    L /= L.sum(axis=1, keepdims=True)
    v = TRI[kt]
    return ky, np.sum(L * VX1[v], axis=1), np.sum(L * VX2[v], axis=1)


def _macro_matrix(lens):
    """
    Lens-equation matrix A = I - Hessian(psi) of the smooth macro model (external convergence and shear), for
    any solver2d lens: the Hessian is measured far from every singular point (10^4 x their extent), where the
    terms of point masses, SIS, NFW, ... have decayed (<~ 1e-4) and only the quadratic macro potential is
    left, averaged over four directions. Used for the macro-image start A^-1 y and the size of the search box.
    """
    S = np.array(lens.singular, dtype=float).reshape(-1, 2)
    c = S.mean(axis=0) if S.shape[0] else np.zeros(2)
    R = 1e4 * (1.0 + (float(np.max(np.hypot(*(S - c).T))) if S.shape[0] else 0.0))
    P = c + R * np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    with np.errstate(all="ignore"):
        hxx, hxy, hyy = _hessian_2d(lens, P[:, 0], P[:, 1], 1e-3 * R)
    H = np.array([[np.mean(hxx), np.mean(hxy)], [np.mean(hxy), np.mean(hyy)]])
    if not np.all(np.isfinite(H)):
        return np.eye(2)
    return np.eye(2) - H


def _images_2d(lens, Y, n_cart=241, n_rad=120, n_ang=144):
    """
    Stationary points of T for source positions Y (N, 2). The lens map L(x) = x - grad psi(x) is computed
    once on a Cartesian grid and on log-polar grids around every singular point (they do not depend on y)
    and split into triangles; a source position starts Newton's method in every triangle whose image under
    the (piecewise linear) map holds it, or nearly does (_triangle_starts), plus the macro image (A^-1 y, and
    with the deflection of the other terms) and y itself; refined by damped Newton iterations.
    """
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    N = Y.shape[0]
    S = np.array(lens.singular, dtype=float).reshape(-1, 2)
    c = S.mean(axis=0) if S.shape[0] else np.zeros(2)
    A = _macro_matrix(lens)
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        Ainv = np.eye(2)
    Xm = Y @ Ainv.T                                    
    # macro image positions (no micro lens)
    # the macro image with the deflection of the other terms: x = A^-1 (y + alpha_micro(x)), by fixed-point
    # iteration from Xm (alpha_micro = grad psi - (I - A) x varies slowly far from the lens: an SIS shifts the
    # macro image by A^-1 times a unit vector, which can be several Einstein radii)
    Xf = Xm.copy()
    with np.errstate(all="ignore"):
        for _ in range(30):
            q1, q2 = lens.grad(Xf[:, 0], Xf[:, 1])
            am = np.stack([q1, q2], axis=-1) - Xf @ (np.eye(2) - A).T
            Xn = (Y + am) @ Ainv.T
            Xf = np.where(np.isfinite(Xn), Xn, Xf)
    # the box holds the source positions, the macro images (with a strong macro model the macro image can
    # lie far from the lens; both estimates also get their own Newton start) and every singular point
    far = lambda X: float(np.max(np.where(np.isfinite(X).all(axis=1), np.hypot(*(X - c).T), 0.0)))
    R = 2.0 + 1.5 * max(far(Y), far(Xm), far(Xf), far(S) if S.shape[0] else 0.0, 1.0)   # and the lens
    # grids
    g = np.linspace(-R, R, n_cart)
    GX, GY = np.meshgrid(c[0] + g, c[1] + g, indexing="ij")
    span = R + float(np.max(np.hypot(*(S - c).T))) if S.shape[0] else R
    # a log-polar disc around each singular point, out to the distance to the nearest other one (at least 4
    # Cartesian cells; discs overlap, so the region between close points is covered finely from both): near
    # the point the Cartesian triangles map to huge, meaningless triangles, so those lying wholly inside a
    # disc are left to the polar grids
    h_c = 2 * R / (n_cart - 1)
    if S.shape[0] > 1:
        dnn = np.array([np.min(np.delete(np.hypot(*(S - p).T), i)) for i, p in enumerate(S)])
    else:
        dnn = np.full(S.shape[0], np.inf)
    rdisc = np.minimum(span, np.maximum(dnn, 4 * h_c))
    cov = np.zeros(GX.shape, bool)
    for p, rd in zip(S, rdisc):
        cov |= np.hypot(GX - p[0], GY - p[1]) < rd
    grids = [(GX, GY, False, cov)]
    th = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    for p, rd in zip(S, rdisc):
        RR, TH = np.meshgrid(np.geomspace(1e-7, rd, n_rad), th, indexing="ij")
        grids.append((p[0] + RR * np.cos(TH), p[1] + RR * np.sin(TH), True, None))
    pre = []
    for X1, X2, per, cv in grids:
        with np.errstate(all="ignore"):
            q1, q2 = lens.grad(X1, X2)
        pre.append((X1, X2, X1 - q1, X2 - q2, per, cv))   # x - grad psi = y at an image

    starts_k = [np.arange(N), np.arange(N), np.arange(N)]
    starts_1, starts_2 = [Xm[:, 0], Xf[:, 0], Y[:, 0]], [Xm[:, 1], Xf[:, 1], Y[:, 1]]
    tk, t1, t2 = _triangle_starts(pre, Y)
    starts_k.append(tk); starts_1.append(t1); starts_2.append(t2)
    k = np.concatenate(starts_k)
    x1, x2, conv = _newton_2d(lens, S, np.concatenate(starts_1), np.concatenate(starts_2), Y[k, 0], Y[k, 1])
    k, x1, x2 = _dedupe(k[conv], x1[conv], x2[conv])
    # images near a caustic come in pairs that merge along the soft direction of the Hessian (eigenvalue
    # ~ 0, |mu| large); on a grid the partner can hide in the same basin. Extra Newton starts along that
    # direction from every highly magnified image find it.
    with np.errstate(all="ignore"):
        hxx, hxy, hyy = _hessian_2d(lens, x1, x2, _fd_step(S, x1, x2, 1e-5))
    det = (1 - hxx) * (1 - hyy) - hxy * hxy
    hi_mu = np.nonzero(np.isfinite(det) & (np.abs(det) < 0.25))[0]       # |mu| > 4
    if hi_mu.size:
        ev = []
        for i in hi_mu:
            lam, vec = np.linalg.eigh(np.array([[1 - hxx[i], -hxy[i]], [-hxy[i], 1 - hyy[i]]]))
            ev.append(vec[:, np.argmin(np.abs(lam))])
        ev = np.array(ev)
        d = np.concatenate([np.geomspace(1e-3, 3.0, 16), -np.geomspace(1e-3, 3.0, 16)])
        kk = np.repeat(k[hi_mu], d.size)
        s1 = (x1[hi_mu, None] + d[None, :] * ev[:, 0, None]).ravel()
        s2 = (x2[hi_mu, None] + d[None, :] * ev[:, 1, None]).ravel()
        e1, e2, c2 = _newton_2d(lens, S, s1, s2, Y[kk, 0], Y[kk, 1])
        k, x1, x2 = _dedupe(np.concatenate([k, kk[c2]]), np.concatenate([x1, e1[c2]]), np.concatenate([x2, e2[c2]]))
    with np.errstate(all="ignore"):
        hxx, hxy, hyy = _hessian_2d(lens, x1, x2, _fd_step(S, x1, x2, 1e-5))
        a_, b_, d_ = 1 - hxx, -hxy, 1 - hyy
        det = a_ * d_ - b_ * b_
        tr = a_ + d_
        T = 0.5 * ((x1 - Y[k, 0]) ** 2 + (x2 - Y[k, 1]) ** 2) - np.real(lens.psi(x1 + 0j, x2 + 0j))
    # a stationary point where psi or its Hessian is not finite (the cusp of an NFW at y = 0) is no image
    ok = np.isfinite(T) & np.isfinite(det)
    k, x1, x2, T, det, tr = k[ok], x1[ok], x2[ok], T[ok], det[ok], tr[ok]
    mu = np.where(np.abs(det) > 1e-12, 1.0 / det, np.inf)
    n = np.where(det < 0, 0.5, np.where(tr > 0, 0.0, 1.0))
    return Images(k, np.stack([x1, x2], axis=-1), T, mu, n, N)


def _dedupe(k, x1, x2):
    """One image per (source, position): within each source, keep a point only if it is farther than
    1e-7 (1 + |x|) from every point kept before it (greedy; order-independent up to that tolerance)."""
    order = np.lexsort((x2, x1, k))
    k, x1, x2 = k[order], x1[order], x2[order]
    keep = np.zeros(k.size, bool)
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]) if k.size else np.zeros(0, int)
    for a, b in zip(starts, np.r_[starts[1:], k.size]):
        kx1, kx2 = [], []
        for i in range(a, b):
            tol = 1e-7 * (1 + np.hypot(x1[i], x2[i]))
            if kx1 and np.min(np.hypot(np.asarray(kx1) - x1[i], np.asarray(kx2) - x2[i])) <= tol:
                continue
            kx1.append(x1[i]); kx2.append(x2[i]); keep[i] = True
    return k[keep], x1[keep], x2[keep]


def images(lens, y, return_all=False):
    """
    The images of source position y: dict(x, T, mu, n, type), earliest first.
    y: a number (solver1d lens) or (y1, y2) (solver2d lens). Many positions: ys of shape (N,) or (N, 2) with
    return_all=True gives the flat Images object.
    """
    if _dim(lens) == 1:
        im = _images_1d(lens, np.atleast_1d(y))
    else:
        im = _images_2d(lens, np.asarray(y, dtype=float).reshape(-1, 2))
    if return_all:
        return im
    if im.n_src != 1:
        raise ValueError("images(): one source position; use return_all=True for many")
    return im.of(0)


def first_arrival(lens, y, fallback="grid"):
    """
    Arrival time of the first image, T_1(y) = min_j T(x_j; y) over all images (minima, saddles, maxima): the
    time origin 'first_image' of solver1d, solver2d and solver2d_macro (for a Type I macro model this is the
    global minimum of T). One image finder for all of them: the images of images().

    y          a number or array (solver1d lens), (2,) or (..., 2) (solver2d lens)
    fallback   where no image is found: 'grid' (default) the lowest T on a grid around the lens and the
               source (with a warning; for a Type I lens a minimum always exists, so this means the search
               failed), or None (NaN, e.g. to let the caller use the macro image's T when the micro lens
               has removed every image, as a point mass on a maximum does)
    Returns a float for one position, else an array of the positions' shape.
    """
    dim = _dim(lens)
    ya = np.asarray(y, dtype=float)
    shape = ya.shape if dim == 1 else ya.shape[:-1]
    Y = _as_positions(lens, ya)
    t = _images_of(lens, Y).t_first()
    bad = ~np.isfinite(t)
    if bad.any() and fallback == "grid":
        warnings.warn(f"geometric.first_arrival: no image found or the images root search failed for {int(bad.sum())} source position(s); "
                      "using the lowest T on a grid")
        t[bad] = _grid_min_T(lens, Y[bad])
    elif bad.any():
        t[bad] = np.nan
    return float(t[0]) if shape == () else t.reshape(shape)


def _grid_min_T(lens, Y):
    """Lowest T(x; y) on a grid (1D: the lens axis, both sides; 2D: a box around the lens and y)."""
    out = np.empty(Y.shape[0])
    if Y.shape[1] == 1:
        r = np.geomspace(1e-9, 10.0 * (1.0 + float(Y.max())), 4000)
        with np.errstate(all="ignore"):
            ps = np.real(lens.real(r))
            for i, yy in enumerate(Y[:, 0]):
                T = np.concatenate([0.5 * (r - yy) ** 2 - ps, 0.5 * (r + yy) ** 2 - ps])
                out[i] = np.nanmin(np.where(np.isfinite(T), T, np.nan))
        return out
    S = np.array(lens.singular, dtype=float).reshape(-1, 2)
    c = S.mean(axis=0) if S.shape[0] else np.zeros(2)
    for i, yy in enumerate(Y):
        R = 2.0 + 1.5 * max(float(np.hypot(*(yy - c))), 1.0)
        g = np.linspace(-R, R, 401)
        X1, X2 = np.meshgrid(c[0] + g, c[1] + g, indexing="ij")
        with np.errstate(all="ignore"):
            T = 0.5 * ((X1 - yy[0]) ** 2 + (X2 - yy[1]) ** 2) - np.real(lens.psi(X1 + 0j, X2 + 0j))
        out[i] = np.nanmin(np.where(np.isfinite(T), T, np.nan))
    return out


# critical curves and caustics
def magnification(lens, x, x2=None):
    """
    Signed magnification at points of the lens plane.

    Computes mu = 1 / det H, where H = I - Hess(psi) is the Hessian of the
    Fermat potential T(x) = |x - y|^2 / 2 - psi(x). H does not depend on the
    source position y, so mu is a property of the lens-plane point alone.

    - For a ``solver1d`` (axisymmetric) lens the points are on the lens
      axis, and

          det H = (1 - psi'(r) / r) (1 - psi''(r)),   r = |x|.

    - For a ``solver2d`` lens,

          det H = (1 - psi_11)(1 - psi_22) - psi_12^2.

    Parameters
    ----------
    lens : object
        A ``solver1d`` potential (with ``dpsi``) or a ``solver2d`` lens (with
        ``grad`` and ``singular``). The kind is detected automatically.
    x : float or array_like
        ``solver1d`` lens: positions on the lens axis, of any shape (only
        |x| is used). ``solver2d`` lens: the first coordinate x1.
    x2 : float or array_like, optional
        ``solver2d`` lens only: the second coordinate, broadcast against
        `x`. Ignored for a ``solver1d`` lens.

    Returns
    -------
    float or ndarray
        Signed magnification, with the shape of `x` (1D) or the broadcast
        shape of `x` and `x2` (2D). Its sign gives the parity: positive at
        minima and maxima of T (types I and III), negative at saddles
        (type II). It is ``inf`` where det H is exactly 0 (a critical
        curve), and NaN where psi or its derivatives are not finite, as at
        a point mass itself.

    See Also
    --------
    _det_2d : det H for a ``solver2d`` lens.
    _d2psi_1d : Finite-difference psi''(r) for a ``solver1d`` lens.
    _critical_radii_1d : Radii where det H = 0 for a ``solver1d`` lens.
    images : Image positions, with their magnifications.

    Notes
    -----
    det H comes from finite differences, so on a critical curve it is
    usually small but not exactly 0. Then mu is very large but finite, with
    a sign that depends on round-off. Only an exact zero returns ``inf``.

    For a ``solver1d`` lens, x = 0 gives psi'(0) / 0, so the result there
    is NaN or inf.

    Examples
    --------
    Point mass, psi = ln r: det H = 1 - 1/r^4.

    >>> lens = solver1d.point_mass(1.0)
    >>> magnification(lens, 2.0)                # 1 / (1 - 1/16) = 16/15
    1.0666...
    >>> magnification(lens, [0.5, 2.0])         # inside the ring: a saddle, mu < 0
    array([-0.0666...,  1.0666...])

    With ``lens2d`` a ``solver2d`` point mass of unit Einstein radius at the
    origin, the same values come from 2D coordinates:

    >>> magnification(lens2d, 2.0, 0.0)
    1.0666...
    """
    with np.errstate(all="ignore"):
        if _dim(lens) == 1:
            r = np.abs(np.asarray(x, dtype=float))
            det = (1.0 - lens.dpsi(r) / r) * (1.0 - _d2psi_1d(lens, r))
        else:
            det = _det_2d(lens, *np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(x2, dtype=float)))
        return np.where(det == 0, np.inf, 1.0 / det)


def _det_2d(lens, x1, x2):
    """
    Computes determinant of Hessian of the Fermat Potential

    det H = (1 - psi_11)(1 - psi_22) - psi_12^2 

    Hessian of psi by central differences of the complex-step gradient, with a step well inside the neighbourhood of every singular point.
    
    Parameters
    ----------
    lens : object
        A solver2d lens object. It must have ``grad (x1,x2)`` returning the two
        components of grad psi and accepting NumPy arrays, and ``singular``,
        a sequence of (x, y) positions of its singular points

    x1,x2 : float or array_like
        Coordinates of the points where the determinant is computed. Must
        broadcast against each other

    Returns
    -------

        float or ndarray
        det H at each point, with the broadcast shape of `x1` and `x2`.

    See Also
    --------
    _hessian_2d : Central differences of the gradient (psi_11, psi_12,
        psi_22).
    _fd_step : Difference step adapted to the distance from singular points.

    Notes
    -----
    The sign of det H classifies a stationary point of T: negative for a
    saddle (type II image); positive for a minimum or a maximum (types I and
    III, told apart by the trace of H). det H = 0 on the critical curves,
    where mu diverges.

    Floating-point warnings are suppressed. At a singular point, or where
    the gradient is not finite, the result is NaN or inf; it is not raised
    as an error.
    """

    S = np.array(lens.singular, dtype=float).reshape(-1, 2)
    with np.errstate(all="ignore"):
        hxx, hxy, hyy = _hessian_2d(lens, x1, x2, _fd_step(S, x1, x2, 1e-5))
    return (1 - hxx) * (1 - hyy) - hxy * hxy


def _critical_radii_1d(lens, r_min=1e-5, r_max=100.0, n=6000):
    """

    Critical radii of an axisymmetric lens.

    Parameters
    ----------
    lens : object
        Axisymmetric lens potential (a ``solver1d`` potential). It must have
        a method ``dpsi(r)`` returning psi'(r) that accepts NumPy arrays.
    r_min : float, optional
        Smallest radius searched. Default is 1e-5.
    r_max : float, optional
        Largest radius searched. Default is 100.
    n : int, optional
        Number of points of the logarithmic grid. Default is 6000.

    
    Returns
    -------
    dict of str to ndarray
        ``{"tangential": r_t, "radial": r_r}``: the critical radii of each
        kind, in increasing order. An array is empty if there are none in
        [r_min, r_max].

    Notes
    -----
    Only roots inside [r_min, r_max] are found. Two roots closer together
    than the grid spacing (a factor (r_max / r_min)^(1 / (n - 1)) in r, about
    0.3 % for the defaults) give no sign change and can be missed, and so
    can a root where the function touches zero without changing sign.

    The robustness test is a sign test at +-1 % and +-5 % of r_c, so it
    also drops a genuine root that lies within 5 % of another root.

    Floating-point warnings are suppressed; grid points where a function is
    not finite never form a bracket.

    
    """
    r = np.geomspace(r_min, r_max, n)
    out = {}
    with np.errstate(all="ignore"):
        for kind, f in (("tangential", lambda z: z - lens.dpsi(z)), ("radial", lambda z: 1.0 - _d2psi_1d(lens, z))):
            v = f(r)
            j = np.nonzero(np.isfinite(v[:-1]) & np.isfinite(v[1:]) & ((v[:-1] * v[1:] < 0) | (v[:-1] == 0)))[0]
            if j.size == 0:
                out[kind] = np.zeros(0)
                continue
            res = elementwise.find_root(f, (r[j], r[j + 1]))
            z = np.asarray(res.x)[np.asarray(res.success)]
            a, b, c2, d = f(0.95 * z), f(0.99 * z), f(1.01 * z), f(1.05 * z)
            robust = (np.sign(a) == np.sign(b)) & (np.sign(c2) == np.sign(d)) & (np.sign(b) != np.sign(c2))
            out[kind] = z[robust]
    return out


def _march(X1, X2, D):
    """
    Zero level of D on the rectilinear grid (X1, X2, D of shape (n1, n2), indexing 'ij') by marching squares:
    segments between crossing points on the grid edges (ambiguous cells resolved by the cell's mean), chained
    into polylines. Returns a list of (edge ids, closed) and the crossing edges as (id -> ((i, j), (k, l))).
    """
    n1, n2 = D.shape
    fin = np.isfinite(D)
    s = D > 0
    c00, c10, c11, c01 = s[:-1, :-1], s[1:, :-1], s[1:, 1:], s[:-1, 1:]
    ok = fin[:-1, :-1] & fin[1:, :-1] & fin[1:, 1:] & fin[:-1, 1:]
    e0, e1, e2, e3 = (c00 != c10) & ok, (c10 != c11) & ok, (c01 != c11) & ok, (c00 != c01) & ok
    I, J = np.meshgrid(np.arange(n1 - 1), np.arange(n2 - 1), indexing="ij")
    N0 = (n1 - 1) * n2
    eid = (I * n2 + J,                                # e0: (i, j) - (i+1, j)
           N0 + (I + 1) * (n2 - 1) + J,               # e1: (i+1, j) - (i+1, j+1)
           I * n2 + J + 1,                            # e2: (i, j+1) - (i+1, j+1)
           N0 + I * (n2 - 1) + J)                     # e3: (i, j) - (i, j+1)
    cnt = e0.astype(int) + e1 + e2 + e3
    segs = []
    two = cnt == 2
    E = np.stack([e0, e1, e2, e3], axis=-1)[two]
    ids = np.stack([e[two] for e in eid], axis=-1)
    first = np.argmax(E, axis=1)
    second = 3 - np.argmax(E[:, ::-1], axis=1)
    r = np.arange(ids.shape[0])
    segs.append(np.stack([ids[r, first], ids[r, second]], axis=-1))
    four = cnt == 4
    if four.any():
        centre = (D[:-1, :-1] + D[1:, :-1] + D[1:, 1:] + D[:-1, 1:])[four] > 0
        same = centre == c00[four]                    # the corners c00 and c11 connect through the centre
        a = [e[four] for e in eid]
        segs.append(np.stack([np.where(same, a[0], a[0]), np.where(same, a[1], a[3])], axis=-1))
        segs.append(np.stack([np.where(same, a[2], a[1]), np.where(same, a[3], a[2])], axis=-1))
    segs = np.concatenate(segs) if segs else np.zeros((0, 2), int)
    adj = {}
    for a, b in segs.tolist():
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    lines, seen = [], set()
    starts = [v for v, nb in adj.items() if len(nb) == 1] + list(adj)
    for v0 in starts:
        if v0 in seen:
            continue
        line, prev, v = [v0], None, v0
        seen.add(v0)
        while True:
            nxt = [u for u in adj[v] if u != prev and u not in seen]
            if not nxt:
                closed = len(line) > 2 and v0 in adj[v] and prev is not None
                break
            prev, v = v, nxt[0]
            line.append(v)
            seen.add(v)
        lines.append((line, closed))

    def ends(e):
        if e < N0:
            i, j = divmod(e, n2)
            return (i, j), (i + 1, j)
        i, j = divmod(e - N0, n2 - 1)
        return (i, j), (i, j + 1)
    return lines, ends


def critical_curves(lens, extent=None, center=None, n=401, refine=40, n_circle=720):
    """
    Critical curves (det of the Hessian of T = 0, mu infinite) and their caustics (the critical curves mapped
    to the source plane by y = x - grad psi(x)).

    solver1d lens (axisymmetric): circles of the tangential (psi'(r) = r) and radial (psi''(r) = 1) critical
        radii; a tangential caustic is the point y = 0, a radial one the circle |y| = |r - psi'(r)|.
    solver2d lens: the zero level of det on a grid by marching squares, each crossing refined by bisection
        along its grid edge to rounding. The grid is n x n over the square |x - center| <= extent, with
        `refine` extra lines per axis around each singular point (up to 30 of them; small critical curves
        round point masses in a macro model are resolved). A critical curve smaller than the local grid
        spacing can be missed: raise n, or narrow extent around the region.
    extent, center   default: center = mean of the singular points (0 if none); extent from the spread of the
                     singular points and the macro model (2.5 / sqrt(smallest |eigenvalue of A|) more).

    Returns a list of dicts, one per curve: critical (M, 2), caustic (M, 2), closed (bool), and for a
    solver1d lens kind ('tangential' / 'radial'), radius and caustic_radius.
    """
    if _dim(lens) == 1:
        rad = _critical_radii_1d(lens)
        th = np.linspace(0.0, 2 * np.pi, n_circle)
        out = []
        for kind in ("tangential", "radial"):
            for r0 in rad[kind]:
                yc = 0.0 if kind == "tangential" else float(abs(r0 - lens.dpsi(np.array([r0]))[0]))
                circ = np.stack([np.cos(th), np.sin(th)], axis=-1)
                out.append(dict(kind=kind, radius=float(r0), caustic_radius=yc, closed=True, critical=r0 * circ,
                                caustic=(yc * circ if yc > 0 else np.zeros((1, 2)))))
        return out
    S = np.array(lens.singular, dtype=float).reshape(-1, 2)
    c = np.asarray(center, dtype=float) if center is not None else (S.mean(axis=0) if S.shape[0] else np.zeros(2))
    if extent is None:
        lam = np.abs(np.linalg.eigvalsh(_macro_matrix(lens)))
        spread = float(np.max(np.hypot(*(S - c).T))) if S.shape[0] else 0.0
        extent = 1.5 * spread + 2.5 / np.sqrt(max(float(lam.min()), 0.04))
    R = float(extent)
    ax = [np.linspace(c[k] - R, c[k] + R, n) for k in (0, 1)]
    if refine and 0 < S.shape[0] <= 30:
        if S.shape[0] > 1:
            dnn = np.array([np.min(np.delete(np.hypot(*(S - p).T), i)) for i, p in enumerate(S)])
        else:
            dnn = np.full(1, np.inf)
        for p, d in zip(S, dnn):
            w = min(0.5 * d, R / 4)
            g = np.geomspace(1e-3, 1.0, max(refine // 2, 1))
            off = w * np.concatenate([-g, g])          # log-spaced on both sides, never through the point
            for k in (0, 1):
                ax[k] = np.concatenate([ax[k], p[k] + off])
    ax = [np.unique(a[(a >= c[k] - R) & (a <= c[k] + R)]) for k, a in enumerate(ax)]
    X1, X2 = np.meshgrid(ax[0], ax[1], indexing="ij")
    D = _det_2d(lens, X1, X2)
    lines, ends = _march(X1, X2, D)
    if not lines:
        return []
    # crossing points: bisection along each edge on the true det
    ids = sorted({e for line, _ in lines for e in line})
    pa = np.array([ends(e)[0] for e in ids]); pb = np.array([ends(e)[1] for e in ids])
    xa = np.stack([X1[pa[:, 0], pa[:, 1]], X2[pa[:, 0], pa[:, 1]]], -1)
    xb = np.stack([X1[pb[:, 0], pb[:, 1]], X2[pb[:, 0], pb[:, 1]]], -1)
    da = D[pa[:, 0], pa[:, 1]]
    lo, hi = np.zeros(len(ids)), np.ones(len(ids))
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        xm = xa + mid[:, None] * (xb - xa)
        dm = _det_2d(lens, xm[:, 0], xm[:, 1])
        left = np.sign(dm) == np.sign(da)
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    pts = xa + (0.5 * (lo + hi))[:, None] * (xb - xa)
    where = {e: k for k, e in enumerate(ids)}
    out = []
    tiny = 1e-6 * R
    for line, closed in lines:
        x = pts[[where[e] for e in line]]
        if S.shape[0] and np.max(_dist_singular(S, x[:, 0], x[:, 1])) < tiny:
            continue                                   # numerical noise at a singular point, no curve
        if closed:
            x = np.vstack([x, x[:1]])
        with np.errstate(all="ignore"):
            g1, g2 = lens.grad(x[:, 0], x[:, 1])
        out.append(dict(critical=x, caustic=np.stack([x[:, 0] - g1, x[:, 1] - g2], axis=-1), closed=bool(closed)))
    return out


def caustics(lens, **kw):
    """
    The caustics alone: a list of (M, 2) arrays (see critical_curves for the keywords).
    
    """
    return [cc["caustic"] for cc in critical_curves(lens, **kw)]


# the GO amplification factor
def _F_images(w, im, origin, select=None):
    """
    GO F. Either w an array and one source position (spectrum; returns F(w)), or w a number and many source
    positions (returns F per source position).
    """
    t0 = np.zeros(im.n_src) if origin is None else (im.t_first() if origin == "first_image"
                                                    else np.full(im.n_src, float(origin)))
    amp = np.sqrt(np.abs(im.mu))
    w = np.asarray(w, dtype=float)
    if w.ndim == 0:
        ph = float(w) * (im.T - t0[im.idx]) - np.pi * im.n
        z = amp * np.exp(1j * ph)
        F = np.bincount(im.idx, z.real, im.n_src) + 1j * np.bincount(im.idx, z.imag, im.n_src)
        return F
    if im.n_src != 1:
        raise ValueError("an array of frequencies needs one source position")
    ph = w[..., None] * (im.T - t0[0])[None, :] - np.pi * im.n[None, :] if w.ndim == 1 else \
        w[..., None] * (im.T - t0[0]) - np.pi * im.n
    return np.sum(amp * np.exp(1j * ph), axis=-1)


def F_geometric(w, y, lens, time_origin="first_image"):
    """
    F_GO at frequencies w (array) for one source position y, or at one frequency w for many positions y
    ((N,) for a solver1d lens, (N, 2) for a solver2d lens). NaN where no valid images are found.
    """
    origin = _origin(time_origin)
    w = np.asarray(w, dtype=float)
    if _dim(lens) == 1:
        Y = np.abs(np.asarray(y, dtype=float))
        im = _images_1d(lens, Y.ravel())
        shape = Y.shape if w.ndim == 0 else w.shape
    else:
        Yr = np.asarray(y, dtype=float)
        im = _images_2d(lens, Yr.reshape(-1, 2))
        shape = Yr.shape[:-1] if w.ndim == 0 else w.shape
    if w.ndim == 0:
        F = _F_images(w, im, origin)
        F = np.where(im.valid, F, np.nan)
    else:
        F = _F_images(w.ravel(), im, origin) if im.valid[0] else np.full(w.size, np.nan + 0j)
    return F.reshape(shape) if shape != () else F[0]


# ====================================================================== the switch (used by the solvers)
def _probe_band(W, d_lo, d_hi):
    """Probe frequencies at and above W: wide enough for a full beat (2 pi / smallest delay), dense
    enough for the largest delay."""
    span = float(np.clip(2 * np.pi / d_lo, 0.1 * W, W)) if d_lo > 0 else 0.25 * W
    n = int(np.clip(4 * span * d_hi / (2 * np.pi) + 9, 17, 513))
    return np.linspace(W, W + span, n)


def _repeat(y, n):
    return np.repeat(np.asarray(y, dtype=float).reshape(1, -1), n, axis=0)


def _band_error(W, y, sub, wave, origin):
    """max |F_wave - F_GO| / sum sqrt|mu| over the probe band at W, for one source position y (images sub)."""
    lo, hi = (float(v[0]) for v in sub.delays())
    P = _probe_band(W, lo, hi)
    Fw = np.asarray(wave(P, _repeat(y, P.size)), dtype=complex).ravel()
    return float(np.max(np.abs(Fw - _F_images(P, sub, origin))) / sub.envelope()[0])


def _switch_frequency(wk, y, sub, wave, mode, w_switch, tol, origin, max_steps=12):
    """
    Switch frequency for one source position y (images sub) and requested frequencies wk > 0: GO for
    w >= the returned value (inf: never). Returns (w_s, error at the switch, probes [(W, error)]).
    """
    if not sub.valid[0]:
        if mode in ("fixed", "only"):
            warnings.warn("geometric: no valid images for this source position (on a caustic / Einstein ring?); "
                          "using wave optics")
        return np.inf, None, []
    if mode == "only":
        return 0.0, None, []
    w_lo, w_hi = float(wk.min()), float(wk.max())
    if mode == "fixed":
        if w_switch is None:
            raise ValueError("geometric='fixed' needs w_switch")
        ws_ = float(w_switch)
        if ws_ > w_hi:
            return ws_, None, []
        e = _band_error(max(ws_, w_lo), y, sub, wave, origin)
        if e > tol:
            warnings.warn(f"geometric: at w_switch = {ws_:.4g} GO differs from wave optics by {e:.2e} "
                          f"(> tol = {tol:.1e}) of the GO amplitude")
        return ws_, e, [(ws_, e)]
    d_lo = float(sub.delays()[0][0])
    W = max(10.0 / d_lo if d_lo > 0 else 10.0, w_lo, float(w_switch or 0.0))
    probes = []
    for _ in range(max_steps):
        e = _band_error(W, y, sub, wave, origin)
        probes.append((W, e))
        if e <= tol:
            return W, e, probes
        if W >= w_hi:
            break
        W = min(W * min(max(1.5, 1.2 * e / tol), 50.0), w_hi)          # error ~ 1/w: jump towards the switch
    return np.inf, None, probes


def _track_order(Y):
    """Order of the positions along their principal direction (a track: along the track)."""
    if Y.shape[1] == 1:
        return np.argsort(Y[:, 0], kind="stable")
    Z = Y - Y.mean(axis=0)
    if not np.any(Z):
        return np.arange(Y.shape[0])
    v = np.linalg.svd(Z, full_matrices=False)[2][0]
    return np.argsort(Z @ v, kind="stable")


def go_mask(w, Y, im, wave, tol, origin="first_image", n_probe=32, max_rounds=8, info=None, margin=0.5):
    """
    Where GO may replace wave optics at frequency w, for positions Y (N, d) ordered along a track (1D: by y).

    At a probe position the error is max |F_wave - F_GO| / sum sqrt|mu| over a band of frequencies
    [w, w + span] that covers a full beat of the images (2 pi / smallest delay, at most w): the error oscillates
    with w (y) through the image delays, and its envelope, not one lucky phase, decides. wave(ws, Ys) gives the
    wave-optics F at the pairs (ws[i], Ys[i]). A probe passes if GO is valid there and the error is
    <= margin x tol.

    Probes: n_probe positions spread along the track, plus the largest GO amplitude (nearest the caustic) and
    the smallest w x image delay; between a passing and a failing probe the interval is bisected (max_rounds
    times). A position uses GO only if the probes on both sides of it pass (conservative).
    """
    N = Y.shape[0]
    order = _track_order(Y)
    valid = im.valid[order]
    scale = im.envelope()[order]
    d_lo, _ = im.delays()
    d_lo = d_lo[order]
    status = {}

    def evaluate(pos_idx):
        for i in sorted(set(int(i) for i in pos_idx) - set(status)):
            e = np.inf
            if valid[i]:
                e = _band_error(w, Y[order[i]], im.subset(order[i]), wave, origin)
            status[i] = bool(e <= margin * tol)
            if info is not None:
                info.setdefault("probes", []).append((int(order[i]), e))

    first = list(np.unique(np.linspace(0, N - 1, min(n_probe, N)).round().astype(int)))
    if valid.any():
        sc = np.where(valid, scale, -np.inf)
        first.append(int(np.argmax(sc)))
        wd = np.where(valid & (d_lo > 0), w * d_lo, np.inf)
        if np.isfinite(wd).any():
            first.append(int(np.argmin(wd)))
    evaluate(first)
    for _ in range(max_rounds):
        P = np.array(sorted(status))
        st = np.array([status[i] for i in P])
        trans = np.nonzero((st[1:] != st[:-1]) & (np.diff(P) > 1))[0]
        if trans.size == 0:
            break
        evaluate((P[trans] + P[trans + 1]) // 2)
    P = np.array(sorted(status))
    st = np.array([status[i] for i in P])
    i = np.arange(N)
    right = np.clip(np.searchsorted(P, i, side="left"), 0, P.size - 1)
    left = np.clip(np.searchsorted(P, i, side="right") - 1, 0, P.size - 1)
    use_sorted = st[left] & st[right] & valid
    mask = np.zeros(N, bool)
    mask[order] = use_sorted
    return mask


def _as_positions(lens, Y):
    """Source positions as an (N, 1) array of |y| (solver1d lens) or (N, 2) (solver2d lens)."""
    Y = np.asarray(Y, dtype=float)
    return np.abs(Y.reshape(-1, 1)) if _dim(lens) == 1 else Y.reshape(-1, 2)


def _images_of(lens, Y):
    return _images_1d(lens, Y[:, 0]) if Y.shape[1] == 1 else _images_2d(lens, Y)


def positions_mask(w, Y, lens, wave, geometric="auto", w_switch=None, tol=1e-3, time_origin="first_image",
                   n_probe=32, max_rounds=8, min_phase=10.0, im=None, info=None):
    """
    At ONE frequency w: True where GO replaces wave optics, for source positions Y ((N,) or (N, 1) for a
    solver1d lens, (N, 2) for a solver2d lens). 'auto': go_mask (probes of the wave solver; the positions are
    taken as points along a track); 'fixed': where GO is resolved (Images.resolved) if w >= w_switch, with a
    few spot checks; 'only': where GO is resolved. wave(ws, Ys) gives wave-optics F at pairs.
    """
    mode = _mode(geometric)
    origin = _origin(time_origin)
    Y = _as_positions(lens, Y)
    if im is None:
        im = _images_of(lens, Y)
    N = Y.shape[0]
    if mode is None:
        return np.zeros(N, bool)
    if mode == "only":
        return im.resolved(w, min_phase)
    if mode == "fixed":
        if w_switch is None:
            raise ValueError("geometric='fixed' needs w_switch")
        use = im.resolved(w, min_phase) if float(w) >= float(w_switch) else np.zeros(N, bool)
        if use.any():                                   # a few spot checks
            k = np.nonzero(use)[0]
            k = k[np.unique(np.linspace(0, k.size - 1, min(5, k.size)).round().astype(int))]
            Fg = _F_images(float(w), im, origin)[k]
            e = np.abs(np.asarray(wave(np.full(k.size, float(w)), Y[k]), dtype=complex).ravel() - Fg) / im.envelope()[k]
            if info is not None:
                info["probes"] = list(zip(k.tolist(), e.tolist()))
            if np.max(e) > tol:
                warnings.warn(f"geometric: at w = {float(w):.4g} >= w_switch GO differs from wave optics by up to "
                              f"{np.max(e):.2e} (> tol = {tol:.1e}) of the GO amplitude")
        return use
    if w_switch is not None and float(w) < float(w_switch):
        return np.zeros(N, bool)
    return go_mask(float(w), Y, im, wave, tol, origin, n_probe, max_rounds, info)


def hybrid(w, Y, lens, wave, geometric="auto", w_switch=None, tol=1e-3, blend=0.0, time_origin="first_image",
           n_probe=32, max_rounds=8, min_phase=10.0):
    """
    The switch itself, for the solvers: F at the pairs (w[i], Y[i]) with GO where it is accurate and wave
    optics elsewhere. Call it through solver1d / solver2d (amplification, amplification_spectrum,
    amplification_profile / amplification_map) with geometric=...; this function holds the logic once for both.

    w       frequencies, flat (N,)
    Y       source positions: (N,) or (N, 1) for a solver1d lens, (N, 2) for a solver2d lens
    wave    callable (ws, Ys) -> wave-optics F at the pairs (ws[i], Ys[i]) (Ys shaped like Y): the solver
    geometric, w_switch, tol, blend, time_origin: see the module docstring (blend: width of a smooth blend
            above the switch frequency, as a fraction of it; per source position only)

    The pairs are grouped as in the solvers: if there are no more distinct positions than distinct frequencies,
    a switch frequency per position (a spectrum each); else a set of positions per frequency (a profile/map
    each). Returns (F, info): info has weight (GO weight per pair, 0..1), F_wave (wave-optics values computed,
    NaN elsewhere), bound (tol x sum sqrt|mu| where GO is used: the accepted error), and per position
    'w_switch' (dict position index -> switch frequency) or per frequency 'masks'.
    """
    mode = _mode(geometric)
    origin = _origin(time_origin)
    wf = np.asarray(w, dtype=float).ravel()
    Y = _as_positions(lens, Y)
    N = wf.size
    F = np.ones(N, dtype=complex)
    weight, bound = np.zeros(N), np.zeros(N)
    Fw = np.full(N, np.nan + 0j)
    Fg = np.zeros(N, dtype=complex)
    info = dict(mode=mode, weight=weight, F_wave=Fw, bound=bound, w_switch={}, masks={}, probes=[])
    pos = wf > 0
    if not pos.any():
        return F, info
    P = np.nonzero(pos)[0]
    if mode is not None:
        uy, iy = np.unique(Y[P], axis=0, return_inverse=True)
        uw, iw = np.unique(wf[P], return_inverse=True)
        iy, iw = iy.reshape(-1), iw.reshape(-1)
        im = _images_of(lens, uy)
        env = im.envelope()
        if uy.shape[0] <= uw.size:                     # a switch frequency per source position
            for k in range(uy.shape[0]):
                sel = P[iy == k]
                wk = wf[sel]
                sub = im.subset(k)
                w_s, e, probes = _switch_frequency(wk, uy[k], sub, wave, mode, w_switch, tol, origin)
                info["w_switch"][k] = None if not np.isfinite(w_s) else w_s
                info["probes"] += [(k, W, err) for W, err in probes]
                if not np.isfinite(w_s):
                    continue
                if blend > 0 and w_s > 0:
                    b = np.where(wk >= w_s, _smoothstep((wk - w_s) / (blend * w_s)), 0.0)
                else:
                    b = (wk >= w_s).astype(float)
                weight[sel] = b
                g = b > 0
                if g.any():
                    Fg[sel[g]] = _F_images(wk[g], sub, origin)
                bound[sel[g]] = tol * env[k]
        else:                                          # a set of positions per frequency
            for k in range(uw.size):
                sel = P[iw == k]
                m = positions_mask(uw[k], uy, lens, wave, mode, w_switch, tol, origin, n_probe, max_rounds,
                                   min_phase, im=im, info=info)
                info["masks"][float(uw[k])] = m
                use = m[iy[iw == k]]
                if use.any():
                    Fall = _F_images(float(uw[k]), im, origin)
                    Fg[sel[use]] = Fall[iy[iw == k][use]]
                    weight[sel[use]] = 1.0
                    bound[sel[use]] = tol * env[iy[iw == k][use]]
    need = pos & (weight < 1)
    if need.any():
        Fw[need] = np.asarray(wave(wf[need], Y[need]), dtype=complex).ravel()
    F[pos] = np.where(weight[pos] >= 1, Fg[pos],
                      np.where(weight[pos] <= 0, Fw[pos], weight[pos] * Fg[pos] + (1 - weight[pos]) * Fw[pos]))
    return F, info