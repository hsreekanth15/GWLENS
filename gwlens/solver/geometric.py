"""
Geometric-optics lensing, and the switch between wave and geometric optics.
In geometric optics the amplification factor of a lens is a sum over the
images of the source,

.. math::

    F_{GO}(w, y) = \\sum_j \\sqrt{|\\mu_j|}\\,
                   \\exp\\left[i\\,w\\,(T_j - t_0) - i\\pi n_j\\right],

where, for image ``j``, ``T_j`` is the Fermat potential
``|x - y|^2 / 2 - psi(x)``, ``mu_j`` the signed magnification, ``n_j`` the
Morse index (0, 1/2 or 1 for a minimum, saddle or maximum) and ``t_0`` the
time origin. GO is accurate when ``w`` times the smallest delay between
images is large, and fails near caustics, where images merge.

This module provides:

* image finding for axisymmetric lenses (``solver1d`` potentials, images on
  the lens axis) and for general 2D lenses (``solver2d`` ``Lens`` objects);
* critical curves, caustics and magnification maps;
* the GO amplification factor, :func:`F_geometric`;
* the switch used by ``solver1d`` and ``solver2d``, :func:`hybrid`, which
  replaces wave optics by GO wherever GO agrees with it to a tolerance.

Lens interface
--------------
A ``solver1d`` potential (1D, axisymmetric) provides ``dpsi(r)``, the radial
derivative psi'(r), and ``real(r)``, the potential psi(r). A ``solver2d``
``Lens`` provides ``grad(x1, x2)``, the gradient of psi (exact, by complex
step), ``psi(x1, x2)`` (complex arguments accepted) and ``singular``, the
list of its singular or centre points.

Switch options
--------------
These keywords (``GEOMETRIC_KEYS``) are accepted by the ``solver1d`` /
``solver2d`` methods ``amplification``, ``amplification_spectrum`` and
``amplification_profile`` / ``amplification_map``, by the lens models and by
the fitting factor:

geometric : {None, "auto", "fixed", "only"} or bool
    None, False or ``"none"`` / ``"off"`` / ``"wave"``: wave optics
    everywhere. ``"auto"`` (or True): GO wherever probes of the wave solver
    agree with it to `geometric_tol`. ``"fixed"``: GO for ``w >= w_switch``.
    ``"only"``: GO everywhere it is defined.
w_switch : float, optional
    For ``"fixed"``, the switch frequency (required). For ``"auto"``, GO is
    not used below it.
geometric_tol : float, default 1e-3
    Accepted ``|F_wave - F_GO| / sum_j sqrt|mu_j|``.
geometric_blend : float, default 0
    Width of a smooth (C2) blend from wave optics to GO above the switch
    frequency, as a fraction of that frequency. Used only when a switch
    frequency is found per source position (spectra).
n_probe : int, default 32
    Initial number of wave-optics probes along a track (``"auto"``, profiles
    and maps).

The time origin (``time_origin``) is None (T as it stands),
``"first_image"`` (the arrival time of the first image, see
:func:`first_arrival`) or a number; it is parsed by the solvers' own parser.

Notes
-----
Vectorised bracketed root finding uses :func:`scipy.optimize.elementwise.find_root`,
which needs SciPy >= 1.15.
"""

import warnings

import numpy as np
from scipy.optimize import elementwise
# vectorised bracketed root finding (SciPy >= 1.15)

# keywords of the switch, accepted by solver1d / solver2d amplification, amplification_spectrum,
# amplification_profile / amplification_map, by the lens models and the fitting factor
GEOMETRIC_KEYS = ("geometric", "w_switch", "geometric_tol", "geometric_blend", "n_probe")


# options
def _mode(geometric):
    """
    Normalise the `geometric` option.

    Parameters
    ----------
    geometric : None, bool or str
        The option, case-insensitive for strings. None, False, ``""``,
        ``"none"``, ``"off"``, ``"false"``, ``"no"`` and ``"wave"`` mean wave
        optics everywhere; True means ``"auto"``.

    Returns
    -------
    {None, "auto", "fixed", "only"}
        The normalised mode.

    Raises
    ------
    ValueError
        If `geometric` is none of the accepted values.
    """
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
    Parse the time origin with the solvers' own parser.

    There is a single definition, ``solver2d._time_origin_mode``, so this
    module and the solvers always agree.

    Parameters
    ----------
    time_origin : None, str or float
        The time origin.

    Returns
    -------
    None, "first_image" or float
        The parsed time origin.
    """
    try:
        from .solver2d import _time_origin_mode
    except ImportError:
        from solver2d import _time_origin_mode
    return _time_origin_mode(time_origin)


def pop_options(kw):
    """
    Remove the switch keywords from a solver keyword dict.

    Parameters
    ----------
    kw : dict
        Keyword arguments of a solver call. Every key in ``GEOMETRIC_KEYS``
        is removed from it **in place**.

    Returns
    -------
    dict or None
        ``dict(geometric, w_switch, tol, blend, n_probe)``, with defaults
        ``tol = 1e-3``, ``blend = 0`` and ``n_probe = 32``; or None if
        `geometric` is off (missing, or a value that means wave optics).
    """
    geo = {k: kw.pop(k) for k in GEOMETRIC_KEYS if k in kw}
    if _mode(geo.get("geometric")) is None:
        return None
    return dict(geometric=geo["geometric"], w_switch=geo.get("w_switch"), tol=geo.get("geometric_tol", 1e-3),
                blend=geo.get("geometric_blend", 0.0), n_probe=geo.get("n_probe", 32))


def _dim(lens):
    """
    Dimension of a lens, from the methods it provides.

    Parameters
    ----------
    lens : object
        A ``solver1d`` potential (has ``dpsi`` and ``real``) or a ``solver2d``
        ``Lens`` (has ``grad`` and ``singular``).

    Returns
    -------
    int
        1 for a ``solver1d`` potential, 2 for a ``solver2d`` lens.

    Raises
    ------
    TypeError
        If `lens` is neither.
    """
    if hasattr(lens, "grad") and hasattr(lens, "singular"):
        return 2
    if hasattr(lens, "dpsi") and hasattr(lens, "real"):
        return 1
    raise TypeError("lens must be a solver1d potential or a solver2d Lens")


def _smoothstep(t):
    """
    Smooth (C2) step from 0 to 1.

    Parameters
    ----------
    t : array_like
        Argument; clipped to [0, 1].

    Returns
    -------
    ndarray
        ``t**3 * (10 - 15 t + 6 t**2)``: 0 for ``t <= 0``, 1 for ``t >= 1``,
        with zero first and second derivatives at both ends.
    """
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


# images
class Images:
    """
    The images of many source positions, stored flat.

    Image ``k`` belongs to source position ``idx[k]``. A root search that
    failed is stored as a NaN image, so that its source position is marked
    invalid instead of silently missing an image.

    Parameters
    ----------
    idx : ndarray of int, shape (n,)
        Source position index of each image.
    x : ndarray, shape (n,) or (n, 2)
        Image positions: the signed position on the lens axis (1D lens) or
        ``(x1, x2)`` (2D lens).
    T : ndarray, shape (n,)
        Fermat potential ``|x - y|^2 / 2 - psi(x)`` at each image.
    mu : ndarray, shape (n,)
        Signed magnification ``1 / det(Hessian of T)``; inf on a critical
        curve.
    n : ndarray, shape (n,)
        Morse index: 0 (minimum, type I), 0.5 (saddle, type II) or 1
        (maximum, type III).
    n_src : int
        Number of source positions.

    Attributes
    ----------
    idx, x, T, mu, n, n_src
        As in Parameters.
    count : ndarray of int, shape (n_src,)
        Number of images of each source position.
    valid : ndarray of bool, shape (n_src,)
        True where images were found, none lies on a critical curve (finite
        `mu`) and no root search failed (finite `T`).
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
        Source positions where GO can be used at all.

        Near a caustic, merging images have tiny delays and GO is meaningless
        there, whatever the mode.

        Parameters
        ----------
        w : float
            Dimensionless frequency.
        min_phase : float, optional
            Smallest accepted ``w`` x (smallest delay between images).
            Default is 10.

        Returns
        -------
        ndarray of bool, shape (n_src,)
            True where the position is `valid` and has either one image or
            ``w * smallest delay >= min_phase``.
        """
        lo, _ = self.delays()
        return self.valid & ((self.count == 1) | (float(w) * lo >= min_phase))

    def envelope(self):
        """
        GO amplitude scale of each source position.

        Returns
        -------
        ndarray, shape (n_src,)
            ``sum_j sqrt|mu_j|``, the largest possible ``|F_GO|``; the
            tolerance of the switch is relative to it.
        """
        return np.bincount(self.idx, weights=np.sqrt(np.abs(self.mu)), minlength=self.n_src)

    def t_first(self):
        """
        Arrival time of the first image of each source position.

        Returns
        -------
        ndarray, shape (n_src,)
            ``min_j T_j``: inf where there are no images, NaN where a root
            search failed (on purpose, so such positions stay invalid).
        """
        t = np.full(self.n_src, np.inf)
        with np.errstate(invalid="ignore"):             # a failed root's NaN makes its source NaN, on purpose
            np.minimum.at(t, self.idx, self.T)
        return t

    def delays(self):
        """
        Smallest and largest time delay between images.

        Returns
        -------
        lo : ndarray, shape (n_src,)
            Smallest nonzero delay between consecutive images (0 for a single
            image, or if all delays are zero).
        hi : ndarray, shape (n_src,)
            Largest delay, last minus first arrival (0 for a single image).
        """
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
        """
        The images of one source position.

        Parameters
        ----------
        i : int
            Source position index.

        Returns
        -------
        Images
            An `Images` object with ``n_src = 1``.
        """
        k = np.nonzero(self.idx == i)[0]
        return Images(np.zeros(k.size, int), self.x[k], self.T[k], self.mu[k], self.n[k], 1)

    def of(self, i):
        """
        The images of one source position as a dict, earliest first.

        Parameters
        ----------
        i : int
            Source position index.

        Returns
        -------
        dict
            Keys ``x``, ``T``, ``mu``, ``n`` (arrays sorted by arrival time)
            and ``type``, a list of ``"I (minimum)"``, ``"II (saddle)"`` or
            ``"III (maximum)"``.
        """
        k = np.nonzero(self.idx == i)[0]
        k = k[np.argsort(self.T[k])]
        typ = [{0.0: "I (minimum)", 0.5: "II (saddle)", 1.0: "III (maximum)"}[float(v)] for v in self.n[k]]
        return dict(x=self.x[k], T=self.T[k], mu=self.mu[k], n=self.n[k], type=typ)


# 1D (axisymmetric)
def _d2psi_1d(lens, r, h=1e-5):
    """
    Second radial derivative psi''(r) of an axisymmetric lens.

    Parameters
    ----------
    lens : solver1d potential
        The lens.
    r : array_like
        Radii (> 0).
    h : float, optional
        Relative step of the central difference. Default is 1e-5.

    Returns
    -------
    ndarray
        ``(psi'(r (1 + h)) - psi'(r (1 - h))) / (2 r h)``.
    """
    return (lens.dpsi(r * (1 + h)) - lens.dpsi(r * (1 - h))) / (2 * r * h)


def _images_1d(lens, ys, n_grid=1500, r_min=1e-9):
    """
    Images of an axisymmetric lens, on the lens axis.

    For a source position ``y >= 0`` the images are ``x = +r`` with
    ``r - psi'(r) = y`` and ``x = -r`` with ``r - psi'(r) = -y``. Roots are
    bracketed on a logarithmic grid of r (the same for every y) and refined
    for all brackets at once with :func:`scipy.optimize.elementwise.find_root`
    (Chandrupatla's method, vectorised).

    Parameters
    ----------
    lens : solver1d potential
        The lens.
    ys : array_like
        Source positions; ``|ys|`` is used.
    n_grid : int, optional
        Number of grid points in r. Default is 1500.
    r_min : float, optional
        Smallest radius of the grid. Default is 1e-9.

    Returns
    -------
    Images
        The images, with ``n_src = ys.size``.

    Warns
    -----
    UserWarning
        If ``r - psi'(r)`` does not exceed ``max(y)`` at large r even after
        the grid is extended 6 times (e.g. an external convergence >= 1); images
        beyond the grid are then not searched.

    Notes
    -----
    The upper end of the grid starts at ``10 (1 + max y)`` and is multiplied
    by 10 until ``r - psi'(r)`` is finite, increasing and above ``max y``.
    Duplicate roots (an exact grid hit bracketed twice) are dropped, as are
    converged roots where psi is not finite (e.g. the NFW centre). Failed
    roots are kept as NaN images (see :class:`Images`).
    """
    ys = np.abs(np.asarray(ys, dtype=float)).ravel()
    ymax = float(ys.max()) if ys.size else 0.0
    r_max = 10.0 * (1.0 + ymax)
    for _ in range(6):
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
    # a converged root where psi is not finite (e.g. the NFW centre) is no image; a failed root is kept as a
    # NaN image so that Images marks its source position invalid instead of silently missing an image
    keep &= np.isfinite(T) | ~ok
    return Images(idx[keep], x[keep], T[keep], mu[keep], n[keep], ys.size)


# ---------------------------------------------------------------------- 2D
def _hessian_2d(lens, x1, x2, h):
    """
    Hessian of psi, by central differences of the exact gradient.

    Parameters
    ----------
    lens : solver2d Lens
        The lens; ``lens.grad`` is exact (complex step).
    x1, x2 : array_like
        Lens-plane points.
    h : float or array_like
        Finite-difference step (may vary per point, see :func:`_fd_step`).

    Returns
    -------
    hxx, hxy, hyy : ndarray
        psi_11, psi_12 (symmetrised) and psi_22.
    """
    a1, a2 = lens.grad(x1 + h, x2)
    b1, b2 = lens.grad(x1 - h, x2)
    c1, c2 = lens.grad(x1, x2 + h)
    d1, d2 = lens.grad(x1, x2 - h)
    hxx = (a1 - b1) / (2 * h)
    hyy = (c2 - d2) / (2 * h)
    hxy = 0.5 * ((a2 - b2) + (c1 - d1)) / (2 * h)
    return hxx, hxy, hyy


def _dist_singular(S, x1, x2):
    """
    Distance from each point to the nearest listed singular point.

    Parameters
    ----------
    S : ndarray, shape (m, 2)
        Singular points of the lens.
    x1, x2 : array_like
        Lens-plane points.

    Returns
    -------
    ndarray
        Distance to the nearest point of `S`; inf everywhere if `S` is empty.
    """
    if S.shape[0] == 0:
        return np.full(np.shape(x1), np.inf)
    d = np.full(np.shape(x1), np.inf)
    for p in S:
        d = np.minimum(d, np.hypot(x1 - p[0], x2 - p[1]))
    return d


def _fd_step(S, x1, x2, rel):
    """
    Finite-difference step for the Hessian at each point.

    Parameters
    ----------
    S : ndarray, shape (m, 2)
        Singular points of the lens.
    x1, x2 : array_like
        Lens-plane points.
    rel : float
        Relative step.

    Returns
    -------
    ndarray
        ``rel * min(d, 1)``, with ``d`` the distance to the nearest singular
        point, so the step stays well inside the neighbourhood of a point
        mass. At a listed point itself (an image at the centre of a cored
        lens, whose centre is listed but not singular) the step is `rel`.
    """
    d = _dist_singular(S, x1, x2)
    return rel * np.where(d > 1e-9, np.minimum(d, 1.0), 1.0)


def _newton_2d(lens, S, x1, x2, y1, y2, iters=60):
    """
    Solve the 2D lens equation by damped Newton iterations, vectorised.

    Solves ``grad T = x - y - grad psi(x) = 0`` from many starts at once. A
    step is capped at half the distance to the nearest singular point (so it
    never jumps over one) and halved, up to 12 times, until it lowers
    ``|grad T|``. Only the starts still moving are iterated: a start leaves
    when ``|grad T|`` is at rounding level, or when no step along the Newton
    direction lowers it (a local minimum of ``|grad T|^2`` that is no image).

    Parameters
    ----------
    lens : solver2d Lens
        The lens.
    S : ndarray, shape (m, 2)
        Its singular points.
    x1, x2 : array_like
        Starting points; flattened.
    y1, y2 : array_like
        Source position of each start; broadcast to the shape of `x1`.
    iters : int, optional
        Largest number of Newton iterations. Default is 60.

    Returns
    -------
    x1, x2 : ndarray
        Final points.
    conv : ndarray of bool
        True where ``|grad T| <= 1e-9 (1 + |x|)``. A point mass itself is
        never reached (its pull diverges); the listed centre of a cored lens
        can be an image.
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
            cap = np.where(np.isfinite(ds), 0.5 * ds, np.inf)
            # do not jump over a singular point
            fac = np.where(sn > cap, cap / np.where(sn > 0, sn, 1), 1.0)
            fac = np.where(np.isfinite(sn), fac, 0.0)
            ok = fac > 0
             # backtracking
            for _ in range(12):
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
    Triangulate an ``n1 x n2`` grid.

    Each grid cell is split into two triangles.

    Parameters
    ----------
    n1, n2 : int
        Grid shape.
    periodic : bool
        If True, axis 1 wraps around (polar grids: the angle).

    Returns
    -------
    ndarray of int, shape (nt, 3)
        Vertex indices into the flattened grid.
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
    Newton starts from a triangulated lens map.

    A start is made in every triangle whose image under the piecewise-linear
    lens map holds the source position y, with all barycentric coordinates
    ``>= -slack``. The slack also catches the pair of images near a fold that
    share one triangle, where the linear map cannot fold. The start is the
    barycentric point, clipped to the triangle. Triangles are binned in the
    source plane, so many source positions cost little more than one.

    Parameters
    ----------
    pre : list of tuple
        One ``(X1, X2, L1, L2, periodic, covered)`` per grid: the grid
        positions, the lens map ``L = x - grad psi`` on them, whether axis 1
        is periodic, and a mask of vertices covered by a finer grid (or None).
        Triangles with every vertex covered are skipped.
    Y : ndarray, shape (N, 2)
        Source positions.
    slack : float, optional
        Tolerance on the barycentric coordinates, and the relative growth of
        each mapped triangle's bounding box. Default is 0.25.
    max_bins : int, optional
        Largest number of bins per axis of the source plane. Default is 128.

    Returns
    -------
    k : ndarray of int
        Source position index of each start.
    x1, x2 : ndarray
        The starting points.

    Notes
    -----
    Mapped triangles whose bounding box covers more than
    ``max(16, nb**2 / 4)`` bins are tested against every source position.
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
    Lens-equation matrix of the smooth macro model.

    ``A = I - Hessian(psi)`` of the macro model (external convergence and
    shear), for any ``solver2d`` lens. The Hessian is measured far from every
    singular point (10^4 times their extent), where the terms of point
    masses, SIS, NFW, ... have decayed (to about 1e-4 or less) and only the
    quadratic macro potential is left, and averaged over four directions.

    Parameters
    ----------
    lens : solver2d Lens
        The lens.

    Returns
    -------
    ndarray, shape (2, 2)
        The matrix A; the identity if the Hessian is not finite there.

    Notes
    -----
    Used for the macro-image start ``A^-1 y`` and for the size of the search
    box and of the critical-curve grid.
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
    Images of a 2D lens: the stationary points of T for many source positions.

    The lens map ``L(x) = x - grad psi(x)`` does not depend on y, so it is
    computed once, on a Cartesian grid and on log-polar grids around every
    singular point, and split into triangles. Newton's method is then started,
    for each source position:

    * in every triangle whose image under the (piecewise-linear) map holds y,
      or nearly does (:func:`_triangle_starts`);
    * at the macro image ``A^-1 y``, and at the macro image including the
      deflection of the other terms (a fixed-point iteration);
    * at y itself.

    The roots are refined by damped Newton iterations (:func:`_newton_2d`)
    and deduplicated. Near a caustic, images come in pairs that merge along
    the soft direction of the Hessian, and on a grid the partner can hide in
    the same basin; so extra starts are made along that direction from every
    image with ``|mu| > 4``.

    Parameters
    ----------
    lens : solver2d Lens
        The lens.
    Y : array_like, shape (N, 2)
        Source positions.
    n_cart : int, optional
        Points per axis of the Cartesian grid. Default is 241.
    n_rad : int, optional
        Radial points of each log-polar grid. Default is 120.
    n_ang : int, optional
        Angular points of each log-polar grid. Default is 144.

    Returns
    -------
    Images
        The images, with ``n_src = N``. Stationary points where psi or its
        Hessian is not finite (the cusp of an NFW at y = 0) are dropped.

    Notes
    -----
    The Cartesian box holds the source positions, both macro-image estimates
    and every singular point. Each log-polar disc reaches to the nearest
    other singular point (at least 4 Cartesian cells, at most the box);
    Cartesian triangles wholly inside a disc are left to the polar grid, as
    near the point they map to huge, meaningless triangles.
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
        pre.append((X1, X2, X1 - q1, X2 - q2, per, cv))

    starts_k = [np.arange(N), np.arange(N), np.arange(N)]
    starts_1, starts_2 = [Xm[:, 0], Xf[:, 0], Y[:, 0]], [Xm[:, 1], Xf[:, 1], Y[:, 1]]
    tk, t1, t2 = _triangle_starts(pre, Y)
    starts_k.append(tk); starts_1.append(t1); starts_2.append(t2)
    k = np.concatenate(starts_k)
    x1, x2, conv = _newton_2d(lens, S, np.concatenate(starts_1), np.concatenate(starts_2), Y[k, 0], Y[k, 1])
    k, x1, x2 = _dedupe(k[conv], x1[conv], x2[conv])
    # images near a caustic come in pairs that merge along the soft direction of the Hessian
    #  on a grid the partner can hide in the same basin. Extra Newton starts along that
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
    """
    Keep one image per source position and lens-plane position.

    Within each source, a point is kept only if it is farther than
    ``1e-7 (1 + |x|)`` from every point kept before it (greedy, in
    lexicographic order; independent of the input order up to that
    tolerance).

    Parameters
    ----------
    k : ndarray of int
        Source position index of each point.
    x1, x2 : ndarray
        The points.

    Returns
    -------
    k, x1, x2 : ndarray
        The points kept, sorted by source index, then x1, then x2.
    """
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
    The images of a source position.

    Parameters
    ----------
    lens : solver1d potential or solver2d Lens
        The lens.
    y : float or array_like
        Source position: a number for a ``solver1d`` lens, ``(y1, y2)`` for a
        ``solver2d`` lens. With ``return_all=True``, many positions: shape
        ``(N,)`` (1D) or ``(N, 2)`` (2D).
    return_all : bool, optional
        If True, return the flat :class:`Images` object for all positions.
        Default is False.

    Returns
    -------
    dict or Images
        For one position (default), a dict with keys ``x``, ``T``, ``mu``,
        ``n`` and ``type``, earliest image first (see :meth:`Images.of`).
        With ``return_all=True``, the :class:`Images` object.

    Raises
    ------
    ValueError
        If several positions are given without ``return_all=True``.

    Examples
    --------
    >>> im = images(lens, 0.3)                 # doctest: +SKIP
    >>> im["type"], im["mu"]                   # doctest: +SKIP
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
    Arrival time of the first image.

    ``T_1(y) = min_j T(x_j; y)`` over all images (minima, saddles, maxima):
    the time origin ``"first_image"`` of ``solver1d``, ``solver2d`` and
    ``solver2d_macro``. For a type I macro model this is the global minimum
    of T. All of them use this one image finder, that of :func:`images`.

    Parameters
    ----------
    lens : solver1d potential or solver2d Lens
        The lens.
    y : float or array_like
        Source position(s): a number or array (``solver1d`` lens), shape
        ``(2,)`` or ``(..., 2)`` (``solver2d`` lens).
    fallback : {"grid", None}, optional
        What to return where no image is found, or a root search failed.
        ``"grid"`` (default): the lowest T on a grid around the lens and the
        source, with a warning (for a type I lens a minimum always exists, so
        this means the search failed). None: NaN, e.g. to let the caller use
        the macro image's T when the micro lens has removed every image, as a
        point mass on a maximum does.

    Returns
    -------
    float or ndarray
        A float for one position, else an array of the positions' shape.

    Warns
    -----
    UserWarning
        With ``fallback="grid"``, when the grid fallback is used.
    """
    dim = _dim(lens)
    ya = np.asarray(y, dtype=float)
    shape = ya.shape if dim == 1 else ya.shape[:-1]
    Y = _as_positions(lens, ya)
    t = _images_of(lens, Y).t_first()
    bad = ~np.isfinite(t)
    if bad.any() and fallback == "grid":
        warnings.warn(f"geometric.first_arrival: no image found, or an image's root search failed, for "
                      f"{int(bad.sum())} source position(s); using the lowest T on a grid")
        t[bad] = _grid_min_T(lens, Y[bad])
    elif bad.any():
        t[bad] = np.nan
    return float(t[0]) if shape == () else t.reshape(shape)


def _grid_min_T(lens, Y):
    """
    Lowest Fermat potential T(x; y) on a grid.

    Parameters
    ----------
    lens : solver1d potential or solver2d Lens
        The lens.
    Y : ndarray, shape (N, 1) or (N, 2)
        Source positions (see :func:`_as_positions`).

    Returns
    -------
    ndarray, shape (N,)
        The lowest finite T: for a 1D lens on 4000 log-spaced radii on both
        sides of the lens axis; for a 2D lens on a 401 x 401 grid of a box
        around the lens and y.
    """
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


#critical curves and caustics
def magnification(lens, x, x2=None):
    """
    Signed magnification at lens-plane points.

    Parameters
    ----------
    lens : solver1d potential or solver2d Lens
        The lens.
    x : array_like
        For a ``solver1d`` lens, positions on the lens axis (any shape;
        ``|x|`` is used). For a ``solver2d`` lens, the first coordinate x1.
    x2 : array_like, optional
        The second coordinate, for a ``solver2d`` lens; broadcast with `x`.

    Returns
    -------
    ndarray
        ``mu = 1 / det(Hessian of T)``: inf on a critical curve, NaN where psi
        is not finite (at a point mass itself).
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
    Determinant of the Hessian of T for a 2D lens.

    Parameters
    ----------
    lens : solver2d Lens
        The lens.
    x1, x2 : array_like
        Lens-plane points.

    Returns
    -------
    ndarray
        ``(1 - psi_11)(1 - psi_22) - psi_12^2``, with the Hessian of psi by
        central differences of the complex-step gradient and a step well
        inside the neighbourhood of every singular point.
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
    lens : solver1d potential
        The lens.
    r_min, r_max : float, optional
        Range of the search. Defaults are 1e-5 and 100.
    n : int, optional
        Number of log-spaced grid points used to bracket the roots.
        Default is 6000.

    Returns
    -------
    dict
        ``"tangential"``: radii with ``psi'(r) = r``; ``"radial"``: radii with
        ``psi''(r) = 1``. Each an ndarray (possibly empty).

    Notes
    -----
    A root is kept only if the sign change holds over +-1 % and +-5 % around
    it: very close to a cusp the finite-difference psi'' is noise, and its
    spurious sign changes are dropped.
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
    Zero level of a function on a rectilinear grid, by marching squares.

    Each cell contributes segments between crossing points on its edges
    (ambiguous cells, with four crossings, are resolved by the sign of the
    cell's mean); the segments are chained into polylines.

    Parameters
    ----------
    X1, X2 : ndarray, shape (n1, n2)
        Grid coordinates (``indexing="ij"``). Only their shape is used.
    D : ndarray, shape (n1, n2)
        Function values. Cells with a non-finite corner are skipped.

    Returns
    -------
    lines : list of tuple of (list of int, bool)
        One ``(edge ids, closed)`` per polyline: the ids of the grid edges it
        crosses, in order, and whether it closes on itself.
    ends : callable
        ``ends(edge_id)`` gives the two grid vertices of an edge as
        ``((i, j), (k, l))``.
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
        """The two grid vertices ``((i, j), (k, l))`` of edge `e`."""
        if e < N0:
            i, j = divmod(e, n2)
            return (i, j), (i + 1, j)
        i, j = divmod(e - N0, n2 - 1)
        return (i, j), (i, j + 1)
    return lines, ends


def critical_curves(lens, extent=None, center=None, n=401, refine=40, n_circle=720):
    """
    Critical curves and caustics of a lens.

    Critical curves are where ``det(Hessian of T) = 0`` (infinite
    magnification); caustics are the critical curves mapped to the source
    plane by ``y = x - grad psi(x)``.

    For a ``solver1d`` lens (axisymmetric) they are circles: tangential
    critical radii (``psi'(r) = r``), whose caustic is the point y = 0, and
    radial ones (``psi''(r) = 1``), whose caustic is the circle
    ``|y| = |r - psi'(r)|``.

    For a ``solver2d`` lens they are the zero level of the determinant on a
    grid, found by marching squares, with each crossing refined to rounding
    by bisection along its grid edge.

    Parameters
    ----------
    lens : solver1d potential or solver2d Lens
        The lens.
    extent : float, optional
        2D only: half-width of the square grid ``|x - center| <= extent``.
        Default: ``1.5 x`` the spread of the singular points plus
        ``2.5 / sqrt(smallest |eigenvalue of A|)`` (eigenvalue at least
        0.04), with A the macro-model matrix.
    center : array_like of shape (2,), optional
        2D only: centre of the grid. Default: the mean of the singular points
        (the origin if there are none).
    n : int, optional
        2D only: grid points per axis. Default is 401.
    refine : int, optional
        2D only: extra grid lines per axis, log-spaced on both sides of each
        singular point (if there are 1 to 30 of them), so that small critical
        curves round point masses in a macro model are resolved. 0 turns this
        off. Default is 40.
    n_circle : int, optional
        1D only: points per circle. Default is 720.

    Returns
    -------
    list of dict
        One dict per curve, with ``critical`` (M, 2), ``caustic`` (M, 2) and
        ``closed`` (bool; a closed curve repeats its first point at the end).
        For a ``solver1d`` lens also ``kind`` (``"tangential"`` or
        ``"radial"``), ``radius`` and ``caustic_radius``; a tangential caustic
        is the single point ``[[0, 0]]``.

    Notes
    -----
    A critical curve smaller than the local grid spacing can be missed:
    raise `n`, or narrow `extent` around the region. Polylines lying within
    ``1e-6 * extent`` of a singular point are numerical noise and dropped.

    See Also
    --------
    caustics : The caustics alone.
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
    The caustics of a lens.

    Parameters
    ----------
    lens : solver1d potential or solver2d Lens
        The lens.
    **kw
        Keyword arguments of :func:`critical_curves`.

    Returns
    -------
    list of ndarray
        One (M, 2) array per caustic.
    """
    return [cc["caustic"] for cc in critical_curves(lens, **kw)]


#  The GO amplification factor
def _F_images(w, im, origin, select=None):
    """
    GO amplification factor from a set of images.

    ``F = sum_j sqrt|mu_j| exp(i w (T_j - t0) - i pi n_j)``.

    Parameters
    ----------
    w : float or array_like
        A number, for any number of source positions; or an array, for one
        source position (a spectrum).
    im : Images
        The images.
    origin : None, "first_image" or float
        Time origin t0: 0, the first arrival of each source position, or the
        given value.
    select : optional
        Not used.

    Returns
    -------
    ndarray of complex
        Shape ``(im.n_src,)`` for a number `w`, else the shape of `w`.

    Raises
    ------
    ValueError
        If `w` is an array and `im` holds more than one source position.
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
    Geometric-optics amplification factor.

    Either many frequencies for one source position (a spectrum), or one
    frequency for many source positions (a profile or map).

    Parameters
    ----------
    w : float or array_like
        Dimensionless frequency, or an array of them for one source position.
    y : float or array_like
        Source position(s): shape ``(N,)`` for a ``solver1d`` lens (``|y|``
        is used), ``(N, 2)`` for a ``solver2d`` lens; a single position when
        `w` is an array.
    lens : solver1d potential or solver2d Lens
        The lens.
    time_origin : None, "first_image" or float, optional
        Time origin of T. Default is ``"first_image"``.

    Returns
    -------
    complex or ndarray of complex
        F_GO with the shape of `y` (minus its last axis for a 2D lens) when
        `w` is a number, else with the shape of `w`. NaN where no valid images
        are found (see :attr:`Images.valid`).

    See Also
    --------
    hybrid : GO where it is accurate, wave optics elsewhere.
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


# The switch (used by the solvers)
def _probe_band(W, d_lo, d_hi):
    """
    Probe frequencies at and above W.

    The band is wide enough for a full beat of the images
    (``2 pi / smallest delay``) and dense enough for the largest delay.

    Parameters
    ----------
    W : float
        Lowest probe frequency.
    d_lo : float
        Smallest delay between images (0 for a single image).
    d_hi : float
        Largest delay between images.

    Returns
    -------
    ndarray
        ``linspace(W, W + span, n)`` with ``span = clip(2 pi / d_lo, 0.1 W, W)``
        (``0.25 W`` if ``d_lo = 0``) and ``n = clip(4 span d_hi / (2 pi) + 9,
        17, 513)``.
    """
    span = float(np.clip(2 * np.pi / d_lo, 0.1 * W, W)) if d_lo > 0 else 0.25 * W
    n = int(np.clip(4 * span * d_hi / (2 * np.pi) + 9, 17, 513))
    return np.linspace(W, W + span, n)


def _repeat(y, n):
    """
    Repeat one source position `n` times.

    Parameters
    ----------
    y : float or array_like
        The source position.
    n : int
        Number of copies.

    Returns
    -------
    ndarray, shape (n, d)
        `y` flattened to one row and repeated.
    """
    return np.repeat(np.asarray(y, dtype=float).reshape(1, -1), n, axis=0)


def _band_error(W, y, sub, wave, origin):
    """
    Relative GO error over the probe band at W, for one source position.

    Parameters
    ----------
    W : float
        Lowest frequency of the probe band (see :func:`_probe_band`).
    y : array_like
        The source position.
    sub : Images
        Its images (``n_src = 1``).
    wave : callable
        ``wave(ws, Ys)``, the wave-optics F at the pairs ``(ws[i], Ys[i])``.
    origin : None, "first_image" or float
        Time origin.

    Returns
    -------
    float
        ``max |F_wave - F_GO| / sum_j sqrt|mu_j|`` over the band.
    """
    lo, hi = (float(v[0]) for v in sub.delays())
    P = _probe_band(W, lo, hi)
    Fw = np.asarray(wave(P, _repeat(y, P.size)), dtype=complex).ravel()
    return float(np.max(np.abs(Fw - _F_images(P, sub, origin))) / sub.envelope()[0])


def _switch_frequency(wk, y, sub, wave, mode, w_switch, tol, origin, max_steps=12):
    """
    Switch frequency for one source position: GO for ``w >= w_s``.

    Parameters
    ----------
    wk : ndarray
        Requested frequencies (> 0) for this position.
    y : array_like
        The source position.
    sub : Images
        Its images (``n_src = 1``).
    wave : callable
        ``wave(ws, Ys)``, the wave-optics F at the pairs.
    mode : {"auto", "fixed", "only"}
        The switch mode.
    w_switch : float or None
        ``"fixed"``: the switch frequency (required). ``"auto"``: a lower
        bound for the first probe.
    tol : float
        Accepted relative error (see :func:`_band_error`).
    origin : None, "first_image" or float
        Time origin.
    max_steps : int, optional
        Number of probes in ``"auto"`` (plus up to 12 back-offs when the wave
        solver cannot reach a probe band). Default is 12.

    Returns
    -------
    w_s : float
        The switch frequency: 0 for ``"only"``, inf if GO is never used (no
        valid images, or the error stays above `tol` over the requested
        band).
    error : float or None
        The relative error at the switch, where it was measured.
    probes : list of tuple of (float, float)
        ``(W, error)`` of every probe.

    Raises
    ------
    ValueError
        If `mode` is ``"fixed"`` without `w_switch`, or wave optics cannot be
        computed even at the lowest probe.

    Warns
    -----
    UserWarning
        If there are no valid images (``"fixed"`` / ``"only"``), if GO exceeds
        `tol` at `w_switch` (``"fixed"``), or if the wave solver cannot reach
        the frequency where GO meets `tol` and the switch is made with a
        larger error (``"auto"``).

    Notes
    -----
    In ``"auto"`` the first probe is at ``10 / smallest delay``, kept within
    the requested band. Since the GO error falls roughly as ``1/w``, each
    failed probe jumps up by ``clip(1.2 error / tol, 1.5, 50)``. If the wave
    solver raises a size error (see :func:`_wave_too_large`), the probe backs
    off to the geometric mean of the last good probe and the limit.
    """
    if not sub.valid[0]:
        if mode in ("fixed", "only"):
            warnings.warn("geometric: no valid images for this source position (on a caustic / Einstein ring, or the image search failed?); "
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
    # first probe: not below the band, not above its top (two images with a tiny delay - e.g. a source
    # near a symmetry axis - would otherwise put it far above the requested frequencies)
    W = min(max(10.0 / d_lo if d_lo > 0 else 10.0, w_lo, float(w_switch or 0.0)), w_hi)
    probes, ok, cap = [], None, np.inf          # ok: last (W, error) that wave optics could compute
    for _ in range(max_steps + 12):
        try:
            e = _band_error(W, y, sub, wave, origin)
        except (ValueError, MemoryError) as err:
            if not _wave_too_large(err):
                raise
            cap = min(cap, W)                   # wave optics cannot reach this probe band: back off
            if ok is None:
                W *= 0.5
                continue
            if cap <= 1.1 * ok[0]:
                break
            W = float(np.sqrt(ok[0] * cap))
            continue
        probes.append((W, e))
        ok = (W, e)
        if e <= tol:
            return W, e, probes
        if W >= w_hi:
            return np.inf, None, probes         # wave optics over the whole band
        W = min(W * min(max(1.5, 1.2 * e / tol), 50.0), w_hi)          # error ~ 1/w: jump towards the switch
        if W >= cap:                            # do not jump past a known limit of the wave solver
            if cap <= 1.1 * ok[0]:
                break
            W = float(np.sqrt(ok[0] * cap))
    if ok is not None and np.isfinite(cap):
        warnings.warn(f"geometric: wave optics cannot reach w ~ {cap:.4g} for this lens (solver node / memory limit); "
                      f"switching to GO at w = {ok[0]:.4g}, where it differs from wave optics by {ok[1]:.2e} "
                      f"(> tol = {tol:.1e}) of the GO amplitude (the GO error falls roughly as 1/w above it)")
        return ok[0], ok[1], probes
    if ok is None and np.isfinite(cap):
        raise ValueError(f"geometric: wave optics could not be computed even at w ~ {W:.3g} for this lens")
    return np.inf, None, probes


def _wave_too_large(err):
    """
    Whether an error means the problem is too large for the wave solver.

    Parameters
    ----------
    err : Exception
        An error raised by the wave solver.

    Returns
    -------
    bool
        True for a :class:`MemoryError`, or an error whose message mentions
        ``max_nodes`` or ``real-plane nodes`` (the saddle-macro solver's node
        limit).
    """
    return isinstance(err, MemoryError) or ("max_nodes" in str(err) or "real-plane nodes" in str(err))


def _track_order(Y):
    """
    Order of source positions along their principal direction.

    Parameters
    ----------
    Y : ndarray, shape (N, 1) or (N, 2)
        Source positions, e.g. points along a microlensing track.

    Returns
    -------
    ndarray of int
        Indices sorting the positions: by y for 1D, by the projection on the
        first principal axis (SVD) for 2D; the identity if all positions are
        equal.
    """
    if Y.shape[1] == 1:
        return np.argsort(Y[:, 0], kind="stable")
    Z = Y - Y.mean(axis=0)
    if not np.any(Z):
        return np.arange(Y.shape[0])
    v = np.linalg.svd(Z, full_matrices=False)[2][0]
    return np.argsort(Z @ v, kind="stable")


def go_mask(w, Y, im, wave, tol, origin="first_image", n_probe=32, max_rounds=8, info=None, margin=0.5):
    """
    Where GO may replace wave optics at one frequency, along a track.

    At a probe position the error is ``max |F_wave - F_GO| / sum_j sqrt|mu_j|``
    over a band of frequencies ``[w, w + span]`` that covers a full beat of
    the images (``2 pi / smallest delay``, at most w): the error oscillates
    with w and y through the image delays, so its envelope decides, not one
    lucky phase. A probe passes if GO is valid there and the error is at most
    ``margin * tol``.

    Parameters
    ----------
    w : float
        Dimensionless frequency.
    Y : ndarray, shape (N, d)
        Source positions, taken as points along a track (ordered by
        :func:`_track_order`; 1D: by y).
    im : Images
        Their images.
    wave : callable
        ``wave(ws, Ys)``, the wave-optics F at the pairs ``(ws[i], Ys[i])``.
    tol : float
        Accepted relative error.
    origin : None, "first_image" or float, optional
        Time origin. Default is ``"first_image"``.
    n_probe : int, optional
        Number of probes spread along the track. Default is 32.
    max_rounds : int, optional
        Rounds of bisection between a passing and a failing probe.
        Default is 8.
    info : dict, optional
        If given, ``info["probes"]`` is extended with
        ``(position index, error)`` for every probe.
    margin : float, optional
        A probe passes with error ``<= margin * tol``. Default is 0.5.

    Returns
    -------
    ndarray of bool, shape (N,)
        True where GO is used, in the order of `Y`.

    Notes
    -----
    The probes are `n_probe` positions spread along the track, plus the
    position with the largest GO amplitude (nearest a caustic) and the one
    with the smallest ``w * delay``. A position uses GO only if the probes on
    both sides of it pass (conservative).
    """
    N = Y.shape[0]
    order = _track_order(Y)
    valid = im.valid[order]
    scale = im.envelope()[order]
    d_lo, _ = im.delays()
    d_lo = d_lo[order]
    status = {}

    def evaluate(pos_idx):
        """Probe the given positions (in track order) not probed yet, and record pass / fail."""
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
    """
    Source positions as a 2D array.

    Parameters
    ----------
    lens : solver1d potential or solver2d Lens
        The lens.
    Y : array_like
        Source positions.

    Returns
    -------
    ndarray
        Shape (N, 1) holding ``|y|`` for a ``solver1d`` lens, (N, 2) for a
        ``solver2d`` lens.
    """
    Y = np.asarray(Y, dtype=float)
    return np.abs(Y.reshape(-1, 1)) if _dim(lens) == 1 else Y.reshape(-1, 2)


def _images_of(lens, Y):
    """
    Images for source positions in the form of :func:`_as_positions`.

    Parameters
    ----------
    lens : solver1d potential or solver2d Lens
        The lens.
    Y : ndarray, shape (N, 1) or (N, 2)
        Source positions.

    Returns
    -------
    Images
        From :func:`_images_1d` for shape (N, 1), :func:`_images_2d` for
        (N, 2).
    """
    return _images_1d(lens, Y[:, 0]) if Y.shape[1] == 1 else _images_2d(lens, Y)


def positions_mask(w, Y, lens, wave, geometric="auto", w_switch=None, tol=1e-3, time_origin="first_image",
                   n_probe=32, max_rounds=8, min_phase=10.0, im=None, info=None):
    """
    Where GO replaces wave optics at one frequency, for many source positions.

    Parameters
    ----------
    w : float
        Dimensionless frequency.
    Y : array_like
        Source positions: (N,) or (N, 1) for a ``solver1d`` lens, (N, 2) for
        a ``solver2d`` lens.
    lens : solver1d potential or solver2d Lens
        The lens.
    wave : callable
        ``wave(ws, Ys)``, the wave-optics F at the pairs ``(ws[i], Ys[i])``.
    geometric : {None, "auto", "fixed", "only"} or bool, optional
        The switch mode (see :func:`_mode`):

        * ``"auto"`` (default): :func:`go_mask`, from probes of the wave
          solver; the positions are taken as points along a track. Nowhere
          below `w_switch`, if given.
        * ``"fixed"``: where GO is resolved (:meth:`Images.resolved`) if
          ``w >= w_switch``, with up to 5 spot checks against wave optics.
        * ``"only"``: where GO is resolved.
        * None: nowhere.
    w_switch : float, optional
        Switch frequency (required for ``"fixed"``).
    tol : float, optional
        Accepted relative error. Default is 1e-3.
    time_origin : None, "first_image" or float, optional
        Time origin. Default is ``"first_image"``.
    n_probe : int, optional
        ``"auto"``: number of probes along the track. Default is 32.
    max_rounds : int, optional
        ``"auto"``: rounds of bisection. Default is 8.
    min_phase : float, optional
        ``"fixed"`` / ``"only"``: smallest accepted ``w`` x smallest image delay.
        Default is 10.
    im : Images, optional
        The images of `Y`, if already computed.
    info : dict, optional
        If given, receives the probes (``info["probes"]``).

    Returns
    -------
    ndarray of bool, shape (N,)
        True where GO is used.

    Raises
    ------
    ValueError
        If `geometric` is invalid, or ``"fixed"`` without `w_switch`.

    Warns
    -----
    UserWarning
        ``"fixed"``: if a spot check exceeds `tol`.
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
    The switch itself: F with GO where it is accurate and wave optics elsewhere.

    Evaluates F at the pairs ``(w[i], Y[i])``. Call it through ``solver1d`` /
    ``solver2d`` (``amplification``, ``amplification_spectrum``,
    ``amplification_profile`` / ``amplification_map``) with
    ``geometric=...``; this function holds the logic once for both.

    The pairs are grouped as in the solvers. If there are no more distinct
    positions than distinct frequencies, a switch frequency is found per
    position (:func:`_switch_frequency`, a spectrum each); otherwise a set of
    positions per frequency (:func:`positions_mask`, a profile or map each).

    Parameters
    ----------
    w : array_like, shape (N,)
        Dimensionless frequencies (flattened). Pairs with ``w <= 0`` get
        ``F = 1``.
    Y : array_like
        Source positions: (N,) or (N, 1) for a ``solver1d`` lens, (N, 2) for
        a ``solver2d`` lens.
    lens : solver1d potential or solver2d Lens
        The lens.
    wave : callable
        ``wave(ws, Ys)``, the wave-optics F at the pairs ``(ws[i], Ys[i])``,
        with `Ys` shaped like `Y`: the solver.
    geometric : {None, "auto", "fixed", "only"} or bool, optional
        The switch mode; see the module docstring. Default is ``"auto"``.
    w_switch : float, optional
        The switch frequency (required for ``"fixed"``; a lower bound for
        ``"auto"``).
    tol : float, optional
        Accepted ``|F_wave - F_GO| / sum_j sqrt|mu_j|``. Default is 1e-3.
    blend : float, optional
        Width of a smooth blend above the switch frequency, as a fraction of
        it. Used only per source position (spectra). Default is 0 (a sharp
        switch).
    time_origin : None, "first_image" or float, optional
        Time origin. Default is ``"first_image"``.
    n_probe : int, optional
        Number of probes along a track (per-frequency grouping).
        Default is 32.
    max_rounds : int, optional
        Rounds of bisection along a track. Default is 8.
    min_phase : float, optional
        Smallest accepted ``w`` x smallest image delay, for ``"fixed"`` and
        ``"only"`` (per-frequency grouping). Default is 10.

    Returns
    -------
    F : ndarray of complex, shape (N,)
        The amplification factor.
    info : dict
        ``mode``; ``weight`` (GO weight per pair, 0 to 1); ``F_wave``
        (wave-optics values computed, NaN elsewhere); ``bound``
        (``tol * sum sqrt|mu|`` where GO is used: the accepted error);
        ``w_switch`` (dict: position index to switch frequency, or None for
        never) or ``masks`` (dict: frequency to the GO mask over the distinct
        positions); and ``probes``.

    See Also
    --------
    F_geometric : GO alone.
    positions_mask, go_mask : The per-frequency switch.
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
        if uy.shape[0] <= uw.size:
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