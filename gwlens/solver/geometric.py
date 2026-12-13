"""
Internal note:
The following things has to be changed:
1. Time origin chooser can be called from solver1d or solver1d or have a separate utils.py to avoid repetation.
2. The _dim() function calls the Potential() and Lens() class from solver1d and solver2d. These names are not compatible with the naming in the paper 
   and has to be changed.
3.

"""


import numpy as np
import warnings
from scipy.optimize import elementwise
from . import solver1d,solver2d



def mode(geometric):
    """
    Convert the geometric argument to a string mode.

    Parameters
    ----------
    geometric : bool or str
        The geometric argument to convert.
    
    Returns
    -------
    str or None
        The string mode corresponding to the geometric argument, or None if geometric is None or False.
    
    Raises
    ------
    ValueError
        If geometric is not None, False, True, or one of the accepted string values ('auto', 'fixed', 'only').
    """
    if geometric is None or geometric is False:
        return None
    if geometric is True:
        return "auto"

    gmode = str(geometric).strip().lower()

    if gmode in ("","none","off","false", "wave"):
        return None
    if gmode in ("auto","fixed","only"):
        return gmode
    raise ValueError(f"geometric must be None, 'auto', 'fixed' or 'only', not {geometric!r}")

def t_origin(time_origin):
    """
    Choosing the time-origin to choose the minimum of the time-delay to the arrival of the first image.
    
    Parameters
    ----------
    time_origin : bool or str
        The time origin to follow.
    
    Returns
    -------
    str or None
        The string mmode corresponding to the time-origin argument
    
    """
    if time_origin is None:
        return None
    if isinstance(time_origin, str):
        t = time_origin.strip().lower()
        if t in ("none", ""):
            return None
        if t == "first_image":
            return "first_image"
        return float(t)
    return float(time_origin)

def _dim(lens):

    """
    Choosing the dimensionality of the lens based on the solver1d.Potential classes

    Parameters
    ----------
    lens object

    Returns
    -------
    int
      1 or 2 based on the Potential Class
    """

    if hasattr(lens, "grad") and hasattr(lens, "singular"):
        return 2
    if hasattr(lens, "dpsi") and hasattr(lens, "real"):
        return 1
    raise TypeError("lens must be a solver1d potential or a solver2d Lens")

def _smoothstep(t):
    """
    A function to enable a smooth change switch to GO from WO.
    C2 step from 0 (t <= 0) to 1 (t >= 1).

    Parameters
    -----------
    t : array_like
        Input value(s) at which to evaluate the smoothstep function.
        Values below 0 are treated as 0, and values above 1 are
        treated as 1.
    
    Returns
    -------
    ndarray or scalar
        Smoothstep values in the interval [0, 1], with the same shape
        as the input.

    Notes
    -----
    The function is defined as

    .. math::

        f(t) = 6t^5 - 15t^4 + 10t^3

    for :math:`t \\in [0, 1]`, and extended constantly outside this
    interval.

    The resulting function is twice continuously differentiable (C2),
    making it suitable for smooth transitions and interpolation.

    """
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


class Images:

    """
    
    """

    def __init__(self,idx,x,td,mu,n,n_src):
        self.idx = idx
        self.x = x
        self.td = td
        self.mu = mu
        self.n = n
        self.n_src = n_src

        all_image_count = np.bincount(idx,minlength=n_src)
        bad_images = np.bincount(idx, weights=(~np.isfinite(mu)) | (~np.isfinite(T)), minlength=n_src) > 0
        self.image_count = all_image_count
        self.valid_images = (all_image_count>0) & ~bad_images

    def resolved(self, w, min_phase=10.0):
        """
        Valid and, for several images, w x (smallest delay between images) >= min_phase: near a caustic
        merging images have tiny delays and GO is meaningless there, whatever the mode.
        
        """
        lo, _ = self.delays()
        return self.valid_images & ((self.image_count == 1) | (float(w) * lo >= min_phase))
    
    def envelope(self):
        """sum_j sqrt|mu_j| per source position: the GO amplitude scale used for the tolerance."""
        return np.bincount(self.idx, weights=np.sqrt(np.abs(self.mu)), minlength=self.n_src)

    def t_first(self):
        t = np.full(self.n_src, np.inf)
        np.minimum.at(t, self.idx, self.T)
        return t

    def delays(self):
        """
        
        """

        lo = np.zeros(self.n_src)
        hi = np.zeros(self.n_src)
        order = np.lexsort((self.T, self.idx))
        idx = self.idx[order]
        T = self.T[order]
        same = idx[1:] == idx[:-1]

        d = np.diff(T)[same]
        di = idx[1:][same]

        if d.size:
            dd = np.where(d > 0, d, np.inf)
            m = np.full(self.n_src, np.inf)
            np.minimum.at(m, di, dd)
            lo = np.where(np.isfinite(m), m, 0.0)

        # Computing the minimum and maximum of the time-delay
        tmin = self.t_first()
        tmax = np.full(self.n_src, -np.inf)
        np.maximum.at(tmax, self.idx, self.T)
        hi = np.where(self.count > 1, tmax - tmin, 0.0)

        return lo,hi





    def subset(self, i):
        """The images of source position i as an Images object of one source."""
        k = np.nonzero(self.idx == i)[0]
        return Images(np.zeros(k.size, int), self.x[k], self.T[k], self.mu[k], self.n[k], 1)

    def of(self, i):
        """The images of source position i as a dict of arrays, earliest first."""
        k = np.nonzero(self.idx == i)[0]
        k = k[np.argsort(self.T[k])]
        typ = np.array([{0.0: "I (minimum)", 0.5: "II (saddle)", 1.0: "III (maximum)"}[float(v)] for v in self.n[k]])
        return dict(x=self.x[k], T=self.T[k], mu=self.mu[k], n=self.n[k], type=typ)


def _d2psi_1d(lens, r, h=1e-5):
    """
    Second derivative of the potential using central difference

    Parameters
    ----------
    lens : object
        Axisymmetric lens potential (a ``solver1d`` potential). It must have a
        method ``dpsi(r)`` that returns psi'(r) and accepts NumPy arrays.
    r : float or array_like
        Radius or radii where the derivative is computed. Must be nonzero.
    h : float, optional
        Relative step size: the absolute step is ``r * h``. Default is 1e-5.

    Returns
    -------
    float or ndarray
        psi''(r), with the same shape as `r`.

    See Also
    --------
    _images_1d : Uses this to compute the radial eigenvalue
        lambda_r = 1 - psi''(r) of the lens-map Jacobian at each image.

    Notes
    -----
    Returns NaN or inf at r = 0 (division by zero), and is inaccurate where
    psi' is not smooth on the scale ``r * h``, such as at a kink of the
    potential.
    """
    return (lens.dpsi(r * (1 + h)) - lens.dpsi(r * (1 - h))) / (2 * r * h)

def _images_1d(lens,ys,n_grid=1500,r_min=1e-9):
    """
    
    """
    ys = np.abs(np.asarray(ys,dtype=float)).ravel()
    ymax = float(ys.max()) if ys.size else 0.0

    r_max = 10.0*(1.0 +  ymax)

    for _ in range(6):
        r = np.geomspace(r_min,r_max,n_grid)
        with np.errstate(all="ignore"):
            g = r - lens.dpsi(r)

        if np.isfinite(g[-1]) and g[-1] > ymax and g[-1] > g[-2]:
            break
        r_max =* 10.0
    else:
        warnings.warn("geometric: r - psi'(r) does not exceed y at large r (an external convergence >= 1?); "
                      "images beyond r = %.3g are not searched" % r_max)
    g = np.where(np.isfinite(g), g, np.nan)

    I, X, Tl, MU, NM = [], [], [], [], []
    step = max(1,2000000 // n_grid)

    for side in (1.0,-1.0):
        for a in range(0, ys.size, step):
            yc = ys[a:a + step]


def _hessian_2d(lens, x1, x2, h):

    """
    Hessian of psi by central differences of the (complex-step, exact) gradient.
    The Hessian is computed over the gradient in the lens class in solver2d by using 
    central difference.
    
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
    if S.shape[0] == 0:
        return np.full(np.shape(x1), np.inf)
    d = np.full(np.shape(x1), np.inf)
    for p in S:
        d = np.minimum(d, np.hypot(x1 - p[0], x2 - p[1]))
    return d

def newton_2d(lens, S, x1,x2,y1,y2,iters=60):
    """
    2D Newton method for solving the lens equation for Non-Axially symmetric lens models.
    There are few additional safety checks done here

    1. Step Capping
    2. Backtracking
    3. Freezing

    Parameters
    ----------

    
    """
    x1= np.array(x1,float)
    x2 = np.array(x2, float)

    with np.errstate(all ="ignore"):
        for _ in range(iters):
            g1,g2 = lens.grad(x1,x2)
            F1= x1 - y1 - g1
            F2 = x2 - y2 - g2

            res = np.hypot(F1,F2)
            done = ~np.isfinite(res) | (res <= 1e-12 * (1 + np.hypot(x1, x2)))

            if np.all(done):
                break
            ds = _dist_singular(S, x1, x2)
            h = 1e-6 * np.clip(ds, 1e-8, 1.0)

            hxx, hxy, hyy = _hessian_2d(lens, x1, x2, h)
            a, b, d = 1 - hxx, -hxy, 1 - hyy

            det = a * d - b * b
            s1 = -(d * F1 - b * F2) / det
            s2 = -(-b * F1 + a * F2) / det

            sn = np.hypot(s1, s2)
            # do not jump over a singular point
            cap = np.where(np.isfinite(ds), 0.5 * ds, np.inf) 
            
            
            fac = np.where(sn > cap, cap / np.where(sn > 0, sn, 1), 1.0)
            fac = np.where(np.isfinite(sn), fac, 0.0)
            fac = np.where(done, 0.0, fac)

            # Backtracking
            for _ in range(12):                                        
                n1, n2 = x1 + fac * s1, x2 + fac * s2
                q1, q2 = lens.grad(n1, n2)
                rn = np.hypot(n1 - y1 - q1, n2 - y2 - q2)
                bad = ~(rn < res) & (fac > 0)
                if not bad.any():
                    break
                fac = np.where(bad, 0.5 * fac, fac)
            x1 = np.where(fac > 0, x1 + fac * s1, x1)
            x2 = np.where(fac > 0, x2 + fac * s2, x2)
        g1, g2 = lens.grad(x1, x2)
        res = np.hypot(x1 - y1 - g1, x2 - y2 - g2)
    conv = np.isfinite(res) & (res <= 1e-9 * (1 + np.hypot(x1, x2))) & (_dist_singular(S, x1, x2) > 1e-10)
    return x1, x2, conv





def _local_minima(Q, periodic_axis1=False):
    """Mask of local minima (8 neighbours) of Q, shape (B, n1, n2); edges in axis 1 periodic if asked."""
    if periodic_axis1:
        Q = np.concatenate([Q[:, :, -1:], Q, Q[:, :, :1]], axis=2)
    C = Q[:, 1:-1, 1:-1]
    m = np.isfinite(C)
    n1, n2 = Q.shape[1], Q.shape[2]
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                m &= C <= Q[:, 1 + di:n1 - 1 + di, 1 + dj:n2 - 1 + dj]
    return m


def _macro_matrix(lens):
    if hasattr(lens, "macro_split") and any(t is not None for t in lens._shear_list()):
        _, k, g1, g2 = lens.macro_split()
        return np.array([[1 - k - g1, -g2], [-g2, 1 - k + g1]])
    return np.eye(2)
