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





