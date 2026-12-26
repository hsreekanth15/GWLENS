import math
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.special import roots_laguerre, roots_legendre

try:
    import finufft
except ImportError:                                   
    finufft = None
try:                                                 
    from . import geometric as _go
except ImportError:                                  
    import geometric as _go

_PHI = math.pi / 6       # rotation angle of the outer coordinates (pi/4 leaves a ridge in the corners of saddles)
_LAG_FAC = 0.18          # Laguerre scale / decay length of exp(i w T) on the rotated path
_N_CHEB = 24             # Chebyshev points in w per octave band for the damping exp(-w Im T) (outer sum)
_CHEB_X = np.cos(np.pi * (np.arange(_N_CHEB) + 0.5) / _N_CHEB)
_CHEB_DCT = (2.0 / _N_CHEB) * np.cos(np.outer(np.pi * (np.arange(_N_CHEB) + 0.5) / _N_CHEB, np.arange(_N_CHEB)))
_CHEB_DCT[:, 0] *= 0.5                  # values at _CHEB_X -> Chebyshev coefficients (DCT-II)


def _smooth_step(t):
    """
    C-infinity step: 1 for t <= 0.5, 0 for t >= 1.
    """
    t = np.asarray(t, dtype=float)
    u = np.clip((t - 0.5) / 0.5, 0.0, 1.0)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        a = np.where(u < 1, np.exp(-1.0 / np.maximum(1 - u, 1e-300)), 0.0)
        b = np.where(u > 0, np.exp(-1.0 / np.maximum(u, 1e-300)), 0.0)
        out = a / (a + b)
    return np.where(u <= 0, 1.0, np.where(u >= 1, 0.0, out))


def _gl_on_edges(edges, n):
    """
    Gauss-Legendre nodes and weights, n per panel, on panels with the given edges.
    """
    x, w = roots_legendre(n)
    a, b = np.asarray(edges[:-1])[:, None], np.asarray(edges[1:])[:, None]
    return (0.5 * (a + b) + 0.5 * (b - a) * x).ravel(), (0.5 * (b - a) * w).ravel()


def _gl_panels(lo, hi, h, n):
    """
    Composite Gauss-Legendre nodes and weights on [lo, hi] with panels of width <= h.
    The roots and weights are necessary for solving the head part of the integral.
    See the methodology paper section III for more details.
    """
    m = max(1, int(math.ceil((hi - lo) / h)))
    x, w = roots_legendre(n)
    edges = np.linspace(lo, hi, m + 1)
    a, b = edges[:-1, None], edges[1:, None]
    return (0.5 * (a + b) + 0.5 * (b - a) * x).ravel(), (0.5 * (b - a) * w).ravel()


class MacroSolver2D:
    """
    micro        solver2d Lens of the localized part (solver2d.point_mass, sis, cis, nfw, sums of them, a
                 custom analytic Lens), or None. Its potential may grow at most linearly far away (no sheet
                 or shear in it: give those as kappa, gamma1, gamma2)
    y            source position (y1, y2)
    kappa, gamma1, gamma2   macro convergence and shear (solver2d.external_shear convention)
    wmax         largest frequency (sets the real-plane resolution); larger w raise an error
    n_gl         Gauss-Legendre nodes per panel;  phase_per_panel: w_max x (phase change per unit length)
                 x (panel width) allowed per panel (smaller = more accurate)
    n_lag        Gauss-Laguerre nodes on the rotated coordinates
    patch_max    largest radius of the polar patch around a singular point
    margin       minimum distance from the box edge to the macro image and to the singular points
    dense_max    octave bands of w with at most this many frequencies are summed directly outside the box
                 (more: Chebyshev expansion in w + one batched NUFFT, see _outer_sum)
    y_radius     radius of the source region around y (0: one source position). One solver then serves
                 every source position |y' - y| <= y_radius: the box holds the macro images of all of them
    time_origin  None (default here): T as it stands. 'first_image': F is multiplied by exp(-i w T_1(y)),
                 T_1 = first_image_delay(y), the earliest arrival among ALL images (stationary points of T:
                 minima, saddles, maxima); with a saddle or maximum macro image T has no global minimum.
                 A number t0: F is multiplied by exp(-i w t0).

    """

    def __init__(self, micro, y, kappa=0.0, gamma1=0.0, gamma2=0.0, wmax=100.0, n_gl=24,
                 phase_per_panel=10.0, n_lag=56, patch_max=0.5, margin=1.0, nufft_eps=1e-13,
                 max_nodes=4e7, dense_max=32, y_radius=0.0, time_origin=None, build=True):
        
        self.micro = micro

        #Dimensionless source position in the 2D plane
        self.y = np.array([float(y[0]), float(y[1])])
        # source region: every |y' - y| <= y_radius is served by this solver (centre: self.y)
        self.Yr = float(y_radius)
        self.time_origin = time_origin
        self._tmincache, self._lens = {}, None

        #Convergence and Shear components which defines the Macropotential
        self.kappa = float(kappa)
        self.gamma1  = float(gamma1)
        self.gamma2 = float(gamma2)

        self.wmax = float(wmax)
        self.n_gl, self.ppp, self.n_lag = int(n_gl), float(phase_per_panel), int(n_lag)
        self.nufft_eps = float(nufft_eps)
        self.dense_max = int(dense_max)      # bands with at most this many frequencies: direct outer sum

        # Below quantities are in the shear frame
        # In shear frame the Jacobian Matric A_{ij} is diagonal havings its Eingenvalues 
        # lam1 = 1-kappa+gamma and lam2 = 1-kappa-gamma
        # shear frame is obatined by a rotation: x = Rot u, T = lam1 u1^2/2 + lam2 u2^2/2 - yt.u + |y|^2/2 - psi_micro(Rot u)
        # In shear frame the shear components are defined by the magnitude of the shear and the angle between shear

        #Shear magnitude
        g = math.hypot(self.gamma1, self.gamma2)
        #Shear angle
        ang = 0.5 * math.atan2(self.gamma2, self.gamma1)
        #Rotation matrix
        self.rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        #Eingenvalue of the diagonalized Jacobian
        self.lam = np.array([1 - self.kappa - g, 1 - self.kappa + g])
        #Capping the lower-value which gives an unusual high magnification when we are close to Caustics
        # Note the magnification is inverse of the determinant .
        if np.min(np.abs(self.lam)) < 1e-10:
            raise ValueError(f"lambda = {self.lam}: the macro image is on a critical curve (infinite magnification)")

        #Identifying the sign of the Eigen values, which tell us the info about the natue of the image
        self.sig = np.sign(self.lam)

        # Source poisiton in the shear frame (obtained by rotating)
        self.yt = self.rot.T @ self.y
        # The image position (simplified in this frame)
        self.ustar = self.yt / self.lam
        n_morse = 0.0 if self.lam[0] > 0 else (1.0 if self.lam[1] < 0 else 0.5)
        # A dictionary containing the Morse Factor, magnification, Fermat potential, Rotation back to the original lens plane
        self.macro = dict(type={0.0: 1, 0.5: 2, 1.0: 3}[n_morse], n=n_morse, mu=float(1 / (self.lam[0] * self.lam[1])),
                          T=float(0.5 * self.y @ self.y - 0.5 * np.sum(self.yt ** 2 / self.lam)),
                          x=tuple(self.rot @ self.ustar), lam=tuple(self.lam))

        #  micro lens: singular points (u frame), far-field mass and slope
        #  warns if psi is not analytic (rotated paths invalid)
        if micro is not None:
            if not getattr(micro, "_checked", True):     
                micro.check_analytic()
            #Singular points of the microlenses
            sing = np.array(micro.singular, dtype=float).reshape(-1, 2)
            # Rotation of those points to the shear frame
            self.sing = sing @ self.rot        
            #Chooseing a lens center            
            c0 = sing.mean(axis=0) if sing.size else np.zeros(2)
            th = np.linspace(0, 2 * np.pi, 128, endpoint=False)
            Rf = 1e4
            g1, g2 = micro.grad(c0[0] + Rf * np.cos(th), c0[1] + Rf * np.sin(th))
            self.M = float(np.max(np.abs(Rf * (np.cos(th) * g1 + np.sin(th) * g2))))
            self.G_inf = float(np.max(np.hypot(g1, g2)))
        else:
            self.sing = np.zeros((0, 2))
            self.M = self.G_inf = 0.0

        #box: macro image + singular points + margin D_i, large enough that, on the rotated paths,
        # the macro slope |lam_i| D_i beats the pull of the micro lens there:
        #     |lam_i| D_i >= max(2 G_box, 3 G_far),
        # G_box = max |grad psi_micro| on the box boundary (and a 2x copy), G_far the same on a 4x copy.
        # Point mass: G_box = M/D, so D = sqrt(2M/|lam|); SIS/CIS: G -> psi0, so D = 3 psi0/|lam|;
        # NFW: G ~ ln(D)/D.
        pts = self._pts()
        D = np.full(2, float(margin))
        if micro is not None:
            lam = np.abs(self.lam)
            for _ in range(400):                      # grow D by 5% on each axis that fails, so the box
                G_box, G_far = self._grad_bound(pts.min(axis=0) - D, pts.max(axis=0) + D)   # ends near
                need = np.maximum(2 * G_box, 3 * G_far) / lam                               # the smallest
                if np.all(D >= need):                                                        # valid size
                    break
                D = np.where(D < need, 1.05 * D, D)
            else:
                raise RuntimeError("could not find a box on whose boundary the macro model dominates the micro lens")
        self.lo, self.hi = pts.min(axis=0) - D, pts.max(axis=0) + D

        # ---- patches around singular points (disjoint, inside the box)
        self.patches = []
        for k, s in enumerate(self.sing):
            d_other = [np.hypot(*(s - q)) for j, q in enumerate(self.sing) if j != k]
            d_edge = min(s[0] - self.lo[0], self.hi[0] - s[0], s[1] - self.lo[1], self.hi[1] - s[1])
            rho = min(float(patch_max), 0.45 * min(d_other) if d_other else np.inf, 0.45 * d_edge)
            self.patches.append((s, rho))
        self._bandcache = {}
        self.info = dict(box=(tuple(self.lo), tuple(self.hi)), patches=[(tuple(s), r) for s, r in self.patches],
                         route=f"MacroSolver2D (Type {self.macro['type']} macro image)")
        if build:                       # build=False: geometry only (box, macro image, first_image_delay)
            self._build_real_plane(max_nodes)

    def _pts(self):
        """Points the box must contain (u frame): the singular points and the macro image u* = yt/lam of
        every source in the region (the corners of the rectangle they fill)."""
        h = self.Yr / np.abs(self.lam)
        corners = self.ustar[None, :] + np.array([[a, b] for a in (-1, 1) for b in (-1, 1)]) * h[None, :]
        return np.vstack([corners, self.sing])

    def _grad_bound(self, lo, hi, n=64):
        """(G_box, G_far), one value per axis i: max |grad psi_micro| on the two box edges u_i = lo_i, hi_i
        (where the strips of axis i start) and on the edges of a copy of the box 2x as large (G_box), and on
        the edges of a copy 4x as large (G_far: catches a gradient that does not fall off, e.g. SIS/CIS)."""
        c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
        t = np.linspace(-1, 1, n)
        G = np.zeros((3, 2))
        for j, f in enumerate((1.0, 2.0, 4.0)):
            for i in (0, 1):
                o = 1 - i
                other = c[o] + f * h[o] * t
                for e in (c[i] - f * h[i], c[i] + f * h[i]):
                    u = [None, None]
                    u[i], u[o] = np.full(n, e), other
                    x1 = self.rot[0, 0] * u[0] + self.rot[0, 1] * u[1]
                    x2 = self.rot[1, 0] * u[0] + self.rot[1, 1] * u[1]
                    with np.errstate(all="ignore"):
                        g1, g2 = self.micro.grad(x1, x2)
                    G[j, i] = max(G[j, i], float(np.nanmax(np.hypot(g1, g2))))
        return np.maximum(G[0], G[1]), G[2]

    # Time delay in the u frame
    def T(self, u1, u2):
        """Time delay at (u1, u2) in the shear frame (complex arguments allowed: analytic continuation)."""
        r = self.rot
        val = (0.5 * self.lam[0] * u1 * u1 + 0.5 * self.lam[1] * u2 * u2 - self.yt[0] * u1 - self.yt[1] * u2
               + 0.5 * float(self.y @ self.y))
        if self.micro is not None:
            with np.errstate(all="ignore"):
                val = val - self.micro.psi(r[0, 0] * u1 + r[0, 1] * u2, r[1, 0] * u1 + r[1, 1] * u2)
        return val

    def _dT(self, u1, u2, axis, h=1e-20):
        """dT/du_axis at real points (complex step)."""
        if axis == 0:
            return np.imag(self.T(u1 + 1j * h, u2 + 0j)) / h
        return np.imag(self.T(u1 + 0j, u2 + 1j * h)) / h

    def _chi(self, u1, u2):
        out = np.zeros(np.broadcast(u1, u2).shape)
        for s, rho in self.patches:
            out = out + _smooth_step(np.hypot(u1 - s[0], u2 - s[1]) / rho)
        return out

    # real plane: box and patches
    def _build_real_plane(self, max_nodes):
        lo, hi = self.lo, self.hi
        self._prof = [None, None]
        g = [np.linspace(lo[i], hi[i], 513) for i in range(2)]
        U1, U2 = np.meshgrid(g[0], g[1], indexing="ij")
        far = np.ones(U1.shape, dtype=bool)
        for s, rho in self.patches:
            far &= np.hypot(U1 - s[0], U2 - s[1]) > 0.5 * rho
        nodes = []
        for i in range(2):
            # panel width from the largest |dT/du_i| across the box at each u_i (non-uniform panels)
            d = np.where(far, np.abs(self._dT(U1, U2, i)) + self.Yr, 0.0)     # + Yr: any y in the region
            prof = maximum_filter1d(d.max(axis=1 - i), size=7, mode="nearest")
            self._prof[i] = (g[i], prof)
            hloc = self.ppp / (self.wmax * np.maximum(prof, 1e-3))
            for s, rho in self.patches:                    # resolve the partition of unity
                hloc = np.where(np.abs(g[i] - s[i]) <= 1.05 * rho, np.minimum(hloc, rho / 3), hloc)
            hloc = np.minimum(hloc, (hi[i] - lo[i]) / 4)
            N = np.concatenate([[0.0], np.cumsum(0.5 * (1 / hloc[1:] + 1 / hloc[:-1]) * np.diff(g[i]))])
            if not np.isfinite(N[-1]) or N[-1] * self.n_gl > max_nodes:
                raise ValueError(
                    f"the box is {hi[i] - lo[i]:.3g} wide along u{i + 1} and needs ~{N[-1] * self.n_gl:.1e} nodes "
                    f"there alone for wmax = {self.wmax:g} (|dT/du{i + 1}| up to {np.nanmax(prof):.2g}; macro "
                    f"lambda = ({float(self.lam[0]):.4g}, {float(self.lam[1]):.4g})). The micro lens dominates the macro model over a large "
                    "region, so exp(i w T) oscillates too often across it: e.g. an NFW with small k = xi0/r_s "
                    "(psi0 = 4 kappa_s/k^2), whose inner cusp acts like an extra convergence ~2 kappa_s ln(1/(k x)). "
                    "Lower wmax, or treat the halo as part of the macro model.")
            edges = np.interp(np.linspace(0, N[-1], int(math.ceil(N[-1])) + 1), N, g[i])
            nodes.append(_gl_on_edges(edges, self.n_gl))
        (x1, w1), (x2, w2) = nodes
        if x1.size * x2.size > max_nodes:
            raise ValueError(f"{x1.size} x {x2.size} real-plane nodes for wmax = {self.wmax:g}: lower wmax "
                             "or raise max_nodes")
        self.edge_nodes = [(x1, w1), (x2, w2)]
        Ts, Ws, P1s, P2s = [], [], [], []
        for a in range(0, x1.size, max(1, int(2e6 // x2.size))):           # box, in chunks of rows
            b = min(x1.size, a + max(1, int(2e6 // x2.size)))
            U1, U2 = np.meshgrid(x1[a:b], x2, indexing="ij")
            W = np.outer(w1[a:b], w2) * (1 - self._chi(U1, U2))
            keep = W != 0
            Ts.append(np.real(self.T(U1[keep], U2[keep])))
            Ws.append(W[keep])
            P1s.append(U1[keep]); P2s.append(U2[keep])
        for s, rho in self.patches:                                         # polar patches in log r
            V = 20.0
            vs = np.linspace(math.log(rho) - V, math.log(rho), 200)
            th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
            Vv, Th = np.meshgrid(vs, th, indexing="ij")
            Rr = np.exp(Vv)
            P1, P2 = s[0] + Rr * np.cos(Th), s[1] + Rr * np.sin(Th)
            d1, d2 = self._dT(P1, P2, 0), self._dT(P1, P2, 1)
            A = np.max(np.abs(Rr * (np.cos(Th) * d1 + np.sin(Th) * d2))) + rho * self.Yr     # |dT/dv|
            B = np.max(np.abs(Rr * (-np.sin(Th) * d1 + np.cos(Th) * d2))) + rho * self.Yr    # |dT/dtheta|
            hv = min(self.ppp / (self.wmax * max(A, 1e-3)), math.log(2) / 3)
            v, wv = _gl_panels(math.log(rho) - V, math.log(rho), hv, self.n_gl)
            nth = int(2 * math.ceil((2.5 * self.wmax * B + 48) / 2))
            th = np.arange(nth) * (2 * np.pi / nth)
            Vv, Th = np.meshgrid(v, th, indexing="ij")
            Rr = np.exp(Vv)
            W = (wv[:, None] * Rr * Rr * (2 * np.pi / nth)) * _smooth_step(Rr / rho)
            P1, P2 = s[0] + Rr * np.cos(Th), s[1] + Rr * np.sin(Th)
            Ts.append(np.real(self.T(P1, P2)).ravel())
            Ws.append(W.ravel())
            P1s.append(P1.ravel()); P2s.append(P2.ravel())
        self._Tr = np.concatenate(Ts)
        self._Wr = np.concatenate(Ws).astype(complex)
        self._U1r, self._U2r = np.concatenate(P1s), np.concatenate(P2s)
        self.info.update(n_real_nodes=int(self._Tr.size), n_edge=(x1.size, x2.size))

    #other source positions
    # T(u; y') = T(u; y) - dyt . u + dc   with  dyt = Rot^T (y' - y),  dc = (|y'|^2 - |y|^2) / 2
    def _shift(self, y):
        y = np.asarray(y, dtype=float)
        if np.hypot(*(y - self.y)) > self.Yr * (1 + 1e-9) + 1e-12:
            raise ValueError(f"source position {tuple(y)} is outside the region |y - {tuple(self.y)}| <= {self.Yr:g} "
                             "of this solver (use y_radius)")
        return self.rot.T @ (y - self.y), 0.5 * float(y @ y - self.y @ self.y)

    def _real_sum(self, ws, y=None):
        if y is None:
            T = self._Tr
        else:
            dyt, dc = self._shift(y)
            T = self._Tr - dyt[0] * self._U1r - dyt[1] * self._U2r + dc
        if finufft is not None and ws.size > 8:
            return finufft.nufft1d3(T, self._Wr, ws, isign=1, eps=self.nufft_eps)
        out = np.empty(ws.size, dtype=complex)
        for i, w in enumerate(ws):
            out[i] = np.sum(self._Wr * np.exp(1j * w * T))
        return out

    # rotated strips and corners
    def _edges(self):
        """(axis, side, edge value) of the four box edges."""
        return [(i, sd, self.hi[i] if sd > 0 else self.lo[i]) for i in (0, 1) for sd in (1, -1)]

    def _rule(self, w):
        """1D rule (s >= 0, weights) on the rotated coordinate of each (axis, side) for frequencies in
        [w, 2 w]: Gauss-Legendre on [0, S] (resolves the micro lens near the box edge, where the
        integrand varies on the scale of the distance d to it) and Gauss-Laguerre beyond S, scaled to the
        decay of exp(i w T) (slope at the edge, curvature lambda)."""
        t, wl = roots_laguerre(self.n_lag)
        wl = wl * np.exp(t)
        xg, wg = roots_legendre(self.n_gl)
        pts = self._pts()
        out = {}
        for i, sd, E in self._edges():
            xo, _ = self.edge_nodes[1 - i]
            u = (np.full(xo.shape, E), xo) if i == 0 else (xo, np.full(xo.shape, E))
            slope = np.min(sd * self.sig[i] * self._dT(u[0], u[1], i)) - self.Yr   # worst y in the region
            if slope <= 0:
                raise RuntimeError("the micro lens is too strong for the box (exp(i w T) would grow on the rotated "
                                   "path); increase margin")
            beta = w * math.sin(_PHI) * slope
            gam = w * abs(self.lam[i]) * math.sin(2 * _PHI) / 2
            scale = 1.0 / (beta + math.sqrt(gam))
            d = float(np.min(sd * (E - pts[:, i])))
            S = min(4 * d, 4 * scale) if self.micro is not None else 0.0
            sg = np.concatenate([0.25 * S * (xg + 1), 0.25 * S * (xg + 3)])           # two GL panels on [0, S]
            cg = np.concatenate([0.25 * S * wg, 0.25 * S * wg])
            sl = S + _LAG_FAC * scale * t
            cl = _LAG_FAC * scale * wl
            out[(i, sd)] = (np.concatenate([sg, sl]), np.concatenate([cg, cl]))
        return out

    def _edge_nodes_for(self, w_top):
        """Nodes along each box edge for frequencies up to w_top: the box panels are sized for wmax, but the
        strips of a lower band only need panels for w_top (phase w dT/du_o per panel <= phase_per_panel),
        and no finer than the distance d of the singular points from the box edges (the scale on which
        the micro lens varies along an edge). Saves 2-4x outer nodes in the low bands."""
        if w_top >= self.wmax:
            return self.edge_nodes
        pts = self._pts()
        d = float(np.min(np.minimum(pts - self.lo, self.hi - pts)))
        out = []
        for i in range(2):
            g, prof = self._prof[i]
            hloc = self.ppp / (w_top * np.maximum(prof, 1e-3))
            hloc = np.minimum(hloc, min((self.hi[i] - self.lo[i]) / 4, d))
            N = np.concatenate([[0.0], np.cumsum(0.5 * (1 / hloc[1:] + 1 / hloc[:-1]) * np.diff(g))])
            edges = np.interp(np.linspace(0, N[-1], int(math.ceil(N[-1])) + 1), N, g)
            out.append(_gl_on_edges(edges, self.n_gl))
        return out

    def _band_nodes(self, w_lo):
        """Complex time delays and weights of the strips and corners, for frequencies in [w_lo, 2 w_lo]."""
        key = round(math.log2(w_lo), 12)
        if key in self._bandcache:
            return self._bandcache[key]
        rule = self._rule(w_lo)
        edge_nodes = self._edge_nodes_for(2 * w_lo)
        Ts, Cs, Z1s, Z2s = [], [], [], []
        for i, sd, E in self._edges():                                       # strips
            xo, wo = edge_nodes[1 - i]
            ph = np.exp(1j * self.sig[i] * _PHI)
            sn, cn = rule[(i, sd)]
            z = E + sd * ph * sn                                               # rotated coordinate
            if i == 0:
                Z1, Z2 = np.meshgrid(z, xo, indexing="ij")
            else:
                Z2, Z1 = np.meshgrid(z, xo, indexing="ij")
            Ts.append(self.T(Z1, Z2).ravel())
            Cs.append((ph * np.outer(cn, wo)).ravel())
            Z1s.append(Z1.ravel()); Z2s.append(Z2.ravel())
        for s1 in (1, -1):                                                   # corners
            for s2 in (1, -1):
                E1 = self.hi[0] if s1 > 0 else self.lo[0]
                E2 = self.hi[1] if s2 > 0 else self.lo[1]
                p1, p2 = np.exp(1j * self.sig[0] * _PHI), np.exp(1j * self.sig[1] * _PHI)
                (sa, ca), (sb, cb) = rule[(0, s1)], rule[(1, s2)]
                Z1, Z2 = np.meshgrid(E1 + s1 * p1 * sa, E2 + s2 * p2 * sb, indexing="ij")
                Ts.append(self.T(Z1, Z2).ravel())
                Cs.append((p1 * p2 * np.outer(ca, cb)).ravel())
                Z1s.append(Z1.ravel()); Z2s.append(Z2.ravel())
        out = (np.concatenate(Ts), np.concatenate(Cs), np.concatenate(Z1s), np.concatenate(Z2s))
        if len(self._bandcache) > 32:
            self._bandcache.clear()
        self._bandcache[key] = out
        return out

    def _band_T(self, b, y):
        """(T, C) of octave band b for source position y (None: the centre)."""
        T, C, Z1, Z2 = self._band_nodes(2.0 ** b)
        if y is not None:
            dyt, dc = self._shift(y)
            T = T - dyt[0] * Z1 - dyt[1] * Z2 + dc
        return T, C

    def _outer_sum(self, ws, y=None):
        """Sum_j C_j exp(i w T_j) over the strip and corner nodes (complex T_j = a_j + i b_j, b_j >= 0), per
        octave band [2^k, 2^(k+1)).

        Nodes whose weight is negligible for every w in the band, |C_j| exp(-w_lo b_j) < 1e-18 sum, are
        dropped first. With few frequencies in a band the sum is done directly. Otherwise the damping is
        expanded in Chebyshev polynomials of tau = (w - w_c) / h on the band's frequency range
        (coefficients by a DCT of exp(-b w) at 24 Chebyshev points),
            S(w) = sum_m T_m(tau) sum_j [C_j c_m(b_j)] exp(i w a_j),
        so the band costs one batched type-3 NUFFT with n_cheb (~20) strength vectors instead of
        (number of frequencies) x (number of nodes) complex exponentials."""
        out = np.zeros(ws.size, dtype=complex)
        band = np.floor(np.log2(ws)).astype(int)
        for b in np.unique(band):
            sel = np.nonzero(band == b)[0]
            wb = ws[sel]
            T, C = self._band_T(b, y)
            a, bi = T.real, np.maximum(T.imag, 0.0)
            w_lo, w_hi = float(wb.min()), float(wb.max())
            mag = np.abs(C) * np.exp(-w_lo * bi)
            keep = mag > 1e-18 * mag.sum()
            a, bi, C, mag = a[keep], bi[keep], C[keep], mag[keep]
            if finufft is None or sel.size <= self.dense_max:
                for k in range(0, sel.size, 8):
                    idx = slice(k, k + 8)
                    E = np.exp(1j * wb[idx, None] * a[None, :] - wb[idx, None] * bi[None, :])
                    out[sel[idx]] = E @ C
                continue
            h, wc = 0.5 * (w_hi - w_lo), 0.5 * (w_hi + w_lo)
            # Chebyshev coefficients of exp(-b_j w) on the band from its values at _N_CHEB Chebyshev points
            # (a DCT; ~1e-17 aliasing for b h <~ 20, beyond which the node is negligible anyway)
            Ek = np.exp(-np.outer(bi, wc + h * _CHEB_X))                       # (N, n)
            coef = (Ek @ _CHEB_DCT) * C[:, None]                                # (N, n), column m = c_m
            big = np.nonzero(np.max(np.abs(coef), axis=0) >= 1e-17 * mag.sum())[0]
            nc = max(4, int(big.max()) + 1 if big.size else 4)                 # drop negligible terms
            Cm = np.ascontiguousarray(coef[:, :nc].T)
            R = finufft.nufft1d3(a, Cm, wb, isign=1, eps=self.nufft_eps)            # (n_cheb, n_w)
            V = np.polynomial.chebyshev.chebvander((wb - wc) / h, Cm.shape[0] - 1)  # (n_w, n_cheb)
            out[sel] = np.einsum("wm,mw->w", V, np.atleast_2d(R))
        return out

    #  public
    def macro_F(self, ws):
        """F of the macro model alone: sqrt|mu| exp(-i pi n) exp(i w T_macro)."""
        ws = np.asarray(ws, dtype=float)
        m = self.macro
        return math.sqrt(abs(m["mu"])) * np.exp(-1j * math.pi * m["n"]) * np.exp(1j * ws * m["T"])

    def _check_w(self, ws):
        if np.any(ws > self.wmax * (1 + 1e-12)):
            raise ValueError(f"w up to {ws.max():g} but the solver was built for wmax = {self.wmax:g}")

    def _origin(self, ws, ys):
        """exp(-i w t0(y)) for the time origin; ws (..., 1) or scalar, ys (..., 2)."""
        if self.time_origin is None:
            return 1.0
        t0 = self.first_image_delay(ys) if self.time_origin == "first_image" else float(self.time_origin)
        return np.exp(-1j * ws * t0)

    def spectrum(self, ws, y=None):
        """F(w) (solver2d convention) at frequencies ws for one source position y (default: the centre;
        any y within y_radius of it). 0 < w <= wmax; w = 0 gives the macro value."""
        ws = np.atleast_1d(np.asarray(ws, dtype=float))
        self._check_w(ws)
        yv = self.y if y is None else np.asarray(y, dtype=float)
        if y is not None:
            self._shift(yv)                                      # raises if outside the region
        F = self.macro_F(np.zeros(ws.size))
        pos = ws > 0
        if pos.any():
            wp = ws[pos]
            S = self._real_sum(wp, y) + self._outer_sum(wp, y)
            F[pos] = wp / (2j * np.pi) * S
        return F * self._origin(ws, yv)

    def map(self, w, y1, y2):
        """F at one frequency w for many source positions (y1, y2 arrays of one shape, all within
        y_radius of the centre). Box and patches: one 2D type-3 NUFFT over the source positions; strips
        and corners: summed for each position (their nodes are complex)."""
        w = float(w)
        self._check_w(np.array([w]))
        y1, y2 = np.broadcast_arrays(np.asarray(y1, dtype=float), np.asarray(y2, dtype=float))
        shape = y1.shape
        Y = np.stack([y1.ravel(), y2.ravel()], axis=1)
        for yk in (Y[np.argmax(np.hypot(*(Y - self.y).T))],) if Y.size else ():
            self._shift(yk)                                      # raises if any is outside the region
        if w == 0:
            return np.full(shape, self.macro_F(np.zeros(1))[0])
        dyt = (Y - self.y) @ self.rot                            # rows: Rot^T (y' - y)
        dc = 0.5 * (np.sum(Y * Y, axis=1) - self.y @ self.y)
        c = self._Wr * np.exp(1j * w * self._Tr)
        if finufft is not None and Y.shape[0] > 8:
            real = finufft.nufft2d3(self._U1r, self._U2r, c, w * dyt[:, 0], w * dyt[:, 1], isign=-1,
                                    eps=self.nufft_eps)
        else:
            real = np.array([np.sum(c * np.exp(-1j * w * (d[0] * self._U1r + d[1] * self._U2r))) for d in dyt])
        T, C, Z1, Z2 = self._band_nodes(2.0 ** math.floor(math.log2(w)))
        a, bi = T.real, np.maximum(T.imag, 0.0)
        mag = np.abs(C) * np.exp(-w * (bi - self.Yr * (np.abs(Z1.imag) + np.abs(Z2.imag))))
        keep = mag > 1e-18 * mag.sum()                          # negligible for every y in the region
        Ck = C[keep] * np.exp(1j * w * T[keep])
        Z1, Z2 = Z1[keep], Z2[keep]
        outer = np.empty(Y.shape[0], dtype=complex)
        step = max(1, int(4e6 // max(Ck.size, 1)))
        for k in range(0, Y.shape[0], step):
            d = dyt[k:k + step]
            outer[k:k + step] = np.exp(-1j * w * (d[:, :1] * Z1[None, :] + d[:, 1:] * Z2[None, :])) @ Ck
        F = w / (2j * np.pi) * np.exp(1j * w * dc) * (real + outer)
        return (F * self._origin(w, Y)).reshape(shape)

    def evaluate(self, ws, ys):
        """Table F[k, m] = F(ws[m], ys[k]) (ys shape (K, 2)): one spectrum per source position, or one
        map per frequency, whichever loop is shorter."""
        ws = np.atleast_1d(np.asarray(ws, dtype=float))
        ys = np.atleast_2d(np.asarray(ys, dtype=float))
        out = np.empty((ys.shape[0], ws.size), dtype=complex)
        if ys.shape[0] <= ws.size:
            for k, yk in enumerate(ys):
                out[k] = self.spectrum(ws, yk)
        else:
            for m, w in enumerate(ws):
                out[:, m] = self.map(w, ys[:, 0], ys[:, 1])
        return out

    def __call__(self, w, y=None):
        return self.spectrum([w], y)[0]

    # images and the first arrival
    def full_lens(self):
        """The whole lens as one solver2d Lens: external_shear(gamma1, gamma2, kappa) + micro."""
        if self._lens is None:
            try:
                from . import solver2d
            except ImportError:                       # used outside the package
                import solver2d
            lens = solver2d.external_shear(self.gamma1, self.gamma2, self.kappa)
            self._lens = lens if self.micro is None else lens + self.micro
        return self._lens

    def images(self, y=None):
        """Stationary points of T for source position y (default: the centre): list of dicts with x
        (lens plane), T, mu and type (1 minimum, 2 saddle, 3 maximum), earliest first. From
        gwlens.solver.geometric.images (the package's one image finder). Singular points (point masses,
        cusps) are not images."""
        yv = self.y if y is None else np.asarray(y, dtype=float)
        im = _go.images(self.full_lens(), (float(yv[0]), float(yv[1])))
        return [dict(x=tuple(map(float, x)), T=float(T), mu=float(mu), type=int(1 + 2 * n))
                for x, T, mu, n in zip(im["x"], im["T"], im["mu"], im["n"])]

    def _macro_T(self, yv):
        """T of the macro image alone, 0.5 |y|^2 - 0.5 sum_i yt_i^2 / lam_i (yt = Rot^T y), for y (..., 2)."""
        yt = yv @ self.rot
        return 0.5 * np.sum(yv * yv, axis=-1) - 0.5 * np.sum(yt ** 2 / self.lam, axis=-1)

    def first_image_delay(self, y=None):
        """Arrival time of the first image, T_1(y) = min of T over its stationary points (all image types;
        for a Type I macro image this is the global minimum of T, as in solver2d), from
        gwlens.solver.geometric.first_arrival. If the micro lens has removed every image (e.g. a point mass
        on a maximum), the macro image's T_macro(y) is used. y: one position (2,) or many (..., 2)."""
        yv = self.y if y is None else np.asarray(y, dtype=float)
        if yv.ndim == 1:
            key = (float(yv[0]), float(yv[1]))
            if key in self._tmincache:
                return self._tmincache[key]
        t = np.atleast_1d(_go.first_arrival(self.full_lens(), yv.reshape(-1, 2), fallback=None))
        Yf = yv.reshape(-1, 2)
        none = ~np.isfinite(t)
        if none.any():
            t[none] = self._macro_T(Yf[none])
        if yv.ndim == 1:
            if len(self._tmincache) > 4096:
                self._tmincache.clear()
            self._tmincache[key] = float(t[0])
            return float(t[0])
        return t.reshape(yv.shape[:-1])

    # for solver2d's front end
    def _err_kws(self, kw):
        """Settings of an independent, more accurate solve (for estimate_error)."""
        return [dict(kw, phase_per_panel=5.0, n_gl=32, n_lag=80)]

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def amplification_macro(ws, y, micro, kappa=0.0, gamma1=0.0, gamma2=0.0, **kw):
    """F(w) at frequencies ws for source y, micro lens `micro` (solver2d Lens or None) in a macro model
    with convergence kappa and shear (gamma1, gamma2) of any type. Keywords go to MacroSolver2D."""
    ws = np.atleast_1d(np.asarray(ws, dtype=float))
    kw.setdefault("wmax", float(ws.max()) if ws.size else 1.0)
    return MacroSolver2D(micro, y, kappa, gamma1, gamma2, **kw).spectrum(ws)