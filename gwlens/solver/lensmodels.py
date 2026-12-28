"""
This lens model registry is specially made for Fitting factot analysis....
There are plans to migrate the lens models in solver1d, solver2d and PE/waveform.py to this file for organizational purpose.
Until the migration is successful please use these models only for fitting factor analysis.
"""
import numpy as np
import inspect
from . import solver1d, solver2d
from . import geometric as _go          


# geometric-optics limit and the switch to it at large w
TSUN = 4.925490947641267e-06 
# keywords of the switch to geometric optics (see gwlens.solver.geometric), accepted by F_of_w, amplification
# and profile next to the lens parameters. Off unless geometric is given.
GEOMETRIC_KEYS = _go.GEOMETRIC_KEYS


def dimensionless_frequency(f, MLz):
    """
    The MLz to dimensionless frequency conversion valid for all lens models,
    where MLz changes from one model to another.
    w = 8 pi G MLz f / c^3, MLz in solar masses (redshifted lens mass), f in Hz.

    Parameters:
    ----------
    f: array_like
      Frequency of the gravitational wave source
    MLz: float
       Redshifted lensing mass

    Returns:
    ndarray
      Returns the dimensionless frequency
    
    """
    return 8.0 * np.pi * TSUN * MLz * np.asarray(f, dtype=float)


def spectrum_1d(w, y, lens, **kw):
    """
    F at frequencies w for an axisymmetric solver1d lens and source position y.
    
    """
    f = solver1d.amplification
    return f(np.asarray(w, dtype=float), float(y), lens, **kw)


def profile_1d(w, ys, lens, **kw):
    """
    F at ONE frequency w for many source positions ys (an axisymmetric solver1d lens): one solver for the
    range of ys, evaluated with Solver1D.profile. Used for continuous waves (w fixed, y moving).
    """
    return solver1d.amplification_profile(float(w), np.abs(np.asarray(ys, dtype=float)), lens, **kw)


def map_2d(w, y1, y2, lens, **kw):
    """
    F at ONE frequency w for many source positions (y1, y2) (a solver2d lens, any macro image type): one
    solver for the region the positions fill, evaluated with one 2D non-uniform FFT.
    """
    return solver2d.amplification_map(float(w), np.asarray(y1, dtype=float), np.asarray(y2, dtype=float), lens, **kw)


def spectrum_2d(w, y, lens, **kw):
    """
    F at frequencies w for a solver2d lens (any macro image type) and source position y = (y1, y2).
    Type I, II and III images are handled internally by the solver2d with support from macro.py
    """
    f = solver2d.amplification
    return f(np.asarray(w, dtype=float), (float(y[0]), float(y[1])), lens, **kw)


class LensModel:
    """
    A lens model: func(w, **params) -> F(w), with the names of its parameters (besides MLz) and
    optional default values for some of them. 
    Allows unpacking other lens parameters
    A function with an argument named MLz also receives the lens mass (e.g. to convert physical halo
    properties into lengths in units of xi0); MLz is not counted among its lens parameters.

    Optionally, `lens` is the function that builds the solver1d / solver2d lens object from the same
    parameters (without w and the source position), and `dim` (1 or 2) says which solver it belongs to.
    With them, profile() evaluates F at one frequency for many source positions with ONE solver
    (continuous waves: w fixed, y moving); without them profile() calls func once per position.
    
    """

    def __init__(self, func, parameters=None, defaults=None, name=None, lens=None, dim=None):

        self.func = func
        sig = list(inspect.signature(func).parameters.values())[1:]
        self.needs_MLz = any(p.name == "MLz" for p in sig)        # func(w, MLz, ...) gets the lens mass
        if parameters is None:                    
            parameters = [p.name for p in sig if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                          and p.name != "MLz"]
            defaults = {**{p.name: p.default for p in sig if p.default is not p.empty and p.name != "MLz"},
                        **(defaults or {})}
        
        self.parameters = tuple(p for p in parameters if p != "MLz")
        self.defaults = dict(defaults or {})
        self.name = name or getattr(func, "__name__", "lens")
        self.lens_builder = lens
        if dim is None:                           # 1D models take the source position y, 2D ones y1, y2
            dim = 2 if {"y1", "y2"} <= set(self.parameters) else 1
        self.dim = int(dim)
        self.source_parameters = ("y1", "y2") if self.dim == 2 else ("y",)

    @property
    def all_parameters(self):
        return ("MLz",) + self.parameters

    def resolve(self, params):
        """
        The lens parameters of params (a dict, extra keys ignored), defaults filled in.
        """
        out = {}
        for p in self.parameters:
            if p in params:
                out[p] = params[p]
            elif p in self.defaults:
                out[p] = self.defaults[p]
            else:
                raise ValueError(f"lens model '{self.name}' needs '{p}' (parameters: {', '.join(self.all_parameters)})")
        return out

    def F_of_w(self, w, MLz=None, geometric=None, w_switch=None, geometric_tol=1e-3, geometric_blend=0.0,
               **params):
        """
        F at dimensionless frequencies w Takahashi convention.
        MLz is passed on to the lens function if it takes it.

        geometric = 'auto' / 'fixed' / 'only' switches to geometric optics at large w (gwlens.solver.geometric):
        wave optics (the model function) below the switch frequency, the image sum above it. w_switch: the
        switch frequency ('fixed'), or the lowest one allowed ('auto'); geometric_tol: the accepted
        |F_wave - F_GO| / sum sqrt|mu|; geometric_blend: width of a smooth blend (fraction of w_switch).
        Needs a registered lens builder. Default None: wave optics only.
        """
        kw = self.resolve(params)
        if self.needs_MLz:
            if MLz is None:
                raise ValueError(f"lens model '{self.name}' needs MLz")
            kw["MLz"] = MLz
        w = np.asarray(w, dtype=float)
        if _go._mode(geometric) is None:
            return np.asarray(self.func(w, **kw), dtype=complex)
        lens = self._lens_for_geometric(MLz, kw)
        y = [abs(float(kw["y"]))] if self.dim == 1 else [float(kw["y1"]), float(kw["y2"])]
        Y = np.repeat(np.array([y]), w.size, axis=0)
        # wave optics: the model function itself (one source position; time origin 'first_image', as the solvers)
        wave = lambda wq, Yq: np.asarray(self.func(np.asarray(wq, dtype=float), **kw), dtype=complex)
        F, _ = _go.hybrid(w.ravel(), Y, lens, wave, geometric=geometric, w_switch=w_switch, tol=geometric_tol,
                          blend=geometric_blend)
        return F.reshape(w.shape)

    def _lens_for_geometric(self, MLz, kw):
        if self.lens_builder is None:
            raise ValueError(f"lens model '{self.name}' has no lens builder (register it with lens=...): the "
                             "geometric-optics switch needs the solver lens object to find the images")
        return self.build_lens(MLz=MLz, **{k: v for k, v in kw.items() if k != "MLz"})

    def amplification(self, f, MLz, f_lower=0.0, f_upper=np.inf, convention="lal", **params):
        """
        F at frequencies f [Hz] for redshifted lens mass MLz [Msun]; F = 1 outside [f_lower, f_upper] and at
        f <= 0. convention='lal': conj(F), the factor that multiplies a LAL / PyCBC / bilby waveform
        h(f) = int h(t) exp(-2 pi i f t) dt; convention='gwlens': F as the solvers return it.
        """

        f = np.asarray(f, dtype=float)
        F = np.ones(f.shape, dtype=complex)
        band = (f > 0) & (f >= f_lower) & (f <= f_upper)
        if band.any():
            F[band] = self.F_of_w(dimensionless_frequency(f[band], MLz), MLz=MLz, **params)
        if convention == "lal":
            return np.conj(F)
        if convention == "default":
            return F
        raise ValueError("convention must be 'lal' or 'default'")

    def build_lens(self, MLz=None, **params):
        """The solver lens object for these parameters (needs `lens` at registration), or None."""
        if self.lens_builder is None:
            return None
        kw = {k: v for k, v in self.resolve(params).items() if k not in self.source_parameters}
        if "MLz" in inspect.signature(self.lens_builder).parameters:
            kw["MLz"] = MLz
        return self.lens_builder(**kw)

    def profile(self, w, ys, MLz=None, chunk=2.0, **params):
        """
        F at ONE dimensionless frequency w for many source positions (continuous waves: w fixed, y moving).

        ys     1D model: array of y (any shape); 2D model: array (..., 2) of (y1, y2)
        chunk  the positions are evaluated in groups spanning at most `chunk` (in y), one solver each, so
               that a long track does not make one solver cover a huge source region
        params the other lens parameters, plus solver keywords (e.g. time_origin=None), which are passed on,
               and the geometric-optics keywords (GEOMETRIC_KEYS, see gwlens.solver.geometric):
               geometric = 'auto' / 'fixed' / 'only', w_switch, geometric_tol, n_probe, or geometric_mask
               (a precomputed bool array, e.g. from geometric_mask(): geometric optics where True)

        With a registered lens builder: solver1d.amplification_profile / solver2d.amplification_map per group.
        Without one: func is called once per position (slower).
        """
        lens_params = {k: v for k, v in params.items() if k in self.parameters}
        solver_kw = {k: v for k, v in params.items() if k not in self.parameters}
        geo = {k: solver_kw.pop(k) for k in GEOMETRIC_KEYS if k in solver_kw}
        mask = solver_kw.pop("geometric_mask", None)
        ys = np.asarray(ys, dtype=float)
        shape = ys.shape[:-1] if self.dim == 2 else ys.shape
        Y = ys.reshape(-1, 2) if self.dim == 2 else ys.reshape(-1, 1)
        lens = self.build_lens(MLz=MLz, **{**lens_params, **dict.fromkeys(self.source_parameters, 0.0)})
        if _go._mode(geo.get("geometric")) is None and mask is None:
            return self._wave_profile(w, Y, MLz, chunk, lens, lens_params, solver_kw).reshape(shape)
        if lens is None:
            raise ValueError(f"lens model '{self.name}' has no lens builder (register it with lens=...): the "
                             "geometric-optics switch needs the solver lens object to find the images")
        origin = solver_kw.get("time_origin", "first_image")
        if mask is not None:                                # GO where the precomputed mask says so
            Fg = _go.F_geometric(float(w), Y if self.dim == 2 else Y[:, 0], lens, time_origin=origin)
            use = np.asarray(mask, bool).ravel() & np.isfinite(Fg)
            F = np.where(use, Fg, 0j)
            if (~use).any():
                F[~use] = self._wave_profile(w, Y[~use], MLz, chunk, lens, lens_params, solver_kw)
            return F.reshape(shape)
        wave = self._wave_pairs_fn(MLz, chunk, lens, lens_params, solver_kw)
        F, _ = _go.hybrid(np.full(Y.shape[0], float(w)), Y, lens, wave, geometric=geo.get("geometric"),
                          w_switch=geo.get("w_switch"), tol=geo.get("geometric_tol", 1e-3), time_origin=origin,
                          n_probe=geo.get("n_probe", 32))
        return F.reshape(shape)

    def _wave_pairs_fn(self, MLz, chunk, lens, lens_params, solver_kw):
        """Wave optics at pairs (ws[i], Ys[i]) for the switch: one frequency -> _wave_profile (in groups of
        extent <= chunk); otherwise (the probes: short spectra) the solver per source position."""
        spectrum = spectrum_1d if self.dim == 1 else spectrum_2d

        def wave(wq, Yq):
            wq = np.asarray(wq, dtype=float)
            Yq = np.asarray(Yq, dtype=float).reshape(wq.size, -1)
            uw = np.unique(wq)
            if uw.size == 1:
                return self._wave_profile(uw[0], Yq, MLz, chunk, lens, lens_params, solver_kw)
            out = np.empty(wq.size, dtype=complex)
            uy, iy = np.unique(Yq, axis=0, return_inverse=True)
            for k in range(uy.shape[0]):
                sel = iy.reshape(-1) == k
                y = uy[k, 0] if self.dim == 1 else uy[k]
                out[sel] = spectrum(wq[sel], y, lens, **solver_kw)
            return out
        return wave

    def geometric_mask(self, w, ys, MLz=None, geometric="auto", geometric_tol=1e-3, n_probe=32, **params):
        """
        Where geometric optics may replace wave optics at ONE frequency w, for source positions ys along a track
        (bool array, shape of the positions), with this model's solver lens.
        geometric='auto': gwlens.solver.geometric.positions_mask with probes (only the probe positions are
        computed with the wave solver, a short spectrum each); 'only' / 'fixed': where images are found and not
        next to a caustic (no wave optics).
        """
        lens_params = {k: v for k, v in params.items() if k in self.parameters}
        solver_kw = {k: v for k, v in params.items() if k not in self.parameters and k not in GEOMETRIC_KEYS}
        ys = np.asarray(ys, dtype=float)
        shape = ys.shape[:-1] if self.dim == 2 else ys.shape
        Y = ys.reshape(-1, 2) if self.dim == 2 else ys.reshape(-1, 1)
        lens = self.build_lens(MLz=MLz, **{**lens_params, **dict.fromkeys(self.source_parameters, 0.0)})
        if lens is None:
            raise ValueError(f"lens model '{self.name}' has no lens builder (register it with lens=...)")
        wave = self._wave_pairs_fn(MLz, 2.0, lens, lens_params, solver_kw)
        m = _go.positions_mask(float(w), Y if self.dim == 2 else Y[:, 0], lens, wave,
                               geometric="auto" if _go._mode(geometric) == "auto" else "only", tol=geometric_tol,
                               time_origin=solver_kw.get("time_origin", "first_image"), n_probe=n_probe)
        return np.asarray(m).reshape(shape)

    def _wave_profile(self, w, Y, MLz, chunk, lens, lens_params, solver_kw):
        """Wave-optics F at frequency w for positions Y (N, 1) or (N, 2), in groups of extent <= chunk."""
        Y = np.asarray(Y, dtype=float).reshape(Y.shape[0], -1)
        out = np.empty(Y.shape[0], dtype=complex)
        # group consecutive positions of the sorted order into pieces of extent <= chunk
        order = np.lexsort(Y.T[::-1])
        start = 0
        while start < order.size:
            stop = start + 1
            lo = Y[order[start]].copy(); hi = lo.copy()
            while stop < order.size:
                p = Y[order[stop]]
                if np.max(np.maximum(hi, p) - np.minimum(lo, p)) > chunk:
                    break
                lo, hi = np.minimum(lo, p), np.maximum(hi, p)
                stop += 1
            idx = order[start:stop]
            if lens is not None and self.dim == 1:
                out[idx] = profile_1d(w, Y[idx, 0], lens, **solver_kw)
            elif lens is not None:
                out[idx] = map_2d(w, Y[idx, 0], Y[idx, 1], lens, **solver_kw)
            else:
                for i in idx:
                    pos = dict(zip(self.source_parameters, Y[i]))
                    out[i] = self.F_of_w(np.array([w]), MLz=MLz, **{**lens_params, **pos})[0]
            start = stop
        return out

    def __repr__(self):
        return f"LensModel('{self.name}', parameters={self.all_parameters})"


_REGISTRY = {}


def register(name, parameters=None, defaults=None, lens=None, dim=None):
    """Decorator: register func(w, **params) as lens model `name` (parameters: from the signature).
    lens, dim: optional builder of the solver lens object and its solver (1 or 2), see LensModel."""
    def deco(func):
        _REGISTRY[name] = LensModel(func, parameters, defaults, name=name, lens=lens, dim=dim)
        return func
    return deco


def get_lens_model(model, parameters=None, defaults=None):
    """
    A LensModel from a registered name, a LensModel, or a function func(w, **params).
    """

    if isinstance(model, LensModel):
        return model
    
    if isinstance(model, str):
        if model not in _REGISTRY:
            raise ValueError(f"unknown lens model '{model}'; available: {', '.join(sorted(_REGISTRY))}")
        return _REGISTRY[model]
    
    if callable(model):
        return LensModel(model, parameters, defaults)
    raise TypeError("model must be a name, a LensModel or a function func(w, **params)")


def available_lens_models():
    """{name: parameters} of the registered lens models."""
    return {k: v.all_parameters for k, v in sorted(_REGISTRY.items())}


def lens_frequency_series(h, model, params, f_lower=0.0, f_upper=np.inf, convention="lal"):
    """
    A PyCBC FrequencySeries h(f) multiplied by the lens model's factor (see LensModel.amplification);
    params holds MLz and the lens parameters.
    """
    
    from pycbc.types import FrequencySeries          # only needed here (not for continuous waves)
    m = get_lens_model(model)
    lens = {k: v for k, v in params.items() if k != "MLz"}
    F = m.amplification(h.sample_frequencies.numpy(), params["MLz"], f_lower, f_upper, convention, **lens)
    return FrequencySeries(h.numpy() * F, delta_f=h.delta_f, epoch=h.epoch)


#built-in lens models
# each model: a builder of the solver lens (shared by the frequency-domain function and by profile())
def _point_lens():
    return solver1d.point_mass(1.0)


def _sis_lens():
    return solver1d.sis(1.0)


def _cis_lens(rc):
    return solver1d.cis(1.0, rc)


def _nfw_lens(kappa_s, k=1.0):
    # psi0 = 4 kappa_s / k^2 keeps kappa_s the NFW characteristic convergence for any k = xi0 / r_s
    return solver1d.nfw(k=k, psi0=4.0 * kappa_s / k ** 2)


def _point_shear_lens(kappa, gamma1, gamma2=0.0):
    return solver2d.point_mass(1.0) + solver2d.external_shear(gamma1, gamma2, kappa)


def _sis_shear_lens(kappa, gamma1, gamma2=0.0):
    return solver2d.sis(1.0) + solver2d.external_shear(gamma1, gamma2, kappa)


def _nfw_shear_lens(kappa, gamma1, kappa_s, gamma2=0.0, k=1.0):
    return solver2d.nfw(k=k, psi0=4.0 * kappa_s / k ** 2) + solver2d.external_shear(gamma1, gamma2, kappa)

def _binary_point(q,d):
    """
    Binary point lens constructed with two point masss separated with a distance d and 
    the mass ratio of the binary componnets decided by q.

    Parameters
    ----------
    q : mass ratio of binary components (q = m2/m1)
    d : Separation between two masses

    Returns
    -------
    A lens object
    
    """
    m1, m2 = 1 / (1 + q), q / (1 + q)
    return solver2d.point_mass(m1, (-d / 2, 0)) + solver2d.point_mass(m2, (d / 2, 0))


@register("point", lens=_point_lens, dim=1)
def point(w, y):
    return spectrum_1d(w, y, _point_lens())


@register("sis", lens=_sis_lens, dim=1)
def sis(w, y):
    return spectrum_1d(w, y, _sis_lens())


@register("cis", lens=_cis_lens, dim=1)
def cis(w, y, rc):
    return spectrum_1d(w, y, _cis_lens(rc))

@register("nfw", defaults={"k": 1.0}, lens=_nfw_lens, dim=1)
def nfw(w, y, kappa_s, k=1.0):
    # psi0 = 4 kappa_s / k^2 keeps kappa_s the NFW characteristic convergence for any k = xi0 / r_s
    return spectrum_1d(w, y, _nfw_lens(kappa_s, k))

@register("binary_point", lens=_binary_point, dim=2 )
def binary_point(w,y1,y2,q,d):
    return spectrum_2d(w,(y1,y2),_binary_point(q,d))

@register("point_shear", defaults={"gamma2": 0.0}, lens=_point_shear_lens, dim=2)
def point_shear(w, y1, y2, kappa, gamma1, gamma2=0.0):
    return spectrum_2d(w, (y1, y2), _point_shear_lens(kappa, gamma1, gamma2))


@register("sis_shear", defaults={"gamma2": 0.0}, lens=_sis_shear_lens, dim=2)
def sis_shear(w, y1, y2, kappa, gamma1, gamma2=0.0):
    return spectrum_2d(w, (y1, y2), _sis_shear_lens(kappa, gamma1, gamma2))


@register("nfw_shear", defaults={"gamma2": 0.0, "k": 1.0}, lens=_nfw_shear_lens, dim=2)
def nfw_shear(w, y1, y2, kappa, gamma1, kappa_s, gamma2=0.0, k=1.0):
    return spectrum_2d(w, (y1, y2), _nfw_shear_lens(kappa, gamma1, kappa_s, gamma2, k))