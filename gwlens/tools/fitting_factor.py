import numpy as np
import copy
import itertools
import os
import time
import warnings
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pycbc.filter import match
from pycbc import conversions
from pycbc.waveform import get_fd_waveform
from scipy.optimize import minimize, minimize_scalar
from gwlens.solver import solver1d, solver2d
from gwlens.solver import geometric as _go
from gwlens.solver.lensmodels import get_lens_model, dimensionless_frequency, TSUN


#FINUFFT for faster non uniform FFT 
# Installed along with gwlens...
#But the fallback is added for older systems where the architecture don't support FINUFFT installation...
try:
    import finufft
except ImportError:                                  
    finufft = None

#Setting thread limits here otherwise, GWLENS's solver
#tried to use every cores for FFT, BLAS and FINUFFT and makes the evaluations slower

_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS")
_LIMITS = None

# template parameters theta = (mchirp, q, spin1z, spin2z): bounds and the spread of the extra starts
TEMPLATE_PARAMETERS = ("mchirp", "q", "spin1z", "spin2z")
DEFAULT_BOUNDS = ((3.5, 150.0), (1.0, 20.0), (-0.99, 0.99), (-0.99, 0.99))
DEFAULT_SIGMA = (2.0, 0.2, 0.1, 0.1)


def masses_from_mchirp_q(mc, q):
    """
    Chirpmass and massratio to component masses
    (m1, m2) from chirp mass and q = m1/m2 >= 1 (any mass unit).
    Kept here for For LISA-mbbh
    """
    m2 = mc * (1 + q) ** 0.2 * q ** -0.6
    return q * m2, m2


def mchirp_q_from_masses(m1, m2):

    """
    Masses to chirp-mass
    Kept here for For LISA-mbbh

    """
    m1, m2 = max(m1, m2), min(m1, m2)
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2, m1 / m2


LENS_OPTIONS = dict(
    geometric="auto",     
                        
                         
    geometric_tol=1e-3,   
    w_switch=None,        
    w_wave_max=None,    
                          
    wave_time_budget=60.0,  
    blend=0.2,            
    n_probe=24,          
    nufft_eps=1e-12,     
    solver_kw=None,      
    check_delays=True,    
    max_memory_gb=None,   
                     
)
_W_WAVE_MAX = {1: 3000.0, 2: 300.0}          
_W_WAVE_LIMIT = {1: 20000.0, 2: 2000.0}      
# measured peak memory: Solver2D 80-110 bytes per grid node (its grid grows as w^2 and, in a macro shear, steeply
# with the source's distance from the lens: kappa = gamma = 0.3, y = 5 needs ~2e8 nodes, > 8 GB, already at w = 50);
# the saddle-macro solver ~150 bytes per real-plane node (4.6 GB for 3.1e7 nodes)
_BASE_GB = 0.4                               
_MACRO_BYTES_PER_NODE = 150.0




def available_memory_gb():
    """
    Memory this process may use [GB]: the smallest of the cgroup limit (SLURM and containers set one),
    the SLURM allocation (SLURM_MEM_PER_NODE, or SLURM_MEM_PER_CPU x CPUs) and the physical memory.
    """
    lims = []
    try:                                         # cgroup v2 (and v1) limit of this process and its parents
        rel = ""
        for line in open("/proc/self/cgroup"):
            parts = line.strip().split(":", 2)
            if len(parts) == 3 and (parts[1] == "" or "memory" in parts[1].split(",")):
                rel = parts[2]
                break
        path = rel
        while True:
            for base, name in (("/sys/fs/cgroup", "memory.max"), ("/sys/fs/cgroup/memory", "memory.limit_in_bytes")):
                fn = os.path.join(base + path, name)
                if os.path.exists(fn):
                    v = open(fn).read().strip()
                    if v.isdigit() and int(v) < (1 << 60):
                        lims.append(int(v) / 1e9)
            if path in ("", "/"):
                break
            path = os.path.dirname(path)
    except Exception:
        pass
    try:
        if os.environ.get("SLURM_MEM_PER_NODE"):
            lims.append(float(os.environ["SLURM_MEM_PER_NODE"]) / 1e3)
        elif os.environ.get("SLURM_MEM_PER_CPU"):
            ncpu = int(os.environ.get("SLURM_CPUS_ON_NODE") or os.cpu_count() or 1)
            lims.append(float(os.environ["SLURM_MEM_PER_CPU"]) * ncpu / 1e3)
    except Exception:
        pass
    try:
        lims.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9)
    except Exception:
        pass
    return min(lims) if lims else 8.0


_SOLVER2D_BYTES_PER_NODE = 60.0             
 # x _solver2d_nodes (which is ~2x the real count; real: 80-110 B/node)


def _solver2d_nodes(lens, y, wmax):
    """
    Rough number of grid nodes (head + tail) of the Solver2D that solver2d.amplification would build for one
    source position, found WITHOUT building it (Solver2D's split-radius rule and node counts; within a factor
    ~2). None for a saddle macro image (MacroSolver2D checks its own node count before allocating).
    The count grows with w^2 and, in a macro shear, steeply with the distance of the source from the lens
    centre: the grid must reach the radius where the tail can be rotated, ~|y| / (1 - kappa - |gamma|) - and
    the angular resolution there grows as w (radius |y| + gamma radius^2).
    """
    route = solver2d._macro_route(lens)
    if route is not None:
        typ, micro, k, g1, g2 = route
        if typ == 2:
            return None
        lens = solver2d.external_shear(-g1, -g2, 2 - k)          # Type III: the Type I problem it maps to
        if micro is not None:
            lens = lens + solver2d._negated(micro)
        y = -np.asarray(y, dtype=float)
    S = np.array(lens.singular, dtype=float).reshape(-1, 2)
    c = S.mean(axis=0) if len(S) else np.zeros(2)
    q = lens.q_inf if lens.q_inf is not None else solver2d._estimate_q_inf(lens, c)
    if q >= 1:
        return None
    yc = np.asarray(y, dtype=float) - c
    Y = float(np.hypot(*yc))
    reach = max([float(np.hypot(*(p - c))) for p in S], default=0.0) + 1.0
    with np.errstate(all="ignore"):
        xb, _ = solver2d._split_radius(lens, c, yc, 0.0, max(0.5, 0.5 * (1 + q)), max(2.0, 2 * Y, 1.25 * reach))
        th = np.linspace(0, 2 * np.pi, 128, endpoint=False)
        g1, g2 = lens.grad(c[0] + xb * np.cos(th), c[1] + xb * np.sin(th))
        D = float(np.nanmax(np.abs(xb * (-np.sin(th) * g1 + np.cos(th) * g2))))
    n_rad = 32 * (wmax * 0.5 * xb * xb / (2 * np.pi * 8) + 40)
    n_ang = 1.3 * wmax * (xb * Y + D) + 32
    return 1.5 * n_rad * n_ang


def _memory_budget(opts):
    """GB one wave-optics solve may use (see LENS_OPTIONS['max_memory_gb'])."""
    gb = opts["max_memory_gb"]
    return float(gb) if gb is not None else max(0.3, 0.7 * available_memory_gb() - _BASE_GB)


class _WaveTooLarge(Exception):
    """Wave optics cannot be built up to the requested frequency (node limit or memory)."""


def _lens_options(options):
    opts = dict(LENS_OPTIONS)
    if options:
        unknown = set(options) - set(LENS_OPTIONS)
        if unknown:
            raise ValueError(f"unknown lens_options {sorted(unknown)}; known: {sorted(LENS_OPTIONS)}")
        opts.update(options)
    if opts["geometric"] is None:
        opts["geometric"] = "wave"
    if opts["geometric"] not in ("auto", "wave", "only"):
        raise ValueError("lens_options['geometric'] must be 'auto', 'wave' (or None) or 'only'")
    return opts


def _smoothstep(t):
    """C1 step from 0 (t <= 0) to 1 (t >= 1)."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _solver_lens(model, params):
    """(model, resolved lens parameters, solver lens object or None, source position)."""
    m = get_lens_model(model)
    kw = m.resolve(params)
    lens = m.build_lens(MLz=params.get("MLz"), **kw) if m.lens_builder is not None else None
    y = abs(float(kw["y"])) if m.dim == 1 else (float(kw["y1"]), float(kw["y2"]))
    return m, kw, lens, y


def _wave(solver, w, y, lens, opts):
    """Wave optics at frequencies w; a too tight FINUFFT tolerance is loosened, a solver keyword this
    lens's solver does not take is dropped (e.g. max_nodes, which only the saddle-macro solver has), a too
    large problem raises _WaveTooLarge."""
    eps, kw = float(opts["nufft_eps"]), dict(opts["solver_kw"] or {})
    kw.pop("nufft_eps", None)
    if solver is solver2d:
        budget = _memory_budget(opts) * 1e9
        if "max_nodes" not in kw:                       # the saddle solver's nodes within the memory budget
            kw["max_nodes"] = int(min(4e7, budget / _MACRO_BYTES_PER_NODE))
        n = _solver2d_nodes(lens, y, float(np.max(w)))  # Solver2D (Type I / III): its size before building it
        if n is not None and n * _SOLVER2D_BYTES_PER_NODE > budget:
            raise _WaveTooLarge(f"Solver2D would need ~{n * _SOLVER2D_BYTES_PER_NODE / 1e9:.1f} GB at w = "
                                f"{float(np.max(w)):.4g} (budget {budget / 1e9:.1f} GB)")
    while True:
        try:
            return np.asarray(solver.amplification(w, y, lens, nufft_eps=eps, **kw), dtype=complex)
        except TypeError as e:
            bad = [k for k in kw if f"'{k}'" in str(e)]
            if "unexpected keyword argument" in str(e) and bad:
                for k in bad:
                    kw.pop(k)
                continue
            raise
        except RuntimeError as e:
            if "eps tolerance" in str(e) and eps < 1e-8:
                eps *= 10.0
                continue
            raise
        except MemoryError as e:
            raise _WaveTooLarge(str(e))
        except ValueError as e:
            if "max_nodes" in str(e) or "real-plane nodes" in str(e):
                raise _WaveTooLarge(str(e))
            raise


def _amplification(w, model, params, opts):
    """F at dimensionless frequencies w (any order) and a dict describing how it was computed."""
    m, kw, lens, y = _solver_lens(model, params)
    w = np.asarray(w, dtype=float)
    if lens is None:                    # a custom model without a lens builder: its own function everywhere
        return np.asarray(m.F_of_w(w, MLz=params.get("MLz"), **kw), dtype=complex), dict(route="model function")
    solver = solver1d if m.dim == 1 else solver2d
    order = np.argsort(w, kind="stable")
    ws = w[order]
    if opts["geometric"] == "wave":
        Fs, info = _wave(solver, ws, y, lens, opts), dict(route="wave optics")
    elif opts["geometric"] == "only":
        Fs = np.asarray(_go.F_geometric(ws, y, lens), dtype=complex)
        if not np.all(np.isfinite(Fs)):
            raise ValueError("geometric optics: no valid images for this source position (on a caustic, or no "
                             "stationary point); use lens_options geometric='auto'")
        info = dict(route="geometric optics")
    else:
        Fs, info = _switch(ws, solver, y, lens, m.dim, opts)
    F = np.empty_like(Fs)
    F[order] = Fs
    return F, info


def _switch(ws, solver, y, lens, dim, opts):
    """Wave optics below the switch frequency, GO above (ws sorted). With w_wave_max=None the wave-optics
    cap starts at _W_WAVE_MAX and is doubled (up to _W_WAVE_LIMIT) while GO is not yet accurate to
    geometric_tol and the next, ~4x more expensive, wave computation fits in wave_time_budget."""
    adaptive = opts["w_wave_max"] is None
    wcap = float(opts["w_wave_max"] or _W_WAVE_MAX[dim])
    wlimit = _W_WAVE_LIMIT[dim] if adaptive else wcap
    tol, blend, budget = float(opts["geometric_tol"]), float(opts["blend"]), float(opts["wave_time_budget"])
    if opts["w_switch"] is None and ws[-1] <= wcap:           # wave optics is affordable everywhere
        try:
            return _wave(solver, ws, y, lens, opts), dict(route="wave optics", w_max=float(ws[-1]))
        except _WaveTooLarge:
            wcap, wlimit = 0.7 * float(ws[-1]), 0.7 * float(ws[-1])

    im = _go.images(lens, y)
    have_images = len(im["T"]) > 0 and np.all(np.isfinite(im["mu"]))
    env = float(np.sum(np.sqrt(np.abs(im["mu"])))) if have_images else 1.0
    T = np.asarray(im["T"], dtype=float)
    dT = float(T.max() - T.min()) if T.size > 1 else 0.0        # the GO error oscillates with period 2 pi / dT

    def probe(top):
        """Wave optics and the GO error in [top / 30, top] (the band may start above the cap: the switch can
        lie below the band, which is then all GO): n_probe log-spaced frequencies plus a linear grid with 8
        points per oscillation 2 pi / dT of the GO error (at most 2000), so that its peaks are not missed.
        More frequencies at the same top cost little: the solver is built once for [top / 30, top]."""
        p = np.geomspace(top / 30.0, top, int(opts["n_probe"]))
        if dT > 0:
            n_lin = int(np.clip((top - top / 30.0) / (2 * np.pi / dT / 8.0), 16, 2000))
            p = np.unique(np.concatenate([p, np.linspace(top / 30.0, top, n_lin)]))
        t0 = time.time()
        Fp = _wave(solver, p, y, lens, opts)
        e = np.abs(Fp - _go.F_geometric(p, y, lens)) / env if have_images else np.abs(Fp)
        return p, Fp, np.maximum.accumulate(e[::-1])[::-1], time.time() - t0   # tail: worst error at/above p

    # ---- wave optics at probe frequencies up to the cap: lowered if the solver cannot reach it, raised
    #      (adaptive) while GO is not accurate yet and wave optics stays cheap
    for _ in range(24):
        top = min(wcap, float(ws[-1]))
        try:
            p, Fp, tail, dt = probe(top)
        except _WaveTooLarge:
            wcap = wlimit = 0.7 * top
            if wcap < 1.0:
                raise RuntimeError("wave optics could not be computed even at w ~ 1")
            continue
        if opts["w_switch"] is not None or not have_images or (tail <= 0.5 * tol).any():
            break
        if top >= float(ws[-1]):                               # wave optics reached the top of the band
            try:
                return _wave(solver, ws, y, lens, opts), dict(route="wave optics", w_max=float(ws[-1]))
            except _WaveTooLarge:
                break
        if adaptive and top < wlimit and 4.0 * dt <= budget:
            wcap = min(2.0 * top, wlimit)
            continue
        break

    # ---- the switch frequency
    if opts["w_switch"] is not None:
        wsw = float(opts["w_switch"])
        if wsw > p[-1]:
            warnings.warn(f"lens factor: w_switch = {wsw:.4g} is above the highest frequency wave optics reaches "
                          f"here ({p[-1]:.4g}); switching there instead")
            wsw = float(p[-1])
        err = float(tail[np.searchsorted(p, wsw * (1 - 1e-12))]) if wsw >= p[0] else float(tail[0])
    elif have_images:
        ok = tail <= 0.5 * tol          # safety factor 2: the GO error above the probes can be ~2x larger
        j = int(np.argmax(ok)) if ok.any() else len(p) - 1
        wsw, err = float(p[j]), float(tail[j])
        if not ok.any() and ws[-1] > p[-1] and err > tol:
            warnings.warn(f"lens factor: geometric optics is accurate only to {err:.1e} (> geometric_tol = {tol:g}) "
                          f"at w = {wsw:.4g}, the highest frequency computed with wave optics; switching there "
                          "(the GO error falls roughly as 1/w above it). Raise lens_options['w_wave_max'], "
                          "'wave_time_budget' or 'max_memory_gb' for more accuracy (wave optics cost grows as w^2).")
    else:                                                       # no images (e.g. a point mass in a maximum
        wsw, err = float(p[-1]), float(np.abs(Fp[-1]))          # macro image): F -> 0 at high frequency
        if ws[-1] > wsw:
            warnings.warn(f"lens factor: this source position has no images, so F -> 0 at high frequency; wave "
                          f"optics is used up to w = {wsw:.4g} (|F| = {err:.1e} there) and F = 0 above it")

    # ---- wave optics below, GO above, blended over [(1 - blend) wsw, wsw]
    F = np.zeros(ws.size, dtype=complex)
    low = ws <= wsw
    if low.any():
        F[low] = _wave(solver, ws[low], y, lens, opts)
    w0 = (1.0 - blend) * wsw
    high = ws > w0
    if high.any():
        G = np.asarray(_go.F_geometric(ws[high], y, lens), dtype=complex) if have_images else 0j
        s = _smoothstep((ws[high] - w0) / max(wsw - w0, 1e-300)) if blend > 0 else (ws[high] > wsw).astype(float)
        F[high] = (1.0 - s) * F[high] + s * G
    return F, dict(route="wave optics + geometric optics", w_switch=wsw, go_error_at_switch=err,
                   n_images=len(im["T"]))


def lens_factor(f, model, params, f_lower=0.0, f_upper=np.inf, convention="lal", options=None,
                return_info=False):
    """
    The lens factor at frequencies f [Hz]: F = 1 outside [f_lower, f_upper] and at f <= 0.
    params holds MLz [Msun, redshifted] and the lens parameters (source position included).
    convention 'lal': conj(F), the factor that multiplies a LAL / PyCBC / bilby h(f); 'default' (or
    'gwlens'): F as the solvers return it. options: see LENS_OPTIONS.
    return_info: also return a dict saying how F was computed (route, w_switch, GO error at the switch).
    """
    opts = _lens_options(options)
    f = np.asarray(f, dtype=float)
    F = np.ones(f.shape, dtype=complex)
    band = (f > 0) & (f >= f_lower) & (f <= f_upper)
    info = dict(route="none (no frequency in the band)")
    if band.any():
        w = dimensionless_frequency(f[band], float(params["MLz"]))
        F[band], info = _amplification(w, model, params, opts)
        info.update(w_min=float(w.min()), w_max=float(w.max()))
    if convention == "lal":
        F = np.conj(F)
    elif convention not in ("default", "gwlens"):
        raise ValueError("convention must be 'lal' or 'default'")
    return (F, info) if return_info else F


def lens_delays(model, params):
    """Arrival-time differences [s] of the images after the first one (empty if none or unknown)."""
    try:
        m, kw, lens, y = _solver_lens(model, params)
    except Exception:
        return np.zeros(0)
    if lens is None:
        return np.zeros(0)
    im = _go.images(lens, y)
    T = np.asarray(im["T"], dtype=float)
    return 4.0 * TSUN * float(params["MLz"]) * (T[1:] - T[0]) if T.size > 1 else np.zeros(0)


def _check_delays(model, params, delta_f=None, f=None):
    """Warn if the frequency grid does not resolve F(f), which oscillates with period 1 / (image delay)."""
    dt = lens_delays(model, params)
    if dt.size == 0:
        return
    dtm = float(dt.max())
    if delta_f is not None:
        if delta_f * dtm > 0.25:
            warnings.warn(f"lensing delay {dtm:.3g} s: F(f) oscillates every {1 / dtm:.3g} Hz but delta_f = "
                          f"{delta_f:.3g} Hz (fewer than 4 samples per oscillation); use delta_f <= {0.25 / dtm:.3g}")
        if dtm > 0.5 / delta_f:
            warnings.warn(f"lensing delay {dtm:.3g} s exceeds half the segment length 1/delta_f = {1 / delta_f:.3g} s: "
                          "the delayed images wrap around in time; use a smaller delta_f")
    elif f is not None:
        check_grid(np.asarray(f, dtype=float), dtm)


#PyCBC (ground based)
@dataclass
class PyCBCSetup:
    """
    The unlensed source and the analysis settings, through PyCBC.

    source      (mchirp, q, spin1z, spin2z) of the injected binary (detector frame; q = m1/m2 >= 1)
    psd         a PyCBC FrequencySeries, or the name of a pycbc.psd analytic PSD
    wf_kwargs   further get_fd_waveform arguments (distance, inclination, coa_phase, ...)
    bounds, sigma   template-parameter bounds and the spread of the extra optimiser starts
    lens_options    how the lens factor is computed (see LENS_OPTIONS), e.g. dict(geometric_tol=1e-4),
                dict(w_wave_max=1000) or dict(solver_kw=dict(max_nodes=1e8)); default {}: LENS_OPTIONS
    """
    source: tuple
    f_lower: float = 20.0
    f_upper: float = 1024.0
    delta_f: float = 1.0 / 16
    approximant: str = "IMRPhenomXAS"
    psd: object = "aLIGOZeroDetHighPower"
    wf_kwargs: dict = field(default_factory=dict)
    convention: str = "lal"                     # how F multiplies h(f), see lens_factor
    bounds: tuple = DEFAULT_BOUNDS
    sigma: tuple = DEFAULT_SIGMA
    lens_options: dict = field(default_factory=dict)

    @property
    def length(self):
        return int(round(self.f_upper / self.delta_f)) + 1

    def waveform_kwargs(self):
        kw = dict(approximant=self.approximant, f_lower=self.f_lower, f_final=self.f_upper,
                  delta_f=self.delta_f, distance=100.0, inclination=0.0, coa_phase=0.0)
        kw.update(self.wf_kwargs)
        return kw

    def get_psd(self):
        if isinstance(self.psd, str):
            import pycbc.psd
            if getattr(self, "_psd_cache", None) is None:
                self._psd_cache = getattr(pycbc.psd, self.psd)(self.length, self.delta_f, self.f_lower)
            return self._psd_cache
        return self.psd

    def template(self, theta):
        """
        Unlensed frequency-domain waveform for theta = (mchirp, q, spin1z, spin2z).
        
        """

        mc, q, s1z, s2z = theta
        hp, _ = get_fd_waveform(mass1=conversions.mass1_from_mchirp_q(mc, q),
                                mass2=conversions.mass2_from_mchirp_q(mc, q),
                                spin1z=s1z, spin2z=s2z, **self.waveform_kwargs())
        hp.resize(self.length)
        return hp

    def lensed(self, h, model, params, return_info=False):
        """h(f) times the lens factor (F = 1 outside [f_lower, f_upper])."""
        from pycbc.types import FrequencySeries
        opts = _lens_options(self.lens_options)
        if opts["check_delays"]:
            _check_delays(model, params, delta_f=self.delta_f)
        F, info = lens_factor(h.sample_frequencies.numpy(), model, params, self.f_lower, self.f_upper,
                              self.convention, opts, return_info=True)
        out = FrequencySeries(h.numpy() * F, delta_f=h.delta_f, epoch=h.epoch)
        return (out, info) if return_info else out

    def match(self, a, b, psd=None):
        return match_value(a, b, self.get_psd() if psd is None else psd, self.f_lower, self.f_upper)


Setup = PyCBCSetup                              


def template(theta, setup):
    """Unlensed template of `setup` for theta = (mchirp, q, spin1z, spin2z)."""
    return setup.template(theta)


def match_value(a, b, psd, f_lower, f_upper):
    """
    PyCBC match of a and b, maximised over time and phase. subsample_interpolation: the peak is
    interpolated between time samples; without it the time is maximised only on the sample grid
    (1 / (2 f_upper)), which underestimates matches by up to ~3e-3 for stellar-mass binaries.
    
    """
    
    m, _ = match(a, b, psd=psd, low_frequency_cutoff=f_lower, high_frequency_cutoff=f_upper,
                 subsample_interpolation=True)
    return float(m)


# arrays (e.g. LISA) 
#Written for Shashwat's LISA-mbbh package...
#Requires installation of lisa-mbbh
# Link to the repo to be added....
def _trapz_weights(f):
    w = np.zeros_like(f)
    d = np.diff(f)
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


def overlap(a, b, psd, f):
    """
    Complex <a|b> = 4 sum_f conj(a) b / S df (trapezoid on the grid f), summed over channels.
    a, b: (n_f,) or (n_channels, n_f); psd broadcast to them; PSD values <= 0, inf or nan get no weight.
    
    """
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    return 4.0 * np.sum(np.conj(a) * b * _inverse_psd_weights(psd, f, a.shape))


def _inverse_psd_weights(psd, f, shape):
    psd = np.broadcast_to(np.atleast_2d(psd), shape)
    ok = np.isfinite(psd) & (psd > 0)
    return np.where(ok, 1.0 / np.where(ok, psd, 1.0), 0.0) * _trapz_weights(np.asarray(f, dtype=float))


def grid_match(a, b, psd, f, dt_max, return_dt=False):
    """
    max over |dt| <= dt_max and over phase of |<a | b exp(-2 pi i f dt)>| / (|a| |b|), on any frequency
    grid. The phase maximisation is analytic (modulus); dt is scanned on a grid of step 1 / (8 f_max)
    (one type-3 NUFFT, or chunked direct sums without FINUFFT) and refined with a bounded 1D search.
    """
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    wt = _inverse_psd_weights(psd, f, a.shape)
    c = 4.0 * np.sum(np.conj(a) * b * wt, axis=0)                # per-frequency integrand
    na = np.sqrt(4.0 * np.sum(np.abs(a) ** 2 * wt))
    nb = np.sqrt(4.0 * np.sum(np.abs(b) ** 2 * wt))
    if na == 0 or nb == 0:
        return (0.0, 0.0) if return_dt else 0.0
    keep = np.abs(c) > 1e-14 * np.abs(c).max()                   # drop the empty part of the band
    fk, ck = np.asarray(f, dtype=float)[keep], c[keep]
    O = lambda dt: abs(np.sum(ck * np.exp(-2j * np.pi * fk * dt)))
    if dt_max <= 0:
        m, dt = O(0.0), 0.0
    else:
        step = 1.0 / (8.0 * fk.max())
        dts = np.arange(-dt_max, dt_max + step, step)
        if finufft is not None and dts.size > 64:
            vals = np.abs(finufft.nufft1d3(2 * np.pi * fk, ck.astype(complex), dts, isign=-1, eps=1e-12))
        else:
            vals = np.concatenate([np.abs(np.exp(-2j * np.pi * np.outer(dts[i:i + 256], fk)) @ ck)
                                   for i in range(0, dts.size, 256)])
        i = int(np.argmax(vals))
        res = minimize_scalar(lambda t: -O(t), bounds=(dts[i] - step, dts[i] + step), method="bounded",
                              options={"xatol": step / 100})
        m, dt = (-res.fun, res.x) if -res.fun >= vals[i] else (vals[i], dts[i])
    m = float(m / (na * nb))
    return (m, float(dt)) if return_dt else m


def check_grid(f, dt_max):
    """Warn if the frequency grid cannot resolve the phase 2 pi f dt of time shifts or delays up to dt_max."""
    worst = np.max(np.diff(f)) * dt_max
    if worst > 0.1:
        warnings.warn(f"max(df) * dt_max = {worst:.2f} > 0.1: the frequency grid may not resolve time "
                      "shifts / lensing delays this large. Use a finer grid or a smaller dt_max.")


@dataclass
class ArraySetup:
    """
    The unlensed source and the analysis settings for any waveform code and noise curve, on any
    frequency grid (e.g. LISA with lisa_mbhb).

    source       (mchirp, q, chi1z, chi2z) of the injected binary, in the units template_fn expects
    f            frequency grid [Hz] (uniform or log-spaced)
    template_fn  template_fn(mchirp, q, chi1z, chi2z) -> h on the grid f: shape (n_f,), or
                 (n_channels, n_f) for stacked channels (e.g. TDI A, E); the extrinsic parameters
                 (sky position, distance, tc, ...) are fixed inside it
    psd          noise PSD on the grid: (n_f,) (e.g. the sky-averaged Sn(f)) or (n_channels, n_f)
    dt_max       largest time shift [s] searched by the match; it must exceed the lensing delays
                 (default: 0.1 / max(df), the largest shift the grid resolves)
    f_lower, f_upper   band where the lens factor is applied (default: the whole grid)
    bounds, sigma      template-parameter bounds and spread of the extra starts; default relative to
                 the source: mchirp in [0.5, 2] x mchirp_0, spread 1 %; q in [1, 20]; spins in +-0.99
    lens_options how the lens factor is computed (see LENS_OPTIONS); default {}: LENS_OPTIONS
    """
    source: tuple
    f: np.ndarray
    template_fn: object
    psd: np.ndarray
    dt_max: float = None
    f_lower: float = None
    f_upper: float = None
    convention: str = "lal"
    bounds: tuple = None
    sigma: tuple = None
    lens_options: dict = field(default_factory=dict)

    def __post_init__(self):
        self.f = np.asarray(self.f, dtype=float)
        if self.dt_max is None:
            self.dt_max = 0.1 / float(np.max(np.diff(self.f)))
        check_grid(self.f, self.dt_max)
        mc = float(self.source[0])
        if self.bounds is None:
            self.bounds = ((0.5 * mc, 2.0 * mc), (1.0, 20.0), (-0.99, 0.99), (-0.99, 0.99))
        if self.sigma is None:
            self.sigma = (0.01 * mc, 0.1, 0.05, 0.05)
        self.f_lower = float(self.f.min()) if self.f_lower is None else self.f_lower
        self.f_upper = float(self.f.max()) if self.f_upper is None else self.f_upper

    def template(self, theta):
        return np.asarray(self.template_fn(*theta))

    def lensed(self, h, model, params, return_info=False):
        """h on the grid f times the lens factor (F = 1 outside [f_lower, f_upper])."""
        opts = _lens_options(self.lens_options)
        if opts["check_delays"]:
            _check_delays(model, params, f=self.f)
        F, info = lens_factor(self.f, model, params, self.f_lower, self.f_upper, self.convention, opts,
                              return_info=True)
        out = h * F
        return (out, info) if return_info else out

    def match(self, a, b, psd=None):
        return grid_match(a, b, self.psd if psd is None else psd, self.f, self.dt_max)


# fitting factor
def lensed_signal(setup, lens_model, lens_params, h=None):
    """The source waveform multiplied by the lens model's factor (F = 1 outside [f_lower, f_upper]);
    lens_params holds MLz and the lens parameters."""
    h = setup.template(setup.source) if h is None else h
    return setup.lensed(h, lens_model, lens_params)


def _initial_simplex(x0, step, lo, hi):
    """
    Simplex with vertices x0 + step_i e_i (flipped inward at a bound).
    
    """
    simplex = [x0]
    for i in range(len(x0)):
        v = x0.copy()
        v[i] = x0[i] + step[i] if x0[i] + step[i] <= hi[i] else x0[i] - step[i]
        simplex.append(v)
    return np.array(simplex)


def fitting_factor(signal, setup, psd=None, x0=None, bounds=None, sigma=None, n_starts=6, seed=None,
                   xatol=1e-3, fatol=1e-6, maxiter=3000):
    """
    Maximise the match between `signal` and the setup's unlensed templates over (mchirp, q, chi1z, chi2z).
    The first Nelder-Mead start is x0 (default: the true source), the others x0 + N(0, sigma). The search
    runs in coordinates scaled by sigma, so xatol is in units of sigma (the same for a 30 Msun and a 1e6
    Msun binary). bounds / sigma default to the setup's. Returns (FF, best_theta, runs) with
    runs = [(match, theta), ...], best first.
    """
    bounds = setup.bounds if bounds is None else bounds
    sigma = np.asarray(setup.sigma if sigma is None else sigma, dtype=float)
    rng = np.random.default_rng(seed)
    lo, hi = np.array(bounds, dtype=float).T
    x0 = np.asarray(setup.source if x0 is None else x0, dtype=float)
    zlo, zhi = (lo - x0) / sigma, (hi - x0) / sigma                 # scaled coordinates z = (x - x0) / sigma

    def mismatch(z):
        try:
            h = setup.template(x0 + sigma * z)
        except Exception:                     # waveform failed at an edge of parameter space
            return 1.0
        return 1.0 - setup.match(signal, h, psd)

    runs = []
    for k in range(n_starts):
        start = np.clip(np.zeros(4) if k == 0 else rng.normal(0.0, 1.0, 4), zlo + 1e-9, zhi - 1e-9)
        res = minimize(mismatch, start, method="Nelder-Mead", bounds=list(zip(zlo, zhi)),
                       options={"xatol": xatol, "fatol": fatol, "maxiter": maxiter,
                                "initial_simplex": _initial_simplex(start, np.ones(4), zlo, zhi)})
        runs.append((1.0 - float(res.fun), np.clip(x0 + sigma * res.x, lo, hi)))
    runs.sort(key=lambda r: r[0], reverse=True)
    return runs[0][0], runs[0][1], runs


def lens_fitting_factor(setup, lens_model, lens_params, psd=None, **ff_kw):
    """FF for one lens: returns dict(FF, best (theta), match_unlensed (match of the lensed signal with the
    unlensed source itself), time, lens_info (how the lens factor was computed: route, w_switch, GO error
    at the switch, w range))."""
    t0 = time.time()
    h0 = setup.template(setup.source)
    try:
        sig, info = setup.lensed(h0, lens_model, lens_params, return_info=True)
    except TypeError:                          # a custom setup whose lensed() has no return_info
        sig, info = setup.lensed(h0, lens_model, lens_params), {}
    m0 = setup.match(sig, h0, psd)
    ff, best, _ = fitting_factor(sig, setup, psd=psd, **ff_kw)
    return dict(FF=ff, best=best, match_unlensed=m0, time=time.time() - t0, lens_info=info)


def _grid_point(args):
    setup, lens_model, params, ff_kw = args
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            r = lens_fitting_factor(setup, lens_model, params, **ff_kw)
        except Exception as e:                     # keep the grid going; report the failure
            r = dict(FF=np.nan, best=np.full(4, np.nan), match_unlensed=np.nan, time=0.0, error=repr(e),
                     lens_info={})
    # keep the lens-factor and delay warnings (they say how accurate this point is); drop library noise
    r["warnings"] = sorted({str(w.message) for w in caught
                            if str(w.message).startswith(("lens factor", "lensing delay", "geometric", "max(df)"))})
    return r


def _limit_threads(n):
    """
    Worker initializer:
    At most n threads for OpenMP (FINUFFT, LAL), BLAS and numexpr in this process.
    The environment variables cover libraries that start later; threadpoolctl also limits
    the ones already loaded.
    """
    global _LIMITS
    for v in _THREAD_ENV:
        os.environ[v] = str(n)
    try:
        from threadpoolctl import threadpool_limits
        _LIMITS = threadpool_limits(limits=n)
    except ImportError:
        pass


_KILLED = ("worker process killed while computing this point (most likely out of memory: lower n_workers or "
           "lens_options['max_memory_gb'])")


def _fork_context():
    """'fork' where available (Linux, macOS): workers start from the parent's state, so scripts need no
    `if __name__ == "__main__":` guard."""
    return mp.get_context("fork") if "fork" in mp.get_all_start_methods() else None


def _run_batch(batch, n_workers, threads, store):
    """Run the (idx, task) items of batch in a fresh pool, storing results as they finish. Returns the items
    left unfinished because a worker died (the pool is then broken)."""
    finished = set()
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=_fork_context(), initializer=_limit_threads,
                             initargs=(int(threads),)) as pool:
        futs = {pool.submit(_grid_point, task): k for k, (idx, task) in enumerate(batch)}
        try:
            for fut in as_completed(futs):
                k = futs[fut]
                r = fut.result()                       # raises BrokenProcessPool if a worker died
                store(*batch[k], r)
                finished.add(k)
        except BrokenProcessPool:
            for fut, k in futs.items():                # results that arrived before the break
                if k not in finished and fut.done() and not fut.cancelled() and fut.exception() is None:
                    store(*batch[k], fut.result())
                    finished.add(k)
    return [it for k, it in enumerate(batch) if k not in finished]


def _run_parallel(items, n_workers, threads, store, recycle=20, verbose=True):
    """
    Grid points in parallel processes, robust to workers killed by the OS (out of memory, scheduler limits):
    * the pool is restarted every recycle x n_workers points, which releases memory that long-lived
      workers accumulate;
    * when a worker dies, the points that were not finished are queued again; a point that was in a broken
      pool twice runs alone in its own process, and if that process dies too the point is stored as failed
      (FF = NaN with the reason) instead of ending the grid.
    """
    queue, broken = list(items), {}
    while queue:
        hard = [it for it in queue if broken.get(it[0], 0) >= 2]
        if hard:
            it = hard[0]
            queue.remove(it)
            if not _run_batch([it], 1, threads, store):
                continue
            store(*it, dict(FF=np.nan, best=np.full(4, np.nan), match_unlensed=np.nan, time=0.0, error=_KILLED,
                            lens_info={}, warnings=[]))
            continue
        batch, queue = queue[:recycle * n_workers], queue[recycle * n_workers:]
        left = _run_batch(batch, n_workers, threads, store)
        if left:
            if verbose:
                print(f"      a worker process died (out of memory?); {len(left)} unfinished point(s) queued again",
                      flush=True)
            for it in left:
                broken[it[0]] = broken.get(it[0], 0) + 1
            queue = left + queue


def fitting_factor_grid(setup, lens_model, grid, fixed=None, n_workers=1, threads_per_worker=1, outfile=None,
                        verbose=True, recycle=20, **ff_kw):
    """
    FF on the Cartesian grid of lens parameters `grid` = {name: values, ...} (axes in this order),
    with the remaining lens parameters in `fixed` = {name: value} (or the model's defaults). MLz may be
    on the grid or fixed, like any other parameter.

    setup       PyCBCSetup or ArraySetup (or any object with source, bounds, sigma, template(theta),
                lensed(h, model, params) and match(a, b, psd=None))
    n_workers   processes running grid points in parallel (None: all cores). Each wave-optics solve then
                gets 70 % of the available memory / n_workers (unless setup.lens_options sets
                max_memory_gb); a worker the OS kills anyway does not stop the grid (see _run_parallel)
    threads_per_worker  threads each worker may use (OpenMP, BLAS); only applied with n_workers > 1
    outfile     .npz file: the results are saved after every point, and a rerun resumes from it
    recycle     worker processes are restarted every recycle x n_workers points (releases their memory)
    ff_kw       passed to fitting_factor (n_starts, seed, bounds, sigma, xatol, ...)

    Returns a dict: 'axes' (names), one array per axis, 'FF', 'match_unlensed' (shape of the grid),
    'best' (grid shape + (4,): mchirp, q, spin1z, spin2z of the best template), 'fixed', and from the lens
    factor 'w_switch' (dimensionless switch frequency to geometric optics; NaN: wave optics only) and
    'go_error' (GO error at the switch, relative to sum_j sqrt|mu_j|).
    """
    model = get_lens_model(lens_model)
    fixed = dict(fixed or {})
    names = tuple(grid)
    axes = [np.atleast_1d(np.asarray(grid[n], dtype=float)) for n in names]
    missing = [p for p in model.all_parameters if p not in names and p not in fixed and p not in model.defaults]
    if missing:
        raise ValueError(f"lens model '{model.name}' needs {missing} on the grid or in `fixed` "
                         f"(parameters: {', '.join(model.all_parameters)})")
    unknown = [p for p in list(names) + list(fixed) if p not in model.all_parameters]
    if unknown:
        raise ValueError(f"{unknown} are not parameters of lens model '{model.name}' ({', '.join(model.all_parameters)})")

    shape = tuple(a.size for a in axes)
    FF, M0 = np.full(shape, np.nan), np.full(shape, np.nan)
    best, done = np.full(shape + (4,), np.nan), np.zeros(shape, dtype=bool)
    WSW, GOE = np.full(shape, np.nan), np.full(shape, np.nan)
    if outfile and os.path.exists(outfile):
        old = np.load(outfile, allow_pickle=True)
        if tuple(old["axes"]) == names and all(np.array_equal(old[n], a) for n, a in zip(names, axes)):
            FF, M0, best, done = old["FF"], old["match_unlensed"], old["best"], old["done"]
            if "w_switch" in old.files:
                WSW, GOE = old["w_switch"], old["go_error"]
            if verbose:
                print(f"resuming from {outfile}: {done.sum()} of {done.size} points done")
        else:
            warnings.warn(f"{outfile} holds a different grid; starting afresh (it will be overwritten)")

    todo = [idx for idx in itertools.product(*(range(n) for n in shape)) if not done[idx]]
    if hasattr(setup, "get_psd"):
        setup.get_psd()                        # computed once here and shipped to the workers
    tasks = [(setup, model, {**fixed, **{n: float(a[i]) for n, a, i in zip(names, axes, idx)}}, dict(ff_kw))
             for idx in todo]

    def save():
        if outfile:
            np.savez(outfile, axes=np.array(names), FF=FF, match_unlensed=M0, best=best, done=done,
                     w_switch=WSW, go_error=GOE,
                     fixed=np.array([fixed], dtype=object), **{n: a for n, a in zip(names, axes)})

    def store(idx, task, r):
        FF[idx], M0[idx], best[idx], done[idx] = r["FF"], r["match_unlensed"], r["best"], True
        info = r.get("lens_info") or {}
        WSW[idx] = info.get("w_switch", np.nan)
        GOE[idx] = info.get("go_error_at_switch", np.nan)
        save()
        if verbose:
            p = ", ".join(f"{n}={task[2][n]:.4g}" for n in names)
            msg = r.get("error") or f"FF={r['FF']:.4f}  match(unlensed)={r['match_unlensed']:.4f}  [{r['time']:.0f} s]"
            if np.isfinite(WSW[idx]):
                msg += f"  (GO above w={WSW[idx]:.4g})"
            print(f"[{done.sum()}/{done.size}] {p}: {msg}", flush=True)
            for w in r.get("warnings", []):
                print(f"      warning: {w}", flush=True)

    n_workers = int(n_workers) if n_workers else (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
    if n_workers == 1 or len(tasks) <= 1:
        for idx, task in zip(todo, tasks):
            store(idx, task, _grid_point(task))
    else:
        lopts = dict(getattr(setup, "lens_options", None) or {})
        if hasattr(setup, "lens_options") and lopts.get("max_memory_gb") is None:
            avail = available_memory_gb()
            gb = 0.7 * avail / n_workers - _BASE_GB    # per worker: its share minus Python + PyCBC/LAL
            if gb < 0.3:
                warnings.warn(f"{avail:.1f} GB of memory for {n_workers} workers leaves {max(gb, 0):.2f} GB per "
                              "wave-optics solve; wave optics will stop at low frequency (GO above). Use fewer workers "
                              "or request more memory.")
            gb = max(gb, 0.3)
            setup = copy.copy(setup)
            setup.lens_options = dict(lopts, max_memory_gb=gb)
            tasks = [(setup,) + t[1:] for t in tasks]
            if verbose:
                print(f"{n_workers} workers, {avail:.1f} GB available: up to {gb:.2f} GB per wave-optics solve",
                      flush=True)
        _run_parallel(list(zip(todo, tasks)), n_workers, threads_per_worker, store, recycle=recycle, verbose=verbose)
    out = dict(axes=names, FF=FF, match_unlensed=M0, best=best, fixed=fixed, w_switch=WSW, go_error=GOE)
    out.update({n: a for n, a in zip(names, axes)})
    return out