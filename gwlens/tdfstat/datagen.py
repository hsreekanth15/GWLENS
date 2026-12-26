"""
Generate TDFstat input data for several segments and detectors.

This module is a Python port of ``datagen.c`` and ``get_barycenter.c`` from
the TDFstat package (port by Sreekanth Harikumar). It produces, for every
segment and detector:

* the ephemeris files ``DetSSB.bin``, ``rDet.bin`` and ``rSSB.bin``;
* a time series ``xdat_<segment>_<band>.bin`` of Gaussian noise, optionally
  with a continuous-wave (CW) signal added, and optionally with that signal
  magnified by gravitational microlensing.

Most of the code follows the C code in TDFstat closely, in particular the
ephemeris generation and the Gaussian noise generation.

The most important parts for the lensing are the :class:`LensingModel` and
:class:`SolverLensingModel` classes and the :func:`prepare_lensing` function.

See Also
--------
sigen.TimeSeries : The CW signal generator used by :func:`generate_signal`.

References
----------
.. [1] TDFstat, https://github.com/Polgraw/TDFstat
.. [2] TDFstat input data, https://polgraw.github.io/TDFstat/input_data/

Examples
--------
Run from the command line with a configuration file holding a ``[tdfstat]``
section (and ``[cwsignal]`` / ``[lensing]`` sections when used)::

    python -m gwlens.datagen params.ini
"""

import argparse
import ast
import operator
import os
import sys
import math
import configparser
from pathlib import Path
import shutil
import h5py
from types import SimpleNamespace
from . import constants
import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline
from gwlens.tools.utilities import spline_eval_chunked
try:                       # datagen imported as part of the gwlens package
    from .utils import get_fpo,suggest_bands,get_detector, gps2mjd,sid, get_psd_for_detector, mkdir_p, _SITE_XYZ, get_position,interpolate_psd
except ImportError:        # run directly from its folder
    from utils import get_fpo,suggest_bands,get_detector, gps2mjd,sid, get_psd_for_detector, mkdir_p, _SITE_XYZ, get_position,interpolate_psd
from gwlens import microlensing
from gwlens.solver import lensmodels
import lal
import lalpulsar
try:
    from .sigen import TimeSeries
except ImportError:
    from sigen import TimeSeries

# Constants from the original C code in TDFSTAT
EPSILON = constants.EPSILON
SIDEREAL_DAY = constants.SIDEREAL_DAY
C_SI = constants.C_SI

# Signal parameters read from the [cwsignal] section (all floats).
_SIGNAL_KEYS = (
    "h0", "frequency", "spin_down", "ra", "dec",
    "wobble_angle", "inclination", "polarization", "reference_phase",
)
_SIGNAL_DEFAULTS = {
    "wobble_angle": math.pi / 2,
    "reference_phase": 0.0,
}

def generate_gaussian_data(N, amp, sigma, dataout, maskfile=None, signal=None):
    """
    Write Gaussian noise, optionally with a signal added, to a binary file.

    Python version of ``gauss-xdat-mask.c`` in TDFstat. Draws `N` samples
    ``amp * Normal(0, sigma)``, adds `signal` if one is given, zeroes the
    samples where the mask is (numerically) zero and writes the result as
    float32 to `dataout`.

    Parameters
    ----------
    N : int
        Number of samples to generate. Must be positive.
    amp : float
        Amplitude multiplying the unit-scaled noise.
    sigma : float
        Standard deviation of the Gaussian noise.
    dataout : str or path-like
        Path of the output file (raw float32, native byte order).
    maskfile : str or path-like, optional
        Path of a raw float32 mask file of `N` values. Samples where
        ``|mask| < 1e-30`` are set to zero. If the file holds fewer than `N`
        values, the missing ones count as zero (masked) and a warning is
        printed. Default is None (no mask).
    signal : array_like, optional
        Signal of length `N`, in the same units as the noise, added to the
        noise before masking. Default is None (noise only).

    Returns
    -------
    int
        0 on success, 1 on failure (invalid `N`, length mismatch between
        `signal` and `N`, or an unreadable mask or unwritable output file).

    Notes
    -----
    The random generator is seeded from ``os.urandom``, as the C code seeds
    from ``/dev/urandom``, so every call gives a different realisation.

    References
    ----------
    .. [1] https://github.com/Polgraw/TDFstat/blob/main/genseg/gauss-xdat-mask.c
    """
    if N <= 0:
        sys.stderr.write(f"Invalid N: {N}\n")
        return 1

    seed = int.from_bytes(os.urandom(4), "little")   # like /dev/urandom seeding
    rng = np.random.default_rng(seed)
    x = (amp * rng.normal(0.0, sigma, size=N)).astype(np.float32)

    if signal is not None:
        if len(signal) != N:
            sys.stderr.write(
                f"Signal length {len(signal)} does not match N = {N}\n"
            )
            return 1
        x += np.asarray(signal, dtype=np.float32)

    if maskfile is not None:
        try:
            zmask = np.fromfile(maskfile, dtype=np.float32, count=N)
        except OSError as e:
            sys.stderr.write(f"Opening mask file: {e}\n")
            return 1
        if zmask.size != N:
            sys.stderr.write(
                f"Warning: expected {N} floats, read {zmask.size} in mask file.\n"
            )
        else:
            print(f"Mask file read successfully ({zmask.size} floats).")
        m = np.zeros(N, dtype=np.float32)
        m[: zmask.size] = zmask
        x[np.abs(m) < 1e-30] = 0.0

    try:
        x.tofile(dataout)
    except OSError as e:
        sys.stderr.write(f"Opening output file: {e}\n")
        return 1

    kind = "noise + signal" if signal is not None else "noise"
    print(f"Data written to {dataout} ({N} samples, {kind})")
    return 0



# Barycentring  (get_barycenter)

def get_barycenter(gps1, site, edat, N, dt):
    """
    Detector position relative to the Solar System barycentre, sample by sample.

    Python version of ``get_barycenter.c``. For each of the `N` sample times
    ``gps1 + i * dt``, ``XLALBarycenter`` is evaluated for three sky
    directions, along the x, y and z axes, so that the returned delays are the
    Cartesian components of the detector's position.

    Parameters
    ----------
    gps1 : float
        GPS time of the first sample [s].
    site : str
        Detector name, used as the key into ``_SITE_XYZ`` for the detector's
        Earth-fixed position [m]. An unknown site prints a warning and uses
        the origin (Earth's centre).
    edat : lalpulsar.EphemerisData
        Earth and Sun ephemerides, as returned by ``lalpulsar.InitBarycenter``.
    N : int
        Number of samples.
    dt : float
        Sample spacing [s].

    Returns
    -------
    DetSSB : ndarray of float64, shape (3 * N,)
        Detector position relative to the SSB in units of `dt`:
        ``DetSSB[3*i + k] = emit.deltaT / dt`` for axis ``k`` (0, 1, 2 = x, y, z).
    rDet : ndarray of float64, shape (3 * N,)
        The part of the delay due to Earth's rotation (the detector relative to
        Earth's centre) in units of `dt`: ``rDet[3*i + k] = emit.erot / dt``.

    Notes
    -----
    The GPS time is split into whole seconds and nanoseconds before building
    the ``LIGOTimeGPS``, as in the C code.
    """
    DetSSB = np.empty(3 * N, dtype=np.float64)
    rDet = np.empty(3 * N, dtype=np.float64)

    baryinput = lalpulsar.BarycenterInput()
    earth = lalpulsar.EarthState()
    emit = lalpulsar.EmissionTime()

    xyz = _SITE_XYZ.get(site)
    if xyz is None:
        sys.stderr.write(
            "No coordinates found for detector site, using defaults\n"
        )
        xyz = (0.0, 0.0, 0.0)
    # positions in light seconds
    baryinput.site.location[0] = xyz[0] / C_SI
    baryinput.site.location[1] = xyz[1] / C_SI
    baryinput.site.location[2] = xyz[2] / C_SI

    # The three sky directions probed, matching get_barycenter.c.
    directions = ((0.0, 0.0), (math.pi / 2, 0.0), (0.0, math.pi / 2))

    for i in range(N):
        gps = gps1 + i * dt
        sec = int(math.floor(gps))                 # split into s + ns as in C
        ns = int((gps - sec) * 1.0e9)
        baryinput.tgps = lal.LIGOTimeGPS(sec, ns)
        lalpulsar.BarycenterEarth(earth, baryinput.tgps, edat)

        for k, (alpha, delta) in enumerate(directions):
            baryinput.alpha = alpha
            baryinput.delta = delta
            baryinput.dInv = 0.0
            lalpulsar.Barycenter(emit, baryinput, earth)
            DetSSB[3 * i + k] = emit.deltaT / dt
            rDet[3 * i + k] = emit.erot / dt

    return DetSSB, rDet


def generate_ephemeris_segment(gps_start, ndays, detector_name, output_dir, N, bandwidth, earth_ephem, sun_ephem):
    """
    Compute and write the ephemeris files for one segment and one detector.

    Writes three raw float64 files to `output_dir`:

    * ``DetSSB.bin``: the detector position relative to the SSB, ``3 * N``
      values, followed by two scalars, the sidereal phase ``phir`` at the
      segment start and the obliquity of the ecliptic ``EPSILON``;
    * ``rDet.bin``: the detector position relative to Earth's centre, ``3 * N``
      values;
    * ``rSSB.bin``: Earth's centre relative to the SSB,
      ``DetSSB - rDet``, ``3 * N`` values.

    All positions are in units of the sample spacing ``dt = 1 / (2 * bandwidth)``.

    Parameters
    ----------
    gps_start : float
        GPS time of the first sample of the segment [s].
    ndays : int
        Segment length in sidereal days. Not used here (the length is set by
        `N`); kept to match the C interface.
    detector_name : str
        Detector name (e.g. ``"H1"``, ``"L1"``, ``"V1"``).
    output_dir : str or path-like
        Directory for the output files; created if it does not exist.
    N : int
        Number of samples in the segment.
    bandwidth : float
        Width of the frequency band [Hz]; sets ``dt = 1 / (2 * bandwidth)``.
    earth_ephem : str
        Path of the LAL Earth ephemeris file.
    sun_ephem : str
        Path of the LAL Sun ephemeris file.

    Returns
    -------
    tuple of (ndarray, float) or None
        ``(DetSSB, phir)``, so the signal generator can reuse them: `DetSSB` is
        the flat ``(3 * N,)`` array in units of ``dt`` and `phir` the sidereal
        phase [rad] at `gps_start`. None if the output directory cannot be
        created.

    Notes
    -----
    The C code computes ``phir = sid(gps2mjd(gps_start), elam)``. Here
    :func:`utils.sid` takes the GPS time directly and uses LAL's GMST.
    A failure to write one of the files is reported but does not stop the
    function.
    """
    dt = 1.0 / (2.0 * bandwidth)

    detector = get_detector(detector_name)

    if mkdir_p(output_dir) != 0:
        sys.stderr.write(f"Failed to create directory {output_dir}\n")
        return None

    position = get_position(detector)
    elam = position[1]
    # C: mjd1 = gps2mjd(gps_start); phir = sid(mjd1, elam).
    # See sid() note -- using LAL GMST(gps) as a correct stand-in.
    phir = sid(gps_start, elam)

    edat = lalpulsar.InitBarycenter(earth_ephem,sun_ephem)

    DetSSB, rDet = get_barycenter(gps_start, detector, edat, N, dt)

    # DetSSB.bin holds 3N values plus the two trailing scalars (phir, epsilon).
    detssb_out = np.empty(3 * N + 2, dtype=np.float64)
    detssb_out[: 3 * N] = DetSSB
    detssb_out[3 * N] = phir
    detssb_out[3 * N + 1] = EPSILON

    rSSB = DetSSB - rDet   # rSSB[j] = DetSSB[j] - rDet[j]

    for fname, arr in (
        ("DetSSB.bin", detssb_out),
        ("rDet.bin", rDet),
        ("rSSB.bin", rSSB),
    ):
        path = os.path.join(output_dir, fname)
        try:
            arr.astype(np.float64).tofile(path)
        except OSError:
            sys.stderr.write(f"Error opening file {path}\n")

    return DetSSB, phir



# Signal generation (bridge to sigen.TimeSeries)

def build_detector(det_name, segment, band, ov, gps_start, N, bandwidth, fpo,
                   DetSSB, phir, strain=None):
    """
    Wrap one segment's data in the detector object ``sigen.TimeSeries`` expects.

    Time is measured in seconds from `gps_start`. `DetSSB` is converted back
    from units of ``dt`` (as stored in ``DetSSB.bin``) to light-seconds and
    reshaped to ``(N, 3)``. With the usual ``bandwidth = 0.5`` Hz, ``dt = 1`` s,
    so seconds and samples coincide.

    Parameters
    ----------
    det_name : str
        Detector name (e.g. ``"H1"``).
    segment : str or int
        Segment label (e.g. ``"001"``).
    band : int
        Band number.
    ov : float
        Band overlap parameter, as used by :func:`utils.get_fpo`.
    gps_start : float
        GPS time of the first sample of the segment [s].
    N : int
        Number of samples in the segment.
    bandwidth : float
        Width of the frequency band [Hz].
    fpo : float
        Lower edge of the band [Hz].
    DetSSB : ndarray, shape (3 * N,)
        Detector position relative to the SSB in units of ``dt``, as returned
        by :func:`generate_ephemeris_segment`.
    phir : float
        Sidereal phase at `gps_start` [rad].
    strain : ndarray of float64, shape (N,), optional
        Array into which ``TimeSeries`` adds the signal, in place. Default is
        None, a zero array, so that afterwards it holds the pure signal.

    Returns
    -------
    types.SimpleNamespace
        Detector object with the attributes ``sigen.TimeSeries`` reads:
        ``name``, ``segment``, ``band``, ``overlap``, ``start_time``,
        ``delta_t``, ``duration``, ``starting_frequency``,
        ``sampling_frequency``, ``bandwidth``, ``time_array``,
        ``time_square_array``, ``t_plus_t2_over_2``,
        ``ephemeris`` (with ``DetSSB`` of shape ``(N, 3)`` in light-seconds and
        ``phir``), ``longitude_radians``, ``orientation_radians`` and
        ``time_domain_strain``.

    Notes
    -----
    ``longitude_radians`` holds the detector **latitude**: ``sigen`` uses this
    attribute as the site angle in the JKS amplitude modulation functions
    a(t), b(t), where the angle is the latitude. The name is kept for
    compatibility. ``orientation_radians`` is the detector orientation
    angle gamma.
    """
    if strain is None:
        strain = np.zeros(N, dtype=np.float64)
    dt = 1.0 / (2.0 * bandwidth)
    latitude, _longitude, _height, gamma = get_position(get_detector(det_name))
    t = np.arange(N, dtype=np.float64) * dt

    return SimpleNamespace(
        name=det_name,
        segment=segment,
        band=band,
        overlap=ov,
        start_time=gps_start,
        delta_t=dt,
        duration=N * dt,
        starting_frequency=fpo,
        sampling_frequency=1.0 / dt,
        bandwidth=bandwidth,
        time_array=t,
        time_square_array=t ** 2,
        t_plus_t2_over_2=0.5 * t ** 2,
        ephemeris=SimpleNamespace(DetSSB=DetSSB.reshape(N, 3) * dt, phir=phir),
        # sigen reads this attribute as the site angle in the JKS a(t), b(t)
        # formulas, where the angle is the detector LATITUDE. The attribute name
        # is kept for compatibility; the value passed is the latitude.
        longitude_radians=latitude,
        orientation_radians=gamma,
        time_domain_strain=strain,
    )


# Safe parsing of numbers such as "np.pi/2" in the .ini file (no eval()).
_EXPR_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_EXPR_MODULES = ("np", "numpy", "math")
_EXPR_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow,
}
_EXPR_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def parse_number(text):
    """
    Parse a number or a simple arithmetic expression into a float, safely.

    The expression is parsed with :mod:`ast` and evaluated node by node, so no
    arbitrary code can run (no ``eval``).

    Parameters
    ----------
    text : str
        The text to parse. Allowed: int and float literals; the constants
        ``pi``, ``e`` and ``tau``, also written as ``np.pi``, ``numpy.pi`` or
        ``math.pi``; the operators ``+ - * / **``; unary ``+`` and ``-``; and
        parentheses.

    Returns
    -------
    float
        The value of the expression.

    Raises
    ------
    ValueError
        If `text` is not valid syntax, contains anything not allowed above,
        divides by zero or overflows.

    Examples
    --------
    >>> parse_number("np.pi/2")
    1.5707963267948966
    >>> parse_number("-0.25*pi")
    -0.7853981633974483
    >>> parse_number("1e-24")
    1e-24
    """
    def _eval(node):
        """Evaluate one AST node; raise ValueError for anything not allowed."""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _EXPR_BINOPS:
            return _EXPR_BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _EXPR_UNARYOPS:
            return _EXPR_UNARYOPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Name) and node.id in _EXPR_CONSTANTS:
            return _EXPR_CONSTANTS[node.id]
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id in _EXPR_MODULES and node.attr in _EXPR_CONSTANTS):
            return _EXPR_CONSTANTS[node.attr]
        raise ValueError("unsupported expression")

    try:
        return float(_eval(ast.parse(text.strip(), mode="eval").body))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as e:
        raise ValueError(f"cannot parse {text!r} as a number ({e})") from None


def read_signal_params(config):
    """
    Read the CW signal parameters from the ``[cwsignal]`` section.

    Each value is parsed with :func:`parse_number`, so expressions such as
    ``np.pi/2`` are accepted.

    Parameters
    ----------
    config : configparser.ConfigParser
        The parsed configuration file.

    Returns
    -------
    dict of str to float or None
        The parameters ``h0``, ``frequency`` [Hz], ``spin_down`` [Hz/s],
        ``ra`` [rad], ``dec`` [rad], ``wobble_angle`` [rad], ``inclination``
        [rad], ``polarization`` [rad] and ``reference_phase`` [rad].
        ``wobble_angle`` defaults to pi/2 and ``reference_phase`` to 0; the
        others are required. None (with a message on stderr) if the section
        is missing, a required key is missing or a value cannot be parsed.
    """
    if not config.has_section("cwsignal"):
        sys.stderr.write("write_signal = true but there is no [cwsignal] section.\n")
        return None
    sec = config["cwsignal"]
    params = {}
    missing = []
    for key in _SIGNAL_KEYS:
        if key in sec:
            try:
                params[key] = parse_number(sec[key])
            except ValueError as e:
                sys.stderr.write(f"[cwsignal] {key}: {e}\n")
                return None
        elif key in _SIGNAL_DEFAULTS:
            params[key] = _SIGNAL_DEFAULTS[key]
        else:
            missing.append(key)
    if missing:
        sys.stderr.write(f"[cwsignal] section is missing: {', '.join(missing)}\n")
        return None
    return params



# Lensing: amplification factor F = |F| exp(i arg F) along the microlensing track

LENS_MODEL_PARAMETERS = {
    "point": ["w_values", "y_values", "results"],
    "sis": ["w_values", "y_values", "results"],
    "nfw": ["w_values", "y_values", "rs_values", "results"],
    "dpbh": ["w_values", "y_values", "f_pbh_values", "m_pbh_values", "results"],
}

# Axes of `results` beyond (w, y), and the [lensing] key selecting a value on each.
_LENS_SELECTION_KEYS = {
    "f_pbh_values": "f_pbh",
    "m_pbh_values": "m_pbh",
    "rs_values": "rs",
}

# The microlensing timescales (Einstein crossing time, impact parameter) are in
# days. Change this if your microlensing module uses a different unit.
_SECONDS_PER_DAY = 86400.0

# w = 8*pi*G*M_Lz*f / c^3, the dimensionless frequency, M_Lz in solar masses.
_W_FACTOR = 8.0 * math.pi * lal.G_SI * lal.MSUN_SI / lal.C_SI ** 3


def _load_hdf5_table(file_path, lens_model):
    """
    Load the datasets of a lens lookup table from an HDF5 file.

    Parameters
    ----------
    file_path : str or path-like
        Path of the HDF5 file.
    lens_model : str
        Lens model, a key of ``LENS_MODEL_PARAMETERS`` (``"point"``,
        ``"sis"``, ``"nfw"`` or ``"dpbh"``). It sets which datasets are read.

    Returns
    -------
    dict of str to ndarray
        Each dataset listed in ``LENS_MODEL_PARAMETERS[lens_model]``, read in
        full (e.g. ``w_values``, ``y_values``, ``results``).

    Raises
    ------
    ValueError
        If `lens_model` is not supported.
    KeyError
        If a required dataset is missing from the file.
    OSError
        If the file cannot be opened.
    """
    if lens_model not in LENS_MODEL_PARAMETERS:
        raise ValueError(f"Unsupported lens model: {lens_model}")

    params = {}
    with h5py.File(file_path, 'r') as f:
        for param in LENS_MODEL_PARAMETERS[lens_model]:
            if param in f:
                params[param] = f[param][:]
            else:
                raise KeyError(f"Parameter '{param}' not found in HDF5 file for lens model '{lens_model}'.")

    return params


class _FixedWSpline:
    """
    A 1-D spline in y called like a 2-D spline in (w, y).

    Used for lookup tables that hold a single w value: the `w` argument is
    ignored, so the spline takes the ``(w, y, grid=False)`` call that
    ``spline_eval_chunked`` makes.

    Parameters
    ----------
    spline : callable
        A 1-D spline of y, e.g. a :class:`scipy.interpolate.CubicSpline`.
    """

    def __init__(self, spline):
        self._spline = spline

    def __call__(self, w, y, grid=False):
        """
        Evaluate the spline at `y`.

        Parameters
        ----------
        w : float or array_like
            Ignored.
        y : float or array_like
            Points at which to evaluate the spline.
        grid : bool, optional
            Ignored; present for call compatibility.

        Returns
        -------
        ndarray
            The spline values at `y`.
        """
        return self._spline(y)


def build_amplification_splines(lens_data, lens_model, selection):
    """
    Reduce a lens lookup table to a (w, y) grid and spline it.

    ``results`` is indexed ``[w, y, <model parameters>, 0/1]``, the last axis
    being the real and imaginary parts of F. For every model parameter beyond
    w and y, the table value nearest to the one requested in `selection` is
    used (the first value if none is requested).

    Parameters
    ----------
    lens_data : dict of str to ndarray
        The table, as returned by :func:`_load_hdf5_table`.
    lens_model : str
        Lens model, a key of ``LENS_MODEL_PARAMETERS``.
    selection : dict of str to float
        Requested values of the extra model parameters, keyed by
        ``f_pbh``, ``m_pbh`` or ``rs``.

    Returns
    -------
    w_values : ndarray
        The table's grid of dimensionless frequencies.
    y_values : ndarray
        The table's grid of impact parameters.
    real_spline : RectBivariateSpline or _FixedWSpline
        Spline of Re F over (w, y). A :class:`_FixedWSpline` (spline in y
        only) when the table holds a single w.
    imag_spline : RectBivariateSpline or _FixedWSpline
        Spline of Im F, as `real_spline`.
    chosen : dict of str to float
        For each selection key, the table value actually used.

    Raises
    ------
    ValueError
        If ``results`` does not reduce to shape
        ``(w_values.size, y_values.size)`` after the selection.

    Notes
    -----
    The spline degree in each direction is 3 or, for short grids, one less
    than the number of grid points.
    """
    w_values = np.asarray(lens_data["w_values"], dtype=np.float64)
    y_values = np.asarray(lens_data["y_values"], dtype=np.float64)
    results = np.asarray(lens_data["results"])

    index = [slice(None), slice(None)]
    chosen = {}
    for param in LENS_MODEL_PARAMETERS[lens_model]:
        if param in ("w_values", "y_values", "results"):
            continue
        grid = np.asarray(lens_data[param], dtype=np.float64)
        key = _LENS_SELECTION_KEYS.get(param, param)
        value = selection.get(key)
        if value is None:
            j = 0
            print(f"  {key}: not given, using {grid[j]:g} (first in the table)")
        else:
            j = int(np.argmin(np.abs(grid - value)))
            print(f"  {key} = {value:g}, using {grid[j]:g} (nearest in the table)")
        chosen[key] = float(grid[j])
        index.append(j)

    real = np.asarray(results[tuple(index) + (0,)], dtype=np.float64)
    imag = np.asarray(results[tuple(index) + (1,)], dtype=np.float64)
    if real.shape != (w_values.size, y_values.size):
        raise ValueError(
            f"results has shape {real.shape} after selecting the model parameters, "
            f"expected (w_values, y_values) = ({w_values.size}, {y_values.size})"
        )

    if w_values.size == 1:
        # Nothing to interpolate over w: spline in y only, at that single w.
        return (w_values, y_values,
                _FixedWSpline(CubicSpline(y_values, real[0])),
                _FixedWSpline(CubicSpline(y_values, imag[0])),
                chosen)

    kx = min(3, w_values.size - 1)
    ky = min(3, y_values.size - 1)
    return (w_values, y_values,
            RectBivariateSpline(w_values, y_values, real, kx=kx, ky=ky),
            RectBivariateSpline(w_values, y_values, imag, kx=kx, ky=ky),
            chosen)


class LensingModel:
    """
    Amplification factor F(t) along a microlensing track, from a lookup table.

    Time is counted in days from the first sample of the run. The closest
    approach is at `t0`, by default the middle of the run, and the impact
    parameter follows
    ``y(t) = microlensing.MicrolensingImpactparameter(t, y0, t0, TE)``.
    Each sample's time comes from its offset in seconds from the start of the
    run rather than from a sample count, so the track stays aligned with the
    data even though segments are a whole number of samples long while the
    GPS time advances by ``nod`` sidereal days per segment.

    Parameters
    ----------
    real_spline : callable
        Spline of Re F, called as ``real_spline(w, y, grid=False)``.
    imag_spline : callable
        Spline of Im F, called the same way.
    w : float
        Dimensionless frequency ``8 pi G M_Lz f / c^3``.
    TE : float
        Einstein crossing time [days].
    t_obs : float
        Length of the run [days].
    y0 : float
        Minimum (dimensionless) impact parameter.
    delta_t : float
        Sample spacing [s].
    t0 : float, optional
        Time of closest approach [days from the first sample of the run].
        Default is None, the middle of the run (``t_obs / 2``).
    y_range : tuple of (float, float), optional
        Range ``(lo, hi)`` of y covered by the table. When given, a warning is
        printed whenever the track leaves it (the spline is then clamped to
        the edge value). Default is None (no check).
    chunk_size : int, optional
        Number of samples per spline evaluation, to bound memory.
        Default is 500 000.

    Attributes
    ----------
    real_spline, imag_spline : callable
        The splines of Re F and Im F.
    w, TE, t_obs, y0, delta_t, t0, y_range, chunk_size
        As in Parameters; `t0` holds the resolved value.

    See Also
    --------
    SolverLensingModel : The same interface, with F computed by the gwlens
        solvers instead of read from a table.
    """

    def __init__(self, real_spline, imag_spline, w, TE, t_obs, y0, delta_t,
                 t0=None, y_range=None, chunk_size=500_000):
        self.real_spline = real_spline
        self.imag_spline = imag_spline
        self.w = w
        self.TE = TE
        self.t_obs = t_obs                # length of the run [days]
        self.y0 = y0                      # minimum impact parameter
        self.delta_t = delta_t            # sample spacing [s]
        # Time of closest approach, in days from the first sample of the run.
        self.t0 = 0.5 * t_obs if t0 is None else t0
        self.y_range = y_range
        self.chunk_size = chunk_size

    def amplification(self, offset, count):
        """
        Complex amplification factor for a block of consecutive samples.

        Parameters
        ----------
        offset : float
            Time of the first sample, in seconds from the first sample of the
            run.
        count : int
            Number of samples, spaced by ``delta_t``.

        Returns 
        -------
        ndarray of complex, shape (count,)
            F at each sample.
        """
        elapsed = offset + np.arange(count, dtype=np.float64) * self.delta_t
        t = elapsed / _SECONDS_PER_DAY    # days from the start of the run
        y = microlensing.MicrolensingImpactparameter(t, self.y0, self.t0, self.TE)

        if self.y_range is not None:
            lo, hi = self.y_range
            if y.min() < lo or y.max() > hi:
                sys.stderr.write(
                    f"Warning: impact parameter y in [{y.min():.4g}, {y.max():.4g}] "
                    f"leaves the table range [{lo:.4g}, {hi:.4g}]; the spline is "
                    f"clamped to the edge value there, so F stops varying.\n"
                )

        return spline_eval_chunked(
            self.real_spline, self.imag_spline, self.w, y, self.chunk_size
        )


# Lensing computed with the gwlens solvers (no lookup table)
#
# For a continuous wave the frequency, hence w, is fixed and only the source position y moves along the
# microlensing track. F is computed directly with solver1d / solver2d for any lens model registered in
# gwlens.solver.lensmodels (point, sis, cis, nfw, point_shear, sis_shear, nfw_shear, or your own), on a
# grid along the track that is refined until a cubic spline through it reproduces F at the midpoints to
# `track_tolerance`; the samples of every segment are then read off the spline.
#
# Track: u = (t - t0) / TE (t in days), and
#   1D models (parameter y):         y(t) = MicrolensingImpactparameter(t, y0, t0, TE) = sqrt(y0^2 + u^2)
#   2D models (parameters y1, y2):   y(t) = y0 (-sin a, cos a) + u (cos a, sin a),  a = track_angle [rad]
# so that the closest approach to the origin of the lens plane (the lens centre; for the *_shear models
# the point mass / halo at the origin of the macro model) is y0 at t0.

def geometric_mode(value):
    """
    Normalise the ``[lensing] geometric_optics`` setting.

    Parameters
    ----------
    value : str or None
        The setting, case-insensitive. ``None``, ``""``, ``"none"``,
        ``"off"``, ``"false"`` and ``"no"`` mean wave optics everywhere.

    Returns
    -------
    {None, "auto", "fixed", "only"}
        The normalised mode.

    Raises
    ------
    ValueError
        If `value` is none of the accepted settings.
    """
    if value is None:
        return None
    v = str(value).strip().lower()
    if v in ("", "none", "off", "false", "no"):
        return None
    if v in ("auto", "fixed", "only"):
        return v
    raise ValueError(f"geometric_optics must be none, auto, fixed or only, not {value!r}")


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


class SolverLensingModel:
    """
    Amplification factor F(t) along a microlensing track, from the gwlens solvers.

    Works for any lens model of :mod:`gwlens.solver.lensmodels`. F is computed
    on a grid along the track, refined by halving until a cubic spline through
    it reproduces F at the midpoints to `tol`; the samples of every segment are
    then read off that spline. The interface, ``amplification(offset, count)``,
    is the same as :class:`LensingModel`.

    The track variable `s` is the impact parameter y for 1D models (F depends
    on ``|y|`` only), and ``u = (t - t0) / TE`` for 2D models, where the source
    position is ``y0 (-sin a, cos a) + u (cos a, sin a)`` with
    ``a = track_angle``.

    Parameters
    ----------
    model : lensmodels.LensModel
        The lens model.
    lens_params : dict of str to float
        Its parameters other than the source position (e.g. ``rc``,
        ``kappa_s``, ``k``, ``kappa``, ``gamma1``, ``gamma2``).
    w : float
        Dimensionless frequency, fixed for a continuous wave.
    MLz : float
        Redshifted lens mass [M_sun], passed to models that need it.
    TE : float
        Einstein crossing time [days].
    t_obs : float
        Length of the run [days].
    y0 : float
        Minimum (dimensionless) impact parameter.
    delta_t : float
        Sample spacing [s].
    t0 : float, optional
        Time of closest approach [days from the first sample of the run].
        Default is None, the middle of the run.
    track_angle : float, optional
        Direction of motion in the lens plane [rad]; 2D models only.
        Default is 0.
    time_origin : {None, "first_image"}, optional
        Passed to the solvers. None (default) keeps the arrival time as it
        stands, so F carries the slow drift of the images' arrival time along
        the track (a physical phase drift of the CW). ``"first_image"``
        measures F from the first image at every y, removing that drift.
    tol : float, optional
        Largest ``|F_spline - F|`` allowed at the midpoints of the track grid.
        Default is 1e-6.
    chunk_size : int, optional
        Number of samples per spline evaluation, to bound memory.
        Default is 500 000.
    max_points : int, optional
        Largest number of points along the track; refinement stops (with a
        warning) beyond it. Default is 2**20.
    geometric : {None, "auto", "fixed", "only"}, optional
        Use geometric optics (GO, :mod:`gwlens.solver.geometric`) instead of
        the wave solvers where it is accurate.

        * None (default): wave optics everywhere.
        * ``"auto"``: GO on the stretches of the track where probes of the wave
          solver agree with it to `geometric_tol`. Decided once, on a grid
          along the track; wave and GO are blended smoothly at the ends of
          each stretch so the spline stays smooth.
        * ``"fixed"``: GO along the whole track if ``w >= w_switch``, else wave
          optics.
        * ``"only"``: GO everywhere.

        In ``"fixed"`` and ``"only"``, stretches next to a caustic
        (w times the smallest image delay < 10) or without images keep wave
        optics, blended in the same way.
    w_switch : float, optional
        For ``"fixed"``, the switch frequency (required). For ``"auto"``, GO is
        not used below it. Default is None.
    geometric_tol : float, optional
        Accepted ``|F_wave - F_GO| / sum_j sqrt|mu_j|``. Default is 1e-3.
    n_probe : int, optional
        Initial number of wave-optics probes along the track (``"auto"``).
        Default is 32.

    Attributes
    ----------
    dim : int
        Dimension of the lens model (1 or 2).
    t0 : float
        Time of closest approach actually used [days].
    s_range : tuple of (float, float)
        Range of the track variable over the run, slightly padded (not below
        0 for 1D models).
    go_mode : {None, "auto", "only"}
        Where geometric optics is used: nowhere, on `go_intervals`, or
        everywhere.
    go_intervals : list of tuple of (float, float)
        Stretches ``[a, b]`` of `s` that use geometric optics.
    go_fraction : float
        Fraction of the probe grid along the track where GO was accepted.
    track_s : ndarray
        Grid of the track variable on which F was computed.
    track_F : ndarray of complex
        F on `track_s`.
    track_error : float
        Largest midpoint error of the spline at the last refinement.
    spline : scipy.interpolate.CubicSpline
        Spline of F over `s`.

    See Also
    --------
    LensingModel : The same interface, with F from a lookup table.
    prepare_lensing : Builds this model from the ``[lensing]`` section.
    """

    def __init__(self, model, lens_params, w, MLz, TE, t_obs, y0, delta_t, t0=None, track_angle=0.0,
                 time_origin=None, tol=1e-6, chunk_size=500_000, max_points=2 ** 20,
                 geometric=None, w_switch=None, geometric_tol=1e-3, n_probe=32):
        self.model, self.lens_params = model, dict(lens_params)
        self.w, self.MLz, self.TE, self.t_obs, self.y0 = float(w), MLz, float(TE), float(t_obs), float(y0)
        self.delta_t = delta_t
        self.t0 = 0.5 * t_obs if t0 is None else float(t0)
        self.track_angle = float(track_angle)
        self.time_origin = time_origin
        self.tol, self.chunk_size, self.max_points = float(tol), int(chunk_size), int(max_points)
        self.dim = model.dim

        # the track variable s: y for 1D models (F depends on |y| only), u for 2D models
        t = np.linspace(0.0, self.t_obs, 4001)
        s = self._s_of_t(t)
        pad = 1e-6 * max(np.ptp(s), 1.0)
        self.s_range = (float(s.min()) - pad, float(s.max()) + pad)
        if self.dim == 1:
            self.s_range = (max(self.s_range[0], 0.0), self.s_range[1])
        self._setup_geometric(geometric, w_switch, geometric_tol, n_probe)
        self._build_spline()

    #  track geometry
    def _s_of_t(self, t_days):
        """
        Track variable at the given times.

        Parameters
        ----------
        t_days : array_like
            Times [days from the first sample of the run].

        Returns
        -------
        ndarray of float64
            The impact parameter y (1D models) or ``u = (t - t0) / TE``
            (2D models).
        """
        if self.dim == 1:
            return np.asarray(microlensing.MicrolensingImpactparameter(t_days, self.y0, self.t0, self.TE),
                              dtype=np.float64)
        return (np.asarray(t_days, dtype=np.float64) - self.t0) / self.TE

    def positions(self, s):
        """
        Source positions in the lens plane for values of the track variable.

        Parameters
        ----------
        s : array_like
            Values of the track variable.

        Returns
        -------
        ndarray of float64
            For 1D models, `s` itself (y). For 2D models, an array of shape
            ``s.shape + (2,)`` holding ``(y1, y2)`` on the last axis.
        """
        s = np.asarray(s, dtype=np.float64)
        if self.dim == 1:
            return s
        a = self.track_angle
        return np.stack([-self.y0 * np.sin(a) + s * np.cos(a), self.y0 * np.cos(a) + s * np.sin(a)], axis=-1)

    def _F(self, s, geometric=None):
        """
        F computed by the lens model at the given track values.

        Parameters
        ----------
        s : array_like
            Values of the track variable.
        geometric : str, optional
            Passed to ``model.profile`` as ``geometric`` when given (e.g.
            ``"only"`` for geometric optics). Default is None (wave optics).

        Returns
        -------
        ndarray of complex
            F at each value of `s`.
        """
        kw = {} if geometric is None else dict(geometric=geometric)
        return self.model.profile(self.w, self.positions(s), MLz=self.MLz, time_origin=self.time_origin,
                                  **kw, **self.lens_params)

    # ---------------------------------------------------------------- geometric optics
    def _setup_geometric(self, geometric, w_switch, geometric_tol, n_probe):
        """
        Decide once where along the track geometric optics replaces the wave solvers.

        Sets ``go_mode`` (None: wave optics everywhere; ``"only"``: GO
        everywhere; ``"auto"``: GO on ``go_intervals``, blended smoothly with
        wave optics at their inner ends), ``go_intervals`` and
        ``go_fraction``. GO stretches shorter than 3 % of the track are
        dropped, as not worth a blend.

        Parameters
        ----------
        geometric : str or None
            The ``geometric`` setting; see the class docstring.
        w_switch : float or None
            The switch frequency; see the class docstring.
        geometric_tol : float
            Accepted relative difference between wave and geometric optics.
        n_probe : int
            Initial number of wave-optics probes along the track.

        Raises
        ------
        ValueError
            If `geometric` is invalid, or is ``"fixed"`` without `w_switch`.
        """
        mode = geometric_mode(geometric)
        self.go_mode, self.go_intervals, self.go_fraction = None, [], 0.0
        if mode is None:
            return
        if mode == "fixed":
            if w_switch is None:
                raise ValueError("geometric_optics = fixed needs w_switch")
            if self.w < float(w_switch):
                return
            s = np.linspace(*self.s_range, 9)          # spot check (warns if GO is off by more than the tolerance)
            self.model.profile(self.w, self.positions(s), MLz=self.MLz, time_origin=self.time_origin,
                               geometric="fixed", w_switch=w_switch, geometric_tol=geometric_tol, **self.lens_params)
            mode = "only"
        if mode == "auto" and w_switch is not None and self.w < float(w_switch):
            return
        # where along the track: 'auto' from probes of the wave solver; 'only' wherever GO is defined and not
        # next to a caustic (no probes). Wave optics elsewhere, blended smoothly into GO.
        sg = np.linspace(*self.s_range, 4001)
        m = np.asarray(self.model.geometric_mask(self.w, self.positions(sg), MLz=self.MLz, geometric=mode,
                                                 geometric_tol=geometric_tol, n_probe=n_probe,
                                                 time_origin=self.time_origin, **self.lens_params), bool)
        self.go_fraction = float(m.mean())
        if not m.any():
            return
        if m.all():
            self.go_mode, self.go_intervals = "only", [self.s_range]
            return
        d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
        starts, stops = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1
        # stretches shorter than 3 % of the track are not worth a blend: wave optics there
        min_len = int(0.03 * sg.size)
        self.go_intervals = [(float(sg[a]), float(sg[b])) for a, b in zip(starts, stops) if b - a >= min_len]
        self.go_mode = "auto" if self.go_intervals else None
        self._ds_grid = float(sg[1] - sg[0])

    def _go_weight(self, s):
        """
        Weight of geometric optics along the track.

        Parameters
        ----------
        s : array_like
            Values of the track variable.

        Returns
        -------
        ndarray of float64
            1 inside the GO stretches and 0 outside, with a smooth (C2) ramp
            inside each stretch at any end that is not an end of the track.
        """
        s = np.asarray(s, dtype=np.float64)
        b = np.zeros(s.shape)
        lo, hi = self.s_range
        for a, e in self.go_intervals:
            L = min(0.5 * (e - a), max(64 * self._ds_grid, 0.1 * (e - a)))   # gentle ramps: few spline points
            wl = np.ones(s.shape) if a <= lo else _smoothstep((s - a) / L)
            wr = np.ones(s.shape) if e >= hi else _smoothstep((e - s) / L)
            b = np.maximum(b, np.where((s >= a) & (s <= e), wl * wr, 0.0))
        return b

    def _F_track(self, s):
        """
        F along the track, by wave optics, geometric optics or their blend.

        Parameters
        ----------
        s : array_like
            Values of the track variable.

        Returns
        -------
        ndarray of complex
            ``(1 - b) F_wave + b F_GO``, with ``b`` from :meth:`_go_weight`
            (each part computed only where its weight is non-zero).
        """
        if self.go_mode is None:
            return self._F(s)
        if self.go_mode == "only":
            return self._F(s, geometric="only")
        s = np.asarray(s, dtype=np.float64)
        b = self._go_weight(s)
        F = np.zeros(s.shape, dtype=complex)
        need_w, need_g = b < 1, b > 0
        if need_w.any():
            F[need_w] = (1 - b[need_w]) * self._F(s[need_w])
        if need_g.any():
            F[need_g] += b[need_g] * self._F(s[need_g], geometric="only")
        return F

    # ---------------------------------------------------------------- F along the track
    def _build_spline(self):
        """
        Compute F along the track and fit the spline used for all samples.

        Starts from about 16 points per oscillation of ``exp(i w y)`` (at
        least 64) and halves the spacing until the cubic spline reproduces F at
        the midpoints to ``tol``, or the grid exceeds ``max_points`` (then a
        warning is printed). Sets ``track_s``, ``track_F``, ``track_error``
        and ``spline``.
        """
        lo, hi = self.s_range
        # start with ~16 points per oscillation of exp(i w y) and at least 64 points
        n = int(min(self.max_points, max(64, np.ceil(16 * self.w * (hi - lo) / (2 * np.pi)) + 1)))
        s = np.linspace(lo, hi, n)
        F = self._F_track(s)
        while True:
            mid = 0.5 * (s[:-1] + s[1:])
            Fm = self._F_track(mid)
            err = float(np.max(np.abs(CubicSpline(s, F)(mid) - Fm)))
            s_all = np.empty(2 * s.size - 1); F_all = np.empty(2 * s.size - 1, dtype=complex)
            s_all[0::2], s_all[1::2] = s, mid
            F_all[0::2], F_all[1::2] = F, Fm
            s, F = s_all, F_all
            if err <= self.tol:
                break
            if s.size > self.max_points:
                sys.stderr.write(f"Warning: F along the track only converged to {err:.1e} (tolerance "
                                 f"{self.tol:.1e}) with {s.size} points; raise max_points or loosen the tolerance.\n")
                break
        self.track_s, self.track_F, self.track_error = s, F, err
        self.spline = CubicSpline(s, F)

    def amplification(self, offset, count):
        """
        Complex amplification factor for a block of consecutive samples.

        Parameters
        ----------
        offset : float
            Time of the first sample, in seconds from the first sample of the
            run.
        count : int
            Number of samples, spaced by ``delta_t``.

        Returns
        -------
        ndarray of complex, shape (count,)
            F at each sample, read off the track spline (the track variable is
            clipped to ``s_range``).
        """
        elapsed = offset + np.arange(count, dtype=np.float64) * self.delta_t
        t = elapsed / _SECONDS_PER_DAY    # days from the start of the run
        out = np.empty(count, dtype=complex)
        for a in range(0, count, self.chunk_size):
            s = self._s_of_t(t[a:a + self.chunk_size])
            out[a:a + self.chunk_size] = self.spline(np.clip(s, *self.s_range))
        return out


def _lens_model_from_config(sec):
    """
    The lens model named in the ``[lensing]`` section.

    Parameters
    ----------
    sec : configparser.SectionProxy
        The ``[lensing]`` section. Either ``lens_model`` names a model
        registered in :mod:`gwlens.solver.lensmodels`, or ``lens_function``
        gives ``module.function``, a function ``func(w, ...)`` of the source
        position and lens parameters. If importing that module registers the
        function (with ``lens=...``, ``dim=...``) under ``lens_model`` (or the
        function's name), the registered model is used; otherwise the function
        is wrapped as a model.

    Returns
    -------
    lensmodels.LensModel
        The lens model.

    Raises
    ------
    ImportError
        If the module of ``lens_function`` cannot be imported.
    AttributeError
        If the module has no such function.
    ValueError, TypeError
        If the model is unknown or cannot be built, as raised by
        ``lensmodels.get_lens_model``.
    """
    func_path = sec.get("lens_function", fallback=None)
    if func_path:
        import importlib
        module, attr = func_path.rsplit(".", 1)
        func = getattr(importlib.import_module(module), attr)
        name = sec.get("lens_model", fallback=attr)
        if name in lensmodels._REGISTRY:          # importing the module registered it under this name
            return lensmodels.get_lens_model(name)
        return lensmodels.get_lens_model(func)
    return lensmodels.get_lens_model(sec.get("lens_model"))


def prepare_lensing(config, cw_params, delta_t, run_seconds):
    """
    Read ``[lensing]`` and build the amplification factor along the track.

    The whole run is one microlensing track, centred by default on the time of
    closest approach. F is obtained in one of two ways:

    * ``lens_lookup_table`` given: F from the HDF5 lookup table
      (:class:`LensingModel`); ``lens_model`` must be a key of
      ``LENS_MODEL_PARAMETERS``.
    * no ``lens_lookup_table``: F computed with the gwlens solvers
      (:class:`SolverLensingModel`) for any lens model of
      :mod:`gwlens.solver.lensmodels` (``point``, ``sis``, ``cis``, ``nfw``,
      ``point_shear``, ``sis_shear``, ``nfw_shear``, ...) or your own
      (``lens_function = module.function``).

    Parameters
    ----------
    config : configparser.ConfigParser
        The parsed configuration file.
    cw_params : dict of str to float
        CW signal parameters, as returned by :func:`read_signal_params`.
        ``frequency`` is used to compute w when ``dimensionless_frequency``
        is not given.
    delta_t : float
        Sample spacing [s].
    run_seconds : float
        Length of the whole run [s], from the first sample of the first
        segment to the last sample of the last one.

    Returns
    -------
    LensingModel or SolverLensingModel or None
        The model giving F segment by segment through
        ``amplification(offset, count)``, or None (with a message on stderr)
        if the configuration is incomplete or inconsistent, or F cannot be
        computed.

    Notes
    -----
    Keys of ``[lensing]`` common to both ways:

    ``distance_to_lens``, ``distance_to_source``, ``velocity`` : float
        Required; passed to ``microlensing.EinsteinCrossingTime``.
    ``lens_mass`` : float
        Redshifted lens mass [M_sun]. With a ``dpbh`` table it defaults to the
        ``m_pbh`` taken from the table; otherwise required.
    ``y0`` : float
        Minimum dimensionless impact parameter (default 0). The older name
        ``closest_approach`` is still accepted.
    ``time_of_closest_approach`` : float
        Days from the start of the run (default: the middle).
    ``dimensionless_frequency`` : float
        w; default ``8 pi G lens_mass f / c^3`` with f the CW frequency. The
        band is narrow, so one w serves for the whole signal.

    Lookup table only: ``lens_lookup_table`` (path) and ``f_pbh``, ``m_pbh``,
    ``rs`` to select the table's extra axes. Before returning, the track is
    probed at nine times and the function fails if y never changes, if the
    whole track lies outside the table's y range, or if ``y0`` exceeds it.

    Solvers only: the model's own parameters by name (e.g. ``rc = 0.1``,
    ``kappa_s = 0.6``, ``kappa = 0.3``, ``gamma1 = 0.2``; parsed with
    :func:`parse_number`), ``track_angle`` (2D models, rad),
    ``time_origin`` (``none`` / ``first_image``), ``track_tolerance``
    (default 1e-6), and the switch to geometric optics at large w:
    ``geometric_optics`` (``none`` / ``auto`` / ``fixed`` / ``only``,
    default ``none``), ``w_switch``, ``geometric_tolerance`` (default 1e-3)
    and ``geometric_probes`` (default 32). ``geometric_optics`` cannot be
    combined with a lookup table.

    A warning is printed if the run length and the Einstein crossing time
    differ by more than a factor of 1000, which usually means a unit mismatch
    (``EinsteinCrossingTime`` must return days).
    """
    if not config.has_section("lensing"):
        sys.stderr.write("lensing = true but there is no [lensing] section.\n")
        return None
    sec = config["lensing"]

    lens_model = sec.get("lens_model", fallback=None)
    table_path = sec.get("lens_lookup_table", fallback=None)
    use_table = table_path is not None
    try:
        go_mode = geometric_mode(sec.get("geometric_optics", fallback=None))
    except ValueError as e:
        sys.stderr.write(f"[lensing] {e}\n")
        return None
    if use_table and go_mode is not None:
        sys.stderr.write("[lensing] geometric_optics needs a lens model computed with the gwlens solvers "
                         "(remove lens_lookup_table, or set geometric_optics = none).\n")
        return None
    if lens_model is None and not sec.get("lens_function", fallback=None):
        sys.stderr.write("[lensing] needs lens_model (and lens_lookup_table for a lookup table).\n")
        return None
    if use_table and lens_model not in LENS_MODEL_PARAMETERS:
        sys.stderr.write(
            f"[lensing] unsupported lens_model {lens_model!r} for a lookup table; known models: "
            f"{', '.join(sorted(LENS_MODEL_PARAMETERS))} (without lens_lookup_table any model of "
            f"gwlens.solver.lensmodels can be used)\n"
        )
        return None

    missing = [
        key for key in ("distance_to_lens", "distance_to_source", "velocity")
        if key not in sec
    ]
    if missing:
        sys.stderr.write(f"[lensing] section is missing: {', '.join(missing)}\n")
        return None

    Dl = sec.getfloat("distance_to_lens")
    Ds = sec.getfloat("distance_to_source")
    velocity = sec.getfloat("velocity")
    # y0 is the dimensionless minimum impact parameter, not a time.
    # "closest_approach" is still accepted for older config files.
    y0 = sec.getfloat("y0", fallback=None)
    if y0 is None:
        y0 = sec.getfloat("closest_approach", fallback=0.0)
    # Optional: when the closest approach happens, in days from the start of
    # the run. Defaults to the middle of the run.
    t0 = sec.getfloat("time_of_closest_approach", fallback=None)

    # ---- the lens: a lookup table, or a lens model computed with the gwlens solvers
    if use_table:
        selection = {
            key: sec.getfloat(key)
            for key in ("f_pbh", "m_pbh", "rs") if key in sec
        }
        print(f"Lensing enabled: model {lens_model}, table {table_path}")
        try:
            lens_data = _load_hdf5_table(table_path, lens_model)
            w_values, y_values, real_spline, imag_spline, chosen = (
                build_amplification_splines(lens_data, lens_model, selection)
            )
        except (OSError, ValueError, KeyError) as e:
            sys.stderr.write(f"Error loading lens data: {e}\n")
            return None
    else:
        try:
            model = _lens_model_from_config(sec)
        except (ValueError, TypeError, ImportError, AttributeError) as e:
            sys.stderr.write(f"[lensing] {e}\n  models available: {lensmodels.available_lens_models()}\n")
            return None
        lens_params = {}
        for p in model.parameters:
            if p in model.source_parameters:
                continue
            if p in sec:
                try:
                    lens_params[p] = parse_number(sec[p])
                except ValueError as e:
                    sys.stderr.write(f"[lensing] {p}: {e}\n")
                    return None
            elif p not in model.defaults:
                sys.stderr.write(f"[lensing] lens model '{model.name}' needs '{p}' "
                                 f"(parameters: {', '.join(model.all_parameters)})\n")
                return None
        chosen = {}
        print(f"Lensing enabled: model {model.name} ({model.dim}D, computed with the gwlens solvers), "
              f"parameters {lens_params or '-'}")

    # Redshifted lens mass: from [lensing], else the m_pbh taken from the table.
    lens_mass = sec.getfloat("lens_mass", fallback=None)
    if lens_mass is None:
        lens_mass = chosen.get("m_pbh")
    if lens_mass is None:
        sys.stderr.write("[lensing] needs lens_mass (redshifted lens mass, M_sun).\n")
        return None

    # The band is narrow, so a single w for the whole signal is enough.
    w = sec.getfloat("dimensionless_frequency", fallback=None)
    if w is None:
        w = _W_FACTOR * lens_mass * cw_params["frequency"]
    if use_table and not w_values[0] <= w <= w_values[-1]:
        sys.stderr.write(
            f"Warning: w = {w:.6g} is outside the table range "
            f"[{w_values[0]:.6g}, {w_values[-1]:.6g}]; the spline is clamped to the "
            f"edge value there.\n"
        )

    t_obs = run_seconds / _SECONDS_PER_DAY
    TE = microlensing.EinsteinCrossingTime(Dl, Ds, velocity, lens_mass)
    print(f"  lens mass = {lens_mass:g} M_sun, w = {w:.6g}, "
          f"minimum impact parameter y0 = {y0:g}")
    print(f"  Einstein crossing time = {TE:.6g} days, "
          f"observation span = {t_obs:.6g} days")
    if not 1e-3 < t_obs / TE < 1e3:
        sys.stderr.write(
            "Warning: the observation span and the Einstein crossing time are "
            "wildly different; check that EinsteinCrossingTime returns days.\n"
        )

    # ---- F along the track
    if not use_table:
        track_angle = parse_number(sec.get("track_angle", "0"))
        origin = sec.get("time_origin", "none").strip().lower()
        time_origin = None if origin in ("none", "") else origin
        tol = sec.getfloat("track_tolerance", fallback=1e-6)
        w_switch = sec.get("w_switch", fallback=None)
        w_switch = None if w_switch in (None, "") else parse_number(w_switch)
        go_tol = sec.getfloat("geometric_tolerance", fallback=1e-3)
        n_probe = sec.getint("geometric_probes", fallback=32)
        try:
            model = SolverLensingModel(model, lens_params, w, lens_mass, TE, t_obs, y0, delta_t, t0=t0,
                                       track_angle=track_angle, time_origin=time_origin, tol=tol,
                                       geometric=go_mode, w_switch=w_switch, geometric_tol=go_tol,
                                       n_probe=n_probe)
        except Exception as e:
            sys.stderr.write(f"Error computing F along the track with the gwlens solvers: {e!r}\n")
            return None
        s0, s1 = model.s_range
        what = "y" if model.dim == 1 else f"u = (t - t0)/TE (track angle {track_angle:g} rad)"
        print(f"  closest approach at {model.t0:.6g} days into the run; {what} from {s0:.4g} to {s1:.4g}; "
              f"time origin: {time_origin or 'none'}")
        print(f"  F along the track: {model.track_s.size} points, spline accuracy {model.track_error:.1e}, "
              f"|F| in [{np.abs(model.track_F).min():.4f}, {np.abs(model.track_F).max():.4f}]")
        if go_mode is not None:
            where = ("nowhere (wave optics everywhere)" if model.go_mode is None else
                     "the whole track" if model.go_mode == "only" else
                     ", ".join(f"[{a:.4g}, {b:.4g}]" for a, b in model.go_intervals))
            print(f"  geometric optics ({go_mode}, tolerance {go_tol:g}): used on {where}")
        return model

    # lookup table: check that the track enters the table, then the LensingModel
    y_lo, y_hi = float(y_values[0]), float(y_values[-1])
    if y0 > y_hi:
        sys.stderr.write(
            f"Error: y0 = {y0:g} is beyond the table's y range [{y_lo:.4g}, "
            f"{y_hi:.4g}], so y never enters the table and F is the same in every "
            f"segment.\n"
            f"  y0 is the dimensionless minimum impact parameter (0 means the "
            f"source passes straight behind the lens), not a time.\n"
            f"  To move the peak in time, use time_of_closest_approach in days "
            f"from the start of the run.\n"
        )
        return None

    model = LensingModel(real_spline, imag_spline, w, TE, t_obs, y0, delta_t, t0=t0,y_range=(y_lo, y_hi))

    print(f"  closest approach at {model.t0:.6g} days into the run "
          f"(run is {t_obs:.6g} days long)")

    # Probe the whole track before generating anything: a y that never moves, or
    # that sits outside the table, gives the same F in every segment.
    t_probe = np.linspace(0.0, run_seconds, 9) / _SECONDS_PER_DAY
    y_probe = np.asarray(
        microlensing.MicrolensingImpactparameter(t_probe, y0, model.t0, TE),
        dtype=np.float64,
    )
    print(f"  impact parameter over the run: y from {y_probe.min():.4g} "
          f"to {y_probe.max():.4g} (table covers {y_lo:.4g} to {y_hi:.4g})")

    if y_probe.size < 2 or np.ptp(y_probe) <= 1e-6 * max(abs(y_probe).max(), 1e-300):
        sys.stderr.write(
            "Error: the impact parameter does not change over the run, so F would "
            "be identical in every segment. Check that\n"
            "  - microlensing.MicrolensingImpactparameter takes its arguments in the "
            "order (t, y0, t0, TE) as called here, and\n"
            "  - EinsteinCrossingTime returns days, matching _SECONDS_PER_DAY.\n"
        )
        return None

    if y_probe.min() > y_hi or y_probe.max() < y_lo:
        sys.stderr.write(
            f"Error: the whole track lies outside the table's y range "
            f"[{y_lo:.4g}, {y_hi:.4g}], so F would be pinned to one edge value "
            f"in every segment.\n"
            f"  The run spans {t_obs:.4g} days against an Einstein crossing time of "
            f"{TE:.4g} days, giving y up to about {t_obs / (2.0 * TE):.4g}.\n"
            f"  For y to stay in the table, the crossing time needs to be at least "
            f"about {t_obs / (2.0 * y_hi):.4g} days.\n"
        )
        return None

    outside = (y_probe < y_lo) | (y_probe > y_hi)
    if outside.any():
        sys.stderr.write(
            f"Warning: part of the track lies outside the table's y range "
            f"[{y_lo:.4g}, {y_hi:.4g}]; F is clamped to the edge value there.\n"
        )

    return model




def generate_signal(detector, cw_params, ref_gps_time, einstein_factor,amplification=None):
    """
    Generate the CW signal for one segment and detector.

    Uses the original ``sigen.TimeSeries`` and returns the signal in the same
    units as the noise. ``[cwsignal]`` gives the absolute GW frequency [Hz]
    and spin-down [Hz/s]; they are converted to what ``TimeSeries`` expects:

    * it has no heterodyne and the data are stored relative to `fpo` (the
      band's lower edge), so the frequency is taken relative to `fpo`;
    * it uses ``cos(2 * phase)``, so it takes half the GW frequency and half
      the spin-down;
    * it has no ``h0``, so the amplitude ``h0 / einstein_factor`` is applied
      here.

    The GW frequency at the segment start is
    ``frequency + spin_down * (start_time - ref_gps_time)``. If it lies outside
    the band, a warning is printed with a suggested band number, but the
    signal is still generated.

    Parameters
    ----------
    detector : types.SimpleNamespace
        Detector object for this segment, from :func:`build_detector`.
    cw_params : dict of str to float
        CW signal parameters, from :func:`read_signal_params`.
    ref_gps_time : float
        Reference GPS time for the frequency and spin-down [s], the start of
        the first segment, so that all segments stay consistent.
    einstein_factor : float
        Scaling of the data: the noise is in units of strain divided by this
        factor, and so is the returned signal.
    amplification : ndarray of complex, shape (N,), optional
        Lensing amplification factor F, one value per sample. ``TimeSeries``
        multiplies the signal by ``|F|`` and shifts its phase by ``arg F``.
        Default is None (no lensing).

    Returns
    -------
    ndarray of float32, shape (N,)
        The signal for this segment and detector, in the units of the noise.

    Raises
    ------
    RuntimeError
        If `amplification` is given but the installed ``sigen.TimeSeries``
        ignored it (a version of ``sigen.py`` that does not accept
        ``amplification``).
    """
    # GW frequency at this segment's start: spin-down evolves it from the
    # reference time (the first segment), so all segments stay consistent.
    f_gw = (cw_params["frequency"] + cw_params["spin_down"] * (detector.start_time - ref_gps_time) )

    fpo = detector.starting_frequency

    bandwidth = detector.bandwidth

    if not fpo <= f_gw <= fpo + bandwidth:
        sys.stderr.write(
            f"Warning: signal frequency {f_gw:.6f} Hz is outside "
            f"band {detector.band} [{fpo:.6f}, {fpo + bandwidth:.6f}] Hz.\n"
        )
        best, candidates = suggest_bands(f_gw, bandwidth, detector.overlap)
        if best is None:
            sys.stderr.write(
                f"  No band contains {f_gw:.6f} Hz (bands start at 10 Hz).\n"
            )
        else:
            best_fpo = get_fpo(best, bandwidth, detector.overlap)
            msg = (
                f"  Suggestion: set band = {best} in [tdfstat] "
                f"(covers [{best_fpo:.6f}, {best_fpo + bandwidth:.6f}] Hz)"
            )
            others = [str(b) for b in candidates if b != best]
            if others:
                msg += f"; band {', '.join(others)} also contains it"
            sys.stderr.write(msg + "\n")
        sys.stderr.write(
            f"  Or keep band = {detector.band} and set frequency in [cwsignal] "
            f"between {fpo:.6f} and {fpo + bandwidth:.6f} Hz.\n"
        )

    params = {
        key: cw_params[key]
        for key in ("ra", "dec", "wobble_angle", "inclination", "polarization", "reference_phase")
    }
    params["frequency"] = 0.5 * (f_gw - fpo)
    params["spin_down"] = 0.5 * cw_params["spin_down"]

    if amplification is not None:
        params["amplification"] = amplification

    time_series = TimeSeries(detector)
    signal, _ = time_series.generate_time_domain_signal(**params)

    lensed = ""

    if amplification is not None:
        if time_series.amplification is None:
            raise RuntimeError(
                "sigen.TimeSeries ignored the amplification factor: this needs "
                "the version of sigen.py that accepts 'amplification'."
            )
        absF = np.abs(amplification)
        lensed = f", lensed: |F| in [{absF.min():.4f}, {absF.max():.4f}]"

    # The noise is in units of strain / einstein_factor, so the signal must be too.
    signal = signal * (cw_params["h0"] / einstein_factor)

    print(
        f"Generated signal for {detector.name} segment {detector.segment} "
        f"(f = {f_gw:.6f} Hz{lensed})"
    )
    return signal.astype(np.float32)



def main(argv=None):
    """
    Command-line entry point: generate all segments for all detectors.

    For each segment (``nod`` sidereal days long, starting ``nod`` sidereal
    days after the previous one) and each detector, this copies the grid
    file, writes the ephemeris files, generates the CW signal if requested
    (lensed if requested) and writes Gaussian noise plus signal to
    ``<output_dir>/<segment>/<detector>/xdat_<segment>_<band>.bin``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments without the program name; the single
        positional argument is the path of the ``.ini`` configuration file.
        Default is None, which reads ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit status: 0 on success, 1 if the configuration is unusable (no
        readable file, no ephemeris or grid file given, no ``psd-dict`` or
        ``detectors``, an invalid ``[cwsignal]`` or ``[lensing]`` section, or
        ``lensing = true`` without ``write_signal = true``). Errors for a
        single segment or detector are reported and that one is skipped.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.

    Notes
    -----
    Keys of the ``[tdfstat]`` section, with their defaults:

    ``starting_gpstime`` (1000000000.0), ``nseg`` (1), ``nod`` (1),
    ``bandwidth`` (1.0 Hz), ``ov`` (5.0), ``band`` (1234),
    ``output_dir`` (``./output``), ``detectors`` (comma-separated, required),
    ``psd-dict`` (required), ``earth-ephem`` and ``sun-ephem`` (required),
    ``grid-file`` (required), ``maskfile`` (optional), ``write_signal``
    (false) and ``lensing`` (false).

    The sample spacing is ``dt = 1 / (2 * bandwidth)`` and each segment holds
    ``N = int(SIDEREAL_DAY * nod / dt)`` samples. The noise standard
    deviation is ``sqrt(PSD(f)) / einstein_factor * sqrt(bandwidth)``, with
    the PSD interpolated at the band centre and ``einstein_factor = 1e-20``,
    the scaling used in TDFstat's CW analysis.
    """

    parser = argparse.ArgumentParser(description="Generate segments for TDFStat")
    parser.add_argument("config", help="Path to the parameters .ini file containing [tdfstat] section")
    args = parser.parse_args(argv)

    config_path = args.config
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # inline_comment_prefixes lets values carry comments: "ra = 1.2  # rad"
    config = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    if not config.read(config_path):
        sys.stderr.write(f"Cannot load configuration file: {config_path}\n")
        return 1

    print(f"Loaded config file: {config_path}")

    tdfstat_config = config["tdfstat"]
    starting_gpstime = tdfstat_config.getfloat("starting_gpstime", 1000000000.0)
    nseg = tdfstat_config.getint("nseg", 1)
    nod = tdfstat_config.getint("nod", 1)
    bandwidth = tdfstat_config.getfloat("bandwidth", 1.0)
    ov = tdfstat_config.getfloat("ov", 5.0)
    detector_list = tdfstat_config.get("detectors", fallback=None)
    psd_dict = tdfstat_config.get("psd-dict", fallback=None)
    bandnumber = tdfstat_config.getint("band", 1234)
    output_dir = tdfstat_config.get("output_dir", fallback="./output")
    earth_ephem = tdfstat_config.get("earth-ephem", fallback=None)
    sun_ephem   = tdfstat_config.get("sun-ephem",   fallback=None)
    #grid_file   = tdfstat_config.get("grid-file",   fallback=None)
    write_signal = tdfstat_config.getboolean("write_signal", fallback=False)
    lensing = tdfstat_config.getboolean("lensing", fallback=False)
    maskfile = tdfstat_config.get("maskfile", fallback=None)

    for label, path in (("earth", earth_ephem), ("sun", sun_ephem)):
        if path is None:
            sys.stderr.write(f"Error: no {label}-ephem given in config file.\n")
            return 1
        if not os.path.isfile(path):
            sys.stderr.write(
                f"WARNING: {label} ephemeris file not found: {path}\n"
            )

    #for label, path in (("grid.bin", grid_file),):
    #    if path is None:
    #        sys.stderr.write(f"Error: no grid.bin given in config file.\n")
    #        return 1
    #    if not os.path.isfile(path):
    #        sys.stderr.write(
    #            f"WARNING: grid file not found: {path}\n"
    #        )


    #The below code is commented out because the amp and sigma parameters are not used in the current implementation of datagen.py,
    # as the Gaussian data is generated with a fixed amplitude of 1.0 and a variance derived from the interpolated PSD value.
    # If you want to use custom values for amp and sigma, you can uncomment the code and adjust the generate_gaussian_data call accordingly.

    #if tdfstat_config.has_option("amp"):
    #     print("Warning: 'amp' option is ignored in this implementation, using default value 1.0")
    #    _amp = float(tdfstat_config.get("amp", 1.0)) if tdfstat_config.has_option("amp") else 1.0       # parity only
    #    _sigma = float(tdfstat_config.get("sigma", 1.0)) if tdfstat_config.has_option("sigma") else 1.0   # parity only
    #else {}


    if psd_dict is None:
        sys.stderr.write("No psd-dict found in config file.\n")
        return 1
    if detector_list is None:
        sys.stderr.write("No detectors specified in config file.\n")
        return 1

    cw_params = None
    if write_signal:
        cw_params = read_signal_params(config)
        if cw_params is None:
            return 1
        print("Signal generation enabled with parameters:")
        for key, value in cw_params.items():
            print(f"  {key} = {value}")

    detectors = [d.strip() for d in detector_list.split(",") if d.strip()]

    dt = 1.0 / (2.0 * bandwidth)
    N = int(SIDEREAL_DAY * nod / dt)          # samples in one segment

    # The whole run is one microlensing track, centred on the closest approach.
    # Its length is measured on the GPS timeline: segments start nod sidereal
    # days apart and the last one is N samples long.
    lens = None
    if lensing:
        if not write_signal:
            sys.stderr.write(
                "lensing = true needs write_signal = true: the amplification "
                "factor is applied to the CW signal.\n"
            )
            return 1
        run_seconds = (nseg - 1) * nod * SIDEREAL_DAY + N * dt
        lens = prepare_lensing(config, cw_params, dt, run_seconds)
        if lens is None:
            return 1

    #The scaling used in CW analysis
    #found by Andrzej Królak in the C code, shared this information by Pawel Ciecialag
    einstein_factor = 1e-20

    print(f"Using the Einstein Factor: {einstein_factor:.6e}")

    gps_time = starting_gpstime
    for seg in range(1, nseg + 1):
        segment_name = f"{seg:03d}"

        # One track for the whole run, so F(t) is the same for every detector.
        lens_amp = None
        if lens is not None:
            lens_amp = lens.amplification(gps_time - starting_gpstime, N)

        for det in detectors:
            fname = get_psd_for_detector(psd_dict, det)
            if not fname:
                sys.stderr.write(
                    f"Error: No PSD found for detector {det} in psd-dict.\n"
                )
                continue
            print(f"Using PSD file: {fname}")
            print(f"Using the Einstein Factor: {einstein_factor:.6e}")
            print(f"band={bandnumber} ")
            print(f"bandwidth={bandwidth:f} ")
            print(f"ov={ov:f} ")

            fpo = get_fpo(bandnumber, bandwidth, ov)
            freq = fpo + bandwidth / 2.0
            psd_val = interpolate_psd(fname, freq)
            asd = math.sqrt(psd_val)
            asd_ef = asd / einstein_factor
            variance = asd_ef * math.sqrt(bandwidth)

            print(f"Frequency : {freq:f} ")
            print(f"Effective ASD: {asd_ef:.6e} ")
            print(f"Noise sigma: {variance:.6e}")

            #segment_directory = os.path.join(output_dir,segment_name)
            output_directory = os.path.join(output_dir, segment_name, det)
            print(
                f"Generating segment {segment_name} for detector {det} "
                f"at GPS time {gps_time:.0f}"
            )

            try:
                Path(output_directory).mkdir(parents=True,exist_ok=True)
                Path(output_directory, "starting_date").write_text(f"{gps_time:.15e}\n")
            #    shutil.copy2(grid_file,segment_directory)
            #    shutil.copy2(grid_file,output_directory)
            except OSError as exc:
                print(f"Error: Copy failed ({exc})", file=sys.stderr)

            ephem = generate_ephemeris_segment(gps_time, nod, det, output_directory, N, bandwidth, earth_ephem, sun_ephem)
            if ephem is None:
                sys.stderr.write(f"Error generating ephemeris for {segment_name}/{det}\n")
                continue
            DetSSB, phir = ephem

            # Signal first (if requested), so it can go into the noise file.
            signal = None
            if write_signal:
                detector = build_detector(
                    det, segment_name, bandnumber, ov, gps_time, N,
                    bandwidth, fpo, DetSSB, phir,
                )
                signal = generate_signal(
                    detector, cw_params, starting_gpstime, einstein_factor,
                    amplification=lens_amp,
                )

            # e.g. ./output/001/H1/xdat_001_1234.bin
            xdat_file = os.path.join(
                output_directory, f"xdat_{segment_name}_{bandnumber:04d}.bin"
            )
            if generate_gaussian_data(N, 1.0, variance, xdat_file, maskfile, signal) != 0:
                sys.stderr.write(
                    f"Error generating Gaussian data for {segment_name}/{det}\n"
                )

        gps_time += nod * SIDEREAL_DAY

    print("All segments processed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())