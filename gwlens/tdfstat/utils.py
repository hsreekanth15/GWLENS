"""
The code contains some helper functions for the datagen module.
The constants are same as derfined in the Time Domain Fstatistic package.
These functions are untilized in the datagen.py module and help in producing CW data
"""


import math
import lal
import numpy as np
import os
import sys
import errno
from . import constants
from scipy.interpolate import CubicSpline


# Detector enum names, in the same order as names[] in get_barycenter.c in the c verison of tdfstat
_NAMES = [
    "none", "GB", "NA", "AO", "HO", "PR", "TD", "PK", "JB", "G3", "G1RAD",
    "G8", "VL", "BO", "MO", "NC", "EF", "FB", "H1", "H2", "LHO", "LLO",
    "L1", "GEO", "G1", "V1", "VIRGO", "TAMA", "T1",
]

# Detector geocentric XYZ [metres], hardcoded exactly as in get_barycenter.c.
_H = (-2161414.92636,   -3834695.17889,    4600350.22664)
_L = (-74276.04472380,  -5496283.71971000, 3224257.01744000)
_V = (4546374.09900000,  842989.69762600,  4378576.96241000)
_SITE_XYZ = {
    "H1": _H, "H2": _H, "LHO": _H,
    "L1": _L, "LLO": _L,
    "V1": _V, "VIRGO": _V,
}

DEG = constants.DEG

def get_position(detector):
    """
    Geographic position of a detector, exactly as in get_position():
        [0] latitude [rad], [1] longitude [rad], [2] height [m], [3] orientation [rad].
    
    Parameters:
    -----------
    detector : str
        The detector name.

    Returns:
    --------
    np.ndarray
        The geographic position of the detector.    
    """
    deg = DEG  # = 180/pi; dividing a degree-valued expression by deg gives radians
    if detector in ("L1", "LLO"):
        ephi = (30 + (33 + 46.4196 / 60.0) / 60.0) / deg
        elam = -(90 + (46 + 27.2654 / 60.0) / 60.0) / deg
        eheight = -6.574
        egam = 242.7165 / deg
    elif detector in ("LHO", "H1", "H2"):
        ephi = (46 + (27 + 18.528 / 60.0) / 60.0) / deg
        elam = -(119 + (24 + 27.5657 / 60.0) / 60.0) / deg
        eheight = 142.554
        egam = 170.9994 / deg
    elif detector in ("VIRGO", "V1"):
        ephi = 0.76151183984
        elam = 0.18333805213
        eheight = 51.884
        x_azi = 0.33916285222
        y_azi = 5.05155183261
        egam = math.pi / 2 - 0.5 * (x_azi + y_azi)
    else:
        sys.stderr.write(f"Detector {detector}: unknown position\n")
        ephi = elam = eheight = egam = 0.0
    return np.array([ephi, elam, eheight, egam])



def mkdir_p(path):
    """
    Docstring for mkdir_p
    
    :param path: Description
    """
    try:
        os.makedirs(path, mode=0o755, exist_ok=True)
        return 0
    except OSError as e:
        if e.errno != errno.EEXIST:
            sys.stderr.write(f"mkdir: {e}\n")
            return -1
        return 0


def get_detector(name):
    """
    Match a detector name against the names[] table; return the canonical
    name, or 'none' if unknown (mirrors get_detector returning enum 0).

    Parameters:
    ------------
    name : str
        The detector name to match.

    Returns:
    --------
    str
        The canonical detector name, or 'none' if unknown.
    """
    name = name.strip()
    return name if name in _NAMES and name != "none" else "none"


def gps2mjd(gps_time):
    """
    GPS seconds -> MJD (GPS epoch = MJD 44244.0, no leap-second handling).
    Kept for parity with the C call site; adjust if your sid.c differs.

    """
    return 44244.0 + gps_time / 86400.0

def sid(gps_time, elam):
    """Local mean sidereal phase phir [rad].

    NOTE (sid.c not yet ported): this returns LAL's Greenwich Mean Sidereal Time
    plus the detector east-longitude `elam`, wrapped to [0, 2*pi). It is a correct
    sidereal phase, but if your sid.c uses a different epoch/offset convention the
    two trailing scalars in DetSSB.bin (phir, EPSILON) will differ. Paste sid.c
    and this one function can be made bit-for-bit identical.

    Parameters:
    -----------
    gps_time : float
        The GPS time in seconds.
    elam : float
        The east longitude of the detector in radians.

    Returns:
    --------
    float
        The local mean sidereal phase in radians.   
    """
    gmst = lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(gps_time))  # radians
    return float(np.mod(gmst + elam, 2.0 * np.pi))

def get_fpo(bandnumber, bandwidth, ov):

    """
    fpo = 10 + (1 - 2^-ov) * bandnumber * bandwidth.
    A specific stcucture of the frequency bands, where bandnumber is an integer >= 0, bandwidth is the width of each band, and ov is the overlap factor.
    More details: see the inpurt data structure for TDFstat packge : https://polgraw.github.io/TDFstat/input_data/

    Parameters:
    -----------
    bandnumber : int
        The band number.
    bandwidth : float
        The width of each band.
    ov : float
        The overlap factor.

    Returns:
    --------
    float
        The reference frequency for the given band.
    """
    return 10.0 + (1.0 - 2.0 ** (-ov)) * bandnumber * bandwidth


def suggest_bands(freq, bandwidth, ov):
    """
    Finding correct band is sometimes tricky, so this function helps to find the correct band for a given frequency.
    Find the band numbers whose range [fpo, fpo + bandwidth] contains freq.

    Neighbouring bands overlap, so a frequency can lie in more than one.
    Returns (best, candidates), where best is the band in which freq sits
    closest to the centre, or (None, []) if no band contains freq
    (bands start at 10 Hz).

    A better version than the one used prior to the GWLENS implementation.

    Parameters:
    -----------
    freq : float
        The frequency to search for.
    bandwidth : float
        The width of each band.
    ov : float
        The overlap factor.

    Returns:
    --------
    tuple
        A tuple (best, candidates) where best is the band in which freq sits closest to the centre, or (None, []) if no band contains freq.
    """
    step = (1.0 - 2.0 ** (-ov)) * bandwidth        # fpo spacing between bands
    if step <= 0.0 or freq < 10.0:
        return None, []

    lo = max(0, math.floor((freq - 10.0 - bandwidth) / step))
    hi = math.ceil((freq - 10.0) / step)
    candidates = [
        b for b in range(lo, hi + 1)
        if get_fpo(b, bandwidth, ov) <= freq <= get_fpo(b, bandwidth, ov) + bandwidth
    ]
    if not candidates:
        return None, []

    best = min(
        candidates,
        key=lambda b: abs(get_fpo(b, bandwidth, ov) + 0.5 * bandwidth - freq),
    )
    return best, candidates


def get_psd_for_detector(psd_dict, detector):
    """
    Pull the PSD path for `detector` from a "{H1:/path, L1:/path}" string in the ini file
    same ini file will be used for the psd_dict and detector name

    Parameters:
    -----------
    psd_dict : str
        The string containing the PSD paths for each detector.
    detector : str
        The name of the detector to retrieve the PSD path for.      
    """
    if not psd_dict or not detector:
        return None
    for token in psd_dict.replace("{", "").replace("}", "").split(","):
        token = token.strip()
        if ":" not in token:
            continue
        det, _, path = token.partition(":")
        if det.strip() == detector:
            return path.strip()
    return None

def interpolate_psd(filename, freq_query):
    """
    Cubic-spline interpolate a 2-column (freq, psd) ASCII file at freq_query.
    It reads the file and interpolates and helps in computes the noise sigma for a given frequency.
    The Gaussian noise generator uses this to compute the noise sigma for a given frequency.

    Parameters:
    -----------
    filename : str
        The path to the PSD file.
    freq_query : float
        The frequency at which to interpolate.

    Returns:
    --------
    float
        The interpolated PSD value.
    """
    try:
        data = np.loadtxt(filename)
    except OSError as e:
        sys.stderr.write(f"Error opening PSD file: {e}\n")
        return -1.0

    if data.ndim != 2 or data.shape[0] < 2:
        sys.stderr.write("Error: need at least 2 points for interpolation.\n")
        return -1.0

    freqs, psds = data[:, 0], data[:, 1]
    if freq_query < freqs[0] or freq_query > freqs[-1]:
        sys.stderr.write(
            f"Warning: frequency {freq_query:.3f} is outside interpolation "
            f"range [{freqs[0]:.3f}, {freqs[-1]:.3f}].\n"
        )
    return float(CubicSpline(freqs, psds)(freq_query))