"""
utils/coordinates.py
────────────────────
Geodetic coordinate transformations used throughout the pipeline.

All functions operate on NumPy arrays for vectorised throughput.
"""

import numpy as np

# WGS-84 ellipsoid constants
_A = 6_378_137.0              # semi-major axis (m)
_F = 1 / 298.257_223_563      # flattening
_B = _A * (1 - _F)            # semi-minor axis (m)
_E2 = 2 * _F - _F ** 2        # first eccentricity squared


def ecef_to_geodetic(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert ECEF (X, Y, Z) coordinates to geodetic (lat, lon, alt).

    Uses Bowring's iterative method for accuracy better than 0.1 mm.

    Parameters
    ----------
    x, y, z : array-like, metres

    Returns
    -------
    lat : geodetic latitude  (degrees)
    lon : geodetic longitude (degrees)
    alt : ellipsoidal height (metres)
    """
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    lon = np.arctan2(y, x)
    p = np.sqrt(x**2 + y**2)

    # Iterative solution
    lat = np.arctan2(z, p * (1 - _E2))
    for _ in range(10):
        N = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
        lat_new = np.arctan2(z + _E2 * N * np.sin(lat), p)
        if np.max(np.abs(lat_new - lat)) < 1e-12:
            lat = lat_new
            break
        lat = lat_new

    N = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
    alt = p / np.cos(lat) - N

    return np.degrees(lat), np.degrees(lon), alt


def geodetic_to_ecef(
    lat: np.ndarray, lon: np.ndarray, alt: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert geodetic (lat °, lon °, alt m) → ECEF (X, Y, Z) metres.
    """
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    N = _A / np.sqrt(1 - _E2 * np.sin(lat_r) ** 2)
    x = (N + alt) * np.cos(lat_r) * np.cos(lon_r)
    y = (N + alt) * np.cos(lat_r) * np.sin(lon_r)
    z = (N * (1 - _E2) + alt) * np.sin(lat_r)
    return x, y, z


def ecef_to_enu(
    dx: np.ndarray, dy: np.ndarray, dz: np.ndarray,
    lat_ref: float, lon_ref: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rotate an ECEF baseline (dX, dY, dZ) into local ENU frame.

    Parameters
    ----------
    dx, dy, dz      : ECEF displacement vectors (metres)
    lat_ref, lon_ref: Reference point geodetic coordinates (degrees)

    Returns
    -------
    e, n, u : East, North, Up components (metres)
    """
    lat_r = np.radians(lat_ref)
    lon_r = np.radians(lon_ref)

    sl, cl = np.sin(lat_r), np.cos(lat_r)
    slo, clo = np.sin(lon_r), np.cos(lon_r)

    # Rotation matrix rows
    e = -slo * dx + clo * dy
    n = -sl * clo * dx - sl * slo * dy + cl * dz
    u =  cl * clo * dx + cl * slo * dy + sl * dz
    return e, n, u


def horizontal_error(de: np.ndarray, dn: np.ndarray) -> np.ndarray:
    """Return 2-D horizontal position error (metres)."""
    return np.sqrt(de**2 + dn**2)


def cep(errors: np.ndarray, percentile: float = 50.0) -> float:
    """
    Circular Error Probable at *percentile* %.

    Parameters
    ----------
    errors     : 1-D array of 2-D horizontal errors (metres).
    percentile : Default 50 (CEP50). Use 95 for CEP95.
    """
    return float(np.percentile(np.abs(errors), percentile))
