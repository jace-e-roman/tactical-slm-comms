"""Pure-Python MGRS to WGS84 (latitude, longitude) conversion using standard UTM equations."""

from __future__ import annotations

import math
import re

# WGS84 ellipsoid constants
_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = 2.0 * _F - _F * _F
_EP2 = _E2 / (1.0 - _E2)
_K0 = 0.9996

# Latitude bands (C..X omitting I, O), each 8 deg tall starting at -80 deg (X is 12 deg)
_LAT_BANDS = "CDEFGHJKLMNPQRSTUVWX"
# 100 km grid square column letters repeat every 3 UTM zones (I, O omitted)
_COL_LETTERS = (
    "ABCDEFGH",  # set 1 (zone % 3 == 1)
    "JKLMNPQR",  # set 2 (zone % 3 == 2)
    "STUVWXYZ",  # set 3 (zone % 3 == 0)
)
# 100 km grid square row letters repeat every 2,000,000 m (I, O omitted)
_ROW_LETTERS_ODD = "ABCDEFGHJKLMNPQRSTUV"
_ROW_LETTERS_EVEN = "FGHJKLMNPQRSTUVABCDE"

# Approximate minimum northing for each latitude band (meters, northern hemisphere or southern offset)
_BAND_MIN_LAT = {b: -80 + 8 * i for i, b in enumerate(_LAT_BANDS)}

_MGRS_RE = re.compile(r"^(\d{1,2})([C-HJ-NP-X])([A-HJ-NP-Z]{2})(\d+)$")


def _utm_to_latlon(zone: int, easting: float, northing: float, northern: bool) -> tuple[float, float]:
    """Inverse UTM projection on WGS84 ellipsoid (Snyder 1987 / DMA TM 8358.2)."""
    x = easting - 500000.0
    y = northing if northern else northing - 10000000.0

    lon0 = math.radians((zone - 1) * 6 - 180 + 3)

    m = y / _K0
    mu = m / (_A * (1.0 - _E2 / 4.0 - 3.0 * _E2**2 / 64.0 - 5.0 * _E2**3 / 256.0))
    e1 = (1.0 - math.sqrt(1.0 - _E2)) / (1.0 + math.sqrt(1.0 - _E2))

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * math.sin(8.0 * mu)
    )

    sin_phi1 = math.sin(phi1)
    cos_phi1 = math.cos(phi1)
    tan_phi1 = math.tan(phi1)

    n1 = _A / math.sqrt(1.0 - _E2 * sin_phi1**2)
    t1 = tan_phi1**2
    c1 = _EP2 * cos_phi1**2
    r1 = _A * (1.0 - _E2) / ((1.0 - _E2 * sin_phi1**2) ** 1.5)
    d = x / (n1 * _K0)

    lat = phi1 - (n1 * tan_phi1 / r1) * (
        d**2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1**2 - 9.0 * _EP2) * d**4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1**2 - 252.0 * _EP2 - 3.0 * c1**2) * d**6 / 720.0
    )
    lon = lon0 + (
        d
        - (1.0 + 2.0 * t1 + c1) * d**3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1**2 + 8.0 * _EP2 + 24.0 * t1**2) * d**5 / 120.0
    ) / cos_phi1

    return round(math.degrees(lat), 6), round(math.degrees(lon), 6)


def _approx_band_northing(min_lat_deg: float) -> float:
    """Compute approximate meridian arc northing for band minimum latitude."""
    phi = math.radians(min_lat_deg)
    m = _A * (
        (1.0 - _E2 / 4.0 - 3.0 * _E2**2 / 64.0 - 5.0 * _E2**3 / 256.0) * phi
        - (3.0 * _E2 / 8.0 + 3.0 * _E2**2 / 32.0 + 45.0 * _E2**3 / 1024.0) * math.sin(2.0 * phi)
        + (15.0 * _E2**2 / 256.0 + 45.0 * _E2**3 / 1024.0) * math.sin(4.0 * phi)
        - (35.0 * _E2**3 / 3072.0) * math.sin(6.0 * phi)
    )
    n = _K0 * m
    if min_lat_deg < 0:
        n += 10000000.0
    return n


def mgrs_to_latlon(mgrs: str) -> tuple[float, float]:
    """Convert an MGRS grid string (e.g., '38SMB44812903') to WGS84 (lat, lon).

    Raises ValueError if the input is not a valid MGRS string.
    """
    cleaned = re.sub(r"\s+", "", mgrs.strip().upper())
    match = _MGRS_RE.match(cleaned)
    if not match:
        raise ValueError(f"Invalid MGRS string: {mgrs!r}")

    zone = int(match.group(1))
    if not (1 <= zone <= 60):
        raise ValueError(f"UTM zone out of range: {zone}")
    band = match.group(2)
    sq_id = match.group(3)
    digits = match.group(4)
    if len(digits) % 2 != 0 or len(digits) > 10:
        raise ValueError(f"MGRS numerical part must have even length <= 10: {digits!r}")

    half = len(digits) // 2
    scale = 10 ** (5 - half) if half > 0 else 100000
    e_local = (int(digits[:half]) * scale) if half > 0 else 0.0
    n_local = (int(digits[half:]) * scale) if half > 0 else 0.0

    col_set = _COL_LETTERS[(zone - 1) % 3]
    if sq_id[0] not in col_set:
        raise ValueError(f"Invalid 100km column letter {sq_id[0]!r} for zone {zone}")
    easting = (col_set.index(sq_id[0]) + 1) * 100000.0 + e_local

    row_set = _ROW_LETTERS_ODD if (zone % 2 == 1) else _ROW_LETTERS_EVEN
    if sq_id[1] not in row_set:
        raise ValueError(f"Invalid 100km row letter {sq_id[1]!r} for zone {zone}")
    n_base = row_set.index(sq_id[1]) * 100000.0

    min_lat = _BAND_MIN_LAT[band]
    band_min_n = _approx_band_northing(min_lat)
    northing = n_base + n_local
    while northing < band_min_n - 50000.0:
        northing += 2000000.0

    northern = band >= "N"
    return _utm_to_latlon(zone, easting, northing, northern)
