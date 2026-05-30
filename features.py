"""Feature engineering utilities for the GridLock traffic demand task."""
import numpy as np
import pandas as pd

_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
_DECODE_MAP = {c: i for i, c in enumerate(_BASE32)}


def decode_geohash(gh: str):
    """Decode a geohash string to (lat, lon) center coordinates."""
    lat_interval = [-90.0, 90.0]
    lon_interval = [-180.0, 180.0]
    is_lon = True
    for ch in gh:
        cd = _DECODE_MAP[ch]
        for mask in (16, 8, 4, 2, 1):
            if is_lon:
                mid = (lon_interval[0] + lon_interval[1]) / 2
                if cd & mask:
                    lon_interval[0] = mid
                else:
                    lon_interval[1] = mid
            else:
                mid = (lat_interval[0] + lat_interval[1]) / 2
                if cd & mask:
                    lat_interval[0] = mid
                else:
                    lat_interval[1] = mid
            is_lon = not is_lon
    lat = (lat_interval[0] + lat_interval[1]) / 2
    lon = (lon_interval[0] + lon_interval[1]) / 2
    return lat, lon


def parse_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    parts = df['timestamp'].str.split(':', expand=True).astype(int)
    df['hour'] = parts[0]
    df['minute'] = parts[1]
    df['tmin'] = df['hour'] * 60 + df['minute']
    # cyclical time-of-day
    ang = 2 * np.pi * df['tmin'] / 1440.0
    df['t_sin'] = np.sin(ang)
    df['t_cos'] = np.cos(ang)
    # quarter index of day (0..95)
    df['tq'] = df['tmin'] // 15
    return df


def add_geo(df: pd.DataFrame, cache: dict) -> pd.DataFrame:
    lats = np.empty(len(df)); lons = np.empty(len(df))
    gh = df['geohash'].values
    for i, g in enumerate(gh):
        if g not in cache:
            cache[g] = decode_geohash(g)
        lats[i], lons[i] = cache[g]
    df['lat'] = lats
    df['lon'] = lons
    # geohash prefixes (coarser spatial buckets)
    df['gh5'] = df['geohash'].str[:5]
    df['gh4'] = df['geohash'].str[:4]
    df['gh3'] = df['geohash'].str[:3]
    return df


def encode_binaries(df: pd.DataFrame) -> pd.DataFrame:
    df['LargeVehicles_b'] = (df['LargeVehicles'] == 'Allowed').astype(int)
    df['Landmarks_b'] = (df['Landmarks'] == 'Yes').astype(int)
    return df


def build_base(df: pd.DataFrame, geo_cache: dict) -> pd.DataFrame:
    df = df.copy()
    df = parse_timestamp(df)
    df = add_geo(df, geo_cache)
    df = encode_binaries(df)
    return df
