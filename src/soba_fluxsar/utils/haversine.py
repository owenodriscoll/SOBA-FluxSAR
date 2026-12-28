import numpy as np


def haversine(lat1, lon1, lat2, lon2):
    """
    Compute great‑circle distance(s) between points on the Earth using the haversine formula.

    - Vectorized: accepts scalars, numpy arrays or pandas Series (will be treated like arrays).
    - Inputs are interpreted as degrees.
    - Returns distances in kilometers with the same shape as the broadcasted inputs.

    Numeric robustness / improvements:
    - Inputs are broadcasted to a common shape.
    - Clamps intermediate value used by arcsin to [0, 1] to avoid NaN from small floating errors.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : array_like
        Latitude and longitude of the first and second points in degrees. Can be scalars,
        1D arrays, or pandas Series. Shapes must be broadcastable.

    Returns
    -------
    ndarray or scalar
        Distance(s) in kilometers between the corresponding points.

    Examples
    --------
    Scalar inputs:
    >>> haversine(0, 0, 0, 1)  # ~111.32 km per degree at equator
    111.19492664455873

    Array inputs (pairwise):
    >>> import numpy as np
    >>> lat1 = np.array([0, 10])
    >>> lon1 = np.array([0, 0])
    >>> lat2 = np.array([0, 10])
    >>> lon2 = np.array([1, 1])
    >>> np.round(haversine(lat1, lon1, lat2, lon2), 3)
    array([111.195 109.506])

    Broadcasting single point to many:
    >>> lat1 = 0
    >>> lon1 = 0
    >>> lat2 = np.array([0, 1])
    >>> lon2 = np.array([0, 1])
    >>> np.round(haversine(lat1, lon1, lat2, lon2), 3)
    array([  0.   , 157.249])

    Works with pandas Series:
    >>> import pandas as pd
    >>> s1 = pd.Series([0, 10])
    >>> s2 = pd.Series([1, 1])
    >>> np.round(haversine(s1, 0, s1, s2), 3)
    0    111.195
    1    109.506
    dtype: float64
    """
    R = 6371.0  # Earth radius in kilometers

    # Convert inputs to numpy arrays and broadcast to common shape
    lat1_a, lon1_a, lat2_a, lon2_a = map(np.asarray, (lat1, lon1, lat2, lon2))
    try:
        lat1_b, lon1_b, lat2_b, lon2_b = np.broadcast_arrays(
            lat1_a, lon1_a, lat2_a, lon2_a
        )
    except ValueError as e:
        raise ValueError(
            "lat/lon inputs could not be broadcast to a common shape"
        ) from e

    # Convert degrees to radians
    lat1r = np.radians(lat1_b)
    lon1r = np.radians(lon1_b)
    lat2r = np.radians(lat2_b)
    lon2r = np.radians(lon2_b)

    dlat = lat2r - lat1r
    dlon = lon2r - lon1r

    # Haversine formula (stable): a = sin^2(dlat/2) + cos(lat1)*cos(lat2)*sin^2(dlon/2)
    sin_dlat = np.sin(dlat / 2.0)
    sin_dlon = np.sin(dlon / 2.0)
    a = sin_dlat**2 + np.cos(lat1r) * np.cos(lat2r) * sin_dlon**2

    # Clamp a to [0, 1] to avoid small floating point issues producing invalid values for arcsin
    a = np.clip(a, 0.0, 1.0)

    c = 2 * np.arcsin(np.sqrt(a))
    distances = R * c

    # If inputs were all scalars, return a scalar
    if distances.shape == ():
        return distances.item()
    return distances
