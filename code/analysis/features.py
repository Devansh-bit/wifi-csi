"""Shared CSI feature extraction.

Both Widar (real) and ns-3 (synthetic) CSI are reduced to the same vector here,
so the comparison runs through identical code.

Input convention everywhere: complex CSI `[packets, subcarriers, antennas]`.
"""

from __future__ import annotations

import numpy as np


def amp_features(csi: np.ndarray) -> np.ndarray:
    """Amplitude-only summary features.

    Per (subcarrier, antenna): mean and std of |CSI| over packets, flattened
    and concatenated. For Widar's `[*, 30, 3]` this yields a 180-vector
    (30*3*2). Amplitude-only, no phase — deliberately the DeepFi *baseline*.

    Note:
        Pools over the packet axis, so it discards all temporal dynamics —
        appropriate for the static-receiver fingerprint baseline only.
        Doppler/spectral analysis must operate on the raw `[packets, sub, ant]`
        series, not this vector.

    Args:
        csi: Complex CSI `[packets, subcarriers, antennas]`.

    Returns:
        1-D feature vector of length `2 * subcarriers * antennas`.
    """
    amp = np.abs(csi)
    mean_profile = amp.mean(axis=0)
    std_profile = amp.std(axis=0)
    return np.concatenate([mean_profile.ravel(), std_profile.ravel()])
