"""Widar 3.0 raw-CSI loader (Intel 5300 .dat format).

Widar ships gesture instances as `id-a-b-c-d-Rx.dat`, one file per receiver:
  id  user, a  gesture, b  torso location, c  face orientation,
  d  repetition, Rx  receiver id (r1..r6).

Each file decodes to a complex CSI array `[packets, 30 subcarriers, 3 rx, 1 tx]`
(Intel 5300 exposes 30 of 48 OFDM subcarriers, 3 antennas). We drop the
singleton tx axis -> `[packets, 30, 3]`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import csiread
import numpy as np


@dataclass(frozen=True)
class Instance:
    """One loaded Widar gesture instance.

    Attributes:
        csi: Complex CSI, shape `[packets, 30, 3]`.
        user, gesture, location, orientation, repetition: Parsed name fields.
        rx: Receiver id (e.g. "r1").
    """

    csi: np.ndarray
    user: str
    gesture: int
    location: int
    orientation: int
    repetition: int
    rx: str


def load_dat(path: str | Path) -> np.ndarray | None:
    """Decode one Intel 5300 .dat file to `[packets, 30, 3]` complex CSI.

    Returns None for empty/unreadable files (Widar ships a few corrupt ones).
    """
    data = csiread.Intel(str(path), nrxnum=3, ntxnum=1, pl_size=0)
    data.read()
    csi = data.csi
    if csi is None or csi.shape[0] == 0:
        return None
    return csi[..., 0]


def parse_name(path: str | Path) -> tuple[str, int, int, int, int, str]:
    """Parse `user-a-b-c-d-Rx.dat` stem -> (user, gesture, loc, orient, rep, rx)."""
    f = Path(path)
    user, a, b, c, d, rx = f.stem.split("-")
    return user, int(a), int(b), int(c), int(d), rx


def load_dir(date_dir: str | Path, rx: str = "r1") -> list[Instance]:
    """Load every `*-{rx}.dat` under a Widar date directory.

    Args:
        date_dir: Path to an unzipped Widar date subset (e.g. .../20181115).
        rx: Receiver to keep (single receiver keeps the baseline simple).

    Returns:
        Instances with non-empty CSI; empty/corrupt files are skipped.
    """
    date_dir = Path(date_dir)
    out: list[Instance] = []
    for f in sorted(date_dir.glob(f"*/*-{rx}.dat")):
        csi = load_dat(f)
        if csi is None:
            continue
        user, g, loc, orient, rep, rxid = parse_name(f)
        out.append(Instance(csi, user, g, loc, orient, rep, rxid))
    return out
