"""Schema for compact extracted media fingerprints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class MediaFingerprint:
    """Versioned compact media features plus the source file digest."""

    format_version: int
    sha256: str
    patterns: NDArray[np.float64]
    colors: NDArray[np.float64]
    contrast: NDArray[np.float64]
    audio: NDArray[np.float64] | None
