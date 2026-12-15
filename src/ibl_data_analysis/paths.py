"""Where the local DANDI downloads live.

Set the ``IBL_DANDI_ROOT`` environment variable to point somewhere other than the default.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DANDI_ROOT = Path("F:/Data/DANDI")
BWM_DANDISET = "000409"


def dandi_root() -> Path:
    """Folder that holds one sub-folder per dandiset (e.g. ``000409``)."""
    return Path(os.environ.get("IBL_DANDI_ROOT", DEFAULT_DANDI_ROOT))


def bwm_root() -> Path:
    """Folder of the Brain Wide Map dandiset (000409)."""
    return dandi_root() / BWM_DANDISET
