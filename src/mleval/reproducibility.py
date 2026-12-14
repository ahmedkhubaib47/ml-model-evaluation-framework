"""Reproducibility utilities: seed management and environment capture."""

from __future__ import annotations

import platform
import random
import sys

import numpy as np


def set_seed(seed: int = 42) -> int:
    """Seed Python and NumPy global generators; return the seed used."""
    random.seed(seed)
    np.random.seed(seed)
    return seed


def environment_info() -> dict[str, str]:
    """Record interpreter and key library versions for the run report."""
    import matplotlib
    import pandas
    import scipy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }
