import os
from pathlib import Path

from .gvars import ROOT

# Benchmark data, feature/prior caches and per-reconstruction results live under
# MPSFM_BENCHMARKS_DIR (default: <repo>/local/benchmarks). Each directory can also
# be overridden on its own, e.g. MPSFM_ETH3D_DATA_DIR to reuse prepared data.
BENCHMARKS_DIR = Path(os.environ.get("MPSFM_BENCHMARKS_DIR", ROOT / "local/benchmarks"))


def _dir(dataset, kind, default):
    return Path(os.environ.get(f"MPSFM_{dataset.upper()}_{kind.upper()}_DIR", BENCHMARKS_DIR / dataset / default))


SMERF_DATA_DIR = _dir("smerf", "data", "data")
SMERF_CACHE_DIR = _dir("smerf", "cache", "cache_dir")
SMERF_EXP_DIR = _dir("smerf", "exp", "experiments")

ETH3D_DATA_DIR = _dir("eth3d", "data", "data")
ETH3D_CACHE_DIR = _dir("eth3d", "cache", "cache_dir")
ETH3D_EXP_DIR = _dir("eth3d", "exp", "experiments")
