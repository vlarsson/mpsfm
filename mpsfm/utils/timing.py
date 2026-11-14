"""Minimal wall-clock accumulators for profiling SfM stages."""

import time
from collections import defaultdict
from contextlib import contextmanager

totals = defaultdict(float)
counts = defaultdict(int)


def reset():
    totals.clear()
    counts.clear()


@contextmanager
def timed(name):
    start = time.perf_counter()
    try:
        yield
    finally:
        totals[name] += time.perf_counter() - start
        counts[name] += 1


def summary():
    return {name: {"seconds": round(totals[name], 3), "calls": counts[name]} for name in sorted(totals)}
