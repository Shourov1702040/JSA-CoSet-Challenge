"""Detection assurance of sampled audits.

A server batch has N sampling units (blocks), b of them corrupted. A round that samples s
distinct units uniformly without replacement misses every corrupted unit with probability
    C(N - b, s) / C(N, s)            (hypergeometric, zero corrupted units drawn).
"""
from __future__ import annotations

import math


def _lncomb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def miss_probability(N: int, b: int, s: int) -> float:
    """Probability that s samples out of N units contain none of the b corrupted units."""
    s = min(s, N)
    if b <= 0:
        return 1.0
    if s > N - b:
        return 0.0
    return math.exp(_lncomb(N - b, s) - _lncomb(N, s))


def samples_for_detection(N: int, b: int, target_miss: float) -> int:
    """Smallest s with miss_probability(N, b, s) <= target_miss (binary search)."""
    lo, hi = 0, N
    while lo < hi:
        mid = (lo + hi) // 2
        if miss_probability(N, b, mid) <= target_miss:
            hi = mid
        else:
            lo = mid + 1
    return lo
