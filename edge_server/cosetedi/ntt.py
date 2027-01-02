"""Radix-2 number-theoretic transform over BabyBear, vectorised with NumPy.

`NTT.forward(a)` transforms along the last axis (length a power of two); extension-field
vectors are transformed coordinate-wise by applying it to arrays of shape (..., 4, n).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .field import BabyBear, P


class NTT:
    @staticmethod
    @lru_cache(maxsize=64)
    def _bitrev(n: int) -> np.ndarray:
        bits = n.bit_length() - 1
        idx = np.arange(n, dtype=np.int64)
        rev = np.zeros(n, dtype=np.int64)
        for b in range(bits):
            rev |= ((idx >> b) & 1) << (bits - 1 - b)
        return rev

    @staticmethod
    @lru_cache(maxsize=256)
    def _twiddles(length: int, inverse: bool) -> np.ndarray:
        w = BabyBear.root_of_unity(length)
        if inverse:
            w = BabyBear.inv(w)
        half = length // 2
        tw = np.empty(half, dtype=np.int64)
        acc = 1
        for i in range(half):
            tw[i] = acc
            acc = acc * w % P
        return tw

    @classmethod
    def _transform(cls, a: np.ndarray, inverse: bool) -> np.ndarray:
        a = np.asarray(a, dtype=np.int64) % P
        n = a.shape[-1]
        if n & (n - 1):
            raise ValueError("NTT length must be a power of two")
        if n == 1:
            return a.copy()
        lead = a.shape[:-1]
        a = a[..., cls._bitrev(n)]
        length = 2
        while length <= n:
            half = length // 2
            tw = cls._twiddles(length, inverse)
            v = a.reshape(lead + (n // length, 2, half))
            u = v[..., 0, :]
            t = (v[..., 1, :] * tw) % P
            a = np.stack([(u + t) % P, (u - t) % P], axis=-2).reshape(lead + (n,))
            length *= 2
        if inverse:
            a = (a * BabyBear.inv(n)) % P
        return a

    @classmethod
    def forward(cls, a: np.ndarray) -> np.ndarray:
        return cls._transform(a, inverse=False)

    @classmethod
    def inverse(cls, a: np.ndarray) -> np.ndarray:
        return cls._transform(a, inverse=True)
