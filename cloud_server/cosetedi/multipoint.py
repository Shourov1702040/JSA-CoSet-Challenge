"""Fast multipoint evaluation at independent points (the strongest independent baseline).

F mod Z with Z = prod_i (X - x_i) is computed through the reversal identity
    rev(Q) = rev(F) * rev(Z)^{-1}  mod X^{n-k},
with the series inverse obtained by Newton iteration. Every polynomial product over E is
done with base-field NTTs applied coordinate-wise and a point-wise product in E, so the
cost is O(n log n) field operations, independent of k up to the final O(k^2) evaluation
of the degree-<k remainder.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .field import Ext4, ExtVec, P
from .ntt import NTT


def _next_pow2(n: int) -> int:
    return 1 << max(0, (n - 1).bit_length())


class ExtPoly:
    """Polynomials with coefficients in E, stored as int64 arrays (length, 4)."""

    @staticmethod
    def mul(a: np.ndarray, b: np.ndarray, keep: int | None = None) -> np.ndarray:
        la, lb = a.shape[0], b.shape[0]
        out_len = la + lb - 1
        n = _next_pow2(out_len)
        fa = NTT.forward(np.pad(np.swapaxes(a, 0, 1), ((0, 0), (0, n - la))))   # (4, n)
        fb = NTT.forward(np.pad(np.swapaxes(b, 0, 1), ((0, 0), (0, n - lb))))
        prod = ExtVec.mul(np.swapaxes(fa, 0, 1), np.swapaxes(fb, 0, 1))          # (n, 4)
        c = np.swapaxes(NTT.inverse(np.swapaxes(prod, 0, 1)), 0, 1)[:out_len]
        return c[:keep] if keep is not None else c

    @staticmethod
    def mul_base(a_base: np.ndarray, b: np.ndarray, keep: int | None = None) -> np.ndarray:
        """Base-field polynomial times E polynomial."""
        la, lb = a_base.shape[0], b.shape[0]
        out_len = la + lb - 1
        n = _next_pow2(out_len)
        fa = NTT.forward(np.pad(np.asarray(a_base, dtype=np.int64) % P, (0, n - la)))  # (n,)
        fb = NTT.forward(np.pad(np.swapaxes(b, 0, 1), ((0, 0), (0, n - lb))))         # (4, n)
        prod = (fb * fa[None]) % P
        c = np.swapaxes(NTT.inverse(prod), 0, 1)[:out_len]
        return c[:keep] if keep is not None else c

    @staticmethod
    def series_inverse(h: np.ndarray, prec: int) -> np.ndarray:
        """g with h*g = 1 mod X^prec; requires h[0] = 1."""
        assert h[0, 0] == 1 and not h[0, 1:].any()
        g = np.zeros((1, 4), dtype=np.int64)
        g[0, 0] = 1
        cur = 1
        while cur < prec:
            nxt = min(2 * cur, prec)
            e = ExtPoly.mul(h[:nxt], g, keep=nxt)               # h g
            two_minus = (-e) % P
            two_minus[0, 0] = (two_minus[0, 0] + 2) % P
            g = ExtPoly.mul(g, two_minus, keep=nxt)              # g (2 - h g)
            cur = nxt
        return g

    @staticmethod
    def from_roots(xs: Sequence[Ext4]) -> np.ndarray:
        z = np.zeros((1, 4), dtype=np.int64)
        z[0, 0] = 1
        for x in xs:
            xa = x.to_array()
            nz = np.zeros((z.shape[0] + 1, 4), dtype=np.int64)
            nz[1:] = z                                            # X * z
            nz[:-1] = (nz[:-1] - ExtVec.mul(z, xa[None])) % P     # - x * z
            z = nz
        return z


class FastMultipoint:
    def evaluate(self, vec: np.ndarray, xs: Sequence[Ext4]) -> np.ndarray:
        f = np.asarray(vec, dtype=np.int64)
        k = len(xs)
        Z = ExtPoly.from_roots(xs)                                # degree k, monic
        n = f.size
        if n > k:
            qlen = n - k
            revZ = Z[::-1].copy()                                 # constant term 1
            g = ExtPoly.series_inverse(revZ, qlen)
            revQ = ExtPoly.mul_base(f[::-1][:qlen], g, keep=qlen)
            Q = revQ[::-1]
            # remainder: low k coefficients of f - Q*Z (only Q_0..Q_{k-1} contribute)
            ql = Q[:k]
            low = np.zeros((k, 4), dtype=np.int64)
            for i in range(min(k, ql.shape[0])):
                low[i:] = (low[i:] + ExtVec.mul(ql[i][None], Z[:k - i])) % P
            R = (-low) % P
            R[:, 0] = (R[:, 0] + f[:k]) % P
        else:
            R = np.zeros((k, 4), dtype=np.int64)
            R[:n, 0] = f % P
        xa = np.stack([x.to_array() for x in xs])                 # (k, 4)
        tab = ExtVec.power_table(xa, R.shape[0])                  # (k_deg, k, 4)
        return ExtVec.sum(ExtVec.mul(tab, R[:, None, :]), axis=0)  # (k, 4)
