"""Evaluation kernels: base-field data at extension-field points.

All recomputing methods (common, independent, coset, ES prover, matrix PoR) use the same
exact float64 BLAS contraction: 24-bit data times extension powers split into three limbs
of at most 11 bits, so every product is < 2^35 and every block sum of B <= 1024 terms is
< 2^45 < 2^53. Results are exact integers and are recombined modulo p.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from .field import BabyBear, Ext4, ExtVec, P
from .ntt import NTT

LIMB_SHIFTS: Tuple[Tuple[int, int], ...] = ((0, 11), (11, 10), (21, 10))
BLOCK = 1024           # level-0 block length
LEVEL_BLOCK = 256      # block length for the extension-valued upper levels


class LimbTable:
    """Splits an int64 table (B, ...) of base-field values into float64 limbs (B, 3*cols)."""

    @staticmethod
    def split(table: np.ndarray) -> np.ndarray:
        t = table.reshape(table.shape[0], -1)
        return np.concatenate([((t >> s) & ((1 << w) - 1)) for s, w in LIMB_SHIFTS], axis=1).astype(np.float64)

    @staticmethod
    def combine(y: np.ndarray, cols: int) -> np.ndarray:
        """y: (..., 3*cols) exact float sums -> (..., cols) int64 reduced mod p."""
        yi = y.astype(np.int64)
        r0 = yi[..., 0:cols] % P
        r1 = ((yi[..., cols:2 * cols] % P) << 11) % P
        r2 = ((yi[..., 2 * cols:3 * cols] % P) << 21) % P
        return (r0 + r1 + r2) % P


def _pad_to(v: np.ndarray, multiple: int, axis: int = 0) -> np.ndarray:
    n = v.shape[axis]
    m = -(-n // multiple) * multiple
    if m == n:
        return v
    pad = [(0, 0)] * v.ndim
    pad[axis] = (0, m - n)
    return np.pad(v, pad)


class EvalKernel:
    """Polynomial evaluation of base-field vectors at points of E.

    Level 0 reads the data once: full blocks of B rows go through one BLAS product and the
    shorter top block (if any) through a second one, so no padding work is done. Upper
    levels evaluate the (much shorter) vector of block values at x^B."""

    def __init__(self, block: int = BLOCK, level_block: int = 4096) -> None:
        if block > 1 << 18:
            raise ValueError("block too large for exact float64 accumulation")
        self.block = block
        self.level_block = level_block

    # ------------------------------------------------------------------ upper levels
    def eval_ext_axis0(self, R: np.ndarray, y) -> np.ndarray:
        """Evaluate sum_j R[j] * y^j along axis 0. R: (m, ..., 4); y: Ext4 or array matching R[0]."""
        y = ExtVec.asarr(y)
        R = np.asarray(R, dtype=np.int64)
        while R.shape[0] > 1:
            m = R.shape[0]
            B2 = min(m, self.level_block)
            R = _pad_to(R, B2, axis=0)
            nb = R.shape[0] // B2
            Rb = R.reshape((nb, B2) + R.shape[1:])
            tab = ExtVec.power_table(y, B2)                           # (B2, ..., 4)
            if y.ndim == 1 and R.ndim > 2:                            # one point shared by every column
                tab = tab.reshape((B2,) + (1,) * (R.ndim - 2) + (4,))
            R = ExtVec.sum(ExtVec.mul(Rb, tab[None]), axis=1)
            if nb > 1:
                flat = y.reshape(-1, 4)
                y = ExtVec.pow_scalar_exps(flat, np.full(flat.shape[0], B2)).reshape(y.shape)
        return R[0]

    # ------------------------------------------------------------------ level 0
    def eval_base(self, vec: np.ndarray, x: Ext4) -> Ext4:
        """F(x) for one point."""
        return ExtVec.to_scalars(self.eval_base_multi(vec, [x]))[0]

    def eval_base_multi(self, vec: np.ndarray, xs) -> np.ndarray:
        """F(x_i) for several independent points in ONE pass over the data (fused).
        Returns an array (k, 4)."""
        xs = np.stack([ExtVec.asarr(x) for x in xs]) if not isinstance(xs, np.ndarray) else xs
        k = xs.shape[0]
        v = np.asarray(vec, dtype=np.float64)
        B = min(self.block, max(1, v.size))
        tab = ExtVec.power_table(xs, B)                               # (B, k, 4)
        TF = LimbTable.split(tab)                                     # (B, 12k)
        full = v.size // B
        parts = []
        if full:
            parts.append(v[: full * B].reshape(full, B) @ TF)         # (full, 12k)
        rem = v.size - full * B
        if rem:
            parts.append((v[full * B:] @ TF[:rem])[None])             # top block
        Y = np.concatenate(parts, axis=0)
        R = LimbTable.combine(Y, k * 4).reshape(-1, k, 4)             # (nb, k, 4)
        if R.shape[0] == 1:
            return R[0]
        xB = ExtVec.pow_scalar_exps(xs, np.full(k, B))                # (k, 4)
        return self.eval_ext_axis0(R, xB)                             # (k, 4)

    def components(self, vec: np.ndarray, s: Ext4, H: int) -> np.ndarray:
        """Polyphase components F_a(s) = sum_l b[l*H + a] s^l for a < H, in one pass.
        Returns (H, 4)."""
        if H == 1:
            return self.eval_base_multi(vec, [s]).reshape(1, 4)
        v = _pad_to(np.asarray(vec, dtype=np.float64), H)
        rows = v.size // H
        M = v.reshape(rows, H)
        B = min(self.block, rows)
        TF = LimbTable.split(ExtVec.power_table(s, B))                # (B, 12)
        full = rows // B
        parts = []
        if full:
            parts.append(np.matmul(TF.T[None], M[: full * B].reshape(full, B, H)))   # (full, 12, H)
        rem = rows - full * B
        if rem:
            parts.append((TF[:rem].T @ M[full * B:])[None])                        # (1, 12, H)
        Y = np.concatenate(parts, axis=0)
        R = LimbTable.combine(np.swapaxes(Y, 1, 2), 4)                # (nb, H, 4)
        if R.shape[0] == 1:
            return R[0]
        sB = ExtVec.pow_scalar_exps(ExtVec.asarr(s)[None], [B])[0]
        return self.eval_ext_axis0(R, sB)                             # (H, 4)


class CosetCombiner:
    """Turns polyphase components into evaluations at coset points r * w^e.

    Cost model in base-field multiplications (also used to choose the branch):
        direct : 16 * k * G            (one extension product per holder per component)
        ntt    : 16 * G + 2 * G * log2(G)  (scale by r^a, then 4 coordinate NTTs)
    The cheaper branch is executed; `last_branch` records which one.
    """

    def __init__(self) -> None:
        self.last_branch = "none"

    @staticmethod
    def cost_direct(k: int, G: int) -> int:
        return 16 * k * G

    @staticmethod
    def cost_ntt(G: int) -> int:
        return 16 * G + 2 * G * max(1, G.bit_length() - 1)

    def combine(self, comps: np.ndarray, r: Ext4, G: int, exps: np.ndarray) -> np.ndarray:
        H = comps.shape[0]
        assert H == G, "components must be computed with H = G"
        exps = np.asarray(exps, dtype=np.int64)
        k = exps.size
        rpow = ExtVec.power_table(r, G)                               # (G, 4)
        d = ExtVec.mul(rpow, comps)                                   # d_a = r^a F_a(s)
        if G >= 2 and self.cost_ntt(G) < self.cost_direct(k, G):
            self.last_branch = "ntt"
            out = NTT.forward(np.swapaxes(d, 0, 1))                   # (4, G): F(r w^e) = sum_a d_a w^{ae}
            return np.swapaxes(out, 0, 1)[exps]
        self.last_branch = "direct"
        w = BabyBear.root_of_unity(G)
        wtab = np.array([pow(w, i, P) for i in range(G)], dtype=np.int64)
        a = np.arange(G, dtype=np.int64)
        wpow = wtab[(exps[:, None] * a[None, :]) % G]                 # (k, G)
        terms = ExtVec.mul_base(d[None], wpow)                        # (k, G, 4)
        return ExtVec.sum(terms, axis=1)                              # (k, 4)
