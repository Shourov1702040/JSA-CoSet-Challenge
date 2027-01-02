"""Finite-field arithmetic.

Base field: BabyBear, p = 15 * 2^27 + 1 (31-bit prime, 2-adicity 27).
Extension:  E = F_p[X] / (X^4 - 11), |E| = p^4 ~ 2^123.8.  X^4 - 11 is irreducible
because p = 1 (mod 4) and 11 is a quadratic non-residue (checked in `BabyBear.self_check`).

Three layers:
  * `BabyBear`  - constants and scalar helpers for the base field.
  * `Ext4`      - an immutable scalar element of E with operator overloading.
  * `ExtVec`    - vectorised NumPy operations on arrays of shape (..., 4) holding E elements.
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import numpy as np


class BabyBear:
    P: int = 2013265921
    TWO_ADICITY: int = 27
    GENERATOR: int = 31          # generator of F_p^*
    W: int = 11                  # E = F_p[X]/(X^4 - W)
    EXT_DEGREE: int = 4
    BITS: float = 30.907         # log2(p)

    @classmethod
    def root_of_unity(cls, order: int) -> int:
        """Primitive root of unity of the given power-of-two order (<= 2^27)."""
        if order < 1 or order & (order - 1) or order > (1 << cls.TWO_ADICITY):
            raise ValueError("order must be a power of two not exceeding 2^27")
        return pow(cls.GENERATOR, (cls.P - 1) // order, cls.P)

    @classmethod
    def inv(cls, a: int) -> int:
        return pow(a % cls.P, cls.P - 2, cls.P)

    @classmethod
    def self_check(cls) -> None:
        p = cls.P
        assert p - 1 == 15 * (1 << 27)
        for q in (2, 3, 5):
            assert pow(cls.GENERATOR, (p - 1) // q, p) != 1, "31 must generate F_p^*"
        assert pow(cls.W, (p - 1) // 2, p) == p - 1, "W must be a quadratic non-residue"
        assert p % 4 == 1  # with W a non-residue this makes X^4 - W irreducible


P = BabyBear.P
W = BabyBear.W


@dataclass(frozen=True)
class Ext4:
    """Element c0 + c1 X + c2 X^2 + c3 X^3 of E (coefficients in [0, p))."""
    c: Tuple[int, int, int, int]

    # ---- construction
    @staticmethod
    def of(v) -> "Ext4":
        if isinstance(v, Ext4):
            return v
        if isinstance(v, (int, np.integer)):
            return Ext4((int(v) % P, 0, 0, 0))
        t = tuple(int(x) % P for x in v)
        if len(t) != 4:
            raise ValueError("an extension element has four coordinates")
        return Ext4(t)  # type: ignore[arg-type]

    @staticmethod
    def zero() -> "Ext4":
        return Ext4((0, 0, 0, 0))

    @staticmethod
    def one() -> "Ext4":
        return Ext4((1, 0, 0, 0))

    @staticmethod
    def random(rng: np.random.Generator | None = None, nonzero: bool = True) -> "Ext4":
        while True:
            if rng is None:
                t = tuple(secrets.randbelow(P) for _ in range(4))
            else:
                t = tuple(int(x) for x in rng.integers(0, P, size=4))
            e = Ext4(t)  # type: ignore[arg-type]
            if not nonzero or not e.is_zero():
                return e

    # ---- arithmetic
    def is_zero(self) -> bool:
        return not any(self.c)

    def __add__(self, o) -> "Ext4":
        o = Ext4.of(o)
        return Ext4(tuple((a + b) % P for a, b in zip(self.c, o.c)))  # type: ignore[arg-type]

    __radd__ = __add__

    def __neg__(self) -> "Ext4":
        return Ext4(tuple((-a) % P for a in self.c))  # type: ignore[arg-type]

    def __sub__(self, o) -> "Ext4":
        return self + (-Ext4.of(o))

    def __rsub__(self, o) -> "Ext4":
        return Ext4.of(o) - self

    def __mul__(self, o) -> "Ext4":
        if isinstance(o, (int, np.integer)):
            k = int(o) % P
            return Ext4(tuple(a * k % P for a in self.c))  # type: ignore[arg-type]
        a0, a1, a2, a3 = self.c
        b0, b1, b2, b3 = Ext4.of(o).c
        return Ext4(((a0 * b0 + W * (a1 * b3 + a2 * b2 + a3 * b1)) % P,
                     (a0 * b1 + a1 * b0 + W * (a2 * b3 + a3 * b2)) % P,
                     (a0 * b2 + a1 * b1 + a2 * b0 + W * a3 * b3) % P,
                     (a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0) % P))

    __rmul__ = __mul__

    def __pow__(self, e: int) -> "Ext4":
        if e < 0:
            return self.inverse() ** (-e)
        r, b = Ext4.one(), self
        while e:
            if e & 1:
                r = r * b
            b = b * b
            e >>= 1
        return r

    def frobenius(self) -> "Ext4":
        return self ** P

    def inverse(self) -> "Ext4":
        if self.is_zero():
            raise ZeroDivisionError("zero has no inverse")
        return self ** (P ** 4 - 2)

    def to_array(self) -> np.ndarray:
        return np.array(self.c, dtype=np.int64)

    def to_bytes(self) -> bytes:
        return b"".join(int(x).to_bytes(4, "little") for x in self.c)

    @staticmethod
    def from_bytes(b: bytes) -> "Ext4":
        if len(b) != 16:
            raise ValueError("an extension element is 16 bytes")
        t = tuple(int.from_bytes(b[4 * i:4 * i + 4], "little") for i in range(4))
        if any(x >= P for x in t):
            raise ValueError("coordinate out of range")
        return Ext4(t)  # type: ignore[arg-type]

    def __repr__(self) -> str:
        return f"Ext4{self.c}"


class ExtVec:
    """Vectorised arithmetic on int64 arrays of shape (..., 4) holding elements of E."""

    @staticmethod
    def asarr(x) -> np.ndarray:
        if isinstance(x, Ext4):
            return x.to_array()
        return np.asarray(x, dtype=np.int64)

    @staticmethod
    def add(a, b) -> np.ndarray:
        return (ExtVec.asarr(a) + ExtVec.asarr(b)) % P

    @staticmethod
    def sub(a, b) -> np.ndarray:
        return (ExtVec.asarr(a) - ExtVec.asarr(b)) % P

    # c_k = sum_{i+j=k} a_i b_j + W * sum_{i+j=k+4} a_i b_j, as a 16x4 coefficient matrix
    _FOLD = np.zeros((16, 4), dtype=np.int64)
    for _i in range(4):
        for _j in range(4):
            _FOLD[4 * _i + _j, (_i + _j) % 4] = 1 if _i + _j < 4 else W

    @staticmethod
    def mul(a, b) -> np.ndarray:
        """Element-wise product with NumPy broadcasting. Inputs must be reduced (< p).
        Each partial product is reduced (< 2^31) and at most four are folded with weight
        <= 11, so every intermediate stays below 2^37."""
        a = ExtVec.asarr(a)
        b = ExtVec.asarr(b)
        prod = (a[..., :, None] * b[..., None, :]) % P              # (..., 4, 4)
        flat = prod.reshape(prod.shape[:-2] + (16,))
        return (flat @ ExtVec._FOLD) % P

    @staticmethod
    def mul_base(a, s) -> np.ndarray:
        """Multiply E elements by base-field scalars s (broadcast over the last axis)."""
        a = ExtVec.asarr(a)
        s = np.asarray(s, dtype=np.int64)
        return (a * s[..., None]) % P

    @staticmethod
    def sum(a, axis: int) -> np.ndarray:
        # Each coordinate < 2^31; safe for up to 2^32 terms.
        return np.sum(ExtVec.asarr(a), axis=axis) % P

    @staticmethod
    def power_table(x, length: int) -> np.ndarray:
        """Powers x^0 .. x^(length-1). `x` may be an Ext4 or an array of shape (..., 4);
        the result has shape (length, ..., 4)."""
        x = ExtVec.asarr(x)
        out = np.zeros((length,) + x.shape, dtype=np.int64)
        out[0, ..., 0] = 1
        filled, xp = 1, x
        while filled < length:
            take = min(filled, length - filled)
            out[filled:filled + take] = ExtVec.mul(out[:take], xp[None])
            filled += take
            xp = ExtVec.mul(xp, xp)
        return out

    @staticmethod
    def pow_scalar_exps(bases, exps: Sequence[int] | np.ndarray) -> np.ndarray:
        """Vectorised bases[i] ** exps[i] (square-and-multiply over all i at once)."""
        b = ExtVec.asarr(bases).copy()
        e = np.asarray(exps, dtype=np.int64).copy()
        if e.size and np.all(e == e.flat[0]) and e.flat[0] > 0 and not (int(e.flat[0]) & (int(e.flat[0]) - 1)):
            for _ in range(int(e.flat[0]).bit_length() - 1):          # common power of two: square
                b = ExtVec.mul(b, b)
            return b
        r = np.zeros_like(b)
        r[..., 0] = 1
        while np.any(e > 0):
            odd = (e & 1).astype(bool)
            if np.any(odd):
                r[odd] = ExtVec.mul(r[odd], b[odd])
            e >>= 1
            if np.any(e > 0):
                b = ExtVec.mul(b, b)
        return r

    @staticmethod
    def dot(a, b, axis: int = 0) -> np.ndarray:
        return ExtVec.sum(ExtVec.mul(a, b), axis=axis)

    @staticmethod
    def to_scalars(a) -> list:
        a = ExtVec.asarr(a).reshape(-1, 4)
        return [Ext4(tuple(int(v) for v in row)) for row in a]  # type: ignore[arg-type]


def ext_horner(coeffs: Iterable, x: Ext4) -> Ext4:
    """Reference (slow) evaluation sum c_t x^t with base or extension coefficients."""
    acc = Ext4.zero()
    for c in reversed(list(coeffs)):
        acc = acc * x + Ext4.of(c)
    return acc
