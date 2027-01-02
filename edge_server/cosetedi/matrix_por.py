"""Matrix-based private verification in the style of Anthoine et al. (USENIX Security 2021).

Each object's payload is laid out row-major as an r x c matrix M (r rows shared by all
objects so that responses can be aggregated). The verifier keeps a secret sigma in E,
u = (1, sigma, ..., sigma^{r-1}) and, per object, V = u^T M in E^c.

Audit of a server batch (o_1, ..., o_s): a fresh rho in E defines challenge vectors
x_o[col] = rho^{off_o + col}, where off_o runs over the batch in manifest order, so the
challenge binds the ordered batch. The prover returns y = sum_o M_o x_o in E^r.
The verifier accepts iff  u . y == sum_o V_o . x_o.

This aggregated batch check is our adaptation; the security theorem of the source paper
is stated for its own protocol. For fixed y != y*, the check passes for at most r - 1
values of sigma, so a single audit with an unrevealed sigma errs with probability
<= (r-1)/(|E|-1).

Shapes are rectangular: response size 16 r bytes; verifier state 16 c bytes per object.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .encoding import ManifestEntry, StoredObject
from .field import Ext4, ExtVec, P
from .kernels import EvalKernel, LimbTable, _pad_to

_BASIS = np.eye(4, dtype=np.int64)
_KERNEL = EvalKernel()


def ext_poly_eval(coeffs: np.ndarray, point: Ext4) -> np.ndarray:
    """sum_j coeffs[j] * point^j for extension-valued coefficients (len, 4), using the shared
    BLAS kernel: the interleaved coordinates form four base-field polynomials (values < 2^31,
    exact with 1024-term blocks and 11-bit limbs), evaluated together as H = 4 components."""
    comps = _KERNEL.components(np.asarray(coeffs, dtype=np.float64).reshape(-1), point, 4)   # (4, 4)
    return ExtVec.sum(ExtVec.mul(comps, _BASIS), axis=0)


@dataclass
class MatrixState:
    cols: int
    V: np.ndarray                   # (cols, 4)


@dataclass
class MatrixPoRVerifier:
    rows: int
    sigma: Ext4 = field(default_factory=Ext4.random)
    states: Dict[Tuple[int, int], MatrixState] = field(default_factory=dict)
    setup_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.u = ExtVec.power_table(self.sigma, self.rows)            # (r, 4)
        self._uF = LimbTable.split(self.u)                            # (r, 12)

    def cols_for(self, n: int) -> int:
        return -(-n // self.rows)

    def matrix(self, payload: np.ndarray) -> np.ndarray:
        c = self.cols_for(payload.size)
        return _pad_to(np.asarray(payload, dtype=np.float64), self.rows * c).reshape(self.rows, c)

    def setup_object(self, obj: StoredObject) -> float:
        t0 = time.perf_counter()
        M = self.matrix(obj.payload)                                  # (r, c)
        V = np.zeros((M.shape[1], 4), dtype=np.int64)
        for r0 in range(0, self.rows, 1 << 17):                       # keep sums < 2^53
            part = M[r0:r0 + (1 << 17)].T @ self._uF[r0:r0 + (1 << 17)]
            V = (V + LimbTable.combine(part, 4)) % P
        self.states[(obj.object_id, obj.version)] = MatrixState(M.shape[1], V)
        dt = time.perf_counter() - t0
        self.setup_seconds += dt
        return dt

    def update_element(self, key: Tuple[int, int], index: int, old: int, new: int) -> None:
        """Incremental update after one payload element changes (O(1))."""
        st = self.states[key]
        row, col = divmod(index, st.cols)
        delta = (new - old) % P
        st.V[col] = (st.V[col] + self.u[row] * delta) % P

    def state_bytes(self) -> int:
        return 16 * (self.rows + sum(s.cols for s in self.states.values())) + 16

    @staticmethod
    def challenge_vectors(rho: Ext4, cols: Sequence[int]) -> List[np.ndarray]:
        total = sum(cols)
        tab = ExtVec.power_table(rho, total)
        out, off = [], 0
        for c in cols:
            out.append(tab[off:off + c])
            off += c
        return out

    def verify(self, entries: Sequence[ManifestEntry], rho: Ext4, y: np.ndarray) -> bool:
        """u . y == sum_o V_o . x_o, both sides evaluated as polynomials with the shared kernel:
        the right side is the concatenation of the V_o (in batch order) evaluated at rho, and
        the left side is y evaluated at sigma."""
        keys = [(e.object_id, e.version) for e in entries]
        Vcat = np.concatenate([self.states[k].V for k in keys], axis=0)
        rhs = ext_poly_eval(Vcat, rho)
        lhs = ext_poly_eval(np.asarray(y, dtype=np.int64), self.sigma)
        return bool(np.array_equal(lhs, rhs))


class MatrixPoRProver:
    def __init__(self, rows: int):
        self.rows = rows

    def respond(self, objects: Sequence[StoredObject], rho: Ext4) -> np.ndarray:
        """y = sum_o M_o x_o with x_o[col] = rho^{off_o + col}: one BLAS product per object
        against a shared table of powers, scaled by rho^{off_o}."""
        cols = [-(-o.n // self.rows) for o in objects]
        cmax = max(cols)
        tab = ExtVec.power_table(rho, cmax)                            # (cmax, 4)
        TF = LimbTable.split(tab)                                      # (cmax, 12)
        y = np.zeros((self.rows, 4), dtype=np.int64)
        off = 0
        for o, c in zip(objects, cols):
            M = _pad_to(np.asarray(o.payload, dtype=np.float64), self.rows * c).reshape(self.rows, c)
            acc = np.zeros((self.rows, 4), dtype=np.int64)
            for c0 in range(0, c, 1 << 17):
                part = M[:, c0:c0 + (1 << 17)] @ TF[c0:min(c, c0 + (1 << 17))]
                acc = (acc + LimbTable.combine(part, 4)) % P
            shift = (rho ** off).to_array()
            y = (y + ExtVec.mul(acc, shift[None])) % P
            off += c
        return y
