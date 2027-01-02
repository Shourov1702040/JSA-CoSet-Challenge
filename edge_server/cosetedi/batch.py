"""Composition of per-object evaluations into batch fingerprints.

For a server with manifest entries (j_1, ..., j_s) at offsets o_t, the batch polynomial is
    A(x) = sum_t x^{o_t} * ( sum_{u<6} h_{j_t,u} x^u  +  x^6 * F_{j_t}(x) ).
`BatchComposer` precomputes, for every copy (server, position), the factor x^{o_t + 6}
and the header term, so references can be accumulated as each object is processed
(the per-object evaluations are never retained). Scratch state is O(C) field elements
for C copies; outputs are O(m) per seed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .encoding import HEADER_ELEMENTS, Manifest, header_elements
from .field import Ext4, ExtVec, P


@dataclass
class CopyRef:
    server: int          # index into the composer's server list
    copy: int            # global copy index


class BatchComposer:
    def __init__(self, manifests: Sequence[Manifest], points: Sequence[Ext4]):
        """manifests[i] belongs to the server receiving points[i] (one seed)."""
        self.m = len(manifests)
        self.points = np.stack([p.to_array() for p in points]) if self.m else np.zeros((0, 4), np.int64)
        servers, exps, hdr_rows, keys = [], [], [], []
        for i, man in enumerate(manifests):
            for e, off in zip(man.entries, man.offsets()):
                servers.append(i)
                exps.append(off)
                hdr_rows.append(header_elements(e.object_id, e.version, e.nbytes))
                keys.append((e.object_id, e.version))
        self.copy_server = np.asarray(servers, dtype=np.int64)
        self.copy_keys = keys
        C = len(servers)
        if C == 0:
            self.acc = np.zeros((self.m, 4), np.int64)
            self.fac = np.zeros((0, 4), np.int64)
            self.by_object: Dict[Tuple[int, int], List[CopyRef]] = {}
            return
        base = self.points[self.copy_server]                                  # (C, 4)
        xo = ExtVec.pow_scalar_exps(base, np.asarray(exps, dtype=np.int64))   # x^{o}
        p6 = ExtVec.pow_scalar_exps(base, np.full(C, HEADER_ELEMENTS))        # x^6
        self.fac = ExtVec.mul(xo, p6)                                         # x^{o+6}
        pw = ExtVec.power_table(base, HEADER_ELEMENTS)                        # (6, C, 4)
        hdr = np.asarray(hdr_rows, dtype=np.int64).T                          # (6, C)
        hsum = ExtVec.sum(ExtVec.mul_base(pw, hdr), axis=0)                   # (C, 4)
        hterm = ExtVec.mul(xo, hsum)
        self.acc = np.zeros((self.m, 4), dtype=np.int64)
        np.add.at(self.acc, self.copy_server, hterm)
        self.acc %= P
        self.by_object = {}
        for c, key in enumerate(keys):
            self.by_object.setdefault(key, []).append(CopyRef(int(servers[c]), c))

    def objects(self) -> List[Tuple[int, int]]:
        return list(self.by_object.keys())

    def holders(self, key: Tuple[int, int]) -> List[CopyRef]:
        return self.by_object[key]

    def add(self, refs: Sequence[CopyRef], values: np.ndarray) -> None:
        """Accumulate F_j(x_i) for the given copies (values: (len(refs), 4))."""
        idx = np.array([r.copy for r in refs], dtype=np.int64)
        srv = np.array([r.server for r in refs], dtype=np.int64)
        contrib = ExtVec.mul(self.fac[idx], values)
        np.add.at(self.acc, srv, contrib)
        self.acc %= P

    def results(self) -> List[Ext4]:
        return ExtVec.to_scalars(self.acc)
