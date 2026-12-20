"""Generate independent FP64 test values for Tests/PIGNet2MetalTests.swift.

Run from the repository root with NumPy. The input is the output of the
intramolecular layers, so this tests the interaction layers and energy head.
"""
from pathlib import Path
import struct

import numpy as np


def weights():
    binary = (Path(__file__).resolve().parents[1] / "Models/druse-models/PIGNet2.weights").read_bytes()
    magic, version, count, size = struct.unpack_from("<4sIII", binary)
    assert (magic, version, count) == (b"PIG2", 1, 61)
    tensors = np.frombuffer(binary, "<u4", 2 * count, 16).reshape((-1, 2))
    values = np.frombuffer(binary, "<f4", size, 16 + 8 * count).astype(np.float64)
    return [values[start:start + length] for start, length in tensors]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def score(w, p, l, shift, dense=False):
    # All coordinates and inputs are exactly representable in FP32.
    def points(count):
        a = np.arange(count)
        return np.stack((a % 5 - 2, a // 5 % 7 - 3, a // 35 - 2), axis=-1)

    protein = points(p) / (8 if dense else 1)
    ligand = points(l) / (8 if dense else 2) + [2.75, 0, shift]
    d = np.linalg.norm(ligand[:, None] - protein, axis=-1)
    edges = (d >= 0.5) & (d <= 5)
    neighbors = [np.flatnonzero(row) + p for row in edges.T] + [np.flatnonzero(row) for row in edges]
    h = ((np.arange((p + l) * 128) * 37 % 97 - 48) / 128).reshape(-1, 128)
    for base in (21, 29, 37):
        a, b, c, e, wi, wh, bi, bh = w[base:base + 8]
        messages = h @ c.reshape(128, 128).T + e
        pool = np.array([messages[ids].max(axis=0) if len(ids) else np.zeros(128) for ids in neighbors])
        x = np.maximum(0, h @ a.reshape(128, 128).T + b + pool)
        ir, iz, inn = np.split(x @ wi.reshape(384, 128).T + bi, 3, axis=1)
        hr, hz, hn = np.split(h @ wh.reshape(384, 128).T + bh, 3, axis=1)
        z = sigmoid(iz + hz)
        h = (1 - z) * np.tanh(inn + sigmoid(ir + hr) * hn) + z * h

    def head(index):
        a, b, c, e = w[index:index + 4]
        values = []
        for atom in h[p:]:
            joined = np.hstack((np.broadcast_to(atom, h[:p].shape), h[:p]))
            values.append(sigmoid(np.maximum(0, joined @ a.reshape(128, 256).T + b) @ c + e))
        return np.array(values)

    eps = 0.0178 * (1 + head(45))
    width = np.where(d > 3.25, 1 + head(53), 2)
    morse = eps * np.minimum(100, (1 - np.exp(-width * (d - 3.25))) ** 2 - 1)
    prot = np.arange(p) % 4
    lig = (np.arange(l)[:, None] + p) % 4
    vdw = np.sum(morse[(d >= 0.5) & (lig != 0) & (prot != 0)])

    def linear(mask, index, c1, c2):
        t = np.clip((d - 3.25 - c2) / (c1 - c2), 0, 1)
        return -w[index][0] ** 2 * t[(d >= 0.5) & mask].sum()

    hb = linear(((lig == 1) & (prot == 2)) | ((lig == 2) & (prot == 1)), 0, -0.7, 0)
    metal = linear(((lig == 0) & (prot == 2)) | ((lig == 2) & (prot == 0)), 3, -0.7, 0)
    hydro = linear((lig == 3) & (prot == 3), 1, 0.5, 1.5)
    penalty = 1 + 5 * w[2][0] ** 2
    clash = 50 * np.square(np.maximum(2 - np.maximum(1e-4, d), 0)).sum()
    terms = np.array([vdw, hb + metal, hydro, metal]) / penalty
    print(p, l, shift, "edges", int(edges.sum()), "steric, H-bond, hydrophobic, metal, clash, rotor, total")
    print(", ".join(f"{e:.9f}" for e in [*terms, clash, penalty, terms[:3].sum() + clash]))


if __name__ == "__main__":
    w = weights()
    for z in [0, 1.25, 7.5]:
        score(w, 11, 5, z)
    score(w, 256, 128, 0, dense=True)
