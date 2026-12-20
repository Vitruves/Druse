#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FP64 reference for Vina site consensus on the synthetic cases in VinaPoseRankTests.

No training, reference ligand pose, target-specific data or receptor alignment.
Run this module to regenerate the expected ranking costs.
"""
import numpy as np
from scipy.special import logsumexp
from scipy.spatial.distance import cdist

RT = 0.0019872 * 298.15
DONOR, ACCEPTOR, NEGATIVE, POSITIVE, METAL, HETERO, POLAR = (1 << i for i in range(7))


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-5)


def scores(poses, energies, torsions, neighbors, ligand, xyz, flags, residues):
    """Distances in Å, energies in kcal/mol, all coordinates relative to the box center."""
    xyz = np.asarray(xyz, float)
    poses = np.asarray(poses, float)
    energies = np.asarray(energies, float)
    ligand, flags = np.asarray(ligand), np.asarray(flags)
    distances = cdist(xyz, xyz)
    bonded = (distances > 0.1) & (distances < 1.92)
    outward = unit(bonded.sum(1)[:, None] * xyz - bonded @ xyz)
    corrections, site = [], []
    for pose in poses:
        d = cdist(pose, xyz)
        correction = 0
        for atom, p in enumerate(pose):
            sides = neighbors[atom]
            v = unit(len(sides) * p - pose[sides].sum(0))
            best, bad, bridge, metals = 0., 0., 0., 0.
            a = ligand[atom]
            for j in np.flatnonzero(d[atom] < 5):
                b, r = flags[j], d[atom, j]
                if (a & POLAR and b & POLAR and
                        ((a & ACCEPTOR and b & DONOR) or (a & DONOR and b & ACCEPTOR))):
                    u = (xyz[j] - p) / max(r, .01)
                    factors = np.clip(1.6 * (np.array([v, -outward[j]]) @ u + .1), 0, 1)
                    proximity = np.exp(-((r - 2.85) / .45) ** 2)
                    match = proximity * np.prod(factors)
                    best = max(best, match)
                    bad += proximity - match
                if a & POLAR and b & METAL:
                    metals += np.exp(-((r - 2.3) / .42) ** 2)
                weight = np.clip(4 - r, 0, 1)
                if (a & POSITIVE and b & NEGATIVE) or (a & NEGATIVE and b & POSITIVE):
                    bridge += weight
                if (a & POSITIVE and b & POSITIVE) or (a & NEGATIVE and b & NEGATIVE):
                    bridge -= weight
            correction += 0.5 * (min(1., bad) - best) - np.clip(bridge, -1, 1) - min(1., metals)
        corrections.append(correction)
        spans = []
        for inner, outer in ((5., 9.), (6., 11.)):
            w = np.zeros(len(xyz))
            for group in residues:
                if not flags[group[0]] & HETERO:
                    w[group] = np.clip((outer - d[:, group].min()) / (outer - inner), 0, 1)
            spans.append(np.linalg.norm(w @ xyz) / max(.01, w.sum()) if w.sum()
                         else np.linalg.norm(pose.mean(0)) + 2.)
        site.append(1.5 * RT * np.log1p(np.mean(spans) ** 2))
    adjusted = energies + RT * np.asarray(corrections) / (1 + .05846 * torsions)
    flat = poses.reshape(len(poses), -1)
    rmsd2 = cdist(flat, flat, "sqeuclidean") / poses.shape[1]
    basin = -RT * logsumexp(-adjusted / RT - rmsd2 / 4, axis=1)
    cost = .5 * (adjusted + basin) + site
    return cost - cost.min()


def fixture():
    # Methylammonium with a nearby carboxylate, a basic residue and a metal.
    poses = [[[-1.45, 0, 0], [0, 0, 0]], [[1.45, 0, 0], [0, 0, 0]],
             [[0, 1.45, 0], [0, 2.9, 0]], [[0, -1.45, 0], [0, -2.9, 0]],
             [[.4, .4, 1.45], [.4, .4, 0]], [[40, 0, 1.45], [40, 0, 0]]]
    receptor = [[2.85, 0, 0], [4.1, 0, 0], [0, 5.95, 0], [0, 7.3, 0],
                [0, -5.2, 0], [-4, -5, 1.2], [-3.1, -6.1, 1.8]]
    return scores(poses, [-6.4, -6.8, -6.6, -6, -6.7, 42], 0, [[1], [0]],
                  [0, DONOR | POSITIVE | POLAR], receptor,
                  [ACCEPTOR | NEGATIVE | POLAR, 0, DONOR | POSITIVE | POLAR, 0,
                   METAL | HETERO, 0, 0], [[0, 1], [2, 3], [4], [5, 6]])


if __name__ == "__main__":
    print(fixture())
