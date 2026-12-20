#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Freeze a size- and flexibility-stratified PDBbind panel without looking at docking results."""
from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
import json
import re

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from redock_panel import PANEL, REFINED, ROOT


def draw_key(pdb):
    return sha256(f"redock100-v1/{pdb}".encode()).digest()


def quotas(sizes, count):
    """Allocate by proportional representation, breaking equal remainders by stratum."""
    total = sum(sizes.values())
    if not 0 < count <= total:
        raise ValueError(f"Cannot draw {count} cases from {total} eligible targets")
    allocation = {k: size * count // total for k, size in sizes.items()}
    ranked = sorted(sizes, key=lambda k: (-(sizes[k] * count % total), k))
    for k in ranked[:count - sum(allocation.values())]:
        allocation[k] += 1
    return allocation


def select():
    casf = {p.name for p in (ROOT / 'Benchmark/data/CASF-2016/coreset').iterdir() if p.is_dir()}
    if len(casf) != 285:
        raise ValueError("The complete CASF-2016 coreset is required for de-duplication")
    exclude = casf | set(PANEL)
    targets = {}
    for line in (REFINED / 'index/INDEX_refined_name.2020').read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        pdb, _, uniprot, name = line.split(maxsplit=3)
        if pdb in exclude or not re.fullmatch('[A-Z0-9]{6,10}', uniprot) or 'TOXIN' in name.upper():
            continue
        targets[pdb] = uniprot
    seen = set()
    strata = defaultdict(list)
    for pdb in sorted(targets, key=draw_key):
        target = targets[pdb]
        if target in seen:
            continue
        folder = REFINED / pdb
        if not all((folder / f'{pdb}_{part}').is_file()
                   for part in ('protein.pdb', 'pocket.pdb', 'ligand.sdf')):
            continue
        mol = next(iter(Chem.SDMolSupplier(str(folder / f'{pdb}_ligand.sdf'))), None)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            continue
        heavy = mol.GetNumHeavyAtoms()
        rotors = rdMolDescriptors.CalcNumRotatableBonds(mol)
        if not 1 <= heavy <= 64 or rotors > 32:
            continue
        seen.add(target)
        key = (bisect_right([16, 26, 36], heavy), bisect_right([4, 9], rotors))
        strata[key].append(dict(pdb=pdb, uniprot=target, heavy=heavy, rotors=rotors))
    sizes = {k: len(v) for k, v in strata.items()}
    counts = quotas(sizes, 100)
    cases = [row for key, rows in strata.items() for row in rows[:counts[key]]]
    return dict(name="redock100-v1", rdkit=rdBase.rdkitVersion, targets=len(seen),
                cases=sorted(cases, key=lambda row: draw_key(row['pdb'])))


if __name__ == '__main__':
    print(json.dumps(select(), indent=2))
