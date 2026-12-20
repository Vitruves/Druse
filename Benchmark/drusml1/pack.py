#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pack a checked subset or a completed run into immutable bounded CUDA inputs."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from dataset import (ATOM_FIELDS, POSE_FIELDS, CASE_FIELDS, WIDTH, SCHEMA, MAX_POSES,
                     digest, validate_case, validation)
from prepare import read_cases


def check_outcomes(candidates, available, outcomes, *, dominant=False):
    """Keep chemistry exclusions distinct from an aborted or failed export."""
    completed = {"generated", "cached"}
    excluded = {"absent", "unreadable", "ineligible", "embedding_failed", "unsupported_uff"}
    if dominant:
        excluded |= {"unmatched_prepared_form", "ligand_preparation_failed"}
    if set(outcomes) != {code for code, _ in candidates} or available != {
            code for code, status in outcomes.items() if status in completed}:
        raise ValueError("Incomplete run. Use --partial only for a pilot.")
    counts = {}
    for code, status in outcomes.items():
        if status in completed:
            continue
        if status not in excluded:
            raise ValueError(f"{code}: unresolved preparation outcome {status}")
        counts[status] = counts.get(status, 0) + 1
    return counts


def save_part(folder, rows, directory):
    arrays = {k: [] for k in CASE_FIELDS + ATOM_FIELDS + POSE_FIELDS}
    for pdb, accession in rows:
        with np.load(directory / (pdb + ".npz"), allow_pickle=False) as archive:
            record = dict(archive)
        if str(record["accession"]) != accession:
            raise ValueError(f"{pdb}: unexpected UniProt accession")
        m, n = validate_case(record)
        for key in ATOM_FIELDS + POSE_FIELDS:
            array = record[key]
            arrays[key].append(array.reshape(-1, WIDTH) if key == "x" else array.ravel())
        for key, value in (("poses", m), ("atoms", n), ("pdb", pdb),
                           ("accession", accession), ("sha256", str(record["sha256"]))):
            arrays[key].append(value)
    data = {k: np.concatenate(v) if k in ATOM_FIELDS + POSE_FIELDS else np.array(v)
            for k, v in arrays.items()}
    # Original and protonated runs may be packed into the same directory
    # concurrently. Only publish complete, content-addressed parts.
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        temp = Path(staging) / "part.npz"
        np.savez_compressed(temp, **data)
        checksum = digest(temp.read_bytes())
        name = f"ml1_{checksum[:24]}.npz"
        temp.replace(folder / name)
    return dict(file=name, sha256=checksum, cases=len(rows), poses=len(data["rmsd"]),
                sites=len(data["x"]), openmm=int(data["openmm"].sum()))


def pack(directory, output, partial=False):
    recipe = json.loads((directory / "recipe.json").read_text())
    candidates, split = read_cases(recipe["role"])
    if (recipe["inputs"] != digest(json.dumps(candidates).encode()) or recipe["split_hash"] != split
            or recipe["schema"] != SCHEMA or recipe["width"] != WIDTH or recipe["max_poses"] != MAX_POSES
            or recipe["reference"] != "metal"):
        raise ValueError("Unexpected source or recipe")
    available = {file.stem for file in directory.glob("*.npz")}
    if not available or not available.issubset({code for code, _ in candidates}):
        raise ValueError("Empty dataset or unexpected complexes")
    excluded = {}
    if not partial:
        outcomes = json.loads((directory / "outcomes.json").read_text())
        excluded = check_outcomes(candidates, available, outcomes, dominant=recipe.get("ligand_mode") == "dominant")
        if excluded and recipe["role"] == "development":
            raise ValueError("A complete development report must cover the entire panel")
    selected = [row for row in candidates if row[0] in available]
    output.parent.mkdir(exist_ok=True, parents=True)
    records = []
    # At most 96 * 64 poses * 64 atoms * 96 float32 features per file.
    for i in range(0, len(selected), 96):
        records.append(save_part(output.parent, selected[i:i + 96], directory))
    totals = {k: sum(p[k] for p in records) for k in ("cases", "poses", "sites", "openmm")}
    totals.update(targets=len({uid for _, uid in selected}), excluded=excluded)
    if recipe["role"] == "fit":
        totals["validation_cases"] = sum(validation(uid) for _, uid in selected)
        totals["validation_targets"] = len({uid for _, uid in selected if validation(uid)})
    # This fingerprint covers the same original protein, pocket and ligand
    # files even when Druse changes protonation and reorders ligand atoms.
    sources = {pdb: (directory / "inputs" / pdb / "source.sha256").read_text() for pdb, _ in selected}
    payload = dict(recipe=recipe, partial=partial, totals=totals, sources=sources, parts=records)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        temp = Path(staging) / "manifest.json"
        temp.write_text(json.dumps(payload, indent=2) + "\n")
        temp.replace(output)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path, help="Manifest next to the packed files")
    parser.add_argument("--partial", action="store_true", help="Mark as incomplete pilot")
    args = parser.parse_args()
    pack(args.directory, args.output, args.partial)
