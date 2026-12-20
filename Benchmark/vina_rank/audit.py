#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the pose ranking split and optionally the provenance of the PIGNet2 weights.

Reads ID lists and raw tensor records only. Does not deserialize pickle or run docking.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import zipfile


HERE = Path(__file__).resolve().parent
BENCH = HERE.parent


def check_split():
    manifest = HERE / "split.csv"
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream))
    metadata = BENCH / "data/refined-set/index/INDEX_general_PL_name.2020"
    uid = {s.split()[0]: s.split()[2] for s in metadata.read_text().splitlines()
           if s.strip() and not s.startswith("#")}
    frozen = BENCH / "redock100.json"
    hundred = json.loads(frozen.read_text())["cases"]
    casf = {p.name for p in (BENCH / "data/CASF-2016/coreset").iterdir() if p.is_dir()}
    if len(casf) != 285 or len(hundred) != 100 or len(rows) != 1154:
        raise ValueError("Incomplete panel")
    panels = {k: {r["pdb"] for r in rows if r["set"] == k} for k in ("fit", "development")}
    panels.update(redock100={r["pdb"] for r in hundred}, casf2016=casf)
    if [len(s) for s in panels.values()] != [1014, 140, 100, 285]:
        raise ValueError("Wrong set sizes or duplicate PDB IDs")
    for row in rows + hundred:
        if uid[row["pdb"]] != row["uniprot"]:
            raise ValueError(f'UniProt mismatch for {row["pdb"]}')
    study = panels["fit"] | panels["development"]
    holdout = panels["redock100"] | panels["casf2016"]
    if (len({uid[p] for p in study}) != 1154 or len({uid[p] for p in panels["redock100"]}) != 100
            or len(holdout) != 385 or {uid[p] for p in study} & {uid[p] for p in holdout}):
        raise ValueError("Repeated target or overlap with the reserved panels")
    return panels, {
        "split_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "redock100_sha256": sha256(frozen.read_bytes()).hexdigest(),
        "pdb_counts": {k: len(v) for k, v in panels.items()},
        "fit_and_development_shared_uniprot": 0,
        "study_and_holdout_shared_uniprot": 0,
    }


def tensor_hashes(data):
    magic, version, count, size = struct.unpack_from("<4sIII", data)
    if (magic, version, count) != (b"PIG2", 1, 61) or len(data) != 16 + 8 * count + 4 * size:
        raise ValueError("Unexpected PIGNet2 export format")
    values = memoryview(data)[16 + 8 * count:]
    result = Counter()
    cursor = 0
    for start, n in struct.iter_unpack("<II", data[16:16 + 8 * count]):
        if start != cursor or not n or start + n > size:
            raise ValueError("Invalid tensor span")
        result[sha256(values[start * 4:(start + n) * 4]).hexdigest()] += 1
        cursor += n
    if cursor != size:
        raise ValueError("Incomplete tensor index")
    return result


def pignet2(root, panels):
    src = root / "src"
    data = (BENCH.parent / "Models/druse-models/PIGNet2.weights").read_bytes()
    exported = tensor_hashes(data)
    ckpts, lists = {}, {}
    for path in sorted((src / "ckpt").glob("pda_*.pt")):
        with zipfile.ZipFile(path) as archive:
            hashes = Counter(sha256(archive.read(i)).hexdigest() for i in archive.infolist()
                             if re.fullmatch(r"[^/]+/data/[0-9]+", i.filename) and i.file_size <= len(data))
        ckpts[path.name] = {"sha256": sha256(path.read_bytes()).hexdigest(),
                            "matching_payloads": (hashes & exported).total()}
    for path in sorted((src / "keys/train/PDBbind_v2020").glob("*/train_keys.txt")):
        keys = {s.strip().split("_")[0].lower() for s in path.read_text().splitlines() if s.strip()}
        lists[path.parent.name] = {"sha256": sha256(path.read_bytes()).hexdigest(), "pdb_count": len(keys),
                                   "pdb_overlap": {k: len(v & keys) for k, v in panels.items()}}
    if not ckpts or not lists:
        raise ValueError("Expected checkpoints and training lists under PIGNet2/src")
    return {"export_sha256": sha256(data).hexdigest(), "tensors": exported.total(),
            "checkpoint_comparison": ckpts, "train_manifests": lists}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pignet2", type=Path, help="Local PIGNet2 checkout, containing src/")
    args = parser.parse_args()
    panels, report = check_split()
    if args.pignet2:
        report["pignet2"] = pignet2(args.pignet2, panels)
    print(json.dumps(report, indent=2))
