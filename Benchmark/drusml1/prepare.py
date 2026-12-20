#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate DrusML1 training inputs with the actual macOS docking engine."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from dataset import MAX_ATOMS, MAX_POSES, SCHEMA, WIDTH, digest, validate_case

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import redock_panel as panel
from vina_rank.audit import check_split


SETTINGS = ("charges=gasteiger vina-ranking=site pocket-refine=off ls-frequency=1 "
            "population=256 remc-steps=100 ls-steps=12 rerank-clusters=64 rerank-variants=3")
DOMINANT = "prep=on mode=dominant ph=7.4 pka=gnn conformers=3"


def read_cases(role):
    """Group by UniProt, excluding the fixed benchmark panels before selection."""
    if role not in {"fit", "development"}:
        raise ValueError("Invalid dataset role")
    panels, audit = check_split()
    names = (panel.REFINED / "index/INDEX_general_PL_name.2020").read_text().splitlines()
    records = [s.split(maxsplit=3) for s in names if s.strip() and not s.startswith("#")]
    uniprot = {r[0]: r[2] for r in records}
    forbidden = panels["redock100"] | panels["casf2016"] | set(panel.PANEL)
    if role == "fit":
        forbidden |= panels["development"]
    else:
        forbidden |= panels["fit"]
    excluded = {uniprot[p] for p in forbidden if p in uniprot}
    # Apply the same conservative target exclusions to the larger collection.
    excluded_names = ("TOXIN", "VIRUS", "PROTEINASE K", "VIRAL", "ANTHRAX", "BOTUL",
                      "RICIN", "HIV", "INFLUENZA", "EBOLA", "SARS", "PLAGUE", "CHOLERA",
                      "POX", "ENTEROVIRUS", "COVID", "HEPATITIS", "DENGUE", "EBOV",
                      "CORONAVIR", "MERS", "ORTHOPOX", "VARIOLA", "LETHAL FACTOR",
                      "TOXOPLASMA", "BURKHOLDERIA PSEUDOMALLEI", "MARBURG", "TETANUS",
                      "YERSINIA PESTIS", "FRANCISELLA TULARENSIS", "BACILLUS ANTHRACIS",
                      "CLOSTRIDIUM BOTULINUM", "CLOSTRIDIUM TETANI")
    rows = []
    for fields in records:
        if len(fields) != 4:
            continue
        pdb, _, accession, name = fields
        if not re.fullmatch(r"[a-z0-9]{4}", pdb) or not re.fullmatch(r"[A-Z0-9]{6,10}", accession):
            continue
        if accession in excluded or pdb in forbidden:
            continue
        if role == "development" and pdb not in panels[role]:
            continue
        if role == "fit" and any(term in name.upper() for term in excluded_names):
            continue
        rows.append((pdb, accession))
    # Start with the one-per-target subset chosen before this experiment.
    rows.sort(key=lambda r: (r[0] not in panels[role], digest(("ml1-v1/" + r[0]).encode())))
    if len({code for code, _ in rows}) != len(rows) or not rows:
        raise ValueError("Empty or duplicated dataset")
    return rows, audit["split_sha256"]


def read_features(path, graph):
    record = json.loads(path.read_text())
    numbers = [a.GetAtomicNum() for a in graph.GetAtoms()]
    n = len(numbers)
    m = record["poseCount"]
    if (record["schema"] != SCHEMA or record["width"] != WIDTH or not 1 <= m <= MAX_POSES
            or not 1 <= n <= MAX_ATOMS or record["atomicNumbers"] != numbers
            or record["pH"] != 7.4 or record["chargeMethod"] != "Gasteiger"
            or not 0 <= record["hydrogens"] < record["preparedAtoms"]):
        raise ValueError("Incompatible DrusML1 inputs or preparation")
    edges = [sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in graph.GetBonds()]
    if sorted(sorted(pair) for pair in record["bonds"]) != sorted(edges):
        raise ValueError("DrusML1 heavy atom bond indices disagree with the input ligand")
    raw = base64.b64decode(record["featuresF32LE"], validate=True)
    features = np.frombuffer(raw, dtype="<f4").reshape(m, n, WIDTH)
    coords = np.array(record["positions"], dtype=np.float32).reshape(m, n, 3)
    if not np.isfinite(features).all() or not np.isfinite(coords).all():
        raise ValueError("Non-finite DrusML1 tensor")
    if not (np.all(features[..., 79] == n) and np.all(features[..., 12] == [a.GetDegree() for a in graph.GetAtoms()])):
        raise ValueError("Inconsistent ligand size or topology")
    energy = np.asarray(record["interactionEnergyKcal"], dtype=np.float32)
    atom_energy = np.asarray(record["atomEnergyKcal"], dtype=np.float32).reshape(m, n)
    if (energy.shape != (m,) or not np.isfinite(energy).all() or record["reference"] != "metal"
            or not np.isfinite(atom_energy).all()
            or not np.allclose(atom_energy.sum(1, dtype=np.float64), energy, rtol=1e-4, atol=.02)
            or len(record["solvers"]) != m or not set(record["solvers"]) <= {"metal", "openmm"}):
        raise ValueError("Missing or invalid minimized receptor–ligand interaction energy")
    return features, coords, energy, atom_energy, np.array(record["solvers"]) == "openmm"


def targets(case, coords):
    # Training labels are computed only after the descriptors have been exported.
    graph, reference = case["graph"], case["crystal"]
    if not reference.HasSubstructMatch(graph) or any(
        a.GetAtomicNum() != b.GetAtomicNum() for a, b in zip(graph.GetAtoms(), reference.GetAtoms())
    ):
        raise ValueError("Ligand graph and reference disagree")
    rmsd = np.array([panel.rmsd(graph, reference, p) for p in coords], dtype=np.float32)
    # Auxiliary local supervision tolerates equivalent atoms. The reported
    # whole-pose metric above always uses a one-to-one graph correspondence.
    ranks = np.array(Chem.CanonicalRankAtoms(graph, breakTies=False, includeChirality=False))
    equiv = ranks[:, None] == ranks[None, :]
    ref = reference.GetConformer().GetPositions()
    displacement = coords[:, :, None, :] - ref[None, None, :, :]
    dist2 = (displacement ** 2).sum(-1)
    atom_error = np.sqrt(np.where(equiv, dist2, np.inf).min(2))
    if not np.isfinite(atom_error).all():
        raise ValueError("Invalid reference coordinates")
    return rmsd, atom_error.astype(np.float32)


def heavy_atom_map(source, prepared):
    """Map original indices to the actual Druse order after ionization.

    Compare uncharged copies. Preserve stereochemistry and bond orders. A
    tautomer, fragment change or ambiguous stereo cannot supply pose labels.
    """
    if source.GetNumAtoms() != prepared.GetNumAtoms():
        return None
    uncharger = rdMolStandardize.Uncharger()
    a, b = uncharger.uncharge(source), uncharger.uncharge(prepared)
    for mol in (a, b):
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    if Chem.MolToSmiles(a) != Chem.MolToSmiles(b):
        return None
    order = b.GetSubstructMatch(a, useChirality=True)
    if len(order) != source.GetNumAtoms() or len(set(order)) != prepared.GetNumAtoms():
        return None
    if any(source.GetAtomWithIdx(i).GetAtomicNum() != prepared.GetAtomWithIdx(j).GetAtomicNum()
           for i, j in enumerate(order)):
        raise ValueError("Ionization changed heavy atom identities")
    return np.asarray(order)


def generate(row, app, directory, seed, extra, ligand_mode="input"):
    pdb, accession = row
    dataset = panel.REFINED
    if not (dataset / pdb / f"{pdb}_protein.pdb").is_file():
        if extra is None or not (extra / pdb / f"{pdb}_protein.pdb").is_file():
            return "absent"
        dataset = extra
    files = [dataset / pdb / f"{pdb}_{part}" for part in ("protein.pdb", "pocket.pdb", "ligand.sdf")]
    if not all(src.is_file() and src.stat().st_size for src in files):
        return "absent"
    mol = next(iter(Chem.SDMolSupplier(str(files[-1]))), None)
    if mol is None:
        return "unreadable"
    if (len(Chem.GetMolFrags(mol)) != 1
            or not 1 <= mol.GetNumHeavyAtoms() <= MAX_ATOMS
            or rdMolDescriptors.CalcNumRotatableBonds(mol) > 32):
        return "ineligible"
    # The panel caches rebuilt inputs. Invalidate those too if a raw file changes.
    source = digest("".join(digest(p.read_bytes()) for p in files).encode())
    source_path = directory / "inputs" / pdb / "source.sha256"
    if source_path.exists():
        if source_path.read_text() != source:
            raise ValueError("Source changed since preparation")
    else:
        source_path.parent.mkdir(exist_ok=True, parents=True)
        pending = source_path.with_suffix(".part")
        pending.write_text(source)
        pending.replace(source_path)
    try:
        case = panel.receptor_without_ions(panel.prepare(pdb, dataset=dataset, cache=directory / "inputs"), {"LI"})
    except RuntimeError as error:
        if "ETKDGv3 embedding failed" in str(error):
            return "embedding_failed"
        # Some unsupported UFF angles throw instead of returning a status
        # code. Keep them out of the training poses and account for them.
        if "Code/ForceField/UFF/" in str(error) and "bad params pointer" in str(error):
            return "unsupported_uff"
        raise
    path = directory / (pdb + ".npz")
    prepared = directory / "inputs" / pdb / "dominant.sdf"
    dominant = ligand_mode == "dominant"
    def fingerprint():
        original = case["input_sha256"]
        return digest(original.encode() + prepared.read_bytes()) if dominant else original

    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if data["sha256"] != fingerprint() or data["accession"] != accession:
                raise ValueError("Cached sample has different inputs")
            validate_case(dict(data))
        return "cached"
    export = path.with_suffix(".json")
    export.unlink(missing_ok=True)
    load_ligand = None
    if dominant:
        prepared.unlink(missing_ok=True)
        load_ligand = (f'ligand load "{case["ligand"]}" {DOMINANT}; ligand use 1; '
                       f'export ligand "{prepared}"')
    script = panel.druse_script(case, seed, SETTINGS, ligand_command=load_ligand)
    script += f'; export drusml1 "{export}" top={MAX_POSES} reference=metal'
    log = path.with_suffix(".log")
    try:
        panel.run([str(app / "Contents/MacOS/Druse"), "--headless", "--cores", str(os.cpu_count() or 1),
                   "--log-level", "info", "--eval", script], log, 120)
    except subprocess.CalledProcessError as error:
        if dominant and error.returncode == 1 and "no ligand could be prepared" in log.read_text():
            return "ligand_preparation_failed"
        raise
    graph, order = case["graph"], None
    if dominant:
        mol = Chem.MolFromMolFile(str(prepared))
        if mol is None:
            raise ValueError("Unreadable prepared ligand")
        graph = Chem.RemoveAllHs(mol)
        order = heavy_atom_map(case["graph"], graph)
        if order is None:
            export.unlink()
            return "unmatched_prepared_form"
    x, coords, energy, atom_energy, openmm = read_features(export, graph)
    if not np.allclose(x[..., 89], Chem.GetFormalCharge(graph), atol=.001):
        raise ValueError("Interaction parameters disagree with the prepared ligand charge")
    # Only the labels need the crystal order. Preserve the docking order in all tensors.
    rmsd, local = targets(case, coords if order is None else coords[:, order])
    if order is not None:
        local = local[:, np.argsort(order)]
    sample = dict(x=x, rmsd=rmsd, atom_error=local, energy=energy,
                  atom_energy=atom_energy, openmm=openmm,
                  accession=accession, sha256=fingerprint())
    validate_case(sample)
    temp = path.with_suffix(".part")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **sample)
    temp.replace(path)
    export.unlink()
    return "generated"


def build(args):
    os.environ["SWIFT_DETERMINISTIC_HASHING"] = "1"
    rows, split_hash = read_cases(args.role)
    app = args.app.resolve()
    directory = args.output.resolve()
    directory.mkdir(exist_ok=True, parents=True)
    recipe = dict(role=args.role, split_hash=split_hash, settings=SETTINGS, schema=SCHEMA, seed=args.seed,
                  max_poses=MAX_POSES, width=WIDTH, rdkit=rdBase.rdkitVersion, embed_seed=panel.EMBED_SEED,
                  box=panel.BOX_EDGE, omit_ions=["Li"], reference="metal",
                  inputs=digest(json.dumps(rows).encode()), driver=digest(Path(__file__).read_bytes()),
                  panel=digest(Path(panel.__file__).read_bytes()),
                  app=digest((app / "Contents/MacOS/Druse").read_bytes()),
                  metal=digest((app / "Contents/Resources/default.metallib").read_bytes()))
    if args.ligand_mode == "dominant":
        recipe.update(ligand_mode="dominant", ligand_settings=DOMINANT,
                      pka_weights=digest((app / "Contents/Resources/PkaGNN.weights").read_bytes()))
    manifest = directory / "recipe.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != recipe:
            raise ValueError("Inconsistent training recipe. Use a new directory.")
    else:
        pending = manifest.with_suffix(".part")
        pending.write_text(json.dumps(recipe, indent=2) + "\n")
        pending.replace(manifest)
    stats, errors, outcomes = {}, {}, {}
    start = time.monotonic()
    def process(row):
        try:
            return generate(row, app, directory, args.seed, args.extra, args.ligand_mode), None
        except Exception as exc:
            if args.strict:
                raise
            return "failed", str(exc)
    def run(pool):
        # Bound outstanding work so a failed --strict run stops promptly.
        selected = rows[:args.limit]
        window = 16 * args.workers
        for offset in range(0, len(selected), window):
            yield from pool.map(process, selected[offset:offset + window])

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (status, error) in enumerate(run(pool)):
            code = rows[i][0]
            outcomes[code] = status
            if error is not None:
                errors[code] = error
                print(code, error[:280], flush=True)
                if i >= 3 and len(errors) == i + 1:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise RuntimeError("No successful preparations")
            stats[status] = stats.get(status, 0) + 1
            if i % 50 == 0:
                print(i + 1, stats, f"{time.monotonic() - start:.1f}s", flush=True)
    (directory / "outcomes.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    (directory / "errors.json").write_text(json.dumps(errors, indent=2) + "\n")
    print("Finished", stats, f"{time.monotonic() - start:.1f}s")
    return int(bool(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role", choices=["fit", "development"], default="fit")
    parser.add_argument("--ligand-mode", choices=["input", "dominant"], default="input",
                        help="Retain input protonation or use the Druse dominant form at pH 7.4")
    parser.add_argument("--extra", type=Path, help="Additional PDBbind receptor, pocket and ligand directories")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--strict", action="store_true")
    sys.exit(build(parser.parse_args()))
