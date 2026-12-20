# SPDX-License-Identifier: Apache-2.0
"""DrusML1 tensor contract shared by the Mac and CUDA hosts."""

import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

SCHEMA = 2
WIDTH = 96
MAX_POSES = 64
MAX_ATOMS = 64
ATOM_FIELDS = ("x", "atom_energy", "atom_error")
POSE_FIELDS = ("energy", "rmsd", "openmm")
CASE_FIELDS = ("pdb", "accession", "sha256", "poses", "atoms")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validation(accession):
    """Fixed 1/8 of UniProt accessions. No ligand or performance-dependent choices."""
    return hashlib.sha256(("drusml1-v1/" + accession).encode()).digest()[0] < 32


def validate_case(sample):
    x = sample["x"]
    if x.ndim != 3:
        raise ValueError("Expected an array of poses, atoms, channels")
    m, n, width = x.shape
    if not (1 <= m <= MAX_POSES and 1 <= n <= MAX_ATOMS and width == WIDTH):
        raise ValueError("Invalid sample shape")
    for key in ATOM_FIELDS + POSE_FIELDS:
        array = sample[key]
        shape = (m, n, WIDTH) if key == "x" else (m, n) if key in ATOM_FIELDS else (m,)
        if array.dtype != (np.bool_ if key == "openmm" else np.float32) or array.shape != shape:
            raise ValueError(f"Incorrect type or shape for {key}")
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite {key}")
    if not (np.all(x[..., 79] == n) and (sample["rmsd"] >= 0).all() and (sample["atom_error"] >= 0).all()):
        raise ValueError("Invalid ligand size or distance")
    # Atom types and charges cannot change while the same ligand is docked.
    # A shift here usually means one pose was exported in a different order.
    if (not np.all(x[..., :16] == x[:1, :, :16]) or not np.all(x[..., 88:91] == x[:1, :, 88:91])
            or not np.allclose(x[..., 89], x[0, :, 88].sum(dtype=np.float64), atol=.001)
            or not np.allclose(x[..., 90], np.abs(x[0, :, 88]).sum(dtype=np.float64), atol=.001)):
        raise ValueError("Inconsistent ligand typing or charge")
    if (not np.all(x[..., 93] == x[:, :1, 93]) or (x[..., 93] < 0).any()
            or (np.abs(x[..., 94]) > x[..., 95] + .001).any()):
        raise ValueError("Inconsistent receptor response")
    if not np.allclose(sample["atom_energy"].sum(1, dtype=np.float64), sample["energy"], rtol=1e-4, atol=.02):
        raise ValueError("Per-atom reference disagrees with total energy")
    if not re.fullmatch(r"[a-f0-9]{64}", str(sample["sha256"])):
        raise ValueError("Invalid input fingerprint")
    return m, n


def load_manifest(path, role="fit"):
    payload = Path(path).read_bytes()
    manifest = json.loads(payload)
    manifest["sha256"] = digest(payload)
    recipe = manifest["recipe"]
    if (recipe["role"] != role or recipe["schema"] != SCHEMA or recipe["width"] != WIDTH
            or recipe["max_poses"] != MAX_POSES or recipe["reference"] != "metal"):
        raise ValueError(f"Incompatible dataset. Expected DrusML1 {role}")
    if not manifest["parts"] or not isinstance(manifest.get("partial"), bool):
        raise ValueError("No samples or missing completion status")
    return manifest


def cases(part):
    """Unpack the variable number of ligand atoms and poses in each complex."""
    pose = atom = 0
    for i, (m, n) in enumerate(zip(part["poses"], part["atoms"])):
        sample = {key: part[key][i] for key in CASE_FIELDS}
        sample.update({key: part[key][pose:pose + m] for key in POSE_FIELDS})
        for key in ATOM_FIELDS:
            shape = (m, n, WIDTH) if key == "x" else (m, n)
            sample[key] = part[key][atom:atom + m * n].reshape(shape)
        yield sample
        pose += m
        atom += m * n


def parts(path, manifest):
    seen = set()
    for entry in manifest["parts"]:
        if not re.fullmatch(r"[a-z0-9_-]+\.npz", entry["file"]):
            raise ValueError("Invalid dataset file")
        blob = Path(path).parent / entry["file"]
        payload = blob.read_bytes()
        if digest(payload) != entry["sha256"]:
            raise ValueError(f"Checksum failed for {blob}")
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            part = {key: archive[key] for key in CASE_FIELDS + ATOM_FIELDS + POSE_FIELDS}
        del payload
        if (not 1 <= entry["cases"] <= 96
                or any(part[k].shape != (entry["cases"],) for k in CASE_FIELDS)
                or any(part[k].dtype != np.int64 for k in ("atoms", "poses"))
                or not ((1 <= part["poses"]) & (part["poses"] <= MAX_POSES)).all()
                or not ((1 <= part["atoms"]) & (part["atoms"] <= MAX_ATOMS)).all()
                or any(not re.fullmatch(r"[a-z0-9]{4}", str(code)) for code in part["pdb"])
                or any(not re.fullmatch(r"[A-Z0-9]{6,10}", str(uid)) for uid in part["accession"])):
            raise ValueError("Invalid complex identifiers or sizes")
        ids = set(part["pdb"])
        if len(ids) != len(part["pdb"]) or seen.intersection(ids):
            raise ValueError("Repeated complex")
        seen.update(ids)
        if (len(ids) != entry["cases"] or part["poses"].sum() != entry["poses"]
                or part["atoms"] @ part["poses"] != entry["sites"]
                or any(part[k].shape != (entry["poses"],) for k in POSE_FIELDS)
                or any(part[k].shape != (entry["sites"],) for k in ("atom_energy", "atom_error"))
                or part["x"].shape != (entry["sites"], WIDTH) or part["openmm"].sum() != entry["openmm"]):
            raise ValueError("Inconsistent part boundaries")
        # A checksum identifies a part, but cannot prove the offsets and
        # labels in a newly assembled training set agree with each other.
        for sample in cases(part):
            validate_case(sample)
        yield part
    if "sources" in manifest and (set(manifest["sources"]) != seen or any(
            not re.fullmatch(r"[a-f0-9]{64}", fingerprint) for fingerprint in manifest["sources"].values())):
        raise ValueError("Invalid training source fingerprints")


def training_inputs(path, alternate=None):
    """Bind the checkpoint to exactly the manifests read before training."""
    index = load_manifest(path)
    metadata = dict(input_sha256=index["sha256"], partial=index["partial"])
    second = None
    if alternate is not None:
        second = load_manifest(alternate)
        metadata.update(alternate_sha256=second["sha256"], partial=index["partial"] or second["partial"])
    return metadata, _training_parts(path, index, alternate, second)


def _training_parts(path, index, alternate, second):
    """Stream original cases followed by verified Druse forms of those cases."""
    if alternate is not None:
        a, b = index["recipe"], second["recipe"]
        common = ("split_hash", "inputs", "settings", "seed", "rdkit", "embed_seed", "box", "omit_ions")
        # A partial pilot can compare builds. A complete paired dataset must
        # isolate protonation as the only change in the generation pipeline.
        if not (index["partial"] or second["partial"]):
            common += ("driver", "panel", "app", "metal")
        if (a.get("ligand_mode", "input") != "input" or b.get("ligand_mode") != "dominant"
                or not b.get("ligand_settings") or not re.fullmatch(r"[a-f0-9]{64}", b.get("pka_weights", ""))
                or any(k not in a or a[k] != b.get(k) for k in common)
                or not index.get("sources") or not second.get("sources")):
            raise ValueError("Incompatible ligand preparation datasets")
    original = {}
    seen = set()
    for source, manifest, additional in ((path, index, False), (alternate, second, True)):
        if source is None:
            continue
        for part in parts(source, manifest):
            for pdb, uid, n, fingerprint in zip(part["pdb"], part["accession"], part["atoms"], part["sha256"]):
                if fingerprint in seen:
                    raise ValueError("Duplicate input fingerprint")
                seen.add(fingerprint)
                if not additional:
                    original[pdb] = (uid, n)
                elif (original.get(pdb) != (uid, n)
                      or index["sources"].get(pdb) != second["sources"].get(pdb)):
                    raise ValueError(f"{pdb}: prepared form has no matching source complex")
            yield part, additional
