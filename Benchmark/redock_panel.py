#!/usr/bin/env python3
"""Known-pocket redocking panel: Druse vs AutoDock Vina on a frozen complex set.

Inputs are rebuilt from connectivity only (ETKDGv3 + UFF, crystal coordinates discarded),
so a run measures search, not memorisation. The receptor is the deposited PDB with waters
stripped; the box is a fixed cube centred on the mean of the deposited pocket atoms. The
metric is symmetry-aware heavy-atom RMSD of the top-ranked pose in the receptor frame, with
no alignment and no best-of-N selection.

    python Benchmark/redock_panel.py --engine paired --variant paired8 --vina-cpus 8 --poses 1
    python Benchmark/redock_panel.py --engine vina  --variant vina
    python Benchmark/redock_panel.py --engine druse --variant base
    python Benchmark/redock_panel.py --engine druse --variant deep \
        --dock-set "remc-steps=1500 ls-frequency=1"
    python Benchmark/redock_panel.py --report base deep vina

Per-trial results are cached under Benchmark/results/redock_panel/<variant>/ so a variant can
be extended or resumed without recomputing finished trials.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem, rdMolAlign

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
REFINED = ROOT / "Benchmark/data/refined-set"
WORK = ROOT / "Benchmark/results/redock_panel"
VINA = ROOT / "temp/AutoDock-Vina/build/mac/release/vina"

BOX_EDGE = 24.0
SEEDS = (17, 29)
EMBED_SEED = 2026

# Frozen panel. "dev" carries recorded baselines from the 2026-11-26 REMC reports and is
# what tuning may look at; "val" is held out from tuning. Selection of the ten additions is
# reproducible via --select.
DEV = [
    "10gs", "1bnt", "1c5o", "1nm6", "1nz7", "1qkt", "1rbp", "1xow",
    "2pog", "2xc4", "3m3x", "4bck", "5cap", "5caq", "5hu9", "5l7g",
]
VAL = [
    "5jq5", "1azm", "2vh0", "4mgd",
    "4ou3", "4zow", "1k21", "4x5p", "3mv0", "1b5h", "6phx", "1c5c", "1ql7", "4b6o",
]
PANEL = DEV + VAL


def redock100() -> list[str]:
    rows = json.loads((ROOT / "Benchmark/redock100.json").read_text())["cases"]
    codes = [row["pdb"] for row in rows]
    if len(codes) != 100 or len(set(codes)) != 100 or len({r["uniprot"] for r in rows}) != 100:
        raise ValueError("Expected 100 distinct complexes and targets")
    return codes


# ---------------------------------------------------------------------------- selection


def select_additions(count: int, exclude: set[str]) -> list[str]:
    """Reproducible frozen choice: smallest SHA256("redock30-v1/<pdb>") among usable entries."""
    usable = []
    for folder in sorted(REFINED.iterdir()):
        pdb = folder.name
        if pdb in exclude or not folder.is_dir():
            continue
        if not all((folder / f"{pdb}_{part}").exists()
                   for part in ("protein.pdb", "ligand.sdf", "pocket.pdb")):
            continue
        usable.append(pdb)
    ranked = sorted(usable, key=lambda p: hashlib.sha256(f"redock30-v1/{p}".encode()).hexdigest())
    picked = []
    for pdb in ranked:  # an unreadable crystal ligand gives nothing to score against
        if len(picked) == count:
            break
        if Chem.SDMolSupplier(str(REFINED / pdb / f"{pdb}_ligand.sdf"))[0] is not None:
            picked.append(pdb)
    return picked


# ---------------------------------------------------------------------------- preparation


def receptor_without_ions(case: dict, elements: set[str]) -> dict:
    """Apply one declared receptor preparation rule to both engines before timing."""
    original = case["receptor"].read_text().splitlines(keepends=True)
    lines = [line for line in original if not (line.startswith("HETATM") and line[76:78].strip().upper() in elements)]
    if len(original) == len(lines):
        return case
    data = "".join(lines).encode()
    digest = hashlib.sha256(data).hexdigest()
    path = case["folder"] / f"protein-{digest}.pdb"
    if not path.exists():
        path.write_bytes(data)
    if path.read_bytes() != data:
        raise ValueError(f"{path}: receptor cache content changed")
    fingerprint = hashlib.sha256((case["input_sha256"] + digest).encode()).hexdigest()
    return case | {"receptor": path, "input_sha256": fingerprint, "removed_ions": len(original) - len(lines)}


def prepare(pdb: str, *, dataset: Path = REFINED, cache: Path | None = None) -> dict:
    """Build receptor, reconstructed ligand conformer and box for one complex. Cached on disk."""
    src = dataset / pdb
    folder = (cache if cache is not None else WORK / "inputs") / pdb
    folder.mkdir(parents=True, exist_ok=True)

    ref = Chem.SDMolSupplier(str(src / f"{pdb}_ligand.sdf"))[0]
    if ref is None:
        raise RuntimeError(f"{pdb}: crystal ligand did not parse")

    ligand = folder / "input.sdf"
    if not ligand.exists():
        mol = Chem.AddHs(ref)
        mol.RemoveAllConformers()
        params = AllChem.ETKDGv3()
        params.randomSeed = EMBED_SEED
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise RuntimeError(f"{pdb}: ETKDGv3 embedding failed")
        AllChem.UFFOptimizeMolecule(mol)
        Chem.MolToMolFile(mol, str(ligand))

    graph = Chem.RemoveAllHs(Chem.SDMolSupplier(str(ligand))[0])
    crystal = Chem.RemoveAllHs(ref)
    if graph.GetNumAtoms() != crystal.GetNumAtoms():
        raise RuntimeError(f"{pdb}: rebuilt ligand has {graph.GetNumAtoms()} heavy atoms "
                           f"vs {crystal.GetNumAtoms()} in the crystal")

    receptor = folder / "protein.pdb"
    if not receptor.exists():
        lines = (src / f"{pdb}_protein.pdb").read_text().splitlines(keepends=True)
        receptor.write_text("".join(l for l in lines if l[17:20].strip() not in {"HOH", "WAT", "DOD"}))

    pocket = [l for l in (src / f"{pdb}_pocket.pdb").read_text().splitlines() if l.startswith("ATOM")]
    if not pocket:
        raise ValueError(f"{pdb}: no pocket atoms")
    center = np.array([[float(l[s:s + 8]) for s in (30, 38, 46)] for l in pocket]).mean(axis=0)
    if not np.isfinite(center).all():
        raise ValueError(f"{pdb}: invalid box center")
    inputs = hashlib.sha256(center.tobytes())
    for path in (receptor, ligand, src / f"{pdb}_ligand.sdf"):
        inputs.update(hashlib.sha256(path.read_bytes()).digest())

    return {
        "pdb": pdb, "folder": folder, "receptor": receptor, "ligand": ligand,
        "graph": graph, "crystal": crystal,
        "input_sha256": inputs.hexdigest(),
        "center": [f"{v:.3f}" for v in center],
    }


def rmsd(graph: Chem.Mol, crystal: Chem.Mol, coords: np.ndarray) -> float:
    pose = Chem.Mol(graph)
    if coords.shape != (graph.GetNumAtoms(), 3) or not np.isfinite(coords).all():
        raise ValueError("Invalid pose coordinates")
    for index, position in enumerate(coords):
        pose.GetConformer().SetAtomPosition(index, position.tolist())
    value = float(rdMolAlign.CalcRMS(pose, crystal))
    if not np.isfinite(value):
        raise ValueError("Invalid RMSD")
    return value


def run(args: list[str], log: Path, timeout: int) -> float:
    start = time.monotonic()
    with open(log, "w") as handle:
        subprocess.run(args, stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=timeout)
    return time.monotonic() - start


# ---------------------------------------------------------------------------- engines


def pdbqt_atoms(path: Path) -> dict[int, np.ndarray]:
    out = {}
    for line in path.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")) and line.split()[-1] not in ("H", "HD", "HS"):
            serial = int(line[6:11])
            if serial in out:
                raise ValueError(f"{path}: duplicate heavy atom serial {serial}")
            out[serial] = np.array([float(line[s:s + 8]) for s in (30, 38, 46)])
    return out


def prepare_vina(case: dict, folder: Path, timeout: int) -> dict:
    """Convert once per complex, outside the timer and before any parallel trials."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp)
        build_pdbqt(case, staged, timeout)
        # Compare freshly converted inputs without overwriting existing evidence.
        if folder.exists():
            for name in ("receptor.pdbqt", "input.pdbqt"):
                if (staged / name).read_bytes() != (folder / name).read_bytes():
                    raise ValueError(f"{folder / name}: Open Babel conversion changed. Choose a new --variant.")
        else:
            staged.rename(folder)
    receptor_qt, ligand_qt = folder / "receptor.pdbqt", folder / "input.pdbqt"
    fingerprint = hashlib.sha256(receptor_qt.read_bytes() + ligand_qt.read_bytes()).hexdigest()
    return {"receptor_qt": receptor_qt, "ligand_qt": ligand_qt, "pdbqt_sha256": fingerprint}


def build_pdbqt(case: dict, folder: Path, timeout: int) -> None:
    receptor_qt, ligand_qt = folder / "receptor.pdbqt", folder / "input.pdbqt"
    for source, dest, flags in ((case["receptor"], receptor_qt, ["-xr"]), (case["ligand"], ligand_qt, [])):
        run(["obabel", str(source), "-O", str(dest), *flags], folder / f"{dest.name}.log", timeout)
        if not dest.is_file() or dest.stat().st_size == 0:
            raise RuntimeError(f"Open Babel failed to prepare {source.name}")
    # Open Babel emits ROOT/BRANCH records for -xr output that Vina rejects; keep coordinates only.
    text = receptor_qt.read_text()
    kept = "".join(l for l in text.splitlines(keepends=True) if l.startswith(("ATOM", "HETATM")))
    if kept != text:
        receptor_qt.write_text(kept)
    if not kept:
        raise RuntimeError("Empty Vina receptor")


def dock_vina(case: dict, seed: int, exhaustiveness: int, timeout: int, cpus: int = 1) -> tuple[float, float]:
    graph, receptor_qt, ligand_qt = case["graph"], case["receptor_qt"], case["ligand_qt"]

    result = case["output"] / f"vina-e{exhaustiveness}-{seed}.pdbqt"
    result.unlink(missing_ok=True)
    args = [str(VINA), "--receptor", str(receptor_qt), "--ligand", str(ligand_qt),
            "--num_modes", "1", "--seed", str(seed), "--cpu", str(cpus),
            "--exhaustiveness", str(exhaustiveness), "--out", str(result)]
    for axis, value in zip("xyz", case["center"]):
        args += [f"--center_{axis}", value, f"--size_{axis}", str(BOX_EDGE)]
    elapsed = run(args, result.with_suffix(".log"), timeout)

    inputs, outputs = pdbqt_atoms(ligand_qt), pdbqt_atoms(result)
    if inputs.keys() != outputs.keys() or len(inputs) != graph.GetNumAtoms():
        raise RuntimeError(f"{case['pdb']}: Vina atom set does not match the input ligand")
    original = graph.GetConformer().GetPositions()
    mapping = {serial: int(np.linalg.norm(original - pos, axis=1).argmin()) for serial, pos in inputs.items()}
    if len(set(mapping.values())) != len(inputs):
        raise RuntimeError(f"{case['pdb']}: Vina atom mapping is not injective")
    if not all(np.linalg.norm(original[i] - inputs[s]) < 3e-3 for s, i in mapping.items()):
        raise RuntimeError(f"{case['pdb']}: Vina input coordinates drifted from the SDF")
    coords = original.copy()
    for serial, index in mapping.items():
        coords[index] = outputs[serial]
    return rmsd(graph, case["crystal"], coords), elapsed


def dock_settings(dock_set: str) -> dict[str, str]:
    """Match the CLI's last-value-wins rule for repeated options."""
    return dict(item.lower().split("=", 1) for item in dock_set.split() if "=" in item)


def verify_site_order(exported: list[Chem.Mol], dock_set: str) -> None:
    """Reject silent scoring or ranking fallbacks, including a one-pose export."""
    settings = dock_settings(dock_set)
    ml = settings.get("scoring") == "drusml1"
    if not ml and settings.get("vina-ranking", "energy") != "site":
        return
    expected = "DrusML1" if ml else "Vina"
    delta_key = "Pose_Rank_Delta" if ml else "Site_Rank_Delta"
    last = -np.inf
    for rank, pose in enumerate(exported, start=1):
        if (not all(pose.HasProp(key) for key in ("Rank", "Scoring", "Energy"))
                or int(pose.GetProp("Rank")) != rank or pose.GetProp("Scoring") != expected):
            raise RuntimeError(f"{expected} ranking missing at pose {rank}")
        if ml and (not pose.HasProp("Score_Unit") or pose.GetProp("Score_Unit") != "kcal/mol"
                   or not pose.HasProp("Score") or pose.GetProp("Score") != pose.GetProp("Energy")):
            raise RuntimeError(f"Invalid DrusML1 energy at pose {rank}")
        energy = float(pose.GetProp("Energy"))
        has_delta = pose.HasProp(delta_key) and bool(pose.GetProp(delta_key).strip())
        if not has_delta:
            raise RuntimeError(f"Missing {expected} ranking delta at pose {rank}")
        value = float(pose.GetProp(delta_key))
        if (not np.isfinite(value) or not np.isfinite(energy)
                or value < last or (rank == 1 and value != 0)):
            raise RuntimeError(f"Invalid {expected} order at pose {rank}")
        last = value


def druse_script(case: dict, seed: int, dock_set: str, *, ligand_command: str | None = None) -> str:
    """Shared candidate generation for benchmarking and DrusML1 training."""
    center = ",".join(case["center"])
    settings = ("scoring=vina search=remc auto-tune=off flex-auto=off "
                f"population=128 remc-replicas=8 remc-swap=4 seed={seed} {dock_set}").strip()
    load_ligand = ligand_command if ligand_command is not None else f'load "{case["ligand"]}"'
    return (f'set onerror=stop; load "{case["receptor"]}"; {load_ligand}; '
            f'pocket box center={center} size={BOX_EDGE},{BOX_EDGE},{BOX_EDGE}; '
            f'dock set {settings}; dock')


def dock_druse(case: dict, seed: int, app: Path, dock_set: str, poses: int,
               timeout: int) -> tuple[list[float], float]:
    """Return the RMSD of every exported pose, rank 1 first, and the elapsed wall time."""
    graph = case["graph"]
    tag = f"druse-{seed}"
    result = case["output"] / f"{tag}.sdf"
    result.unlink(missing_ok=True)
    script = druse_script(case, seed, dock_set) + f'; export poses "{result}" top={poses}'
    elapsed = run([str(app / "Contents/MacOS/Druse"), "--headless", "--cores", str(os.cpu_count() or 1),
                   "--log-level", "info", "--eval", script],
                  result.with_suffix(".log"), timeout)

    exported = list(Chem.SDMolSupplier(str(result), sanitize=False, removeHs=False))
    if not exported or any(m is None for m in exported):
        raise RuntimeError(f"{case['pdb']}: Druse export is empty or contains an unreadable pose")
    verify_site_order(exported, dock_set)
    symbols = [a.GetSymbol() for a in graph.GetAtoms()]
    if any([a.GetSymbol() for a in m.GetAtoms()] != symbols for m in exported):
        raise RuntimeError(f"{case['pdb']}: Druse pose atom order does not match the input ligand")
    return [rmsd(graph, case["crystal"], m.GetConformer().GetPositions()) for m in exported], elapsed


# ---------------------------------------------------------------------------- driver


def trial(case: dict, seed: int, opts: argparse.Namespace, app: Path) -> dict:
    record = {"pdb": case["pdb"], "seed": seed, "input_sha256": case["input_sha256"]}
    if "removed_ions" in case:
        record["removed_ions"] = case["removed_ions"]
    try:
        if opts.engine == "vina":
            record["pdbqt_sha256"] = case["pdbqt_sha256"]
            value, elapsed = dock_vina(case, seed, opts.exhaustiveness, opts.timeout, opts.vina_cpus)
            record |= {"rmsd": value, "elapsed_s": round(elapsed, 6)}
        else:
            values, elapsed = dock_druse(case, seed, app, opts.dock_set, opts.poses, opts.timeout)
            # rank 1 measures the engine; the minimum over exported poses separates a search
            # that never found the pose from a search that found it and ranked it below another.
            record |= {"rmsd": values[0], "best_rmsd": min(values),
                       "poses": len(values), "elapsed_s": round(elapsed, 6)}
    except Exception as exc:  # a failed trial is a result: record it, never silently drop it
        record |= {"rmsd": None, "error": f"{type(exc).__name__}: {exc}"}
    return record


def summarise(records: list[dict]) -> dict:
    solved = [r["rmsd"] for r in records if r.get("rmsd") is not None]
    oracle = [r["best_rmsd"] for r in records if r.get("best_rmsd") is not None]
    return {
        "any_under_2": sum(1 for v in oracle if v < 2.0) if oracle else None,
        "n": len(records),
        "failed": sum(1 for r in records if r.get("rmsd") is None),
        "under_2A": sum(1 for v in solved if v < 2.0),
        "under_3A": sum(1 for v in solved if v < 3.0),
        "median": round(statistics.median(solved), 3) if solved else None,
        "median_s": round(statistics.median([r["elapsed_s"] for r in records if "elapsed_s" in r]), 2)
        if any("elapsed_s" in r for r in records) else None,
    }


def load(variant: str) -> dict[tuple[str, int], dict]:
    folder = WORK / variant
    out = {}
    if folder.exists():
        for path in folder.glob("*.json"):
            record = json.loads(path.read_text())
            out[(record["pdb"], record["seed"])] = record
    return out


def paired_summary(left: dict, right: dict, panel: list[str], seeds: list[int]) -> dict:
    """Compare two engines on the full schedule. Bootstrap complexes, keeping their seeds together."""
    keys = [(p, s) for p in panel for s in seeds]
    missing = sum(k not in left or k not in right for k in keys)
    if missing:
        return {"missing_pairs": missing}
    different = sum(left[k].get("input_sha256") != right[k].get("input_sha256")
                    for k in keys if "input_sha256" in left[k] and "input_sha256" in right[k])
    if different:
        return {"mismatched_inputs": different}
    delta = []
    ratios = []
    for key in keys:
        a, b = left[key], right[key]
        ar, br = a.get("rmsd"), b.get("rmsd")
        delta.append(int(ar is not None and ar < 2) - int(br is not None and br < 2))
        if ar is not None and br is not None and a.get("elapsed_s", 0) > 0 and b.get("elapsed_s", 0) > 0:
            ratios.append(b["elapsed_s"] / a["elapsed_s"])
    # The two seeds of a given complex are repeated measurements.
    draws = np.random.default_rng(2026).integers(len(panel), size=(10000, len(panel)))
    def interval(samples):
        return [float(x) for x in np.percentile(samples, [2.5, 97.5])]
    changes = np.asarray(delta).reshape(len(panel), -1).mean(axis=1) * 100
    summary = {"pairs": len(keys), "wins": delta.count(1), "losses": delta.count(-1),
               "unverified_inputs": sum("input_sha256" not in left[k] or "input_sha256" not in right[k] for k in keys),
               "success_delta_pp": float(changes.mean()),
               "success_ci95": interval(changes[draws].mean(axis=1))}
    if len(ratios) == len(keys):
        times = np.asarray(ratios).reshape(len(panel), -1)
        summary["median_speedup"] = float(np.median(times))
        summary["speedup_ci95"] = interval(np.median(times[draws], axis=(1, 2)))
    return summary


def protocol(opts: argparse.Namespace, app: Path) -> dict:
    """Keep resume runs from silently combining binary or search-setting changes."""
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    info = {"engine": opts.engine, "box_edge": BOX_EDGE, "embed_seed": EMBED_SEED, "jobs": opts.jobs,
            "rdkit": rdBase.rdkitVersion, "numpy": np.__version__, "omit_ions": sorted(opts.omit_ions),
            "timeout": opts.timeout, "driver_sha256": digest(Path(__file__))}
    if opts.engine == "vina":
        return info | {"vina_sha256": digest(VINA), "cpus": opts.vina_cpus, "exhaustiveness": opts.exhaustiveness}
    if dock_settings(opts.dock_set).get("scoring") == "drusml1":
        info["drusml1_sha256"] = digest(app / "Contents/Resources/DrusML1.weights")
    return info | {"druse_sha256": digest(app / "Contents/MacOS/Druse"),
                   "metal_sha256": digest(app / "Contents/Resources/default.metallib"),
                   "cores": os.cpu_count() or 1,
                   "dock_set": opts.dock_set, "poses": opts.poses,
                   "deterministic_hashing": os.environ.get("SWIFT_DETERMINISTIC_HASHING")}


def report(variants: list[str], panel: list[str], seeds=SEEDS) -> None:
    data = {v: load(v) for v in variants}
    width = max(len(v) for v in variants)
    print(f"\n{'pdb':<6} {'seed':<5} " + " ".join(f"{v:>{max(width, 8)}}" for v in variants))
    for pdb in panel:
        for seed in seeds:
            cells = []
            for v in variants:
                record = data[v].get((pdb, seed))
                value = record.get("rmsd") if record else None
                cells.append(f"{value:>{max(width, 8)}.3f}" if value is not None
                             else f"{'FAIL' if record else '-':>{max(width, 8)}}")
            print(f"{pdb:<6} {seed:<5} " + " ".join(cells))

    for label, subset in (("dev", DEV), ("val", VAL), ("all", panel)):
        members = [p for p in subset if p in panel]
        if not members:
            continue
        print(f"\n--- {label} ({len(members)} complexes) ---")
        for v in variants:
            records = [data[v][(p, s)] for p in members for s in seeds if (p, s) in data[v]]
            if not records:
                continue
            s = summarise(records)
            print(f"  {v:<{width}}  <2A {s['under_2A']:>3}/{s['n']:<3}  <3A {s['under_3A']:>3}/{s['n']:<3}  "
                  f"median {s['median']!s:>7}  median_s {s['median_s']!s:>6}"
                  + (f"  sampled<2A {s['any_under_2']:>3}" if s["any_under_2"] is not None else "")
                  + (f"  FAILED {s['failed']}" if s["failed"] else ""))
        if len(variants) == 2:
            a, b = variants
            paired = paired_summary(data[a], data[b], members, seeds)
            print(f"  paired {a} vs {b}: {json.dumps(paired)}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=("druse", "vina", "paired"))
    parser.add_argument("--variant", help="cache + report label for this configuration")
    parser.add_argument("--dock-set", default="", help="extra 'dock set' key=value pairs for Druse")
    parser.add_argument("--exhaustiveness", type=int, default=8, help="Vina exhaustiveness (default 8)")
    parser.add_argument("--vina-cpus", type=int, default=1, help="Threads per Vina process (default 1)")
    parser.add_argument("--poses", type=int, default=20,
                        help="poses Druse exports; the minimum over them is the sampling diagnostic")
    parser.add_argument("--config", default="Release", choices=("Debug", "Release"))
    parser.add_argument("--only", help="comma-separated PDB subset")
    parser.add_argument("--group", choices=("dev", "val", "all", "redock100"), default="all")
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--omit-ions", default="", metavar="ELEMENTS",
                        help="Remove listed monatomic HETATM ions from both receptors, e.g. Li (default none)")
    parser.add_argument("--jobs", type=int, default=1, help="concurrent trials (>1 distorts timings)")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--redo", action="store_true", help="recompute trials already cached")
    parser.add_argument("--report", nargs="+", metavar="VARIANT", help="print a comparison table and exit")
    parser.add_argument("--select", type=int, metavar="N", help="print N reproducible panel additions and exit")
    opts = parser.parse_args()

    opts.omit_ions = {s.strip().upper() for s in opts.omit_ions.split(",") if s.strip()}
    if not opts.omit_ions <= {"LI", "NA", "K", "RB", "CS"}:
        parser.error("--omit-ions supports the alkali ions Li,Na,K,Rb,Cs")
    panel = redock100() if opts.group == "redock100" else {"dev": DEV, "val": VAL, "all": PANEL}[opts.group]
    if opts.only:
        wanted = [p.strip() for p in opts.only.split(",") if p.strip()]
        panel = wanted

    if opts.select:
        print(" ".join(select_additions(opts.select, set(PANEL))))
        return 0
    seeds = [int(s) for s in opts.seeds.split(",")]
    if not panel or len(set(panel)) != len(panel) or not all(len(p) == 4 and p.isalnum() for p in panel):
        parser.error("Use a nonempty panel of distinct four-character PDB codes")
    if opts.vina_cpus < 1 or len(set(seeds)) != len(seeds) or not all(0 < s <= 2147483647 for s in seeds):
        parser.error("Use positive CPU counts and distinct positive 32-bit seeds")
    if opts.report:
        report(opts.report, panel, seeds)
        return 0
    if not opts.engine or not opts.variant:
        parser.error("--engine and --variant are required unless --report or --select is used")

    engines = ("druse", "vina") if opts.engine == "paired" else (opts.engine,)
    if len(engines) > 1 and opts.jobs != 1:
        parser.error("Use --jobs 1 for paired wall times")
    if opts.jobs < 1 or opts.exhaustiveness < 1 or opts.poses < 1 or opts.timeout < 1:
        parser.error("Jobs, exhaustiveness, pose count and timeout must be positive")
    if not all(c.isalnum() or c in "_-." for c in opts.variant) or opts.variant in {".", "..", "inputs"}:
        parser.error("Use a non-reserved variant label without directory separators")
    app = Path(os.environ.get("DRUSE_APP", ROOT / f"build/Build/Products/{opts.config}/Druse.app"))
    if "druse" in engines and not (app / "Contents/MacOS/Druse").is_file():
        parser.error(f"Missing app: {app}")
    if "vina" in engines and not VINA.is_file():
        parser.error(f"Missing Vina: {VINA}")

    variants = []
    done = {}
    for engine in engines:
        label = f"{opts.variant}-{engine}" if len(engines) > 1 else opts.variant
        variant = argparse.Namespace(**(vars(opts) | {"variant": label, "engine": engine}))
        variants.append(variant)
        meta = WORK / label / "artifacts" / "protocol.json"
        config = protocol(variant, app)
        cached = load(label)
        if cached and (not meta.is_file() or json.loads(meta.read_text()) != config):
            parser.error(f"{label} has different or unknown settings. Choose a new --variant.")
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps(config, indent=2) + "\n")
        done[label] = {} if opts.redo else cached

    vina = next((v for v in variants if v.engine == "vina"), None)
    cases = {}
    for pdb in panel:
        try:
            cases[pdb] = prepare(pdb)
            if opts.omit_ions:
                cases[pdb] = receptor_without_ions(cases[pdb], opts.omit_ions)
            if vina:
                # Never alter a previous variant's raw inputs.
                folder = WORK / vina.variant / "artifacts" / pdb / cases[pdb]["input_sha256"]
                cases[pdb].update(prepare_vina(cases[pdb], folder, opts.timeout))
        except Exception as exc:
            parser.error(f"{pdb} preparation failed: {exc}")

    pending = []
    for i, pdb in enumerate(panel):
        if pdb not in cases:
            continue
        for j, seed in enumerate(seeds):
            for v in variants:
                cached = done[v.variant].get((pdb, seed))
                if cached and cached.get("input_sha256") != cases[pdb]["input_sha256"]:
                    parser.error(f"{v.variant}: {pdb} inputs changed. Choose a new --variant.")
                if cached and v.engine == "vina" and cached.get("pdbqt_sha256") != cases[pdb]["pdbqt_sha256"]:
                    parser.error(f"{v.variant}: {pdb} PDBQT changed. Choose a new --variant.")
            # Always rerun both members of an interrupted pair next to each other.
            if all((pdb, seed) in done[v.variant] for v in variants):
                continue
            order = variants if (i + j) % 2 == 0 else variants[::-1]
            pending.extend((v, cases[pdb], seed) for v in order)
    print(f"variant={opts.variant} engine={opts.engine} trials={len(pending)} jobs={opts.jobs}", flush=True)

    def execute(item):
        variant, case, seed = item
        folder = WORK / variant.variant
        output = folder / "artifacts" / case["pdb"]
        output.mkdir(parents=True, exist_ok=True)
        record = trial(case | {"output": output}, seed, variant, app)
        path = folder / f"{case['pdb']}-{seed}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1) + "\n")
        tmp.replace(path)
        value = record.get("rmsd")
        print(f"{variant.engine:<6} {record['pdb']:<6} {seed:<5} "
              + (f"{value:8.3f}  {record['elapsed_s']:7.2f}s" if value is not None
                 else f"   FAILED  {record.get('error', '')[:90]}"), flush=True)

    if opts.jobs > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=opts.jobs) as pool:
            list(pool.map(execute, pending))
    else:
        for item in pending:
            execute(item)

    report([v.variant for v in variants], panel, seeds)
    for variant in variants:
        records = load(variant.variant)
        if any(records.get((p, s), {}).get("rmsd") is None for p in panel for s in seeds):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
