#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit a frozen checkpoint on unseen UniProt accessions using CPU FP64."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import dataset
from train import energy_terms
from verify import predictions, read_model


def energy_rank_correlation(predicted, reference):
    """Within one ligand, use average ranks for ties. Skip undefined cases."""
    if len(reference) < 3:
        return None

    def centered_ranks(values):
        _, group, counts = np.unique(values, return_inverse=True, return_counts=True)
        ranks = counts.cumsum() - (counts - 1) / 2
        return ranks[group] - (len(values) + 1) / 2

    a, b = centered_ranks(predicted), centered_ranks(reference)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / denominator) if denominator else None


def paired_intervals(accessions, measurements):
    """Resample proteins, keeping all ligands and both methods paired."""
    ids, group, counts = np.unique(accessions, return_inverse=True, return_counts=True)
    if len(ids) < 2:
        return {}
    rows = np.stack([np.bincount(group, weights=v) for v in measurements.values()], axis=1)
    rng = np.random.default_rng(2127)
    samples = []
    for _ in range(40):
        indices = rng.integers(len(ids), size=(100, len(ids)))
        samples.append(rows[indices].sum(1) / counts[indices].sum(1)[:, None])
    bounds = np.quantile(np.concatenate(samples), [.025, .975], axis=0)
    return {name: dict(mean=float(np.mean(v)), ci95=ci.tolist())
            for (name, v), ci in zip(measurements.items(), bounds.T)}


def training_set(checkpoint):
    with np.load(checkpoint, allow_pickle=False) as archive:
        codes, accessions = archive["fit_ids"], archive["fit_uids"]
        if not len(codes) or len(codes) != len(accessions) or len(set(codes)) != len(codes):
            raise ValueError("Invalid training identifiers")
        if any(dataset.validation(uid) for uid in set(accessions)):
            raise ValueError("Training contains validation targets")
        details = dict(checkpoint=dataset.digest(checkpoint.read_bytes()), cases=len(codes),
                       targets=len(set(accessions)), seed=int(archive["seed"]), epoch=int(archive["epoch"]),
                       hidden=archive["net.0.bias"].size,
                       parameters=sum(archive[k].size for k in archive.files if k.startswith("net.")))
        if "fit_poses" in archive:
            details["poses"] = int(archive["fit_poses"])
        extra = archive.get("alternate_ids", [])
        if (len(extra) != len(set(extra)) or not set(extra).issubset(codes)
                or bool(len(extra)) != ("alternate_sha256" in archive)):
            raise ValueError("Invalid alternate training forms")
        if len(extra):
            details.update(alternate_forms=len(extra), alternate_poses=int(archive["alternate_poses"]))
        return details, set(codes), set(accessions)


def audit(checkpoint, path, role="fit", compare=None):
    index = dataset.load_manifest(path, role)
    model = read_model(checkpoint)
    training, train_ids, train_uids = training_set(checkpoint)
    if compare is not None:
        other = read_model(compare)
        comparison, ids, accessions = training_set(compare)
        train_ids.update(ids)
        train_uids.update(accessions)
    differences, correlations, gaps = [], [], []
    uids, rows, errors = [], [], []
    for part in dataset.parts(path, index):
        for sample in dataset.cases(part):
            uid = sample["accession"]
            if role == "fit" and not dataset.validation(uid):
                continue
            if sample["pdb"] in train_ids or uid in train_uids:
                raise ValueError("An evaluation complex or target was used for training")
            x = sample["x"]
            energy, quality = predictions(*model, x)
            if not (np.isfinite(energy).all() and np.isfinite(quality).all()):
                raise ValueError("Non-finite prediction")
            terms = energy_terms(torch.from_numpy(x).double()).numpy()
            y = sample["energy"]
            error = energy - y
            rho = energy_rank_correlation(energy, y)
            if rho is not None:
                correlations.append(rho)
            # Reference energy forgone when selecting the predicted minimum.
            gaps.append(float(y[energy.argmin()]) - float(y.min()))
            baseline = terms[..., 0].sum(1) - y
            rigid = x[..., [80, 92]].sum((1, 2), dtype=np.float64) - y
            active = terms[:, 0, 1] > 0
            charge = np.rint(x[:, 0, 89])
            errors.append(np.stack([error, rigid, baseline, error - error.mean(), active,
                                    charge, sample["openmm"], y], axis=1))
            # The first pose is the analytical Vina site choice. Preserve its
            # index in ties. Neither selection has access to the RMSD labels.
            hit = sample["rmsd"] < 2.
            order = np.argsort(-quality, kind="stable")
            uids.append(uid)
            rows.append([abs(error).mean(), abs(baseline).mean(), hit[0], hit[order[0]],
                         hit[order[:5]].any(), hit.any(), hit[energy.argmin()], hit[y.argmin()]])
            if compare is not None:
                e2, q2 = predictions(*other, x)
                if not (np.isfinite(e2).all() and np.isfinite(q2).all()):
                    raise ValueError("Non-finite comparison")
                differences.append([abs(error).mean() - abs(e2 - y).mean(),
                                    int(hit[order[0]]) - int(hit[q2.argmax()])])
    if not rows:
        raise ValueError("No held-out complexes")
    mae, prior, vina, pose, top5, oracle, predicted, reference = np.array(rows).T
    err, rigid, baseline, centered, active, charge, fallback, reference_energy = np.concatenate(errors).T
    groups = {}
    for key, mask in (("all", np.ones(len(err), dtype=bool)), ("stationary", active == 0),
                      ("moving", active == 1), ("neutral", charge == 0), ("cation", charge > 0),
                      ("anion", charge < 0), ("openmm", fallback == 1)):
        if mask.any():
            v = np.abs(err[mask])
            groups[key] = dict(poses=len(v), mae=float(v.mean()), median_ae=float(np.median(v)),
                               p90_ae=float(np.quantile(v, .9)), rmse=float(np.sqrt((v**2).mean())),
                               bias=float(err[mask].mean()), mean_abs_target=float(abs(reference_energy[mask]).mean()),
                               baseline_mae=float(abs(baseline[mask]).mean()), rigid_mae=float(abs(rigid[mask]).mean()))
    paired = dict(case_mae=mae, mae_minus_baseline=mae - prior, pose_minus_vina_site=pose - vina)
    report = dict(checkpoint=training["checkpoint"], training=training, manifest=index["sha256"],
                  role=role, partial=index["partial"], cases=len(rows), targets=len(set(uids)), kcal_mol=groups,
                  within_complex_mae=float(abs(centered).mean()),
                  energy_ordering=dict(spearman_cases=len(correlations),
                                       median_spearman=float(np.median(correlations)) if correlations else None,
                                       mean_gap_kcal=float(np.mean(gaps)), median_gap_kcal=float(np.median(gaps))),
                  rmsd_lt_2=dict(vina_site=int(vina.sum()), pose=int(pose.sum()), top5=int(top5.sum()),
                                 available=int(oracle.sum()), energy=int(predicted.sum()), reference=int(reference.sum())))
    if compare is not None:
        report["comparison"] = comparison
        paired["mae_minus_comparison"], paired["pose_minus_comparison"] = np.array(differences).T
    report["paired_by_target"] = paired_intervals(uids, paired)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--role", choices=("fit", "development"), default="fit")
    parser.add_argument("--compare", type=Path, help="Paired differences against a second checkpoint on the very same poses")
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = audit(args.checkpoint, args.manifest, args.role, args.compare)
    print(json.dumps(result, indent=2, allow_nan=False))
