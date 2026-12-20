#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise both DrusML1 scoring paths and exports against Torch FP64."""

import argparse
import base64
import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from rdkit import Chem

import prepare
from verify import read_model, predictions


def check_scores(folder, stem, model):
    export = json.loads((folder / f"{stem}.json").read_text())
    m, n = export["poseCount"], len(export["atomicNumbers"])
    x = np.frombuffer(base64.b64decode(export["featuresF32LE"]), "<f4").reshape(m, n, prepare.WIDTH)
    energy, logit = predictions(*model, x)
    with (folder / f"{stem}.csv").open() as stream:
        table = list(csv.DictReader(stream))
    poses = list(Chem.SDMolSupplier(str(folder / f"{stem}.sdf"), removeHs=False, sanitize=False))
    if not (len(table) == len(poses) == m and m > 0):
        raise ValueError(f"{stem}: missing poses")
    values = np.array([float(row["Score"]) for row in table])
    np.testing.assert_allclose(values, energy, atol=.005, rtol=2.e-6)
    delta = np.array([float(row["Pose_Rank_Delta"]) for row in table])
    np.testing.assert_allclose(delta, logit.max() - logit, atol=.0005, rtol=1.e-5)
    if delta[0] != 0 or np.any(np.diff(delta) < 0):
        raise ValueError("Invalid pose order")
    for i, (row, pose) in enumerate(zip(table, poses), start=1):
        if (row["Scoring"] != "DrusML1" or int(row["Rank"]) != i or row["Score_Unit"] != "kcal/mol"
                or row["Energy"] != row["Score"] or pose is None
                or any(k in row for k in ("Steric", "HBond", "pKd", "Confidence", "Site_Rank_Delta"))):
            raise ValueError(f"{stem}: incorrect score metadata")
        for key in ("Score", "Energy", "Score_Unit", "Scoring", "Rank", "Cluster"):
            if row[key] != pose.GetProp(key):
                raise ValueError(f"{stem}: CSV and SDF disagree on {key}")
    coordinates = np.array(export["positions"]).reshape(m, n, 3)
    print(stem, m, "max energy error", round(float(abs(values - energy).max()), 6))
    return sorted(zip((a.tobytes() for a in coordinates), values))


def run(app, checkpoint, count):
    os.environ["SWIFT_DETERMINISTIC_HASHING"] = "1"
    model = read_model(checkpoint)
    for code, _ in prepare.read_cases("fit")[0][:count]:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            case = prepare.panel.receptor_without_ions(prepare.panel.prepare(code, cache=folder), {"LI"})
            def outputs(stem):
                return (f'; export drusml1 "{folder}/{stem}.json"; export results "{folder}/{stem}.csv"'
                        f'; export poses "{folder}/{stem}.sdf" top=1024')
            script = prepare.panel.druse_script(case, 17, prepare.SETTINGS).replace("scoring=vina", "scoring=drusml1")
            script += outputs("direct") + '; rescore drusml1; dock set scoring=vina'
            script += outputs("rescored")
            log = folder / "test.log"
            try:
                prepare.panel.run([str(app / "Contents/MacOS/Druse"), "--headless", "--eval", script], log, 120)
            except Exception:
                print(log.read_text()[-1500:])
                raise
            print(code, end=" ")
            a = check_scores(folder, "direct", model)
            b = check_scores(folder, "rescored", model)
            if a != b:
                raise ValueError("Rescoring moved a pose or changed an energy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    run(args.app, args.checkpoint, args.count)
