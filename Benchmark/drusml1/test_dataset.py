# SPDX-License-Identifier: Apache-2.0
"""Run with python -m unittest discover -s Benchmark/drusml1."""

import base64
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from rdkit import Chem

import dataset
from pack import check_outcomes, save_part
import prepare


class DataTests(unittest.TestCase):
    def test_prepared_form_keeps_stereochemistry_and_reorders_only_the_labels(self):
        source = Chem.MolFromSmiles("N[C@@H](C)C(=O)O")
        form = Chem.MolFromSmiles("[NH3+][C@@H](C)C(=O)[O-]")
        order = [1, 0, 3, 5, 2, 4]
        prepared = Chem.RenumberAtoms(form, order)
        mapping = prepare.heavy_atom_map(source, prepared)
        np.testing.assert_array_equal(mapping, np.argsort(order))
        target = np.arange(6)
        np.testing.assert_array_equal(target[order][mapping], target)
        np.testing.assert_array_equal(target[np.argsort(mapping)], target[order])
        self.assertEqual(prepared.GetAtomWithIdx(1).GetFormalCharge(), 1)
        for other in ("[NH3+][C@H](C)C(=O)[O-]", "NC(C)C(=O)O", "NCCC(=O)O", "CCOC(=O)N"):
            self.assertIsNone(prepare.heavy_atom_map(source, Chem.MolFromSmiles(other)))

    def test_dominant_form_exclusions_are_accounted_for_separately(self):
        rows = [("1abc", "A12345"), ("2abc", "B12345")]
        outcomes = {"1abc": "generated", "2abc": "unmatched_prepared_form"}
        self.assertEqual(check_outcomes(rows, {"1abc"}, outcomes, dominant=True),
                         {"unmatched_prepared_form": 1})
        with self.assertRaisesRegex(ValueError, "unresolved"):
            check_outcomes(rows, {"1abc"}, outcomes)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.mol = Chem.MolFromSmiles("CN")
        self.x = np.zeros((2, 2, dataset.WIDTH), dtype="<f4")
        self.x[:, :, 79] = 2
        self.x[:, :, 12] = 1
        self.record = dict(schema=dataset.SCHEMA, width=dataset.WIDTH, poseCount=2, pH=7.4,
                           preparedAtoms=400, hydrogens=25, atomicNumbers=[6, 7], bonds=[[1, 0]],
                           positions=list(range(12)), chargeMethod="Gasteiger", reference="metal",
                           featuresF32LE=base64.b64encode(self.x).decode(),
                           interactionEnergyKcal=[-3.1, -3.2], atomEnergyKcal=[-1.6, -1.5, -2.1, -1.1],
                           solvers=["openmm", "metal"])

    def read(self, **edits):
        path = self.folder / "inputs.json"
        path.write_text(json.dumps(self.record | edits))
        return prepare.read_features(path, self.mol)

    def test_features_are_independent_of_labels_and_positions_are_preserved(self):
        x, pos, energy, atom, source = self.read()
        np.testing.assert_array_equal(x, self.x)
        np.testing.assert_array_equal(pos.ravel(), np.arange(12))
        np.testing.assert_array_equal(source, [True, False])
        np.testing.assert_allclose(atom.sum(1), energy)
        changed = self.read(atomEnergyKcal=[1, 2, 3, 4], interactionEnergyKcal=[3, 7])
        np.testing.assert_array_equal(changed[0], x)

    def test_release_excludes_known_chemistry_failures_but_rejects_unresolved_errors(self):
        candidates = [("0aaa", "A11111"), ("0bbb", "A22222"), ("0ccc", "A33333")]
        outcomes = {"0aaa": "cached", "0bbb": "generated", "0ccc": "unsupported_uff"}
        available = {"0aaa", "0bbb"}
        self.assertEqual(check_outcomes(candidates, available, outcomes), {"unsupported_uff": 1})
        for status in ("failed", "timeout", "cached"):
            with self.assertRaises(ValueError):
                check_outcomes(candidates, available, outcomes | {"0ccc": status})
        with self.assertRaises(ValueError):
            check_outcomes(candidates, {"0aaa"}, outcomes)

    def test_rejects_bad_schema_order_preparation_geometry_and_solver(self):
        for key, value in (("schema", -1), ("width", dataset.WIDTH - 1), ("poseCount", 1),
                           ("atomicNumbers", [7, 6]), ("bonds", []), ("bonds", [[0, 0]]),
                           ("chargeMethod", "unspecified"), ("pH", 6), ("positions", [float("nan")] * 12),
                           ("reference", "off"), ("solvers", ["metal"]), ("solvers", ["metal", "unknown"]),
                           ("interactionEnergyKcal", [1, 2]), ("atomEnergyKcal", [1, 2, 3, 4]),
                           ("featuresF32LE", "Zg==")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.read(**{key: value})

    def test_parts_have_no_ambiguous_offsets_and_reject_corruption(self):
        x, _, energy, atom, source = self.read()
        rows = [("0aaa", "A11111"), ("0bbb", "A11111")]
        for i, (code, uid) in enumerate(rows):
            np.savez(self.folder / (code + ".npz"), x=x[i:], atom_energy=atom[i:], energy=energy[i:],
                     rmsd=-energy[i:], atom_error=-atom[i:], openmm=source[i:],
                     accession=uid, sha256=dataset.digest(code.encode()))
        part = save_part(self.folder, rows, self.folder)
        manifest = {"parts": [part], "partial": True, "recipe": dict(role="fit", width=dataset.WIDTH, schema=dataset.SCHEMA,
                                                    max_poses=dataset.MAX_POSES, reference="metal")}
        index = self.folder / "data.json"
        index.write_text(json.dumps(manifest))
        entries = list(dataset.parts(index, dataset.load_manifest(index)))
        self.assertEqual(len(entries), 1)
        np.testing.assert_array_equal(entries[0]["poses"], [2, 1])
        np.testing.assert_array_equal(entries[0]["atoms"], [2, 2])
        np.testing.assert_array_equal(entries[0]["energy"], energy[[0, 1, 1]])
        with self.assertRaises(ValueError):
            dataset.load_manifest(index, role="development")
        with self.assertRaises(ValueError):
            list(dataset.parts(index, dict(parts=[part, part])))
        # Recompute the file hash as if an upstream packer itself was faulty.
        # Swapping these counts preserves every aggregate size in the manifest.
        entry = entries[0]
        for field, malformed in (("poses", np.array([3, 0])), ("energy", np.ones(3, dtype=np.float32)),
                                 ("accession", np.array(["", ""])), ("x", entry["x"].astype("d"))):
            with self.subTest(field=field):
                blob = self.folder / part["file"]
                np.savez(blob, **(entry | {field: malformed}))
                checksum = dataset.digest(blob.read_bytes())
                with self.assertRaises(ValueError):
                    list(dataset.parts(index, dict(parts=[part | {"sha256": checksum}])))
        (self.folder / part["file"]).write_bytes(b"bad")
        with self.assertRaises(ValueError):
            list(dataset.parts(index, manifest))

    def test_rejects_pose_dependent_atom_types_or_charges(self):
        x, _, energy, atom, source = self.read()
        sample = dict(x=x, rmsd=-energy, atom_error=-atom, energy=energy, atom_energy=atom,
                      openmm=source, sha256=dataset.digest(b"sample"))
        self.assertEqual(dataset.validate_case(sample), (2, 2))
        for channel in (1, 10, 88, 89, 90, 93, 94):
            changed = x.copy()
            changed[1, 0, channel] += 1
            with self.subTest(channel=channel), self.assertRaises(ValueError):
                dataset.validate_case(sample | {"x": changed})

    @unittest.skipUnless((prepare.panel.REFINED / "index").exists(), "PDBbind not installed")
    def test_disjoint_targets(self):
        fit, development = [prepare.read_cases(role)[0] for role in ("fit", "development")]
        self.assertEqual(len(development), 140)
        fit_uids = {uid for _, uid in fit}
        self.assertTrue(fit_uids.isdisjoint(uid for _, uid in development))
        self.assertGreater(len(fit_uids), 1000)
        validation = {uid for _, uid in fit if dataset.validation(uid)}
        self.assertGreater(len(validation), 100)
        self.assertTrue(validation.isdisjoint(uid for _, uid in fit if not dataset.validation(uid)))


if __name__ == "__main__":
    unittest.main()
