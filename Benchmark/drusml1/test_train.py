# SPDX-License-Identifier: Apache-2.0
"""Small CPU checks of the training, validation and production export boundary."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import dataset
from export import weights
from pack import save_part

try:
    import torch
except ImportError:
    torch = None
else:
    import evaluate
    import train
    import verify


@unittest.skipIf(torch is None, "Install PyTorch to exercise the trainer")
class TrainerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.index = self.folder / "data.json"
        uids = [f"A{i:05d}" for i in range(1000)]
        fit = next(uid for uid in uids if not dataset.validation(uid))
        valid = next(uid for uid in uids if dataset.validation(uid))
        rows = [("0aaa", fit), ("0bbb", valid), ("0ccc", fit)]
        self.rows = rows
        for i, (code, uid) in enumerate(rows):
            m, n = i + 1, 3 - i
            x = np.zeros((m, n, dataset.WIDTH), dtype="<f4")
            x[..., 0] = 1
            x[..., 79] = n
            x[..., 80] = np.arange(m)[:, None] + i
            x[:, 0, 88] = i - 1
            x[..., 89] = i - 1
            x[..., 90] = abs(i - 1)
            x[..., 92] = -.75
            x[..., 93] = np.arange(m)[:, None] + .5
            x[..., 94] = -1
            x[..., 95] = 2
            error = np.arange(m, dtype="<f4")
            energy = x[..., 80] - 1
            np.savez(self.folder / (code + ".npz"), x=x, atom_energy=energy, energy=energy.sum(1),
                     rmsd=error, atom_error=np.broadcast_to(error[:, None], (m, n)), openmm=error > 1,
                     accession=uid, sha256=dataset.digest(code.encode()))
        part = save_part(self.folder, rows, self.folder)
        manifest = dict(recipe=dict(role="fit", width=dataset.WIDTH, schema=dataset.SCHEMA,
                                    max_poses=dataset.MAX_POSES, reference="metal", settings="site",
                                    seed=17, inputs="ids", split_hash="split", rdkit="2026", embed_seed=2026,
                                    box=24., omit_ions=["Li"], app=dataset.digest(b"app"), metal=dataset.digest(b"gpu"),
                                    driver=dataset.digest(b"prepare"), panel=dataset.digest(b"panel")), parts=[part], partial=True,
                        sources={pdb: dataset.digest(("raw/" + pdb).encode()) for pdb, _ in rows})
        self.index.write_text(json.dumps(manifest))

    def dominant(self):
        alt = self.folder / "alt.json"
        manifest = json.loads(self.index.read_text())
        manifest["recipe"].update(ligand_mode="dominant", ligand_settings="ph=7.4",
                                  pka_weights=dataset.digest(b"model"))
        for pdb, _ in self.rows:
            path = self.folder / (pdb + ".npz")
            with np.load(path) as archive:
                data = dict(archive)
            data["sha256"] = dataset.digest(("prepared/" + pdb).encode())
            data["x"][..., 80] += 12
            np.savez(path, **data)
        manifest["parts"] = [save_part(self.folder, self.rows[::-1], self.folder)]
        alt.write_text(json.dumps(manifest))
        return alt

    def test_alternate_forms_follow_fit_only_and_are_verified_at_export(self):
        alt = self.dominant()
        _, data, fit, valid = train.load(self.index, alternate=alt)
        np.testing.assert_array_equal(fit, [0, 2, 3, 5])
        np.testing.assert_array_equal(valid, [1])
        self.assertTrue(set(data["accession"][fit]).isdisjoint(data["accession"][valid]))
        args = argparse.Namespace(input=self.index, out=str(self.folder / "paired"), device="cpu",
                                  epochs=2, seed=3, lr=.002, rank_weight=.6, batch=2, dropout=0.,
                                  fit_targets=1, alternate=alt)
        with contextlib.redirect_stdout(io.StringIO()):
            train.train(args)
        checkpoint = self.folder / "paired-best.npz"
        weights(checkpoint, self.index, pilot=True, alternate=alt)
        with self.assertRaises(ValueError):
            weights(checkpoint, self.index, pilot=True)
        report = evaluate.audit(checkpoint, alt)
        self.assertEqual(report["cases"], 1)
        for key, n in dict(cases=2, targets=1, poses=8, alternate_poses=4, alternate_forms=2).items():
            self.assertEqual(report["training"][key], n)
        with np.load(checkpoint) as saved:
            tensors = dict(saved)
        for k, value in (("alternate_ids", ["0aaa", "0bbb"]), ("alternate_sha256", "abc"),
                         ("alternate_poses", 3), ("fit_poses", 4)):
            np.savez(checkpoint, **(tensors | {k: value}))
            with self.assertRaises(ValueError):
                weights(checkpoint, self.index, pilot=True, alternate=alt)

    def test_alternate_forms_must_match_source_split_and_target(self):
        alt = self.dominant()
        manifest = json.loads(alt.read_text())
        for group, key, value in (("recipe", "split_hash", "bad"), ("recipe", "role", "development"),
                                  ("recipe", "ligand_mode", "input"), ("recipe", "settings", "other"),
                                  ("sources", "0bbb", dataset.digest(b"changed"))):
            alt.write_text(json.dumps(manifest | {group: manifest[group] | {key: value}}))
            with self.assertRaises(ValueError):
                train.load(self.index, alternate=alt)
        with np.load(self.folder / "0aaa.npz") as archive:
            data = dict(archive)
        data["accession"] = self.rows[1][1]
        np.savez(self.folder / "0aaa.npz", **data)
        rows = [("0aaa", self.rows[1][1])]
        manifest["parts"] = [save_part(self.folder, rows, self.folder)]
        alt.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "matching source"):
            train.load(self.index, alternate=alt)

    def test_complete_forms_require_the_same_preparation_and_docking_build(self):
        alt = self.dominant()
        for path in (self.index, alt):
            manifest = json.loads(path.read_text())
            manifest["partial"] = False
            path.write_text(json.dumps(manifest))
        train.load(self.index, alternate=alt)
        for key in ("driver", "panel", "app", "metal"):
            altered = manifest["recipe"] | {key: dataset.digest(b"other")}
            alt.write_text(json.dumps(manifest | {"recipe": altered}))
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "Incompatible"):
                train.load(self.index, alternate=alt)

    def test_force_threshold_and_correction_scale(self):
        x = torch.zeros(4, dataset.WIDTH, dtype=torch.float64)
        x[:, 80] = -8
        x[:, 92] = torch.tensor([2., -2., 2., -2.])
        x[:, 93] = torch.tensor([.1, 1., 1.01, 3.])
        x[:, 94] = -3
        x[:, 95] = 4
        values = train.energy_terms(x)
        np.testing.assert_array_equal(values[:, 0].numpy(), [-6, -10, -11, -13])
        np.testing.assert_array_equal(values[:, 1].numpy(), [0, 0, .5, .5])

    def test_capacity_study_keeps_the_split_and_prevents_incompatible_export(self):
        args = argparse.Namespace(input=self.index, out=str(self.folder / "wide"), device="cpu",
                                  epochs=2, seed=3, lr=.002, rank_weight=.6, batch=2, dropout=0.,
                                  fit_targets=None, alternate=None, hidden=128)
        with contextlib.redirect_stdout(io.StringIO()):
            train.train(args)
        checkpoint = self.folder / "wide-best.npz"
        report = evaluate.audit(checkpoint, self.index)
        self.assertEqual(report["training"]["hidden"], 128)
        self.assertEqual(report["training"]["parameters"], 29186)
        self.assertEqual(report["training"]["cases"], 2)
        self.assertEqual(report["cases"], 1)
        with self.assertRaisesRegex(ValueError, "Metal inference"):
            weights(checkpoint, self.index, pilot=True)
        with self.assertRaises(ValueError):
            train.DrusML1(hidden=513)
        with np.load(checkpoint) as saved:
            tensors = dict(saved)
        np.savez(checkpoint, **(tensors | {"hidden": 64}))
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            verify.read_model(checkpoint)

    def test_normalization_ignores_validation_and_does_not_mutate_descriptors(self):
        _, data, fit, valid = train.load(self.index)
        np.testing.assert_array_equal(fit, [0, 2])
        np.testing.assert_array_equal(valid, [1])
        raw = data["x"].copy()
        _, mean, std = train.preprocess(train.subset(data, fit), torch.device("cpu"))
        np.testing.assert_array_equal(data["x"], raw)
        data["x"][3:7, 80] += 1000
        _, mean2, std2 = train.preprocess(train.subset(data, fit), torch.device("cpu"))
        torch.testing.assert_close(mean, mean2, rtol=0, atol=0)
        torch.testing.assert_close(std, std2, rtol=0, atol=0)

    def test_compressed_fit_preserves_terms_and_autocast_output(self):
        _, data, fit, valid = train.load(self.index, alternate=self.dominant())
        device = torch.device("cpu")
        subset = train.subset(data, fit)
        raw = subset["x"].copy()
        fp, mean, std = train.preprocess(subset, device)
        compact, _, _ = train.preprocess(subset, device, mixed=True)
        check, _, _ = train.preprocess(train.subset(data, valid), device, (mean, std))
        np.testing.assert_array_equal(raw, subset["x"])
        self.assertEqual(check["x"].dtype, torch.float32)
        self.assertEqual(compact["x"].dtype, torch.bfloat16)
        for key in ("terms", "atom_energy", "energy", "rmsd", "atom_error"):
            self.assertEqual(compact[key].dtype, torch.float32)
            torch.testing.assert_close(compact[key], fp[key], rtol=0, atol=0)
        model = train.DrusML1().eval()
        batch = next(train.batches(subset, fp, 4))
        for a, b in zip(train.step(model, fp, batch, mixed=True), train.step(model, compact, batch, mixed=True)):
            self.assertEqual(b.dtype, torch.float32)
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_graph_padding_preserves_losses_predictions_and_gradients(self):
        _, data, fit, _ = train.load(self.index, alternate=self.dominant())
        rows = train.subset(data, fit)
        values, _, _ = train.preprocess(rows, torch.device("cpu"))
        model = train.DrusML1(dropout=0)
        results = []
        for fixed in (False, True):
            batch, = train.batches(rows, values, len(fit), fixed_poses=fixed)
            if fixed:
                self.assertEqual(batch[1].size(1), dataset.MAX_POSES)
            model.zero_grad(set_to_none=True)
            loss, eloss, rank, energy, pose, _ = train.step(model, values, batch)
            loss.backward()
            results.append([loss, eloss, rank, energy[batch[3]], pose[batch[3]],
                            *(p.grad.clone() for p in model.parameters())])
        for a, b in zip(*results):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        with self.assertRaisesRegex(ValueError, "require --device cuda"):
            train.train(argparse.Namespace(device="cpu", cuda_graphs=True, epochs=1,
                                           batch=2, lr=.002, dropout=0., rank_weight=.6))

    def test_learning_curve_uses_nested_targets_and_fixed_validation(self):
        accessions = np.repeat([f"A{i:05d}" for i in range(100)], 2)
        small, v1 = train.split(accessions, 10)
        large, v2 = train.split(accessions, 50)
        full, v3 = train.split(accessions)
        self.assertEqual(len(small), 20)
        self.assertEqual(len(set(accessions[small])), 10)
        self.assertTrue(set(small) < set(large) < set(full))
        np.testing.assert_array_equal(v1, v2)
        np.testing.assert_array_equal(v2, v3)
        self.assertTrue(set(accessions[v1]).isdisjoint(accessions[full]))
        reverse, _ = train.split(accessions[::-1], 10)
        self.assertEqual(set(accessions[small]), set(accessions[::-1][reverse]))
        for n in (0, 100):
            with self.assertRaises(ValueError):
                train.split(accessions, n)

    def test_training_export_and_padding(self):
        args = argparse.Namespace(input=self.index, out=str(self.folder / "model"), device="cpu",
                                  epochs=2, seed=3, lr=.002, rank_weight=.6, batch=2, dropout=0., fit_targets=None,
                                  alternate=None)
        with contextlib.redirect_stdout(io.StringIO()):
            train.train(args)
        checkpoint = self.folder / "model-best.npz"
        with self.assertRaises(ValueError):
            weights(checkpoint, self.index)
        packed = weights(checkpoint, self.index, pilot=True)
        self.assertEqual(packed[:4], b"DML1")
        self.assertEqual(packed[-32:].hex(), dataset.digest(packed[:-32]))
        model, mean, std = verify.read_model(checkpoint)
        _, data, fit, valid = train.load(self.index)
        values, _, _ = train.preprocess(data, torch.device("cpu"), (mean.float(), std.float()))
        batch = next(train.batches(data, values, 3))
        _, _, _, energy, logit, _ = train.step(model.float(), values, batch)
        model.double()
        for row, i in enumerate(batch[-1]):
            with np.load(self.folder / (data["pdb"][i] + ".npz")) as item:
                e, q = verify.predictions(model, mean, std, item["x"])
                self.assertEqual(e.dtype, np.float64)
                np.testing.assert_allclose(energy[row, :len(e)].detach().numpy(), e, atol=.0001)
                np.testing.assert_allclose(logit[row, :len(q)].detach().numpy(), q, atol=.0001)
        with np.load(checkpoint) as saved:
            tensors = dict(saved)
        report = evaluate.audit(checkpoint, self.index)
        self.assertEqual((report["cases"], report["targets"]), (1, 1))
        self.assertEqual(report["kcal_mol"]["all"]["poses"], 2)
        self.assertEqual(report["energy_ordering"]["spearman_cases"], 0)
        self.assertIsNone(report["energy_ordering"]["median_spearman"])
        self.assertGreaterEqual(report["energy_ordering"]["mean_gap_kcal"], 0)
        self.assertAlmostEqual(report["kcal_mol"]["all"]["mae"],
                               json.loads(str(tensors["metrics"]))["mae"], places=5)
        self.assertEqual(report["rmsd_lt_2"]["pose"], 1)
        self.assertEqual(report["training"]["poses"], 4)
        control = self.folder / "control.npz"
        np.savez(control, **tensors)
        paired = evaluate.audit(checkpoint, self.index, compare=control)
        self.assertEqual(paired["comparison"]["cases"], 2)
        tensors["fit_uids"][0] = data["accession"][valid[0]]
        np.savez(checkpoint, **tensors)
        with self.assertRaises(ValueError):
            weights(checkpoint, self.index, pilot=True)
        with self.assertRaises(ValueError):
            evaluate.audit(checkpoint, self.index)
        with self.assertRaises(ValueError):
            evaluate.audit(control, self.index, compare=checkpoint)

    def test_energy_rank_correlation_uses_tie_averages_and_skips_undefined_cases(self):
        rho = evaluate.energy_rank_correlation
        self.assertIsNone(rho([1, 2], [1, 2]))
        self.assertIsNone(rho([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(rho([1, 2, 3], [0, 0, 0]))
        self.assertAlmostEqual(rho([-4, -2, -2], [4, 2, 2]), -1.)
        self.assertAlmostEqual(rho([2, 2, 5], [1, 2, 3]), np.sqrt(.75))

    def test_intervals_keep_ligands_of_a_protein_together(self):
        # A protein with two ligands always contributes both in a draw.
        summary = evaluate.paired_intervals(["A", "A", "B"], {"shift": [-1, 1, 0]})
        self.assertEqual(summary["shift"], dict(mean=0., ci95=[0., 0.]))


if __name__ == "__main__":
    unittest.main()
