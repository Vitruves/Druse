# SPDX-License-Identifier: Apache-2.0
"""Run with python -m unittest discover -s Benchmark -p test_redock_panel.py."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import redock_panel as panel
from select_redock100 import quotas


class SamplingTests(unittest.TestCase):
    def test_strata_sum_to_requested_count(self):
        self.assertEqual(quotas({"a": 4, "b": 3, "c": 2}, 5), {"a": 2, "b": 2, "c": 1})
        self.assertEqual(quotas({"b": 1, "a": 1}, 1), {"a": 1, "b": 0})

    def test_frozen_panel_is_distinct_from_development(self):
        self.assertEqual(len(panel.redock100()), 100)
        self.assertFalse(set(panel.redock100()) & set(panel.PANEL))


class PairedSummaryTests(unittest.TestCase):
    def setUp(self):
        self.pdbs = ["aaaa", "bbbb"]
        self.seeds = [17, 29]
        self.left = {(p, s): {"rmsd": 1.99999 if p == "aaaa" else 2.0,
                             "elapsed_s": 1, "input_sha256": p}
                     for p in self.pdbs for s in self.seeds}
        self.right = {k: dict(v, rmsd=2 if k[0] == "aaaa" else 1, elapsed_s=3)
                      for k, v in self.left.items()}

    def summary(self):
        return panel.paired_summary(self.left, self.right, self.pdbs, self.seeds)

    def test_strict_threshold_and_cluster_bootstrap(self):
        result = self.summary()
        self.assertEqual((result["wins"], result["losses"]), (2, 2))
        self.assertEqual(result["success_delta_pp"], 0)
        self.assertEqual(result["success_ci95"], [-100, 100])
        self.assertEqual(result["median_speedup"], 3)
        self.assertEqual(result["speedup_ci95"], [3, 3])

    def test_missing_or_changed_inputs_block_comparison(self):
        self.left["aaaa", 17]["input_sha256"] = "modified"
        self.assertEqual(self.summary(), {"mismatched_inputs": 1})
        del self.left["aaaa", 17]
        self.assertEqual(self.summary(), {"missing_pairs": 1})

    def test_failure_is_a_miss_and_suppresses_speedup(self):
        self.left["aaaa", 17]["rmsd"] = None
        result = self.summary()
        self.assertEqual(result["pairs"], 4)
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["success_delta_pp"], -25)
        self.assertNotIn("median_speedup", result)


class PairedRunnerTests(unittest.TestCase):
    def test_protocol_tracks_the_selected_drusml1_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path in ["MacOS/Druse", "Resources/default.metallib", "Resources/DrusML1.weights"]:
                dest = root / "Contents" / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"fixture")
            opts = panel.argparse.Namespace(engine="druse", jobs=1, omit_ions=[], timeout=20,
                                            dock_set="scoring=vina scoring=drusml1", poses=1)
            first = panel.protocol(opts, root)
            dest.write_bytes(b"new model")
            self.assertNotEqual(first["drusml1_sha256"], panel.protocol(opts, root)["drusml1_sha256"])
            opts.dock_set += " scoring=drusina"
            self.assertNotIn("drusml1_sha256", panel.protocol(opts, root))

    def test_alternation_resume_and_protocol(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            root = Path(folder)
            for path in ["vina", "Contents/MacOS/Druse", "Contents/Resources/default.metallib"]:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes(b"fixture")
            stack.enter_context(patch.multiple(panel, VINA=root / "vina", WORK=root))
            stack.enter_context(patch.dict(os.environ, DRUSE_APP=folder))
            stack.enter_context(patch("sys.argv", ["redock_panel", "--engine", "paired",
                                                   "--variant", "test", "--only", "aaaa,bbbb"]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            stack.enter_context(patch.object(panel, "prepare", lambda p: {"pdb": p, "input_sha256": p}))
            stack.enter_context(patch.object(panel, "prepare_vina", return_value={"pdbqt_sha256": "fixture"}))
            calls = []
            def simulate(engine, value):
                def dock(case, seed, *args):
                    calls.append((case["pdb"], seed, engine))
                    return value, 1
                return dock
            stack.enter_context(patch.object(panel, "dock_druse", simulate("D", [1.1])))
            stack.enter_context(patch.object(panel, "dock_vina", simulate("V", 1.2)))
            self.assertEqual(panel.main(), 0)
            self.assertEqual("".join(c[2] for c in calls), "DVVDVDDV")
            calls.clear()
            self.assertEqual(panel.main(), 0)
            self.assertEqual(calls, [])
            (root / "test-vina/aaaa-17.json").unlink()
            self.assertEqual(panel.main(), 0)
            self.assertEqual(calls, [("aaaa", 17, "D"), ("aaaa", 17, "V")])
            (root / "Contents/Resources/default.metallib").write_bytes(b"changed")
            with self.assertRaises(SystemExit):
                panel.main()

class InputIntegrityTests(unittest.TestCase):
    def test_drusml1_requires_the_requested_scorer_units_and_order(self):
        def pose(rank, energy, delta=None):
            mol = panel.Chem.MolFromSmiles("CO")
            for name, value in {"Rank": rank, "Scoring": "DrusML1", "Score": energy,
                                "Energy": energy, "Score_Unit": "kcal/mol"}.items():
                mol.SetProp(name, str(value))
            if delta is not None:
                mol.SetProp("Pose_Rank_Delta", str(delta))
            return mol

        mode = "scoring=drusml1 vina-ranking=site"
        panel.verify_site_order([pose(1, -3, 0), pose(2, -9, 0.1)], mode)
        for field, value in [("Scoring", "Vina"), ("Score_Unit", "pKi"), ("Score", "-4")]:
            invalid = pose(1, -3, 0)
            invalid.SetProp(field, value)
            with self.assertRaises(RuntimeError):
                panel.verify_site_order([invalid], mode)
        for settings, poses in [(mode, [pose(1, -3)]), (mode, [pose(1, "nan", 0)]),
                                (mode, [pose(1, -3, 0.1)])]:
            with self.assertRaises(RuntimeError):
                panel.verify_site_order(poses, settings)

    def test_site_order_requires_ranked_vina_output_even_with_one_pose(self):
        def pose(rank, delta):
            mol = panel.Chem.MolFromSmiles("CO")
            for name, value in {"Rank": rank, "Scoring": "Vina", "Energy": -5,
                                "Site_Rank_Delta": delta}.items():
                mol.SetProp(name, str(value))
            return mol

        mode = "vina-ranking=site"
        panel.verify_site_order([pose(1, 0), pose(2, 0), pose(3, 0.1)], mode)
        missing = pose(1, 0)
        missing.ClearProp("Site_Rank_Delta")
        panel.verify_site_order([missing], mode + " vina-ranking=energy")
        for invalid in ([missing], [pose(1, "nan")], [pose(1, 0.1)], [pose(2, 0)],
                        [pose(1, 0), pose(2, 0.2), pose(3, 0.1)]):
            with self.assertRaises(RuntimeError):
                panel.verify_site_order(invalid, "vina-ranking=energy " + mode)

    def test_removing_alkali_ions_is_explicit_and_does_not_mutate_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "protein.pdb"
            kept = "ATOM      1  CB  ALA A   1".ljust(76) + " C\n"
            original.write_text(kept + "HETATM    2 LI    LI     1".ljust(76) + "LI\n")
            case = {"receptor": original, "folder": root, "input_sha256": "source"}
            self.assertIs(panel.receptor_without_ions(case, {"NA"}), case)
            cleaned = panel.receptor_without_ions(case, {"LI"})
            self.assertEqual(cleaned["receptor"].read_text(), kept)
            self.assertEqual(cleaned["removed_ions"], 1)
            self.assertIn("HETATM", original.read_text())
            self.assertNotEqual(case["input_sha256"], cleaned["input_sha256"])

    def test_changed_pdbqt_does_not_overwrite_prior_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "variant" / "inputs"
            ligand = b"first"
            def build(case, path, timeout):
                (path / "receptor.pdbqt").write_bytes(b"receptor")
                (path / "input.pdbqt").write_bytes(ligand)
            with patch.object(panel, "build_pdbqt", build):
                saved = panel.prepare_vina({}, output, 1)
                self.assertEqual(saved, panel.prepare_vina({}, output, 1))
                ligand = b"changed"
                with self.assertRaisesRegex(ValueError, "conversion changed"):
                    panel.prepare_vina({}, output, 1)
                self.assertEqual(saved["ligand_qt"].read_bytes(), b"first")

    def test_duplicate_heavy_atom_serial_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.pdbqt"
            path.write_text("ATOM      1  C   LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 C\n" * 2)
            with self.assertRaisesRegex(ValueError, "duplicate heavy atom"):
                panel.pdbqt_atoms(path)
