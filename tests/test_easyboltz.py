"""Automated test suite for EasyBoltz."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from easyboltz import (
    BoltzConfig,
    RDKIT_AVAILABLE,
    build_boltz_command,
    build_job_matrix,
    check_3d_conformer,
    export_results_csv,
    export_results_json,
    export_run_scripts,
    parse_fasta_text,
    parse_smiles_text,
    render_boltz2_yaml,
    render_ligand_image,
    sanitize_id,
    scan_boltz_outputs,
    windows_to_wsl_path,
    write_batch_inputs,
    yaml_single_quote,
)


class TestFastaParser(unittest.TestCase):
    def test_multiline_and_duplicates_and_invalid(self) -> None:
        raw = """
>sp|P1|TEST Protein one
mqifvktltg
ktitleveps*

>sp|P1|TEST duplicate header
ACDEFGHIKLMNPQRSTVWY

>ambig_seq
ACDEFXBZ

>bad_seq
ACDEF123!

>empty_seq
"""
        recs = parse_fasta_text(raw)
        self.assertEqual(len(recs), 5)
        self.assertEqual(recs[0].name, "sp|P1|TEST")
        self.assertEqual(recs[0].sequence, "MQIFVKTLTGKTITLEVEPS")
        self.assertTrue(recs[0].valid)

        self.assertEqual(recs[1].name, "sp|P1|TEST_2")
        self.assertTrue(recs[1].valid)

        self.assertTrue(recs[2].valid)
        self.assertIn("Non-standard", recs[2].warning)

        self.assertFalse(recs[3].valid)
        self.assertIn("Invalid characters", recs[3].warning)

        self.assertFalse(recs[4].valid)
        self.assertIn("Empty", recs[4].warning)


class TestSmilesParser(unittest.TestCase):
    def test_smi_and_desalting_and_invalid(self) -> None:
        text = """# comment line
CC(=O)Oc1ccccc1C(=O)O\taspirin
Cn1cnc2c1c(=O)n(C)c(=O)n2C caffeine
CC(=O)[O-].[Na+] acetate_salt
C(C bad_mol
"""
        recs = parse_smiles_text(text, desalt=True, canonicalize=True)
        self.assertEqual(len(recs), 4)
        self.assertEqual(recs[0].name, "aspirin")
        self.assertTrue(recs[0].valid)
        self.assertEqual(recs[1].name, "caffeine")
        self.assertTrue(recs[1].valid)

        self.assertTrue(recs[2].has_salt)
        self.assertIn("Desalted", recs[2].warning)
        self.assertNotIn(".", recs[2].smiles)

        self.assertFalse(recs[3].valid)

    def test_basic_validation_without_rdkit(self) -> None:
        with patch("easyboltz.parsers.RDKIT_AVAILABLE", False):
            recs = parse_smiles_text("CC(=O)[O-] acetate\nC(C bad_mol\n")

        self.assertTrue(recs[0].valid)
        self.assertFalse(recs[1].valid)
        self.assertEqual(recs[1].warning, "Unbalanced parentheses")

    @unittest.skipUnless(RDKIT_AVAILABLE, "RDKit not installed")
    def test_rdkit_rejects_invalid_smiles(self) -> None:
        recs = parse_smiles_text("NOT_A_SMILES bad_mol\n")
        self.assertFalse(recs[0].valid)
        self.assertEqual(recs[0].warning, "Invalid SMILES")

    def test_csv_with_swapped_headers_and_bare_smiles(self) -> None:
        csv_text = "compound_id,canonical_smiles\nmolA,CCO\nmolB,c1ccccc1\n"
        recs = parse_smiles_text(csv_text, source_ext=".csv")
        self.assertEqual([r.name for r in recs], ["molA", "molB"])
        self.assertTrue(all(r.valid for r in recs))

        bare = "CCO\nCC(=O)O\n"
        bare_recs = parse_smiles_text(bare)
        self.assertEqual([r.name for r in bare_recs], ["lig_001", "lig_002"])

    @unittest.skipUnless(RDKIT_AVAILABLE, "RDKit not installed")
    def test_rdkit_3d_and_2d_preview(self) -> None:
        ok, msg = check_3d_conformer("CC(=O)Oc1ccccc1C(=O)O")
        self.assertTrue(ok, msg)
        img = render_ligand_image("CC(=O)Oc1ccccc1C(=O)O", size=(160, 120))
        self.assertIsNotNone(img)
        self.assertEqual(img.size, (160, 120))


class TestYamlAndScripts(unittest.TestCase):
    def test_yaml_quoting_and_blocks(self) -> None:
        # Backslash, forward slash, single quote, hash, @, brackets
        smi = r"C/C=C\C#[N+]1@'test"
        quoted = yaml_single_quote(smi)
        self.assertEqual(quoted, "'C/C=C\\C#[N+]1@''test'")

        cfg = BoltzConfig(
            model="boltz2",
            msa_mode="empty",
            predict_affinity=True,
            pocket_residues="42, 43, 67",
            pocket_max_distance=5.5,
        )
        y = render_boltz2_yaml("ACDEFGHIKL", smi, cfg)
        self.assertIn("version: 1", y)
        self.assertIn("msa: empty", y)
        self.assertIn(f"smiles: {quoted}", y)
        self.assertIn("- [ A, 42 ]", y)
        self.assertIn("- [ A, 67 ]", y)
        self.assertIn("max_distance: 5.5", y)
        self.assertIn("properties:", y)
        self.assertIn("- affinity:", y)
        self.assertIn("binder: B", y)

    def test_job_matrix_cartesian_paired_and_uniqueness(self) -> None:
        prots = parse_fasta_text(
            f">{'A'*50}_one\nACDEFG\n>{'A'*50}_two\nGHIKLM\n"
        )
        ligs = parse_smiles_text("CCO\tlig1\nCCC\tlig2\nCCCC\tlig3\n")
        cart = build_job_matrix(prots, ligs, pairing_mode="cartesian")
        self.assertEqual(len(cart), 6)
        self.assertEqual(len({j.job_id for j in cart}), 6)
        self.assertTrue(all(len(sanitize_id(j.job_id, 120)) > 0 for j in cart))

        paired = build_job_matrix(prots, ligs, pairing_mode="paired")
        self.assertEqual(len(paired), 2)

    def test_write_inputs_and_scripts(self) -> None:
        prots = parse_fasta_text(">protA\nACDEFGHIKL\n")
        ligs = parse_smiles_text("CC(=O)Oc1ccccc1C(=O)O\taspirin\n")
        jobs = build_job_matrix(prots, ligs)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = BoltzConfig(output_dir=tmp, msa_mode="server", predict_affinity=True)
            inputs_dir, m_json, m_csv = write_batch_inputs(jobs, cfg)
            self.assertTrue((inputs_dir / f"{jobs[0].job_id}.yaml").is_file())
            self.assertTrue(m_json.is_file())
            self.assertTrue(m_csv.is_file())

            ps_path, sh_path = export_run_scripts(Path(tmp), inputs_dir, cfg, build_boltz_command)
            self.assertTrue(ps_path.is_file())
            self.assertTrue(sh_path.is_file())
            sh_text = sh_path.read_text(encoding="utf-8")
            self.assertTrue(sh_text.startswith("#!/usr/bin/env bash"))
            self.assertNotIn("\r\n", sh_path.read_bytes().decode("utf-8"))
            self.assertIn("boltz predict ./inputs", sh_text)

    def test_write_batch_inputs_prunes_stale_yamls(self) -> None:
        prots = parse_fasta_text(">protA\nACDEFGHIKL\n")
        ligs = parse_smiles_text("CCO\tethanol\n")
        jobs = build_job_matrix(prots, ligs)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = BoltzConfig(output_dir=tmp, msa_mode="empty", predict_affinity=False)
            inputs_dir = Path(tmp) / "inputs"
            inputs_dir.mkdir(parents=True)
            stale = inputs_dir / "old_job.yaml"
            stale.write_text("version: 1\n", encoding="utf-8")

            out_inputs, _m_json, _m_csv = write_batch_inputs(jobs, cfg)
            self.assertFalse(stale.exists())
            self.assertEqual([p.name for p in out_inputs.glob("*.yaml")], [f"{jobs[0].job_id}.yaml"])


class TestRunnerCommands(unittest.TestCase):
    def test_all_backends_and_wsl_translation(self) -> None:
        self.assertEqual(windows_to_wsl_path(r"C:\Users\Alice\out"), "/mnt/c/Users/Alice/out")
        self.assertEqual(windows_to_wsl_path("/home/alice/out"), "/home/alice/out")

        base = dict(
            output_dir=r"C:\work\out",
            model="boltz2",
            accelerator="gpu",
            msa_mode="server",
            predict_affinity=True,
            affinity_mw_correction=True,
            use_potentials=True,
            no_kernels=True,
            override=True,
            cache_dir=r"C:\boltz_cache",
            extra_args="--num_workers 2",
        )

        c_boltz = build_boltz_command(r"C:\work\in", BoltzConfig(backend="boltz", executable_path="boltz", **base))
        self.assertEqual(c_boltz[:3], ["boltz", "predict", r"C:\work\in"])
        self.assertIn("--use_msa_server", c_boltz)
        self.assertIn("--affinity_mw_correction", c_boltz)
        self.assertIn("--use_potentials", c_boltz)
        self.assertIn("--num_workers", c_boltz)

        c_conda = build_boltz_command(r"C:\work\in", BoltzConfig(backend="conda", conda_env="boltz2", **base))
        self.assertIn("-n", c_conda)
        self.assertIn("boltz2", c_conda)
        self.assertIn("predict", c_conda)

        c_uvx = build_boltz_command(r"C:\work\in", BoltzConfig(backend="uvx", **base))
        self.assertEqual(c_uvx[:5], ["uvx", "--python", "3.11", "--from", "boltz"])

        c_wsl = build_boltz_command(
            r"C:\work\in",
            BoltzConfig(backend="wsl", wsl_distro="Ubuntu", wsl_command="boltz", **base),
        )
        self.assertEqual(c_wsl[:4], ["wsl", "-d", "Ubuntu", "boltz"])
        self.assertIn("/mnt/c/work/in", c_wsl)
        self.assertIn("/mnt/c/work/out", c_wsl)
        self.assertIn("/mnt/c/boltz_cache", c_wsl)

        c_custom = build_boltz_command(
            r"C:\work\in", BoltzConfig(backend="custom", custom_prefix="python -m boltz.main", **base)
        )
        self.assertEqual(c_custom[:4], ["python", "-m", "boltz.main", "predict"])

    def test_prefer_conda_exe_over_bat(self) -> None:
        from easyboltz.runner import _prefer_conda_exe

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "miniconda3"
            bat = root / "condabin" / "conda.BAT"
            exe = root / "Scripts" / "conda.exe"
            bat.parent.mkdir(parents=True)
            bat.write_text("@echo off\n", encoding="utf-8")

            # Without conda.exe present, returns original path
            self.assertEqual(_prefer_conda_exe(str(bat)), str(bat))

            # With conda.exe present, prefers Scripts/conda.exe
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"")
            self.assertEqual(_prefer_conda_exe(str(bat)), str(exe))

    def test_cpu_boltz2_auto_enables_no_kernels(self) -> None:
        cmd = build_boltz_command(
            r"C:\work\in",
            BoltzConfig(
                backend="boltz",
                model="boltz2",
                accelerator="cpu",
                no_kernels=False,
                output_dir=r"C:\work\out",
            ),
        )
        self.assertIn("--no_kernels", cmd)

    def test_backend_default_timeout_and_empty_conda_env(self) -> None:
        from easyboltz.runner import test_backend

        default_timeout = inspect.signature(test_backend).parameters["timeout"].default
        self.assertGreaterEqual(default_timeout, 60)

        ok, msg = test_backend(BoltzConfig(backend="conda", conda_env=""))
        self.assertFalse(ok)
        self.assertIn("Conda Env Name", msg)

    def test_clear_processed_cache_preserves_msa(self) -> None:
        from easyboltz.runner import _clear_processed_cache

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "boltz_results_inputs"
            processed = root / "processed"
            msa = root / "msa"
            processed.mkdir(parents=True)
            msa.mkdir(parents=True)
            (processed / "manifest.json").write_text("{}", encoding="utf-8")
            msa_file = msa / "test.csv"
            msa_file.write_text("a,b\n", encoding="utf-8")

            self.assertTrue(_clear_processed_cache(tmp, "inputs"))
            self.assertFalse(processed.exists())
            self.assertTrue(msa_file.exists())
            self.assertFalse(_clear_processed_cache(tmp, "inputs"))

    def test_result_freshness_respects_override_mtime(self) -> None:
        import os
        import time
        from easyboltz.models import JobResult
        from easyboltz.runner import _result_freshness

        with tempfile.TemporaryDirectory() as tmp:
            jdir = Path(tmp) / "job1"
            jdir.mkdir(parents=True)
            conf = jdir / "confidence_job1_model_0.json"
            conf.write_text("{}", encoding="utf-8")
            now = time.time()
            os.utime(conf, (now - 60.0, now - 60.0))

            res = JobResult(job_id="job1", result_dir=str(jdir))
            # Stale file ignored when min_mtime is set
            self.assertEqual(_result_freshness(res, min_mtime=now - 1.0), (False, False))
            # Accepted when min_mtime is None
            self.assertEqual(_result_freshness(res, min_mtime=None), (True, False))

            # Fresh confidence file detected; affinity still pending
            os.utime(conf, (now, now))
            self.assertEqual(_result_freshness(res, min_mtime=now - 1.0), (True, False))

            # Fresh affinity file completes both
            aff = jdir / "affinity_job1.json"
            aff.write_text("{}", encoding="utf-8")
            self.assertEqual(_result_freshness(res, min_mtime=now - 1.0), (True, True))

    def test_classify_final_job_status_affinity_failure(self) -> None:
        from easyboltz.runner import _classify_final_job_status

        self.assertEqual(_classify_final_job_status(True, True, True, 0, False), ("Done", ""))
        self.assertEqual(_classify_final_job_status(True, False, False, 0, False), ("Done", ""))
        self.assertEqual(
            _classify_final_job_status(True, False, True, 1, False),
            ("Failed", "Affinity failed (exit code 1)"),
        )
        self.assertEqual(
            _classify_final_job_status(True, False, True, 0, False),
            ("Failed", "Affinity output missing"),
        )
        self.assertEqual(
            _classify_final_job_status(False, False, True, 1, False),
            ("Failed", "No output (exit code 1)"),
        )
        self.assertEqual(
            _classify_final_job_status(True, False, True, 1, True),
            ("Cancelled", "Stopped by user"),
        )

    def test_sampling_steps_clamped_to_minimum_two(self) -> None:
        cmd = build_boltz_command(
            r"C:\work\in",
            BoltzConfig(
                sampling_steps=1,
                sampling_steps_affinity=1,
                predict_affinity=True,
                output_dir=r"C:\work\out",
            ),
        )
        self.assertEqual(cmd[cmd.index("--sampling_steps") + 1], "2")
        self.assertEqual(cmd[cmd.index("--sampling_steps_affinity") + 1], "2")


class TestResultsAndExport(unittest.TestCase):
    def test_scan_both_layouts_and_conversions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Layout 1: boltz_results_inputs/predictions/<job_id>
            d1 = root / "boltz_results_inputs" / "predictions" / "protA__lig1"
            d1.mkdir(parents=True)
            (d1 / "confidence_protA__lig1_model_0.json").write_text(
                json.dumps(
                    {
                        "confidence_score": 0.91,
                        "ptm": 0.88,
                        "iptm": 0.85,
                        "ligand_iptm": 0.82,
                        "complex_plddt": 0.93,
                    }
                ),
                encoding="utf-8",
            )
            (d1 / "affinity_protA__lig1.json").write_text(
                json.dumps(
                    {
                        "affinity_pred_value": -3.0,
                        "affinity_probability_binary": 0.94,
                    }
                ),
                encoding="utf-8",
            )
            (d1 / "protA__lig1_model_0.cif").write_text("data_test\n", encoding="utf-8")

            # Layout 2: boltz_results_<job_id>/predictions/<job_id>
            d2 = root / "boltz_results_protB__lig2" / "predictions" / "protB__lig2"
            d2.mkdir(parents=True)
            (d2 / "confidence_protB__lig2_model_0.json").write_text(
                json.dumps({"confidence_score": 0.72, "iptm": 0.65}),
                encoding="utf-8",
            )

            results = scan_boltz_outputs(str(root))
            self.assertEqual(len(results), 2)
            r1 = results[0]
            self.assertEqual(r1.job_id, "protA__lig1")
            self.assertAlmostEqual(r1.predicted_ic50_uM, 0.001, places=9)
            self.assertAlmostEqual(r1.predicted_pic50, 9.0, places=6)
            self.assertAlmostEqual(r1.predicted_dg_kcal, -12.276, places=6)
            self.assertAlmostEqual(r1.affinity_probability_binary, 0.94, places=6)
            self.assertTrue(r1.structure_path.endswith(".cif"))

            csv_p = export_results_csv(results, str(root / "out.csv"))
            json_p = export_results_json(results, str(root / "out.json"))
            self.assertTrue(csv_p.is_file())
            self.assertTrue(json_p.is_file())
            parsed_json = json.loads(json_p.read_text(encoding="utf-8"))
            self.assertEqual(parsed_json["count"], 2)


class TestGuiSmoke(unittest.TestCase):
    def test_headless_gui_workflow(self) -> None:
        import tkinter as tk
        from easyboltz.app import EasyBoltzApp

        try:
            app = EasyBoltzApp(load_example=False)
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        app.withdraw()
        try:
            from easyboltz import __copyright__
            from easyboltz.app import HELP_TEXT

            self.assertEqual(app.lbl_copyright.cget("text"), __copyright__)
            self.assertIn("use_potentials", HELP_TEXT)
            self.assertIn("BFloat16", HELP_TEXT)
            app.var_use_potentials.set(True)
            app._preset_fast_cpu()
            self.assertFalse(app.var_use_potentials.get())
            self.assertTrue(app.var_no_kernels.get())
            app._load_example_fasta()
            app._load_example_smiles()
            app.update_idletasks()
            self.assertEqual(len(app.proteins), 2)
            self.assertEqual(len(app.ligands), 4)
            self.assertEqual(len(app.jobs), 8)

            with tempfile.TemporaryDirectory() as tmp:
                app.var_output_dir.set(tmp)
                app.var_results_dir.set(tmp)
                inputs_dir = app._prepare_jobs_and_yamls()
                self.assertIsNotNone(inputs_dir)
                assert inputs_dir is not None
                yaml_files = list(inputs_dir.glob("*.yaml"))
                self.assertEqual(len(yaml_files), 8)

                # Populate mock Boltz-2 prediction output
                sample_id = app.jobs[0].job_id
                pdir = Path(tmp) / "boltz_results_inputs" / "predictions" / sample_id
                pdir.mkdir(parents=True)
                (pdir / f"confidence_{sample_id}_model_0.json").write_text(
                    json.dumps({"confidence_score": 0.87, "ptm": 0.84, "iptm": 0.81}),
                    encoding="utf-8",
                )
                (pdir / f"affinity_{sample_id}.json").write_text(
                    json.dumps({"affinity_pred_value": -1.5, "affinity_probability_binary": 0.89}),
                    encoding="utf-8",
                )
                app.refresh_results()
                app.update_idletasks()
                self.assertEqual(len(app.tree_results.get_children("")), 1)
                self.assertTrue(math.isclose(app.results[0].predicted_pic50 or 0.0, 7.5))

            # Removing rows from the lower tables should sync the upper textboxes
            removed_prot = app.proteins[0].name
            app.tree_proteins.selection_set("0")
            app._remove_selected_protein()
            self.assertEqual(len(app.proteins), 1)
            self.assertNotIn(removed_prot, app.txt_fasta.get("1.0", "end"))
            app.parse_proteins_now()
            self.assertEqual(len(app.proteins), 1)

            removed_lig = app.ligands[0].name
            app.tree_ligands.selection_set("0")
            app._remove_selected_ligand()
            self.assertEqual(len(app.ligands), 3)
            self.assertNotIn(removed_lig, app.txt_smiles.get("1.0", "end"))
            app.parse_ligands_now()
            self.assertEqual(len(app.ligands), 3)
        finally:
            app.destroy()


if __name__ == "__main__":
    unittest.main()
