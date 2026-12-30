"""Pure-Python Boltz-2 YAML generator, job matrix builder, manifest writer, and script exporter."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import shlex
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from .models import BatchJob, BoltzConfig, LigandRecord, ProteinRecord


def sanitize_id(raw: str, max_len: int = 36) -> str:
    """Convert an arbitrary FASTA/SMILES name into a safe filesystem job ID component."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    if not cleaned:
        cleaned = "item"
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._-") or "item"
    return cleaned


def yaml_single_quote(value: str) -> str:
    """Return a YAML 1.2 single-quoted scalar preserving backslashes literally.

    In YAML single-quoted strings, `\\` is literal (vital for SMILES cis/trans
    slashes `/` and `\\`), and only `'` is escaped by doubling it (`''`).
    """
    return "'" + value.replace("'", "''") + "'"


def _parse_pocket_residues(raw: str) -> List[int]:
    """Parse comma- or whitespace-separated 1-based positive residue indices."""
    tokens = [t.strip() for t in re.split(r"[,;\s]+", raw.strip()) if t.strip()]
    residues: List[int] = []
    seen: Set[int] = set()
    for tok in tokens:
        # Allow optional "A:" prefix
        if ":" in tok:
            tok = tok.split(":", 1)[1].strip()
        try:
            idx = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid pocket residue number: '{tok}'") from exc
        if idx < 1:
            raise ValueError(f"Pocket residue indices must be 1-based positive integers, got {idx}")
        if idx not in seen:
            seen.add(idx)
            residues.append(idx)
    return residues


def build_job_matrix(
    proteins: Sequence[ProteinRecord],
    ligands: Sequence[LigandRecord],
    pairing_mode: str = "cartesian",
) -> List[BatchJob]:
    """Build deterministic, collision-free BatchJob entries from valid proteins & ligands."""
    valid_prots = [p for p in proteins if p.valid and p.sequence]
    valid_ligs = [l for l in ligands if l.valid and l.smiles]

    pairs: List[Tuple[ProteinRecord, LigandRecord]]
    if pairing_mode == "paired":
        pairs = list(zip(valid_prots, valid_ligs))
    else:
        pairs = [(p, l) for p in valid_prots for l in valid_ligs]

    jobs: List[BatchJob] = []
    used_ids: Set[str] = set()

    for prot, lig in pairs:
        safe_p = sanitize_id(prot.name)
        safe_l = sanitize_id(lig.name)
        base_id = f"{safe_p}__{safe_l}"
        truncated = (len(prot.name.strip()) > 36) or (len(lig.name.strip()) > 36)

        if truncated or base_id in used_ids:
            digest = hashlib.sha1(f"{prot.name}\0{lig.name}".encode("utf-8")).hexdigest()[:6]
            job_id = f"{base_id}_{digest}"
            counter = 2
            while job_id in used_ids:
                job_id = f"{base_id}_{digest}_{counter}"
                counter += 1
        else:
            job_id = base_id

        used_ids.add(job_id)
        jobs.append(
            BatchJob(
                job_id=job_id,
                protein_name=prot.name,
                ligand_name=lig.name,
                sequence=prot.sequence,
                smiles=lig.smiles,
            )
        )

    return jobs


def render_boltz2_yaml(
    sequence: str,
    smiles: str,
    config: BoltzConfig,
    protein_msa_path: str = "",
) -> str:
    """Serialize a Boltz-2 v1 protein-ligand YAML input without requiring PyYAML."""
    lines: List[str] = [
        "version: 1",
        "sequences:",
        "  - protein:",
        "      id: A",
        f"      sequence: {sequence}",
    ]
    if config.msa_mode == "empty":
        lines.append("      msa: empty")
    elif config.msa_mode == "none" and protein_msa_path.strip():
        lines.append(f"      msa: {yaml_single_quote(protein_msa_path.strip())}")

    lines.extend(
        [
            "  - ligand:",
            "      id: B",
            f"      smiles: {yaml_single_quote(smiles)}",
        ]
    )

    if config.pocket_residues.strip():
        residues = _parse_pocket_residues(config.pocket_residues)
        if residues:
            lines.extend(
                [
                    "constraints:",
                    "  - pocket:",
                    "      binder: B",
                    "      contacts:",
                ]
            )
            for res in residues:
                lines.append(f"        - [ A, {res} ]")
            lines.append(f"      max_distance: {float(config.pocket_max_distance):.1f}")

    if config.predict_affinity and config.model == "boltz2":
        lines.extend(
            [
                "properties:",
                "  - affinity:",
                "      binder: B",
            ]
        )

    return "\n".join(lines) + "\n"


def write_batch_inputs(
    jobs: List[BatchJob],
    config: BoltzConfig,
    proteins_by_name: Optional[Dict[str, ProteinRecord]] = None,
) -> Tuple[Path, Path, Path]:
    """Write all per-job YAML files plus batch_manifest.json and batch_manifest.csv."""
    out_dir = Path(config.output_dir)
    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale YAML inputs from previous batches so Directory Batch mode
    # only predicts the jobs currently in the queue.
    expected_names = {f"{job.job_id}.yaml" for job in jobs}
    for existing_yaml in inputs_dir.glob("*.yaml"):
        if existing_yaml.name not in expected_names:
            existing_yaml.unlink()

    manifest_rows: List[Dict[str, object]] = []
    for job in jobs:
        msa_path = ""
        if proteins_by_name and job.protein_name in proteins_by_name:
            msa_path = proteins_by_name[job.protein_name].msa_path
        yaml_text = render_boltz2_yaml(job.sequence, job.smiles, config, protein_msa_path=msa_path)
        yaml_file = inputs_dir / f"{job.job_id}.yaml"
        yaml_file.write_text(yaml_text, encoding="utf-8", newline="\n")
        job.yaml_path = str(yaml_file)

        manifest_rows.append(
            {
                "job_id": job.job_id,
                "protein_name": job.protein_name,
                "seq_length": len(job.sequence),
                "ligand_name": job.ligand_name,
                "smiles": job.smiles,
                "yaml_path": str(yaml_file),
                "model": config.model,
                "predict_affinity": bool(config.predict_affinity and config.model == "boltz2"),
                "msa_mode": config.msa_mode,
            }
        )

    manifest_json = out_dir / "batch_manifest.json"
    manifest_json.write_text(
        json.dumps(
            {
                "config": config.to_dict(),
                "total_jobs": len(jobs),
                "jobs": manifest_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest_csv = out_dir / "batch_manifest.csv"
    fieldnames = [
        "job_id",
        "protein_name",
        "seq_length",
        "ligand_name",
        "smiles",
        "yaml_path",
        "model",
        "predict_affinity",
        "msa_mode",
    ]
    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    return inputs_dir, manifest_json, manifest_csv


def _ps_quote(arg: str) -> str:
    """Safely quote a single argument for PowerShell."""
    if not arg:
        return "''"
    if re.fullmatch(r"[A-Za-z0-9_./:=+-]+", arg):
        return arg
    return "'" + arg.replace("'", "''") + "'"


def export_run_scripts(
    output_dir: Path,
    inputs_dir: Path,
    config: BoltzConfig,
    command_builder: Callable[[str, BoltzConfig], List[str]],
) -> Tuple[Path, Path]:
    """Export standalone PowerShell (.ps1) and Bash/HPC (.sh) scripts for running the batch."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd_args = command_builder(str(inputs_dir), config)

    # PowerShell script
    ps_cmd = " ".join(_ps_quote(a) for a in cmd_args)
    ps_lines = [
        "# Generated by EasyBoltz",
        "# Executes all Boltz-2 YAML files in the inputs directory.",
        "$ErrorActionPreference = 'Stop'",
        f"Write-Host {_ps_quote(f'Starting Boltz-2 batch from {inputs_dir}')}",
        f"& {ps_cmd}",
        "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }",
        "Write-Host 'Batch complete!'",
        "",
    ]
    ps_path = output_dir / "run_batch.ps1"
    ps_path.write_text("\n".join(ps_lines), encoding="utf-8")

    # Bash / WSL / HPC script (portable relative paths + LF endings)
    hpc_flags: List[str] = [
        "--out_dir",
        ".",
        "--model",
        config.model,
        "--devices",
        str(int(config.devices)),
        "--recycling_steps",
        str(int(config.recycling_steps)),
        "--sampling_steps",
        str(max(2, int(config.sampling_steps))),
        "--diffusion_samples",
        str(int(config.diffusion_samples)),
        "--output_format",
        config.output_format,
    ]
    if config.accelerator in ("gpu", "cpu"):
        hpc_flags.extend(["--accelerator", config.accelerator])
    else:
        hpc_flags.extend(["--accelerator", "gpu"])
    if config.model == "boltz2" and config.predict_affinity:
        hpc_flags.extend(
            [
                "--sampling_steps_affinity",
                str(max(2, int(config.sampling_steps_affinity))),
                "--diffusion_samples_affinity",
                str(int(config.diffusion_samples_affinity)),
            ]
        )
        if config.affinity_mw_correction:
            hpc_flags.append("--affinity_mw_correction")
    if config.msa_mode == "server":
        hpc_flags.append("--use_msa_server")
        if config.msa_server_url.strip():
            hpc_flags.extend(["--msa_server_url", config.msa_server_url.strip()])
    if config.use_potentials:
        hpc_flags.append("--use_potentials")
    if config.no_kernels:
        hpc_flags.append("--no_kernels")
    if config.override:
        hpc_flags.append("--override")
    if config.extra_args.strip():
        hpc_flags.extend(shlex.split(config.extra_args.strip()))

    sh_cmd = " ".join(shlex.quote(a) for a in ["boltz", "predict", "./inputs", *hpc_flags])
    sh_lines = [
        "#!/usr/bin/env bash",
        "# Generated by EasyBoltz",
        "# Copy this folder (including ./inputs) to a Linux GPU machine, WSL, or HPC cluster.",
        "set -euo pipefail",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'cd "$SCRIPT_DIR"',
        'echo "Starting Boltz-2 batch in $SCRIPT_DIR"',
        sh_cmd,
        'echo "Batch complete!"',
        "",
    ]
    sh_path = output_dir / "run_batch.sh"
    sh_path.write_text("\n".join(sh_lines), encoding="utf-8", newline="\n")

    return ps_path, sh_path
