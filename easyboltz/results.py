"""Boltz-2 output scanner, affinity metric converter, and CSV/JSON exporter."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .models import JobResult


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_manifest_map(output_dir: Path, manifest_path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    path = Path(manifest_path) if manifest_path else output_dir / "batch_manifest.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        jobs = data.get("jobs", [])
        return {str(j["job_id"]): j for j in jobs if "job_id" in j}
    except Exception:
        return {}


def _find_prediction_dirs(output_dir: Path) -> List[Path]:
    """Locate all `predictions/<job_id>/` directories under output_dir."""
    if not output_dir.exists():
        return []
    pred_job_dirs: List[Path] = []
    seen_resolved: set[Path] = set()

    for predictions_root in output_dir.rglob("predictions"):
        if not predictions_root.is_dir():
            continue
        for child in sorted(predictions_root.iterdir()):
            if child.is_dir():
                resolved = child.resolve()
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    pred_job_dirs.append(child)
    return pred_job_dirs


def _find_first(job_dir: Path, preferred: str, fallback_glob: str) -> Optional[Path]:
    p = job_dir / preferred
    if p.is_file():
        return p
    matches = sorted(job_dir.glob(fallback_glob))
    return matches[0] if matches else None


def _parse_job_dir(job_dir: Path, manifest_info: Optional[Dict[str, Any]] = None) -> Optional[JobResult]:
    job_id = job_dir.name

    conf_file = _find_first(job_dir, f"confidence_{job_id}_model_0.json", "confidence_*_model_0.json")
    if conf_file is None:
        conf_file = _find_first(job_dir, f"confidence_{job_id}.json", "confidence_*.json")

    aff_file = _find_first(job_dir, f"affinity_{job_id}.json", "affinity_*.json")

    struct_file = _find_first(job_dir, f"{job_id}_model_0.cif", "*_model_0.cif")
    if struct_file is None:
        struct_file = _find_first(job_dir, f"{job_id}_model_0.pdb", "*_model_0.pdb")
    if struct_file is None:
        cifs = sorted(job_dir.glob("*.cif")) + sorted(job_dir.glob("*.pdb"))
        struct_file = cifs[0] if cifs else None

    if conf_file is None and aff_file is None and struct_file is None:
        return None

    conf: Dict[str, Any] = {}
    if conf_file is not None:
        try:
            conf = json.loads(conf_file.read_text(encoding="utf-8"))
        except Exception:
            conf = {}

    aff: Dict[str, Any] = {}
    if aff_file is not None:
        try:
            aff = json.loads(aff_file.read_text(encoding="utf-8"))
        except Exception:
            aff = {}

    aff_val = _safe_float(aff.get("affinity_pred_value"))
    aff_prob = _safe_float(aff.get("affinity_probability_binary"))

    pred_ic50_uM: Optional[float] = None
    pred_pic50: Optional[float] = None
    pred_dg_kcal: Optional[float] = None
    if aff_val is not None:
        pred_ic50_uM = 10.0 ** aff_val
        pred_pic50 = 6.0 - aff_val
        pred_dg_kcal = (aff_val - 6.0) * 1.364

    protein_name = ""
    ligand_name = ""
    smiles = ""
    if manifest_info:
        protein_name = str(manifest_info.get("protein_name", ""))
        ligand_name = str(manifest_info.get("ligand_name", ""))
        smiles = str(manifest_info.get("smiles", ""))
    elif "__" in job_id:
        protein_name, ligand_name = job_id.split("__", 1)

    return JobResult(
        job_id=job_id,
        protein_name=protein_name,
        ligand_name=ligand_name,
        smiles=smiles,
        confidence_score=_safe_float(conf.get("confidence_score")),
        ptm=_safe_float(conf.get("ptm")),
        iptm=_safe_float(conf.get("iptm")),
        ligand_iptm=_safe_float(conf.get("ligand_iptm")),
        protein_iptm=_safe_float(conf.get("protein_iptm")),
        complex_plddt=_safe_float(conf.get("complex_plddt")),
        complex_iplddt=_safe_float(conf.get("complex_iplddt")),
        complex_pde=_safe_float(conf.get("complex_pde")),
        complex_ipde=_safe_float(conf.get("complex_ipde")),
        affinity_pred_value=aff_val,
        affinity_probability_binary=aff_prob,
        predicted_ic50_uM=pred_ic50_uM,
        predicted_pic50=pred_pic50,
        predicted_dg_kcal=pred_dg_kcal,
        structure_path=str(struct_file) if struct_file else "",
        result_dir=str(job_dir),
    )


def scan_boltz_outputs(output_dir: str, manifest_path: Optional[str] = None) -> List[JobResult]:
    """Recursively scan a Boltz-2 output directory for completed prediction metrics."""
    out_path = Path(output_dir)
    manifest_map = _load_manifest_map(out_path, manifest_path=manifest_path)

    results_by_id: Dict[str, JobResult] = {}
    for job_dir in _find_prediction_dirs(out_path):
        info = manifest_map.get(job_dir.name)
        res = _parse_job_dir(job_dir, manifest_info=info)
        if res is not None:
            results_by_id[res.job_id] = res

    return sorted(results_by_id.values(), key=lambda r: r.job_id)


CSV_COLUMNS = [
    "job_id",
    "protein_name",
    "ligand_name",
    "smiles",
    "confidence_score",
    "ptm",
    "iptm",
    "ligand_iptm",
    "protein_iptm",
    "complex_plddt",
    "complex_iplddt",
    "complex_pde",
    "complex_ipde",
    "affinity_pred_value",
    "affinity_probability_binary",
    "predicted_ic50_uM",
    "predicted_pic50",
    "predicted_dg_kcal",
    "structure_path",
    "result_dir",
]


def export_results_csv(results: Sequence[JobResult], csv_path: str) -> Path:
    """Export parsed Boltz-2 results to a UTF-8 CSV file."""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for res in results:
            row = res.to_dict()
            writer.writerow({col: row.get(col) for col in CSV_COLUMNS})
    return target


def export_results_json(results: Sequence[JobResult], json_path: str) -> Path:
    """Export parsed Boltz-2 results to a UTF-8 JSON file."""
    target = Path(json_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "count": len(results),
        "results": [r.to_dict() for r in results],
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target
