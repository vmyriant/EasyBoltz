"""EasyBoltz — Desktop GUI for batch Boltz-2 protein-ligand co-folding and affinity prediction."""

__version__ = "1.0.0"
__author__ = "Vassilios Myrianthopoulos"
__copyright__ = "© 2026 Vassilios Myrianthopoulos, National and Kapodistrian University of Athens"

from .models import BatchJob, BoltzConfig, JobResult, LigandRecord, ProteinRecord
from .parsers import (
    RDKIT_AVAILABLE,
    check_3d_conformer,
    load_fasta_files,
    load_smiles_files,
    parse_fasta_text,
    parse_smiles_text,
    render_ligand_image,
)
from .results import export_results_csv, export_results_json, scan_boltz_outputs
from .runner import (
    BoltzBatchRunner,
    build_boltz_command,
    detect_environment,
    test_backend,
    windows_to_wsl_path,
)
from .yaml_generator import (
    build_job_matrix,
    export_run_scripts,
    render_boltz2_yaml,
    sanitize_id,
    write_batch_inputs,
    yaml_single_quote,
)

__all__ = [
    "__version__",
    "__author__",
    "__copyright__",
    "ProteinRecord",
    "LigandRecord",
    "BatchJob",
    "BoltzConfig",
    "JobResult",
    "RDKIT_AVAILABLE",
    "parse_fasta_text",
    "load_fasta_files",
    "parse_smiles_text",
    "load_smiles_files",
    "check_3d_conformer",
    "render_ligand_image",
    "sanitize_id",
    "yaml_single_quote",
    "build_job_matrix",
    "render_boltz2_yaml",
    "write_batch_inputs",
    "export_run_scripts",
    "windows_to_wsl_path",
    "detect_environment",
    "build_boltz_command",
    "test_backend",
    "BoltzBatchRunner",
    "scan_boltz_outputs",
    "export_results_csv",
    "export_results_json",
]
