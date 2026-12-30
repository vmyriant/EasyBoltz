"""Data models and configuration for EasyBoltz."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import os
from pathlib import Path
from typing import Any, Dict, Optional


def default_output_dir() -> str:
    """Return a sensible default batch output directory."""
    return str(Path.cwd() / "easyboltz_output")


@dataclass
class ProteinRecord:
    """Parsed protein sequence entry from FASTA input."""

    name: str
    header: str
    sequence: str
    msa_path: str = ""
    valid: bool = True
    warning: str = ""

    @property
    def length(self) -> int:
        return len(self.sequence)


@dataclass
class LigandRecord:
    """Parsed small-molecule ligand entry from SMILES input."""

    name: str
    original_smiles: str
    smiles: str
    valid: bool = True
    warning: str = ""
    mw: Optional[float] = None
    formula: str = ""
    heavy_atoms: Optional[int] = None
    has_salt: bool = False
    embed_3d_status: str = ""


@dataclass
class BatchJob:
    """A single protein-ligand co-folding / affinity prediction job."""

    job_id: str
    protein_name: str
    ligand_name: str
    sequence: str
    smiles: str
    yaml_path: str = ""
    status: str = "Pending"
    error: str = ""


@dataclass
class BoltzConfig:
    """All execution, backend, MSA, sampling, and affinity settings."""

    # Execution backend
    backend: str = "boltz"  # "boltz", "conda", "uvx", "wsl", "custom"
    executable_path: str = "boltz"
    conda_env: str = ""
    wsl_distro: str = ""
    wsl_command: str = "boltz"
    custom_prefix: str = ""

    # Batch settings
    output_dir: str = ""
    pairing_mode: str = "cartesian"  # "cartesian" | "paired"
    execution_mode: str = "directory"  # "directory" | "per_job"
    skip_existing: bool = True
    dry_run: bool = False

    # Model & MSA
    model: str = "boltz2"  # "boltz2" | "boltz1"
    msa_mode: str = "server"  # "server" | "empty" | "none"
    msa_server_url: str = ""

    # Affinity & constraints
    predict_affinity: bool = True
    affinity_mw_correction: bool = False
    pocket_residues: str = ""
    pocket_max_distance: float = 6.0

    # Hardware & sampling
    accelerator: str = "auto"  # "auto" | "gpu" | "cpu"
    devices: int = 1
    recycling_steps: int = 3
    sampling_steps: int = 200
    diffusion_samples: int = 1
    sampling_steps_affinity: int = 200
    diffusion_samples_affinity: int = 5
    output_format: str = "mmcif"  # "mmcif" | "pdb"
    use_potentials: bool = False
    no_kernels: bool = False
    override: bool = False
    cache_dir: str = ""
    extra_args: str = ""

    def __post_init__(self) -> None:
        if not self.output_dir:
            self.output_dir = str(Path(os.getcwd()) / "easyboltz_output")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BoltzConfig":
        """Deserialize configuration ignoring unknown keys."""
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        return cls(**filtered)


@dataclass
class JobResult:
    """Aggregated confidence and affinity metrics for a completed Boltz-2 job."""

    job_id: str
    protein_name: str = ""
    ligand_name: str = ""
    smiles: str = ""
    confidence_score: Optional[float] = None
    ptm: Optional[float] = None
    iptm: Optional[float] = None
    ligand_iptm: Optional[float] = None
    protein_iptm: Optional[float] = None
    complex_plddt: Optional[float] = None
    complex_iplddt: Optional[float] = None
    complex_pde: Optional[float] = None
    complex_ipde: Optional[float] = None
    affinity_pred_value: Optional[float] = None
    affinity_probability_binary: Optional[float] = None
    predicted_ic50_uM: Optional[float] = None
    predicted_pic50: Optional[float] = None
    predicted_dg_kcal: Optional[float] = None
    structure_path: str = ""
    result_dir: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
