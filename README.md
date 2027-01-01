# EasyBoltz

A lightweight desktop GUI for preparing, running, monitoring, and analyzing **batch Boltz-2** protein–ligand co-folding and binding affinity predictions from lists of **FASTA proteins** and **SMILES ligands**.

EasyBoltz is available both as a **Python script** (`.py`) and as a **standalone Windows executable** ([download the latest `.exe` here](https://github.com/vmyriant/EasyBoltz/releases/latest)).

<p align="center">
  <img src="./assets/icon.jpg" alt="Project banner" width="600" />
</p>

## Features

- **Flexible Input Parsing**:
  - Multi-record FASTA paste or file import (`.fasta`, `.fa`, `.faa`, `.fas`, `.txt`) with sequence validation and duplicate-name handling.
  - SMILES paste or file import (`.smi`, `.smiles`, `.csv`, `.tsv`, `.txt`) with automatic CSV/TSV column detection, optional **RDKit desalting** (largest fragment), canonicalization, molecular weight/formula calculation, **3D ETKDGv3 conformer pre-flight check**, and live **2D structure preview**.
- **Cartesian or Paired Batch Matrix**: Run **All × All** (every protein × every ligand) or **1-to-1 Paired**, generating collision-free job IDs safe for cross-platform paths.
- **Zero-PyYAML Boltz-2 v1 YAML Generator**: Pure-Python YAML 1.2 single-quoted serializer preserving SMILES cis/trans stereochemistry (`/` and `\`), optional `msa: empty`, pocket residue constraints, and `properties: [affinity: {binder: B}]`.
- **Multiple Execution Backends**:
  - `boltz` (local CLI executable on `PATH` or custom path)
  - `conda` (`conda run --no-capture-output -n <env> boltz predict ...`, automatically detecting installed Conda environments)
  - `uvx` (`uvx --python 3.11 --from boltz boltz predict ...`)
  - `wsl` (automatic Windows-to-WSL `/mnt/<drive>/...` path translation)
  - `custom` (any custom command prefix)
- **Batch Modes & Script Export**:
  - **Directory Batch** (single `boltz predict ./inputs` call so model weights load once) with live output polling.
  - **Per-Job Sequential** with resume/skip of completed jobs.
  - **Dry-Run & HPC Export**: Writes `batch_manifest.json`, `batch_manifest.csv`, `run_batch.ps1` (Windows), and `run_batch.sh` (Linux/WSL/HPC with relative paths).
- **Results Dashboard & Export**:
  - Parses both `confidence_*_model_0.json` and `affinity_*.json` from Boltz-2 output trees.
  - Computes derived potency metrics alongside raw outputs.
  - Search, minimum binder-probability filter, column sorting, CSV/JSON export, and quick open for structures/folders.
- **Project Save/Load**: Save and reload your FASTA list, SMILES list, and configuration as `.easyboltz.json` (also supports legacy `.boltzbatch.json` files).



## Python script

## Installation

```bash
git clone https://github.com/vmyriant/EasyBoltz.git
cd EasyBoltz

# Install dependencies (recommended: includes RDKit & Pillow for validation and 2D previews)
pip install -r requirements.txt

# Or install as an editable package with the optional chemistry extras
pip install -e ".[chemistry]"
```

## Quick Start

```bash
# Launch the GUI
python main.py

# Launch with example proteins (Ubiquitin, Lysozyme) and ligands (aspirin, ibuprofen, caffeine, imatinib mesylate)
python main.py --example

# Check environment diagnostics without opening a window
python main.py --check

# If installed via pip install -e .
easyboltz
```

On Windows, you can also double-click `launch_gui.bat`.

## Installing Boltz-2

EasyBoltz wraps the official **Boltz-2** CLI (`boltz`). If Boltz-2 is not yet installed in your active environment, the recommended approach is a dedicated Python 3.11 Conda environment (with CUDA GPU drivers when available):

```bash
conda create -n boltz2 python=3.11 -y
conda activate boltz2
pip install boltz
```

Then select the `conda` backend in the **Configuration** tab, confirm the environment name is `boltz2`, and click **Test Backend** (cold PyTorch/Boltz imports via Conda can take 15–45 seconds on Windows; EasyBoltz runs this check asynchronously so the UI stays responsive).

> **GPU VRAM Note:** Local Boltz-2 GPU inference typically requires at least **8–16 GB VRAM**. On machines without a large GPU, you can still use EasyBoltz to validate inputs, generate YAMLs, run in **CPU mode** (slow; `--no_kernels` is enabled automatically for CPU `boltz2` runs — try the `Fast / CPU` preset), or export `run_batch.sh` to execute on WSL, a Linux/HPC cluster, or a cloud GPU and then scan the downloaded output folder in **Tab 4 (Results & Export)**.

### Known Compatibility Notes

- **`--use_potentials` on CPU (Boltz-2 v2.2.1):** Enabling **Use Potentials** (`--use_potentials`) together with `--accelerator cpu` triggers an upstream PyTorch `RuntimeError` in `boltz/model/potentials/potentials.py:272`:
  `Index put requires the source and destination dtypes match, got Float for the destination and BFloat16 for the source.`
  Leave **Use Potentials** unchecked on CPU (the **Fast / CPU** preset disables it automatically, and EasyBoltz warns before starting a CPU run with it enabled). Only enable it for GPU runs.
- **Stale preprocessed inputs cache (`--override`):** Boltz-2 caches parsed YAMLs in `boltz_results_*/processed/` and reuses them even when `--override` is passed. When **Override Existing** is checked in EasyBoltz, it automatically clears `processed/` (preserving `msa/`) so YAML changes such as enabling binding affinity or pocket constraints take effect.

## Interpreting Boltz-2 Affinity Outputs

| Field | Meaning |
| --- | --- |
| `affinity_probability_binary` | Probability (0–1) that the ligand is a true binder vs. decoy. Primary metric for **hit discovery / virtual screening**. |
| `affinity_pred_value` | Predicted $\log_{10}(\text{IC}_{50})$ in **$\mu\text{M}$**. **Lower / more negative = stronger binding** (e.g. `-3` ≈ 1 nM, `0` ≈ 1 µM, `+2` ≈ 100 µM). |
| `predicted_ic50_uM` | $10^{\text{affinity\_pred\_value}}$ (µM). |
| `predicted_pic50` | $6 - \text{affinity\_pred\_value}$ (standard Molar pIC50 scale; higher = stronger). |
| `predicted_dg_kcal` | $(\text{affinity\_pred\_value} - 6) \times 1.364$ (approx. $\Delta G$ in kcal/mol at 298 K). |
| `confidence_score`, `ptm`, `iptm`, `ligand_iptm`, `complex_plddt` | Structural confidence metrics from `confidence_*_model_0.json`. |

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Acknowledgments

EasyBoltz provides a desktop workflow frontend for [Boltz-2](https://github.com/jwohlwend/boltz), the open-source biomolecular interaction model developed by researchers at MIT and Recursion. Please cite the Boltz-2 authors when publishing results generated with this tool.

## License

Copyright © 2026 Vassilios Myrianthopoulos, National and Kapodistrian University of Athens. Released under the [MIT License](LICENSE).
