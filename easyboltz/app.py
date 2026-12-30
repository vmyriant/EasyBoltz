"""CustomTkinter desktop GUI for batch Boltz-2 protein-ligand calculations."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Sequence, Tuple

import customtkinter as ctk

from . import __copyright__, __version__
from .models import BatchJob, BoltzConfig, JobResult, LigandRecord, ProteinRecord
from .parsers import (
    PIL_AVAILABLE,
    RDKIT_AVAILABLE,
    check_3d_conformer,
    parse_fasta_text,
    parse_smiles_text,
    render_ligand_image,
)
from .results import export_results_csv, export_results_json, scan_boltz_outputs
from .runner import (
    BoltzBatchRunner,
    build_boltz_command,
    detect_environment,
    resolve_accelerator,
    test_backend,
)
from .yaml_generator import (
    build_job_matrix,
    export_run_scripts,
    render_boltz2_yaml,
    write_batch_inputs,
)

USER_CONFIG_PATH = Path.home() / ".easyboltz_config.json"

EXAMPLE_FASTA = """>sp|P62988|UBIQ_HUMAN Ubiquitin (76 aa)
MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
>sp|P00698|LYSC_CHICK Lysozyme C (mature, 129 aa)
KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL
"""

EXAMPLE_SMILES = """# Name optional; multi-fragment salts are desalted automatically when enabled
CC(=O)Oc1ccccc1C(=O)O\taspirin
CC(C)Cc1ccc(C(C)C(=O)O)cc1\tibuprofen
Cn1cnc2c1c(=O)n(C)c(=O)n2C\tcaffeine
Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1.CS(=O)(=O)O\timatinib_mesylate
"""

HELP_TEXT = """EasyBoltz — Help & Compatibility Notes
======================================

Workflow
--------
1. Inputs (FASTA & SMILES)
   Load or paste protein FASTA sequences and ligand SMILES/CSV/TSV lists.
   Choose All × All (Cartesian) or 1-to-1 Paired matrix mode.
2. Configuration
   Select your Boltz-2 backend (conda, boltz, uvx, wsl, custom), output
   directory, MSA mode, sampling presets, and affinity options.
3. Batch Queue & Run
   Generate YAMLs, export standalone .ps1/.sh run scripts, or run the batch
   directly with live console logs and progress tracking.
4. Results & Export
   Scan completed output folders to inspect confidence and affinity metrics,
   filter/sort complexes, open structures, and export CSV or JSON.

Known Compatibility Notes
-------------------------
• --use_potentials on CPU (Boltz-2 v2.2.1):
  Enabling 'Use Potentials' (--use_potentials) with --accelerator cpu triggers
  an upstream PyTorch RuntimeError in boltz/model/potentials/potentials.py:272:
    "Index put requires the source and destination dtypes match,
     got Float for the destination and BFloat16 for the source."
  Workaround: Leave 'Use Potentials' unchecked on CPU (the 'Fast / CPU' preset
  disables it automatically). Only enable it on GPU runs.

• CPU Kernels (--no_kernels):
  CUDA cuequivariance kernels are unavailable on CPU. EasyBoltz automatically
  passes --no_kernels when running boltz2 on CPU.

• GPU VRAM Requirements:
  Local Boltz-2 GPU inference typically requires ≥ 8–16 GB VRAM. On laptops or
  machines with less VRAM, use CPU mode for small tests or export run_batch.sh
  to execute on a Linux GPU workstation, HPC cluster, or cloud GPU.

• Conda Startup Time:
  On Windows, cold PyTorch/Boltz imports via `conda run` can take 15–45 seconds.
  EasyBoltz runs 'Test Backend' asynchronously so the GUI stays responsive.

• Stale Preprocessed Inputs Cache:
  Boltz-2 caches parsed YAMLs in `boltz_results_*/processed/` and reuses them
  even when `--override` is passed. Whenever 'Override Existing' is checked,
  EasyBoltz clears `processed/` (while keeping `msa/`) so YAML changes such as
  enabling binding affinity or pocket constraints take effect.

Affinity Metrics
----------------
• affinity_probability_binary  Probability (0–1) of being a true binder.
• affinity_pred_value          Predicted log10(IC50 in µM); lower = stronger.
• IC50 (µM)                    10^(affinity_pred_value).
• pIC50                        6 - affinity_pred_value; higher = stronger.
• ΔG (kcal/mol)                (affinity_pred_value - 6) × 1.364 (at 298 K).
"""


def _fmt_num(val: Optional[float], digits: int = 3) -> str:
    if val is None:
        return "—"
    if abs(val) >= 1000 or (0 < abs(val) < 0.001):
        return f"{val:.2e}"
    return f"{val:.{digits}f}"


def _open_path_in_os(path: str) -> None:
    target = Path(path)
    if not target.exists():
        messagebox.showwarning("Path Not Found", f"Does not exist:\n{target}")
        return
    try:
        if os.name == "nt":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            import subprocess
            subprocess.Popen(["open", str(target)])
        else:
            import subprocess
            subprocess.Popen(["xdg-open", str(target)])
    except Exception as exc:
        messagebox.showerror("Open Failed", str(exc))


class EasyBoltzApp(ctk.CTk):
    """Main desktop window for EasyBoltz."""

    def __init__(self, load_example: bool = False) -> None:
        super().__init__()
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        self.title(f"EasyBoltz v{__version__}")
        self.geometry("1280x840")
        self.minsize(1020, 680)

        self.config_obj = self._load_user_config()
        self.env_info: Dict[str, Any] = detect_environment()
        rec_conda_env = str(self.env_info.get("recommended_conda_env") or "")
        if not self.config_obj.conda_env:
            if rec_conda_env:
                self.config_obj.conda_env = rec_conda_env
            elif self.env_info.get("conda_envs"):
                boltz_envs = [e for e in self.env_info["conda_envs"] if "boltz" in e.lower()]
                if boltz_envs:
                    self.config_obj.conda_env = boltz_envs[0]
        if (
            self.config_obj.backend == "boltz"
            and not self.env_info.get("boltz_path")
            and self.env_info.get("conda_boltz_envs")
        ):
            self.config_obj.backend = "conda"
            if rec_conda_env:
                self.config_obj.conda_env = rec_conda_env

        self.proteins: List[ProteinRecord] = []
        self.ligands: List[LigandRecord] = []
        self.jobs: List[BatchJob] = []
        self.results: List[JobResult] = []
        self.results_by_id: Dict[str, JobResult] = {}

        self.runner: Optional[BoltzBatchRunner] = None
        self.event_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._ligand_preview_ctk: Optional[ctk.CTkImage] = None
        self._sort_state: Dict[str, Tuple[str, bool]] = {}
        self._help_window: Optional[ctk.CTkToplevel] = None

        self._init_tk_vars()
        self._configure_treeview_style()
        self._build_header()
        self._build_footer()
        self._build_tabs()
        self._populate_widgets_from_config()
        self._update_env_status_ui()

        if load_example:
            self._load_example_fasta()
            self._load_example_smiles()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(150, self._poll_events)

    # ------------------------------------------------------------------
    # State & Config Persistence
    # ------------------------------------------------------------------

    def _load_user_config(self) -> BoltzConfig:
        if USER_CONFIG_PATH.is_file():
            try:
                data = json.loads(USER_CONFIG_PATH.read_text(encoding="utf-8"))
                return BoltzConfig.from_dict(data)
            except Exception:
                pass
        return BoltzConfig()

    def _save_user_config(self) -> None:
        try:
            self._sync_config_from_widgets(show_errors=False)
            USER_CONFIG_PATH.write_text(
                json.dumps(self.config_obj.to_dict(), indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _init_tk_vars(self) -> None:
        c = self.config_obj
        self.var_desalt = tk.BooleanVar(value=True)
        self.var_canonicalize = tk.BooleanVar(value=False)
        self.var_pairing_mode = tk.StringVar(
            value="1-to-1 Paired" if c.pairing_mode == "paired" else "All × All (Cartesian)"
        )

        self.var_backend = tk.StringVar(value=c.backend)
        self.var_executable = tk.StringVar(value=c.executable_path)
        self.var_conda_env = tk.StringVar(value=c.conda_env)
        self.var_conda_bin_display = tk.StringVar(
            value=self.env_info.get("conda_path") or "(conda not found)"
        )
        self.var_wsl_distro = tk.StringVar(value=c.wsl_distro)
        self.var_wsl_cmd = tk.StringVar(value=c.wsl_command)
        self.var_custom_prefix = tk.StringVar(value=c.custom_prefix)

        self.var_output_dir = tk.StringVar(value=c.output_dir)
        self.var_exec_mode = tk.StringVar(
            value="Directory Batch (load model once)"
            if c.execution_mode == "directory"
            else "Per-Job Sequential"
        )
        self.var_skip_existing = tk.BooleanVar(value=c.skip_existing)
        self.var_dry_run = tk.BooleanVar(value=c.dry_run)

        self.var_model = tk.StringVar(value=c.model)
        self.var_msa_mode = tk.StringVar(value=c.msa_mode)
        self.var_msa_url = tk.StringVar(value=c.msa_server_url)
        self.var_predict_affinity = tk.BooleanVar(value=c.predict_affinity)
        self.var_mw_correction = tk.BooleanVar(value=c.affinity_mw_correction)
        self.var_pocket_residues = tk.StringVar(value=c.pocket_residues)
        self.var_pocket_dist = tk.StringVar(value=str(c.pocket_max_distance))

        self.var_accelerator = tk.StringVar(value=c.accelerator)
        self.var_devices = tk.StringVar(value=str(c.devices))
        self.var_recycling = tk.StringVar(value=str(c.recycling_steps))
        self.var_sampling = tk.StringVar(value=str(c.sampling_steps))
        self.var_diff_samples = tk.StringVar(value=str(c.diffusion_samples))
        self.var_aff_sampling = tk.StringVar(value=str(c.sampling_steps_affinity))
        self.var_aff_samples = tk.StringVar(value=str(c.diffusion_samples_affinity))
        self.var_output_format = tk.StringVar(value=c.output_format)
        self.var_use_potentials = tk.BooleanVar(value=c.use_potentials)
        self.var_no_kernels = tk.BooleanVar(value=c.no_kernels)
        self.var_override = tk.BooleanVar(value=c.override)
        self.var_cache_dir = tk.StringVar(value=c.cache_dir)
        self.var_extra_args = tk.StringVar(value=c.extra_args)

        self.var_autoscroll = tk.BooleanVar(value=True)
        self.var_search = tk.StringVar(value="")
        self.var_min_prob = tk.StringVar(value="")
        self.var_results_dir = tk.StringVar(value=c.output_dir)

    def _configure_treeview_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        self._apply_treeview_palette(ctk.get_appearance_mode())

    def _apply_treeview_palette(self, mode: str) -> None:
        style = ttk.Style(self)
        if mode.lower() == "dark":
            bg = "#1e232a"
            fg = "#e5e9f0"
            field_bg = "#1e232a"
            head_bg = "#2b323c"
            sel_bg = "#1f6aa5"
        else:
            bg = "#ffffff"
            fg = "#1d232a"
            field_bg = "#ffffff"
            head_bg = "#e6eaf0"
            sel_bg = "#2a7ec9"
        style.configure(
            "Boltz.Treeview",
            background=bg,
            foreground=fg,
            fieldbackground=field_bg,
            rowheight=24,
            borderwidth=0,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Boltz.Treeview.Heading",
            background=head_bg,
            foreground=fg,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "Boltz.Treeview",
            background=[("selected", sel_bg)],
            foreground=[("selected", "#ffffff")],
        )
        style.map("Boltz.Treeview.Heading", background=[("active", sel_bg)])

    # ------------------------------------------------------------------
    # Header & Tabs
    # ------------------------------------------------------------------

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, corner_radius=0, height=54)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        left = ctk.CTkFrame(header, fg_color="transparent")
        left.pack(side="left", padx=16, pady=8)

        ctk.CTkLabel(
            left,
            text="EasyBoltz",
            font=ctk.CTkFont(size=20, weight="bold"),
        ).pack(side="left")

        self.lbl_status_pill = ctk.CTkLabel(
            left,
            text="Detecting environment...",
            corner_radius=12,
            fg_color="#2b323c",
            text_color="#d8dee9",
            padx=12,
            pady=4,
            font=ctk.CTkFont(size=11),
        )
        self.lbl_status_pill.pack(side="left", padx=(14, 0))

        right = ctk.CTkFrame(header, fg_color="transparent")
        right.pack(side="right", padx=16, pady=8)

        ctk.CTkButton(right, text="Load Project", width=104, command=self._load_project).pack(
            side="left", padx=4
        )
        ctk.CTkButton(right, text="Save Project", width=104, command=self._save_project).pack(
            side="left", padx=4
        )
        ctk.CTkButton(right, text="Help", width=72, command=self._show_help).pack(
            side="left", padx=4
        )
        self.theme_switch = ctk.CTkSegmentedButton(
            right,
            values=["Dark", "Light"],
            command=self._on_theme_change,
            width=110,
        )
        self.theme_switch.set("Dark")
        self.theme_switch.pack(side="left", padx=(8, 0))

    def _show_help(self) -> None:
        if self._help_window is not None and self._help_window.winfo_exists():
            self._help_window.focus()
            return
        win = ctk.CTkToplevel(self)
        win.title("EasyBoltz — Help & Compatibility")
        win.geometry("680x540")
        win.minsize(520, 380)
        win.transient(self)
        self._help_window = win

        txt = ctk.CTkTextbox(win, font=ctk.CTkFont(family="Consolas", size=12), wrap="word")
        txt.pack(fill="both", expand=True, padx=14, pady=(14, 8))
        txt.insert("1.0", HELP_TEXT)
        txt.configure(state="disabled")

        btn_bar = ctk.CTkFrame(win, fg_color="transparent")
        btn_bar.pack(fill="x", padx=14, pady=(0, 12))
        ctk.CTkButton(btn_bar, text="Close", width=96, command=win.destroy).pack(side="right")

    def _on_theme_change(self, value: str) -> None:
        ctk.set_appearance_mode(value)
        self._apply_treeview_palette(value)

    def _build_footer(self) -> None:
        footer = ctk.CTkFrame(self, corner_radius=0, height=28)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)

        self.lbl_copyright = ctk.CTkLabel(
            footer,
            text=__copyright__,
            font=ctk.CTkFont(size=11),
            text_color=("#4a5568", "#8b949e"),
        )
        self.lbl_copyright.pack(side="right", padx=16, pady=2)

    def _build_tabs(self) -> None:
        self.tabs = ctk.CTkTabview(self, corner_radius=8)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(8, 4))

        self.tab_inputs = self.tabs.add("1. Inputs (FASTA & SMILES)")
        self.tab_config = self.tabs.add("2. Configuration")
        self.tab_run = self.tabs.add("3. Batch Queue & Run")
        self.tab_results = self.tabs.add("4. Results & Export")

        self._build_inputs_tab()
        self._build_config_tab()
        self._build_run_tab()
        self._build_results_tab()

    # ------------------------------------------------------------------
    # Tab 1: Inputs (FASTA & SMILES)
    # ------------------------------------------------------------------

    def _build_inputs_tab(self) -> None:
        self.tab_inputs.grid_rowconfigure(0, weight=1)
        self.tab_inputs.grid_columnconfigure(0, weight=1)
        self.tab_inputs.grid_columnconfigure(1, weight=1)

        # Left Panel — Proteins (FASTA)
        prot_card = ctk.CTkFrame(self.tab_inputs)
        prot_card.grid(row=0, column=0, sticky="nsew", padx=(4, 6), pady=4)
        prot_card.grid_rowconfigure(3, weight=1)
        prot_card.grid_columnconfigure(0, weight=1)

        p_hdr = ctk.CTkFrame(prot_card, fg_color="transparent")
        p_hdr.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 4))
        ctk.CTkLabel(
            p_hdr,
            text="Proteins (FASTA)",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(side="left")
        self.lbl_prot_count = ctk.CTkLabel(p_hdr, text="0 valid / 0 total", text_color="#88c0d0")
        self.lbl_prot_count.pack(side="right")

        p_bar = ctk.CTkFrame(prot_card, fg_color="transparent")
        p_bar.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 4))
        ctk.CTkButton(p_bar, text="Load FASTA...", width=110, command=self._browse_fasta).pack(
            side="left", padx=(0, 4)
        )
        ctk.CTkButton(p_bar, text="Load Example", width=102, command=self._load_example_fasta).pack(
            side="left", padx=4
        )
        ctk.CTkButton(p_bar, text="Parse", width=72, command=self.parse_proteins_now).pack(
            side="left", padx=4
        )
        ctk.CTkButton(
            p_bar,
            text="Clear",
            width=64,
            fg_color="#5c3c3c",
            hover_color="#784848",
            command=self._clear_proteins,
        ).pack(side="right")

        self.txt_fasta = ctk.CTkTextbox(
            prot_card, height=190, font=ctk.CTkFont(family="Consolas", size=12)
        )
        self.txt_fasta.grid(row=2, column=0, sticky="ew", padx=10, pady=4)

        p_tree_frame = ctk.CTkFrame(prot_card, fg_color="transparent")
        p_tree_frame.grid(row=3, column=0, sticky="nsew", padx=10, pady=(4, 4))
        p_tree_frame.grid_rowconfigure(0, weight=1)
        p_tree_frame.grid_columnconfigure(0, weight=1)

        self.tree_proteins = self._make_treeview(
            p_tree_frame,
            columns=[("name", "Name", 170), ("length", "Length (aa)", 90), ("status", "Status", 200)],
        )
        self.tree_proteins.grid(row=0, column=0, sticky="nsew")
        p_sb = ttk.Scrollbar(p_tree_frame, orient="vertical", command=self.tree_proteins.yview)
        self.tree_proteins.configure(yscrollcommand=p_sb.set)
        p_sb.grid(row=0, column=1, sticky="ns")

        p_foot = ctk.CTkFrame(prot_card, fg_color="transparent")
        p_foot.grid(row=4, column=0, sticky="ew", padx=10, pady=(0, 8))
        ctk.CTkButton(
            p_foot,
            text="Remove Selected",
            width=124,
            height=28,
            command=self._remove_selected_protein,
        ).pack(side="left")

        # Right Panel — Ligands (SMILES)
        lig_card = ctk.CTkFrame(self.tab_inputs)
        lig_card.grid(row=0, column=1, sticky="nsew", padx=(6, 4), pady=4)
        lig_card.grid_rowconfigure(3, weight=1)
        lig_card.grid_columnconfigure(0, weight=1)

        l_hdr = ctk.CTkFrame(lig_card, fg_color="transparent")
        l_hdr.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 4))
        ctk.CTkLabel(
            l_hdr,
            text="Ligands (SMILES / CSV / TSV)",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(side="left")
        self.lbl_lig_count = ctk.CTkLabel(l_hdr, text="0 valid / 0 total", text_color="#88c0d0")
        self.lbl_lig_count.pack(side="right")

        l_bar = ctk.CTkFrame(lig_card, fg_color="transparent")
        l_bar.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 4))
        ctk.CTkButton(l_bar, text="Load SMILES/CSV...", width=130, command=self._browse_smiles).pack(
            side="left", padx=(0, 4)
        )
        ctk.CTkButton(l_bar, text="Example", width=72, command=self._load_example_smiles).pack(
            side="left", padx=3
        )
        ctk.CTkButton(l_bar, text="Validate 3D", width=90, command=self._validate_ligands_3d).pack(
            side="left", padx=3
        )
        ctk.CTkButton(l_bar, text="Parse", width=60, command=self.parse_ligands_now).pack(
            side="left", padx=3
        )
        ctk.CTkButton(
            l_bar,
            text="Clear",
            width=58,
            fg_color="#5c3c3c",
            hover_color="#784848",
            command=self._clear_ligands,
        ).pack(side="right")

        self.txt_smiles = ctk.CTkTextbox(
            lig_card, height=130, font=ctk.CTkFont(family="Consolas", size=12)
        )
        self.txt_smiles.grid(row=2, column=0, sticky="ew", padx=10, pady=4)

        l_tree_frame = ctk.CTkFrame(lig_card, fg_color="transparent")
        l_tree_frame.grid(row=3, column=0, sticky="nsew", padx=10, pady=(4, 4))
        l_tree_frame.grid_rowconfigure(0, weight=1)
        l_tree_frame.grid_columnconfigure(0, weight=1)

        self.tree_ligands = self._make_treeview(
            l_tree_frame,
            columns=[
                ("name", "Name", 130),
                ("smiles", "SMILES", 170),
                ("mw", "MW", 64),
                ("status", "Status", 135),
            ],
        )
        self.tree_ligands.grid(row=0, column=0, sticky="nsew")
        self.tree_ligands.bind("<<TreeviewSelect>>", self._on_ligand_select)
        l_sb = ttk.Scrollbar(l_tree_frame, orient="vertical", command=self.tree_ligands.yview)
        self.tree_ligands.configure(yscrollcommand=l_sb.set)
        l_sb.grid(row=0, column=1, sticky="ns")

        # RDKit Options + 2D Structure Preview Card
        l_opts = ctk.CTkFrame(lig_card, fg_color="transparent")
        l_opts.grid(row=4, column=0, sticky="ew", padx=10, pady=(0, 4))
        ctk.CTkCheckBox(
            l_opts, text="Desalt (largest frag)", variable=self.var_desalt, command=self.parse_ligands_now
        ).pack(side="left", padx=(0, 10))
        ctk.CTkCheckBox(
            l_opts, text="Canonicalize", variable=self.var_canonicalize, command=self.parse_ligands_now
        ).pack(side="left", padx=(0, 10))
        ctk.CTkButton(
            l_opts, text="Remove Selected", width=120, height=26, command=self._remove_selected_ligand
        ).pack(side="right")

        preview_card = ctk.CTkFrame(lig_card, height=138)
        preview_card.grid(row=5, column=0, sticky="ew", padx=10, pady=(0, 8))
        preview_card.grid_propagate(False)
        preview_card.grid_columnconfigure(1, weight=1)

        self.lbl_mol_img = ctk.CTkLabel(
            preview_card,
            text="Select a ligand\nfor 2D preview",
            width=210,
            height=124,
            fg_color="#252b34",
            corner_radius=6,
            text_color="#9aa5b1",
        )
        self.lbl_mol_img.grid(row=0, column=0, padx=8, pady=7)

        self.lbl_mol_info = ctk.CTkLabel(
            preview_card,
            text=(
                f"RDKit: {'Available' if RDKIT_AVAILABLE else 'Not installed'}\n"
                "Click any parsed ligand row to inspect its 2D depiction, "
                "formula, molecular weight, and desalting status."
            ),
            justify="left",
            anchor="w",
            wraplength=300,
        )
        self.lbl_mol_info.grid(row=0, column=1, sticky="nsew", padx=(4, 10), pady=8)

        # Bottom Pairing Bar
        bottom = ctk.CTkFrame(self.tab_inputs)
        bottom.grid(row=1, column=0, columnspan=2, sticky="ew", padx=4, pady=(6, 2))

        ctk.CTkLabel(bottom, text="Pairing Mode:", font=ctk.CTkFont(weight="bold")).pack(
            side="left", padx=(12, 8), pady=10
        )
        self.seg_pairing = ctk.CTkSegmentedButton(
            bottom,
            values=["All × All (Cartesian)", "1-to-1 Paired"],
            variable=self.var_pairing_mode,
            command=lambda _v: self._refresh_job_matrix(),
        )
        self.seg_pairing.pack(side="left", pady=8)

        self.lbl_job_summary = ctk.CTkLabel(
            bottom,
            text="0 proteins × 0 ligands = 0 Boltz-2 jobs",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#a3be8c",
        )
        self.lbl_job_summary.pack(side="left", padx=20)

        ctk.CTkButton(
            bottom,
            text="Configure & Run →",
            width=155,
            command=self._go_to_config,
        ).pack(side="right", padx=12, pady=8)

    # ------------------------------------------------------------------
    # Tab 2: Configuration
    # ------------------------------------------------------------------

    def _build_config_tab(self) -> None:
        scroll = ctk.CTkScrollableFrame(self.tab_config)
        scroll.pack(fill="both", expand=True, padx=4, pady=4)
        scroll.grid_columnconfigure(0, weight=1)
        scroll.grid_columnconfigure(1, weight=1)

        # Card 1: Execution Backend & Environment
        c1 = ctk.CTkFrame(scroll)
        c1.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=6)
        c1.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(c1, text="Execution Backend & Environment", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 6)
        )

        self.lbl_hw_banner = ctk.CTkLabel(
            c1,
            text="",
            justify="left",
            wraplength=520,
            fg_color="#2b323c",
            corner_radius=6,
            padx=10,
            pady=6,
        )
        self.lbl_hw_banner.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 8))

        ctk.CTkLabel(c1, text="Backend:").grid(row=2, column=0, sticky="w", padx=12, pady=4)
        self.opt_backend = ctk.CTkOptionMenu(
            c1,
            values=["boltz", "conda", "uvx", "wsl", "custom"],
            variable=self.var_backend,
            command=lambda _v: self._update_backend_fields(),
        )
        self.opt_backend.grid(row=2, column=1, sticky="ew", padx=12, pady=4)

        self.lbl_dyn_1 = ctk.CTkLabel(c1, text="Executable Path:")
        self.lbl_dyn_1.grid(row=3, column=0, sticky="w", padx=12, pady=4)
        self.ent_dyn_1 = ctk.CTkEntry(c1, textvariable=self.var_executable)
        self.ent_dyn_1.grid(row=3, column=1, sticky="ew", padx=12, pady=4)

        self.lbl_dyn_2 = ctk.CTkLabel(c1, text="WSL Command:")
        self.lbl_dyn_2.grid(row=4, column=0, sticky="w", padx=12, pady=4)
        self.ent_dyn_2 = ctk.CTkEntry(c1, textvariable=self.var_wsl_cmd)
        self.ent_dyn_2.grid(row=4, column=1, sticky="ew", padx=12, pady=4)

        b_row = ctk.CTkFrame(c1, fg_color="transparent")
        b_row.grid(row=5, column=0, columnspan=2, sticky="ew", padx=12, pady=(8, 12))
        ctk.CTkButton(b_row, text="Auto-Detect", width=110, command=self._auto_detect_env).pack(
            side="left", padx=(0, 6)
        )
        self.btn_test_backend = ctk.CTkButton(
            b_row, text="Test Backend", width=110, command=self._test_backend_click
        )
        self.btn_test_backend.pack(side="left")

        # Card 2: Output & Batch Strategy
        c2 = ctk.CTkFrame(scroll)
        c2.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=6)
        c2.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(c2, text="Output & Batch Strategy", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 6)
        )

        ctk.CTkLabel(c2, text="Output Directory:").grid(row=1, column=0, sticky="w", padx=12, pady=4)
        out_row = ctk.CTkFrame(c2, fg_color="transparent")
        out_row.grid(row=1, column=1, sticky="ew", padx=12, pady=4)
        out_row.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(out_row, textvariable=self.var_output_dir).grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(out_row, text="Browse...", width=82, command=self._browse_output_dir).grid(
            row=0, column=1, padx=(6, 0)
        )

        ctk.CTkLabel(c2, text="Execution Mode:").grid(row=2, column=0, sticky="w", padx=12, pady=4)
        ctk.CTkOptionMenu(
            c2,
            values=["Directory Batch (load model once)", "Per-Job Sequential"],
            variable=self.var_exec_mode,
        ).grid(row=2, column=1, sticky="ew", padx=12, pady=4)

        ctk.CTkCheckBox(
            c2, text="Skip existing completed jobs (Per-Job mode)", variable=self.var_skip_existing
        ).grid(row=3, column=0, columnspan=2, sticky="w", padx=12, pady=5)
        ctk.CTkCheckBox(
            c2, text="Dry-Run (Generate YAMLs + Scripts only)", variable=self.var_dry_run
        ).grid(row=4, column=0, columnspan=2, sticky="w", padx=12, pady=5)

        ctk.CTkLabel(c2, text="Cache Directory (optional):").grid(row=5, column=0, sticky="w", padx=12, pady=4)
        cache_row = ctk.CTkFrame(c2, fg_color="transparent")
        cache_row.grid(row=5, column=1, sticky="ew", padx=12, pady=(4, 12))
        cache_row.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(cache_row, textvariable=self.var_cache_dir).grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(cache_row, text="Browse...", width=82, command=self._browse_cache_dir).grid(
            row=0, column=1, padx=(6, 0)
        )

        # Card 3: Boltz-2 Model, MSA & Sampling Parameters
        c3 = ctk.CTkFrame(scroll)
        c3.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=6)
        for col in (1, 3):
            c3.grid_columnconfigure(col, weight=1)

        hdr3 = ctk.CTkFrame(c3, fg_color="transparent")
        hdr3.grid(row=0, column=0, columnspan=4, sticky="ew", padx=12, pady=(10, 6))
        ctk.CTkLabel(
            hdr3,
            text="Boltz-2 Model, MSA & Sampling Parameters",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(side="left")

        presets = ctk.CTkFrame(hdr3, fg_color="transparent")
        presets.pack(side="right")
        ctk.CTkLabel(presets, text="Presets:", text_color="#9aa5b1").pack(side="left", padx=(0, 6))
        for label, fn in [
            ("Standard GPU", self._preset_standard_gpu),
            ("Fast / CPU", self._preset_fast_cpu),
            ("High Accuracy", self._preset_high_accuracy),
            ("Affinity Screen", self._preset_affinity_screen),
        ]:
            ctk.CTkButton(presets, text=label, width=108, height=26, command=fn).pack(side="left", padx=2)

        def _row_field(r: int, c_idx: int, label: str, widget: tk.Widget) -> None:
            ctk.CTkLabel(c3, text=label).grid(row=r, column=c_idx, sticky="w", padx=(12, 6), pady=4)
            widget.grid(row=r, column=c_idx + 1, sticky="ew", padx=(0, 14), pady=4)

        _row_field(1, 0, "Model:", ctk.CTkOptionMenu(c3, values=["boltz2", "boltz1"], variable=self.var_model))
        _row_field(
            1, 2, "MSA Mode:", ctk.CTkOptionMenu(c3, values=["server", "empty", "none"], variable=self.var_msa_mode)
        )
        _row_field(2, 0, "MSA Server URL (opt):", ctk.CTkEntry(c3, textvariable=self.var_msa_url))
        _row_field(
            2,
            2,
            "Accelerator:",
            ctk.CTkOptionMenu(c3, values=["auto", "gpu", "cpu"], variable=self.var_accelerator),
        )
        _row_field(3, 0, "Devices:", ctk.CTkEntry(c3, textvariable=self.var_devices))
        _row_field(
            3, 2, "Output Format:", ctk.CTkOptionMenu(c3, values=["mmcif", "pdb"], variable=self.var_output_format)
        )
        _row_field(4, 0, "Sampling Steps (≥2):", ctk.CTkEntry(c3, textvariable=self.var_sampling))
        _row_field(4, 2, "Diffusion Samples:", ctk.CTkEntry(c3, textvariable=self.var_diff_samples))
        _row_field(5, 0, "Affinity Sampling Steps (≥2):", ctk.CTkEntry(c3, textvariable=self.var_aff_sampling))
        _row_field(5, 2, "Affinity Samples:", ctk.CTkEntry(c3, textvariable=self.var_aff_samples))
        _row_field(
            6,
            0,
            "Pocket Residues (A, 1-based):",
            ctk.CTkEntry(c3, textvariable=self.var_pocket_residues, placeholder_text="e.g. 42, 43, 67"),
        )
        _row_field(6, 2, "Pocket Max Distance (Å):", ctk.CTkEntry(c3, textvariable=self.var_pocket_dist))
        _row_field(7, 0, "Recycling Steps:", ctk.CTkEntry(c3, textvariable=self.var_recycling))
        _row_field(7, 2, "Extra CLI Args:", ctk.CTkEntry(c3, textvariable=self.var_extra_args))

        chk_row = ctk.CTkFrame(c3, fg_color="transparent")
        chk_row.grid(row=8, column=0, columnspan=4, sticky="w", padx=12, pady=(8, 12))
        ctk.CTkCheckBox(chk_row, text="Predict Binding Affinity", variable=self.var_predict_affinity).pack(
            side="left", padx=(0, 14)
        )
        ctk.CTkCheckBox(chk_row, text="MW Correction", variable=self.var_mw_correction).pack(
            side="left", padx=(0, 14)
        )
        ctk.CTkCheckBox(chk_row, text="Use Potentials (GPU only)", variable=self.var_use_potentials).pack(
            side="left", padx=(0, 14)
        )
        ctk.CTkCheckBox(chk_row, text="No Kernels (CPU safe)", variable=self.var_no_kernels).pack(
            side="left", padx=(0, 14)
        )
        ctk.CTkCheckBox(chk_row, text="Override Existing", variable=self.var_override).pack(side="left")

        # Card 4: Live YAML & Command Preview
        c4 = ctk.CTkFrame(scroll)
        c4.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=6)
        c4.grid_columnconfigure(0, weight=1)
        c4.grid_columnconfigure(1, weight=1)

        hdr4 = ctk.CTkFrame(c4, fg_color="transparent")
        hdr4.grid(row=0, column=0, columnspan=2, sticky="ew", padx=12, pady=(10, 4))
        ctk.CTkLabel(hdr4, text="Live YAML & Command Preview", font=ctk.CTkFont(size=14, weight="bold")).pack(
            side="left"
        )
        ctk.CTkButton(hdr4, text="Refresh Preview", width=130, height=26, command=self._refresh_previews).pack(
            side="right"
        )

        self.txt_yaml_preview = ctk.CTkTextbox(c4, height=160, font=ctk.CTkFont(family="Consolas", size=11))
        self.txt_yaml_preview.grid(row=1, column=0, sticky="nsew", padx=(12, 6), pady=(4, 12))

        self.txt_cmd_preview = ctk.CTkTextbox(c4, height=160, font=ctk.CTkFont(family="Consolas", size=11))
        self.txt_cmd_preview.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=(4, 12))

    # ------------------------------------------------------------------
    # Tab 3: Batch Queue & Run
    # ------------------------------------------------------------------

    def _build_run_tab(self) -> None:
        self.tab_run.grid_rowconfigure(2, weight=3)
        self.tab_run.grid_rowconfigure(3, weight=2)
        self.tab_run.grid_columnconfigure(0, weight=1)

        bar = ctk.CTkFrame(self.tab_run)
        bar.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 6))

        ctk.CTkButton(bar, text="Generate YAMLs Only", width=148, command=self._generate_yamls_action).pack(
            side="left", padx=(10, 4), pady=8
        )
        self.btn_start = ctk.CTkButton(
            bar,
            text="▶ Start Batch",
            width=126,
            fg_color="#2e7d32",
            hover_color="#388e3c",
            command=self._start_batch,
        )
        self.btn_start.pack(side="left", padx=4, pady=8)
        self.btn_stop = ctk.CTkButton(
            bar,
            text="■ Stop",
            width=86,
            fg_color="#a83232",
            hover_color="#c63f3f",
            state="disabled",
            command=self._stop_batch,
        )
        self.btn_stop.pack(side="left", padx=4, pady=8)
        ctk.CTkButton(
            bar, text="Export Run Scripts (.ps1/.sh)", width=196, command=self._export_scripts_action
        ).pack(side="left", padx=4, pady=8)
        ctk.CTkButton(bar, text="Open Output Folder", width=142, command=self._open_output_dir).pack(
            side="right", padx=10, pady=8
        )

        prog_frame = ctk.CTkFrame(self.tab_run, fg_color="transparent")
        prog_frame.grid(row=1, column=0, sticky="ew", padx=6, pady=(0, 6))
        prog_frame.grid_columnconfigure(0, weight=1)

        self.progress_bar = ctk.CTkProgressBar(prog_frame)
        self.progress_bar.grid(row=0, column=0, sticky="ew", padx=(4, 12))
        self.progress_bar.set(0.0)
        self.lbl_progress = ctk.CTkLabel(
            prog_frame, text="Ready — 0 / 0 done | 0 failed | 0 skipped | 0s"
        )
        self.lbl_progress.grid(row=0, column=1, sticky="e", padx=4)

        q_frame = ctk.CTkFrame(self.tab_run)
        q_frame.grid(row=2, column=0, sticky="nsew", padx=4, pady=(0, 6))
        q_frame.grid_rowconfigure(0, weight=1)
        q_frame.grid_columnconfigure(0, weight=1)

        self.tree_queue = self._make_treeview(
            q_frame,
            columns=[
                ("job_id", "Job ID", 220),
                ("protein", "Protein", 130),
                ("ligand", "Ligand", 130),
                ("status", "Status", 90),
                ("confidence", "Confidence", 86),
                ("iptm", "ipTM", 72),
                ("prob", "Binder Prob", 88),
                ("pic50", "pIC50", 72),
                ("error", "Error / Note", 200),
            ],
        )
        self.tree_queue.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=6)
        q_sb = ttk.Scrollbar(q_frame, orient="vertical", command=self.tree_queue.yview)
        self.tree_queue.configure(yscrollcommand=q_sb.set)
        q_sb.grid(row=0, column=1, sticky="ns", pady=6, padx=(0, 4))

        log_card = ctk.CTkFrame(self.tab_run)
        log_card.grid(row=3, column=0, sticky="nsew", padx=4, pady=(0, 2))
        log_card.grid_rowconfigure(1, weight=1)
        log_card.grid_columnconfigure(0, weight=1)

        log_hdr = ctk.CTkFrame(log_card, fg_color="transparent")
        log_hdr.grid(row=0, column=0, sticky="ew", padx=10, pady=(6, 2))
        ctk.CTkLabel(log_hdr, text="Console Output", font=ctk.CTkFont(weight="bold")).pack(side="left")
        ctk.CTkButton(log_hdr, text="Save Log...", width=90, height=24, command=self._save_log).pack(
            side="right", padx=(4, 0)
        )
        ctk.CTkButton(
            log_hdr, text="Clear Log", width=80, height=24, command=lambda: self.txt_log.delete("1.0", "end")
        ).pack(side="right", padx=4)
        ctk.CTkCheckBox(log_hdr, text="Auto-scroll", variable=self.var_autoscroll).pack(
            side="right", padx=10
        )

        self.txt_log = ctk.CTkTextbox(log_card, font=ctk.CTkFont(family="Consolas", size=11))
        self.txt_log.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

    # ------------------------------------------------------------------
    # Tab 4: Results & Export
    # ------------------------------------------------------------------

    def _build_results_tab(self) -> None:
        self.tab_results.grid_rowconfigure(2, weight=1)
        self.tab_results.grid_columnconfigure(0, weight=1)

        bar = ctk.CTkFrame(self.tab_results)
        bar.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 6))

        ctk.CTkButton(bar, text="Scan Output Folder...", width=150, command=self._browse_results_dir).pack(
            side="left", padx=(10, 4), pady=8
        )
        ctk.CTkButton(bar, text="Refresh", width=82, command=self.refresh_results).pack(
            side="left", padx=4, pady=8
        )

        ctk.CTkLabel(bar, text="Search:").pack(side="left", padx=(12, 4))
        ent_search = ctk.CTkEntry(bar, textvariable=self.var_search, width=150, placeholder_text="protein / ligand")
        ent_search.pack(side="left", padx=(0, 8))
        ent_search.bind("<KeyRelease>", lambda _e: self._render_results_table())

        ctk.CTkLabel(bar, text="Min Prob:").pack(side="left", padx=(4, 4))
        ent_prob = ctk.CTkEntry(bar, textvariable=self.var_min_prob, width=64, placeholder_text="0.5")
        ent_prob.pack(side="left", padx=(0, 8))
        ent_prob.bind("<KeyRelease>", lambda _e: self._render_results_table())

        ctk.CTkButton(bar, text="Export CSV", width=94, command=self._export_csv).pack(
            side="right", padx=(4, 10), pady=8
        )
        ctk.CTkButton(bar, text="Export JSON", width=98, command=self._export_json).pack(
            side="right", padx=4, pady=8
        )
        ctk.CTkButton(bar, text="Open Folder", width=98, command=self._open_selected_result_dir).pack(
            side="right", padx=4, pady=8
        )
        ctk.CTkButton(bar, text="Open Structure", width=112, command=self._open_selected_structure).pack(
            side="right", padx=4, pady=8
        )

        self.lbl_results_summary = ctk.CTkLabel(
            self.tab_results,
            text="No results loaded yet. Run a batch or click 'Scan Output Folder...'.",
            anchor="w",
            text_color="#88c0d0",
        )
        self.lbl_results_summary.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 4))

        r_frame = ctk.CTkFrame(self.tab_results)
        r_frame.grid(row=2, column=0, sticky="nsew", padx=4, pady=(0, 4))
        r_frame.grid_rowconfigure(0, weight=1)
        r_frame.grid_columnconfigure(0, weight=1)

        self.tree_results = self._make_treeview(
            r_frame,
            columns=[
                ("job_id", "Job ID", 175),
                ("protein", "Protein", 105),
                ("ligand", "Ligand", 105),
                ("confidence", "Conf.", 66),
                ("ptm", "pTM", 60),
                ("iptm", "ipTM", 60),
                ("lig_iptm", "Lig ipTM", 70),
                ("plddt", "pLDDT", 64),
                ("prob", "Binder Prob", 84),
                ("aff_val", "log10(IC50 µM)", 96),
                ("ic50", "IC50 (µM)", 82),
                ("pic50", "pIC50", 64),
                ("dg", "ΔG (kcal/mol)", 92),
            ],
        )
        self.tree_results.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=6)
        r_sb_y = ttk.Scrollbar(r_frame, orient="vertical", command=self.tree_results.yview)
        r_sb_x = ttk.Scrollbar(r_frame, orient="horizontal", command=self.tree_results.xview)
        self.tree_results.configure(yscrollcommand=r_sb_y.set, xscrollcommand=r_sb_x.set)
        r_sb_y.grid(row=0, column=1, sticky="ns", pady=6, padx=(0, 4))
        r_sb_x.grid(row=1, column=0, sticky="ew", padx=(6, 0), pady=(0, 4))

    # ------------------------------------------------------------------
    # Treeview Helpers
    # ------------------------------------------------------------------

    def _make_treeview(
        self, parent: tk.Widget, columns: Sequence[Tuple[str, str, int]]
    ) -> ttk.Treeview:
        col_ids = [c[0] for c in columns]
        tv = ttk.Treeview(
            parent,
            columns=col_ids,
            show="headings",
            style="Boltz.Treeview",
            selectmode="extended",
        )
        for col_id, heading, width in columns:
            tv.heading(col_id, text=heading, command=lambda c=col_id, t=tv: self._sort_treeview(t, c))
            tv.column(col_id, width=width, minwidth=48, anchor="w")
        return tv

    def _sort_treeview(self, tv: ttk.Treeview, col: str) -> None:
        key = f"{id(tv)}:{col}"
        prev_col, prev_rev = self._sort_state.get(key, (col, False))
        reverse = not prev_rev if prev_col == col else False
        self._sort_state[key] = (col, reverse)

        items = [(tv.set(iid, col), iid) for iid in tv.get_children("")]

        def _sort_key(pair: Tuple[str, str]) -> Tuple[int, Any]:
            val = pair[0].strip()
            if val in ("", "—"):
                return (2, "")
            try:
                return (0, float(val))
            except ValueError:
                return (1, val.lower())

        items.sort(key=_sort_key, reverse=reverse)
        for idx, (_val, iid) in enumerate(items):
            tv.move(iid, "", idx)

    # ------------------------------------------------------------------
    # Inputs Actions
    # ------------------------------------------------------------------

    def _browse_fasta(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select FASTA file(s)",
            filetypes=[("FASTA files", "*.fasta *.fa *.faa *.fas *.txt"), ("All files", "*.*")],
        )
        if not paths:
            return
        chunks: List[str] = []
        existing = self.txt_fasta.get("1.0", "end").strip()
        if existing:
            chunks.append(existing)
        for p in paths:
            try:
                chunks.append(Path(p).read_text(encoding="utf-8-sig").strip())
            except Exception as exc:
                messagebox.showerror("Read Error", f"Failed to read {p}:\n{exc}")
        self.txt_fasta.delete("1.0", "end")
        self.txt_fasta.insert("1.0", "\n\n".join(chunks) + "\n")
        self.parse_proteins_now()

    def _browse_smiles(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select SMILES / CSV / TSV file(s)",
            filetypes=[
                ("SMILES & Tables", "*.smi *.smiles *.csv *.tsv *.txt"),
                ("All files", "*.*"),
            ],
        )
        if not paths:
            return
        # Parse files directly with extension awareness, then append clean lines to textbox
        try:
            loaded_recs = []
            for p in paths:
                content = Path(p).read_text(encoding="utf-8-sig")
                loaded_recs.extend(
                    parse_smiles_text(
                        content,
                        desalt=self.var_desalt.get(),
                        canonicalize=self.var_canonicalize.get(),
                        source_ext=Path(p).suffix,
                    )
                )
            lines = [f"{r.original_smiles}\t{r.name}" for r in loaded_recs]
            existing = self.txt_smiles.get("1.0", "end").strip()
            combined = (existing + "\n" if existing else "") + "\n".join(lines) + "\n"
            self.txt_smiles.delete("1.0", "end")
            self.txt_smiles.insert("1.0", combined)
            self.parse_ligands_now()
        except Exception as exc:
            messagebox.showerror("Read Error", f"Failed to load SMILES file:\n{exc}")

    def _load_example_fasta(self) -> None:
        self.txt_fasta.delete("1.0", "end")
        self.txt_fasta.insert("1.0", EXAMPLE_FASTA)
        self.parse_proteins_now()

    def _load_example_smiles(self) -> None:
        self.txt_smiles.delete("1.0", "end")
        self.txt_smiles.insert("1.0", EXAMPLE_SMILES)
        self.parse_ligands_now()

    def _clear_proteins(self) -> None:
        self.txt_fasta.delete("1.0", "end")
        self.proteins = []
        self._render_proteins_table()
        self._refresh_job_matrix()

    def _clear_ligands(self) -> None:
        self.txt_smiles.delete("1.0", "end")
        self.ligands = []
        self._render_ligands_table()
        self._refresh_job_matrix()
        self._reset_ligand_preview()

    def _reset_ligand_preview(self) -> None:
        self.lbl_mol_img.configure(image=None, text="Select a ligand\nfor 2D preview")
        self.lbl_mol_info.configure(
            text=(
                f"RDKit: {'Available' if RDKIT_AVAILABLE else 'Not installed'}\n"
                "Click any parsed ligand row to inspect its 2D depiction, "
                "formula, molecular weight, and desalting status."
            )
        )
        self._ligand_preview_ctk = None

    def _sync_fasta_textbox_from_proteins(self) -> None:
        self.txt_fasta.delete("1.0", "end")
        if self.proteins:
            content = "\n".join(f">{p.header or p.name}\n{p.sequence}" for p in self.proteins) + "\n"
            self.txt_fasta.insert("1.0", content)

    def _sync_smiles_textbox_from_ligands(self) -> None:
        self.txt_smiles.delete("1.0", "end")
        if self.ligands:
            content = "\n".join(f"{l.original_smiles}\t{l.name}" for l in self.ligands) + "\n"
            self.txt_smiles.insert("1.0", content)

    def parse_proteins_now(self) -> None:
        text = self.txt_fasta.get("1.0", "end")
        self.proteins = parse_fasta_text(text)
        self._render_proteins_table()
        self._refresh_job_matrix()

    def parse_ligands_now(self) -> None:
        text = self.txt_smiles.get("1.0", "end")
        self.ligands = parse_smiles_text(
            text,
            desalt=self.var_desalt.get(),
            canonicalize=self.var_canonicalize.get(),
        )
        self._render_ligands_table()
        self._refresh_job_matrix()

    def _render_proteins_table(self) -> None:
        for iid in self.tree_proteins.get_children(""):
            self.tree_proteins.delete(iid)
        valid_count = 0
        for idx, p in enumerate(self.proteins):
            if p.valid:
                valid_count += 1
            status = p.warning if p.warning else ("Valid" if p.valid else "Invalid")
            self.tree_proteins.insert("", "end", iid=str(idx), values=(p.name, p.length, status))
        self.lbl_prot_count.configure(text=f"{valid_count} valid / {len(self.proteins)} total")

    def _render_ligands_table(self) -> None:
        for iid in self.tree_ligands.get_children(""):
            self.tree_ligands.delete(iid)
        valid_count = 0
        for idx, l in enumerate(self.ligands):
            if l.valid:
                valid_count += 1
            mw_str = f"{l.mw:.1f}" if l.mw is not None else "—"
            parts = []
            if not l.valid:
                parts.append(l.warning or "Invalid")
            else:
                parts.append(l.warning if l.warning else "Valid")
            if l.embed_3d_status:
                parts.append(f"3D:{l.embed_3d_status}")
            self.tree_ligands.insert(
                "", "end", iid=str(idx), values=(l.name, l.smiles, mw_str, " | ".join(parts))
            )
        self.lbl_lig_count.configure(text=f"{valid_count} valid / {len(self.ligands)} total")

    def _remove_selected_protein(self) -> None:
        selected = {int(i) for i in self.tree_proteins.selection()}
        if not selected:
            return
        self.proteins = [p for i, p in enumerate(self.proteins) if i not in selected]
        self._sync_fasta_textbox_from_proteins()
        self._render_proteins_table()
        self._refresh_job_matrix()

    def _remove_selected_ligand(self) -> None:
        selected = {int(i) for i in self.tree_ligands.selection()}
        if not selected:
            return
        self.ligands = [l for i, l in enumerate(self.ligands) if i not in selected]
        self._sync_smiles_textbox_from_ligands()
        self._render_ligands_table()
        self._refresh_job_matrix()
        self._reset_ligand_preview()

    def _validate_ligands_3d(self) -> None:
        if not self.ligands:
            self.parse_ligands_now()
        if not RDKIT_AVAILABLE:
            messagebox.showwarning("RDKit Unavailable", "Install rdkit to run 3D conformer validation.")
            return
        failed = 0
        for lig in self.ligands:
            if not lig.valid:
                lig.embed_3d_status = "SKIP"
                continue
            ok, msg = check_3d_conformer(lig.smiles)
            lig.embed_3d_status = "OK" if ok else "FAIL"
            if not ok:
                failed += 1
                lig.warning = msg
        self._render_ligands_table()
        if failed == 0:
            messagebox.showinfo("3D Pre-Flight", "All valid ligands passed RDKit 3D conformer embedding.")
        else:
            messagebox.showwarning("3D Pre-Flight", f"{failed} ligand(s) failed 3D embedding.")

    def _on_ligand_select(self, _event: Any = None) -> None:
        sel = self.tree_ligands.selection()
        if not sel:
            return
        idx = int(sel[0])
        if idx < 0 or idx >= len(self.ligands):
            return
        lig = self.ligands[idx]
        info_lines = [
            f"Name: {lig.name}",
            f"Formula: {lig.formula or '—'}   MW: {lig.mw if lig.mw is not None else '—'}",
            f"Heavy atoms: {lig.heavy_atoms if lig.heavy_atoms is not None else '—'}",
            f"Status: {'Valid' if lig.valid else 'INVALID'}"
            + (f" ({lig.warning})" if lig.warning else ""),
            f"SMILES: {lig.smiles}",
        ]
        self.lbl_mol_info.configure(text="\n".join(info_lines))

        if lig.valid and RDKIT_AVAILABLE and PIL_AVAILABLE:
            pil_img = render_ligand_image(lig.smiles, size=(206, 120))
            if pil_img is not None:
                ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(206, 120))
                self._ligand_preview_ctk = ctk_img
                self.lbl_mol_img.configure(image=ctk_img, text="")
                return
        self._ligand_preview_ctk = None
        self.lbl_mol_img.configure(
            image=None,
            text="Invalid SMILES" if not lig.valid else "RDKit/PIL unavailable",
        )

    def _current_pairing_mode(self) -> str:
        return "paired" if "1-to-1" in self.var_pairing_mode.get() else "cartesian"

    def _refresh_job_matrix(self) -> None:
        mode = self._current_pairing_mode()
        self.config_obj.pairing_mode = mode
        valid_p = sum(1 for p in self.proteins if p.valid)
        valid_l = sum(1 for l in self.ligands if l.valid)
        self.jobs = build_job_matrix(self.proteins, self.ligands, pairing_mode=mode)
        if mode == "cartesian":
            self.lbl_job_summary.configure(
                text=f"{valid_p} proteins × {valid_l} ligands = {len(self.jobs)} Boltz-2 jobs"
            )
        else:
            self.lbl_job_summary.configure(
                text=f"Paired: min({valid_p}, {valid_l}) = {len(self.jobs)} Boltz-2 jobs"
            )
        self._render_queue_table()

    def _render_queue_table(self) -> None:
        for iid in self.tree_queue.get_children(""):
            self.tree_queue.delete(iid)
        for job in self.jobs:
            res = self.results_by_id.get(job.job_id)
            self.tree_queue.insert(
                "",
                "end",
                iid=job.job_id,
                values=(
                    job.job_id,
                    job.protein_name,
                    job.ligand_name,
                    job.status,
                    _fmt_num(res.confidence_score) if res else "—",
                    _fmt_num(res.iptm) if res else "—",
                    _fmt_num(res.affinity_probability_binary) if res else "—",
                    _fmt_num(res.predicted_pic50, 2) if res else "—",
                    job.error,
                ),
            )

    def _go_to_config(self) -> None:
        self._refresh_previews()
        self.tabs.set("2. Configuration")

    # ------------------------------------------------------------------
    # Configuration Actions & Presets
    # ------------------------------------------------------------------

    def _populate_widgets_from_config(self) -> None:
        c = self.config_obj
        self.var_backend.set(c.backend)
        self.var_output_dir.set(c.output_dir)
        self.var_results_dir.set(c.output_dir)
        self.var_exec_mode.set(
            "Directory Batch (load model once)" if c.execution_mode == "directory" else "Per-Job Sequential"
        )
        self.var_skip_existing.set(c.skip_existing)
        self.var_dry_run.set(c.dry_run)
        self.var_model.set(c.model)
        self.var_msa_mode.set(c.msa_mode)
        self.var_msa_url.set(c.msa_server_url)
        self.var_predict_affinity.set(c.predict_affinity)
        self.var_mw_correction.set(c.affinity_mw_correction)
        self.var_pocket_residues.set(c.pocket_residues)
        self.var_pocket_dist.set(str(c.pocket_max_distance))
        self.var_accelerator.set(c.accelerator)
        self.var_devices.set(str(c.devices))
        self.var_recycling.set(str(c.recycling_steps))
        self.var_sampling.set(str(c.sampling_steps))
        self.var_diff_samples.set(str(c.diffusion_samples))
        self.var_aff_sampling.set(str(c.sampling_steps_affinity))
        self.var_aff_samples.set(str(c.diffusion_samples_affinity))
        self.var_output_format.set(c.output_format)
        self.var_use_potentials.set(c.use_potentials)
        self.var_no_kernels.set(c.no_kernels)
        self.var_override.set(c.override)
        self.var_cache_dir.set(c.cache_dir)
        self.var_extra_args.set(c.extra_args)
        self._update_backend_fields()

    def _update_backend_fields(self) -> None:
        backend = self.var_backend.get()
        if backend == "conda":
            self.lbl_dyn_1.configure(text="Conda Env Name:")
            self.ent_dyn_1.configure(textvariable=self.var_conda_env, state="normal")
            self.lbl_dyn_2.configure(text="Conda Binary (auto):")
            self.var_conda_bin_display.set(self.env_info.get("conda_path") or "(conda not found)")
            self.ent_dyn_2.configure(textvariable=self.var_conda_bin_display, state="disabled")
        elif backend == "uvx":
            self.lbl_dyn_1.configure(text="uvx Command:")
            self.ent_dyn_1.configure(state="disabled")
            self.lbl_dyn_2.configure(text="(Uses Python 3.11 + boltz)")
            self.ent_dyn_2.configure(state="disabled")
        elif backend == "wsl":
            self.lbl_dyn_1.configure(text="WSL Distro (optional):")
            self.ent_dyn_1.configure(textvariable=self.var_wsl_distro, state="normal")
            self.lbl_dyn_2.configure(text="WSL Boltz Command:")
            self.ent_dyn_2.configure(textvariable=self.var_wsl_cmd, state="normal")
        elif backend == "custom":
            self.lbl_dyn_1.configure(text="Custom Command Prefix:")
            self.ent_dyn_1.configure(textvariable=self.var_custom_prefix, state="normal")
            self.lbl_dyn_2.configure(text="(e.g. python -m boltz.main)")
            self.ent_dyn_2.configure(state="disabled")
        else:
            self.lbl_dyn_1.configure(text="Executable Path:")
            self.ent_dyn_1.configure(textvariable=self.var_executable, state="normal")
            self.lbl_dyn_2.configure(text="(Uses PATH if 'boltz')")
            self.ent_dyn_2.configure(state="disabled")

    def _sync_config_from_widgets(self, show_errors: bool = True) -> bool:
        try:
            c = self.config_obj
            c.backend = self.var_backend.get()
            c.executable_path = self.var_executable.get().strip() or "boltz"
            c.conda_env = self.var_conda_env.get().strip()
            c.wsl_distro = self.var_wsl_distro.get().strip()
            c.wsl_command = self.var_wsl_cmd.get().strip() or "boltz"
            c.custom_prefix = self.var_custom_prefix.get().strip()
            c.output_dir = self.var_output_dir.get().strip() or c.output_dir
            c.pairing_mode = self._current_pairing_mode()
            c.execution_mode = "directory" if "Directory" in self.var_exec_mode.get() else "per_job"
            c.skip_existing = bool(self.var_skip_existing.get())
            c.dry_run = bool(self.var_dry_run.get())
            c.model = self.var_model.get()
            c.msa_mode = self.var_msa_mode.get()
            c.msa_server_url = self.var_msa_url.get().strip()
            c.predict_affinity = bool(self.var_predict_affinity.get())
            c.affinity_mw_correction = bool(self.var_mw_correction.get())
            c.pocket_residues = self.var_pocket_residues.get().strip()
            c.pocket_max_distance = float(self.var_pocket_dist.get().strip() or "6.0")
            c.accelerator = self.var_accelerator.get()
            c.devices = max(1, int(self.var_devices.get().strip() or "1"))
            c.recycling_steps = max(1, int(self.var_recycling.get().strip() or "3"))
            sampling = int(self.var_sampling.get().strip() or "200")
            aff_sampling = int(self.var_aff_sampling.get().strip() or "200")
            if show_errors and (sampling < 2 or aff_sampling < 2):
                raise ValueError(
                    "Sampling Steps and Affinity Sampling Steps must be at least 2 "
                    "(1 causes NaN in Boltz-2's diffusion schedule)."
                )
            c.sampling_steps = max(2, sampling)
            c.diffusion_samples = max(1, int(self.var_diff_samples.get().strip() or "1"))
            c.sampling_steps_affinity = max(2, aff_sampling)
            c.diffusion_samples_affinity = max(1, int(self.var_aff_samples.get().strip() or "5"))
            c.output_format = self.var_output_format.get()
            c.use_potentials = bool(self.var_use_potentials.get())
            c.no_kernels = bool(self.var_no_kernels.get())
            c.override = bool(self.var_override.get())
            c.cache_dir = self.var_cache_dir.get().strip()
            c.extra_args = self.var_extra_args.get().strip()
            return True
        except ValueError as exc:
            if show_errors:
                messagebox.showerror("Invalid Configuration", f"Check numeric parameter values:\n{exc}")
            return False

    def _update_env_status_ui(self) -> None:
        info = self.env_info
        if info.get("gpu_available"):
            gpu_txt = f"{info['gpu_name']} ({info['gpu_vram_mb']} MiB)"
        else:
            gpu_txt = "CPU only"

        conda_boltz = info.get("conda_boltz_envs") or {}
        rec_env = info.get("recommended_conda_env") or (
            next(iter(conda_boltz)) if conda_boltz else ""
        )

        if info.get("boltz_path"):
            pill = f"boltz: Ready | {gpu_txt}"
            color = "#2e5e3a"
        elif conda_boltz:
            pill = f"boltz: Ready (conda: {rec_env}) | {gpu_txt}"
            color = "#2e5e3a"
        elif info.get("uvx_path"):
            pill = f"uvx: Ready | {gpu_txt}"
            color = "#2e5266"
        elif info.get("wsl_available"):
            pill = f"boltz: Not on PATH (WSL available) | {gpu_txt}"
            color = "#5c4d2b"
        else:
            pill = f"boltz: Not detected | {gpu_txt}"
            color = "#5c3c3c"
        self.lbl_status_pill.configure(text=pill, fg_color=color)

        boltz_banner = info.get("boltz_path") or (
            f"conda ({rec_env})" if conda_boltz else "not found"
        )
        lines = [
            f"GPU: {gpu_txt}   |   boltz: {boltz_banner}   |   "
            f"uvx: {'yes' if info.get('uvx_path') else 'no'}   |   "
            f"WSL: {'yes' if info.get('wsl_available') else 'no'}",
        ]
        if info.get("conda_envs"):
            lines.append("Conda envs: " + ", ".join(info["conda_envs"][:8]))
        if info.get("low_vram_warning"):
            lines.append(
                "Note: Detected GPU has < 8 GB VRAM. Boltz-2 GPU inference typically requires ≥8–16 GB VRAM. "
                "Consider CPU mode (slow), WSL/remote HPC script export (.sh), or a cloud GPU."
            )
        self.lbl_hw_banner.configure(text="\n".join(lines))

    def _auto_detect_env(self) -> None:
        self.env_info = detect_environment()
        self.var_conda_bin_display.set(self.env_info.get("conda_path") or "(conda not found)")
        rec = self.env_info.get("recommended_backend", "boltz")
        self.var_backend.set(rec)
        if rec == "conda":
            conda_boltz = self.env_info.get("conda_boltz_envs") or {}
            rec_env = str(self.env_info.get("recommended_conda_env") or "")
            current_env = self.var_conda_env.get().strip()
            if not current_env or (conda_boltz and current_env not in conda_boltz):
                if rec_env:
                    self.var_conda_env.set(rec_env)
                elif self.env_info.get("conda_envs"):
                    self.var_conda_env.set(self.env_info["conda_envs"][0])
        self._update_backend_fields()
        self._update_env_status_ui()
        self._refresh_previews()

    def _test_backend_click(self) -> None:
        if not self._sync_config_from_widgets():
            return
        cfg_copy = BoltzConfig.from_dict(self.config_obj.to_dict())
        self.btn_test_backend.configure(state="disabled", text="Testing...")

        def _worker() -> None:
            ok, msg = test_backend(cfg_copy)

            def _finish() -> None:
                if not self.winfo_exists():
                    return
                self.btn_test_backend.configure(state="normal", text="Test Backend")
                if ok:
                    messagebox.showinfo("Backend Check Passed", msg)
                else:
                    messagebox.showwarning("Backend Check Failed", msg)

            self.after(0, _finish)

        threading.Thread(target=_worker, name="BoltzBackendTest", daemon=True).start()

    def _browse_output_dir(self) -> None:
        d = filedialog.askdirectory(title="Select Output Directory", initialdir=self.var_output_dir.get() or None)
        if d:
            self.var_output_dir.set(d)
            self.var_results_dir.set(d)
            self._refresh_previews()

    def _browse_cache_dir(self) -> None:
        d = filedialog.askdirectory(title="Select Boltz Cache Directory")
        if d:
            self.var_cache_dir.set(d)
            self._refresh_previews()

    def _preset_standard_gpu(self) -> None:
        self.var_model.set("boltz2")
        self.var_accelerator.set("gpu")
        self.var_msa_mode.set("server")
        self.var_recycling.set("3")
        self.var_sampling.set("200")
        self.var_diff_samples.set("1")
        self.var_predict_affinity.set(True)
        self.var_aff_sampling.set("200")
        self.var_aff_samples.set("5")
        self.var_use_potentials.set(False)
        self.var_no_kernels.set(False)
        self._refresh_previews()

    def _preset_fast_cpu(self) -> None:
        self.var_model.set("boltz2")
        self.var_accelerator.set("cpu")
        self.var_msa_mode.set("empty")
        self.var_recycling.set("1")
        self.var_sampling.set("50")
        self.var_diff_samples.set("1")
        self.var_predict_affinity.set(False)
        self.var_use_potentials.set(False)
        self.var_no_kernels.set(True)
        self._refresh_previews()

    def _preset_high_accuracy(self) -> None:
        self.var_model.set("boltz2")
        self.var_accelerator.set("gpu")
        self.var_msa_mode.set("server")
        self.var_recycling.set("10")
        self.var_sampling.set("200")
        self.var_diff_samples.set("5")
        self.var_predict_affinity.set(True)
        self.var_aff_sampling.set("200")
        self.var_aff_samples.set("5")
        self.var_use_potentials.set(True)
        self.var_no_kernels.set(False)
        self._refresh_previews()

    def _preset_affinity_screen(self) -> None:
        self.var_model.set("boltz2")
        self.var_accelerator.set("gpu")
        self.var_msa_mode.set("server")
        self.var_recycling.set("3")
        self.var_sampling.set("100")
        self.var_diff_samples.set("1")
        self.var_predict_affinity.set(True)
        self.var_aff_sampling.set("200")
        self.var_aff_samples.set("5")
        self.var_use_potentials.set(True)
        self.var_no_kernels.set(False)
        self._refresh_previews()

    def _refresh_previews(self) -> None:
        if not self._sync_config_from_widgets(show_errors=False):
            return
        sample_seq = self.jobs[0].sequence if self.jobs else "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
        sample_smi = self.jobs[0].smiles if self.jobs else "CC(=O)Oc1ccccc1C(=O)O"
        try:
            yaml_txt = render_boltz2_yaml(sample_seq, sample_smi, self.config_obj)
        except Exception as exc:
            yaml_txt = f"# Error rendering YAML:\n# {exc}\n"

        inputs_dir = str(Path(self.config_obj.output_dir) / "inputs")
        target = inputs_dir if self.config_obj.execution_mode == "directory" else str(Path(inputs_dir) / "<job_id>.yaml")
        cmd_list = build_boltz_command(target, self.config_obj)
        cmd_txt = " \\\n  ".join(cmd_list)

        self.txt_yaml_preview.delete("1.0", "end")
        self.txt_yaml_preview.insert("1.0", yaml_txt)
        self.txt_cmd_preview.delete("1.0", "end")
        self.txt_cmd_preview.insert("1.0", cmd_txt)

    # ------------------------------------------------------------------
    # Batch Generation, Execution & Logging
    # ------------------------------------------------------------------

    def _prepare_jobs_and_yamls(self) -> Optional[Path]:
        if not self._sync_config_from_widgets():
            return None
        if not self.jobs:
            self.parse_proteins_now()
            self.parse_ligands_now()
        if not self.jobs:
            messagebox.showwarning("No Jobs", "Load at least one valid protein FASTA and one valid SMILES ligand.")
            return None
        try:
            prot_map = {p.name: p for p in self.proteins}
            inputs_dir, m_json, _m_csv = write_batch_inputs(self.jobs, self.config_obj, proteins_by_name=prot_map)
            self._append_log(f"[OK] Wrote {len(self.jobs)} YAML file(s) to {inputs_dir}\n")
            self._append_log(f"[OK] Manifest saved to {m_json}\n")
            self._render_queue_table()
            self.var_results_dir.set(self.config_obj.output_dir)
            return inputs_dir
        except Exception as exc:
            messagebox.showerror("YAML Generation Failed", str(exc))
            return None

    def _generate_yamls_action(self) -> None:
        inputs_dir = self._prepare_jobs_and_yamls()
        if inputs_dir is not None:
            messagebox.showinfo(
                "YAMLs Generated",
                f"Generated {len(self.jobs)} Boltz-2 YAML input file(s) in:\n{inputs_dir}",
            )

    def _export_scripts_action(self) -> None:
        inputs_dir = self._prepare_jobs_and_yamls()
        if inputs_dir is None:
            return
        ps_path, sh_path = export_run_scripts(
            Path(self.config_obj.output_dir), inputs_dir, self.config_obj, build_boltz_command
        )
        self._append_log(f"[OK] Exported scripts:\n  {ps_path}\n  {sh_path}\n")
        messagebox.showinfo("Scripts Exported", f"Exported:\n• {ps_path}\n• {sh_path}")

    def _start_batch(self) -> None:
        if self.runner is not None and self.runner.is_running:
            return
        if not self._sync_config_from_widgets():
            return
        if resolve_accelerator(self.config_obj) == "cpu" and self.config_obj.use_potentials:
            disable = messagebox.askyesno(
                "CPU Compatibility Warning",
                "Use Potentials (--use_potentials) on CPU triggers a known Float/BFloat16 "
                "dtype crash in Boltz-2's potentials.py.\n\n"
                "Disable 'Use Potentials' for this run?",
            )
            if disable:
                self.var_use_potentials.set(False)
                self.config_obj.use_potentials = False
                self._refresh_previews()
        inputs_dir = self._prepare_jobs_and_yamls()
        if inputs_dir is None:
            return
        export_run_scripts(
            Path(self.config_obj.output_dir), inputs_dir, self.config_obj, build_boltz_command
        )
        self._save_user_config()
        for job in self.jobs:
            job.status = "Pending"
            job.error = ""
            if self.config_obj.override:
                self.results_by_id.pop(job.job_id, None)
        self._render_queue_table()
        self.progress_bar.set(0.0)
        self.lbl_progress.configure(text=f"Running — 0 / {len(self.jobs)} done | 0 failed | 0 skipped | 0s")

        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.tabs.set("3. Batch Queue & Run")

        self.runner = BoltzBatchRunner(
            jobs=self.jobs,
            config=self.config_obj,
            inputs_dir=inputs_dir,
            event_queue=self.event_queue,
        )
        self.runner.start()

    def _stop_batch(self) -> None:
        if self.runner is not None and self.runner.is_running:
            self._append_log("[STOP] Cancelling active Boltz-2 batch...\n")
            self.runner.stop()
            self.btn_stop.configure(state="disabled")

    def _poll_events(self) -> None:
        try:
            while True:
                ev = self.event_queue.get_nowait()
                etype = ev.get("type")
                if etype == "log":
                    self._append_log(str(ev.get("text", "")))
                elif etype == "job_status":
                    jid = str(ev.get("job_id", ""))
                    status = str(ev.get("status", ""))
                    err = str(ev.get("error", ""))
                    for j in self.jobs:
                        if j.job_id == jid:
                            j.status = status
                            j.error = err
                            break
                    if self.tree_queue.exists(jid):
                        self.tree_queue.set(jid, "status", status)
                        self.tree_queue.set(jid, "error", err)
                elif etype == "job_result":
                    res: JobResult = ev["result"]
                    self.results_by_id[res.job_id] = res
                    if self.tree_queue.exists(res.job_id):
                        self.tree_queue.set(res.job_id, "confidence", _fmt_num(res.confidence_score))
                        self.tree_queue.set(res.job_id, "iptm", _fmt_num(res.iptm))
                        self.tree_queue.set(res.job_id, "prob", _fmt_num(res.affinity_probability_binary))
                        self.tree_queue.set(res.job_id, "pic50", _fmt_num(res.predicted_pic50, 2))
                elif etype == "progress":
                    total = max(1, int(ev.get("total", 1)))
                    comp = int(ev.get("completed", 0))
                    fail = int(ev.get("failed", 0))
                    skip = int(ev.get("skipped", 0))
                    elapsed = int(ev.get("elapsed", 0))
                    self.progress_bar.set(min(1.0, (comp + fail + skip) / total))
                    self.lbl_progress.configure(
                        text=f"Running — {comp} / {total} done | {fail} failed | {skip} skipped | {elapsed}s"
                    )
                elif etype == "error":
                    self._append_log(f"[ERROR] {ev.get('message', '')}\n")
                elif etype == "finished":
                    self.btn_start.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    total = max(1, int(ev.get("total", 0)))
                    comp = int(ev.get("completed", 0))
                    fail = int(ev.get("failed", 0))
                    skip = int(ev.get("skipped", 0))
                    elapsed = float(ev.get("elapsed", 0.0))
                    cancelled = bool(ev.get("cancelled", False))
                    self.progress_bar.set(min(1.0, (comp + fail + skip) / total) if ev.get("total") else 0.0)
                    tag = "Cancelled" if cancelled else "Finished"
                    self.lbl_progress.configure(
                        text=f"{tag} — {comp} / {ev.get('total', 0)} done | {fail} failed | {skip} skipped | {elapsed:.1f}s"
                    )
                    self._append_log(f"\n[{tag.upper()}] {comp} done, {fail} failed, {skip} skipped ({elapsed:.1f}s)\n")
                    self.refresh_results()
        except queue.Empty:
            pass
        finally:
            self.after(150, self._poll_events)

    def _append_log(self, text: str) -> None:
        self.txt_log.insert("end", text)
        if self.var_autoscroll.get():
            self.txt_log.see("end")

    def _save_log(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save Console Log",
            defaultextension=".log",
            filetypes=[("Log files", "*.log *.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        Path(path).write_text(self.txt_log.get("1.0", "end"), encoding="utf-8")

    def _open_output_dir(self) -> None:
        target = self.var_output_dir.get().strip() or self.config_obj.output_dir
        Path(target).mkdir(parents=True, exist_ok=True)
        _open_path_in_os(target)

    # ------------------------------------------------------------------
    # Results Actions
    # ------------------------------------------------------------------

    def _browse_results_dir(self) -> None:
        d = filedialog.askdirectory(title="Select Boltz-2 Output Folder", initialdir=self.var_results_dir.get() or None)
        if d:
            self.var_results_dir.set(d)
            self.refresh_results()

    def refresh_results(self) -> None:
        target_dir = self.var_results_dir.get().strip() or self.config_obj.output_dir
        self.results = scan_boltz_outputs(target_dir)
        self.results_by_id = {r.job_id: r for r in self.results}
        self._render_results_table()
        self._render_queue_table()

    def _filtered_results(self) -> List[JobResult]:
        query = self.var_search.get().strip().lower()
        min_prob_txt = self.var_min_prob.get().strip()
        min_prob: Optional[float] = None
        if min_prob_txt:
            try:
                min_prob = float(min_prob_txt)
            except ValueError:
                min_prob = None

        out: List[JobResult] = []
        for r in self.results:
            if query and query not in f"{r.job_id} {r.protein_name} {r.ligand_name} {r.smiles}".lower():
                continue
            if min_prob is not None:
                if r.affinity_probability_binary is None or r.affinity_probability_binary < min_prob:
                    continue
            out.append(r)
        return out

    def _render_results_table(self) -> None:
        for iid in self.tree_results.get_children(""):
            self.tree_results.delete(iid)
        rows = self._filtered_results()
        for r in rows:
            self.tree_results.insert(
                "",
                "end",
                iid=r.job_id,
                values=(
                    r.job_id,
                    r.protein_name,
                    r.ligand_name,
                    _fmt_num(r.confidence_score),
                    _fmt_num(r.ptm),
                    _fmt_num(r.iptm),
                    _fmt_num(r.ligand_iptm),
                    _fmt_num(r.complex_plddt),
                    _fmt_num(r.affinity_probability_binary),
                    _fmt_num(r.affinity_pred_value),
                    _fmt_num(r.predicted_ic50_uM),
                    _fmt_num(r.predicted_pic50, 2),
                    _fmt_num(r.predicted_dg_kcal, 2),
                ),
            )

        if not self.results:
            self.lbl_results_summary.configure(
                text="No completed Boltz-2 outputs found in the selected folder."
            )
            return

        prob_cands = [r for r in rows if r.affinity_probability_binary is not None]
        pic50_cands = [r for r in rows if r.predicted_pic50 is not None]
        top_prob_txt = "—"
        if prob_cands:
            best = max(prob_cands, key=lambda x: x.affinity_probability_binary or -1.0)
            top_prob_txt = f"{best.job_id} ({best.affinity_probability_binary:.3f})"
        top_pic50_txt = "—"
        if pic50_cands:
            best = max(pic50_cands, key=lambda x: x.predicted_pic50 or -999.0)
            top_pic50_txt = f"{best.job_id} ({best.predicted_pic50:.2f})"

        self.lbl_results_summary.configure(
            text=f"Showing {len(rows)} / {len(self.results)} complex(es)   |   "
            f"Top Binder Prob: {top_prob_txt}   |   Best pIC50: {top_pic50_txt}"
        )

    def _selected_result(self) -> Optional[JobResult]:
        sel = self.tree_results.selection()
        if not sel:
            messagebox.showinfo("No Selection", "Select a row in the results table first.")
            return None
        return self.results_by_id.get(sel[0])

    def _open_selected_structure(self) -> None:
        r = self._selected_result()
        if r and r.structure_path:
            _open_path_in_os(r.structure_path)
        elif r:
            messagebox.showwarning("No Structure File", f"No .cif/.pdb file recorded for {r.job_id}.")

    def _open_selected_result_dir(self) -> None:
        r = self._selected_result()
        if r and r.result_dir:
            _open_path_in_os(r.result_dir)

    def _export_csv(self) -> None:
        rows = self._filtered_results()
        if not rows:
            messagebox.showinfo("Nothing to Export", "No results available to export.")
            return
        path = filedialog.asksaveasfilename(
            title="Export Results CSV",
            defaultextension=".csv",
            initialfile="easyboltz_results.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        export_results_csv(rows, path)
        messagebox.showinfo("Exported", f"Saved {len(rows)} row(s) to:\n{path}")

    def _export_json(self) -> None:
        rows = self._filtered_results()
        if not rows:
            messagebox.showinfo("Nothing to Export", "No results available to export.")
            return
        path = filedialog.asksaveasfilename(
            title="Export Results JSON",
            defaultextension=".json",
            initialfile="easyboltz_results.json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        export_results_json(rows, path)
        messagebox.showinfo("Exported", f"Saved {len(rows)} row(s) to:\n{path}")

    # ------------------------------------------------------------------
    # Project Save / Load & Lifecycle
    # ------------------------------------------------------------------

    def _save_project(self) -> None:
        if not self._sync_config_from_widgets():
            return
        path = filedialog.asksaveasfilename(
            title="Save EasyBoltz Project",
            defaultextension=".easyboltz.json",
            filetypes=[("EasyBoltz Project", "*.easyboltz.json *.boltzbatch.json *.json"), ("All files", "*.*")],
        )
        if not path:
            return
        payload = {
            "version": __version__,
            "proteins_text": self.txt_fasta.get("1.0", "end"),
            "ligands_text": self.txt_smiles.get("1.0", "end"),
            "desalt": bool(self.var_desalt.get()),
            "canonicalize": bool(self.var_canonicalize.get()),
            "config": self.config_obj.to_dict(),
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        messagebox.showinfo("Project Saved", f"Saved project to:\n{path}")

    def _load_project(self) -> None:
        path = filedialog.askopenfilename(
            title="Load EasyBoltz Project",
            filetypes=[("EasyBoltz Project", "*.easyboltz.json *.boltzbatch.json *.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if "config" in payload:
                self.config_obj = BoltzConfig.from_dict(payload["config"])
                self._populate_widgets_from_config()
            self.var_desalt.set(bool(payload.get("desalt", True)))
            self.var_canonicalize.set(bool(payload.get("canonicalize", False)))
            self.var_pairing_mode.set(
                "1-to-1 Paired" if self.config_obj.pairing_mode == "paired" else "All × All (Cartesian)"
            )
            self.txt_fasta.delete("1.0", "end")
            self.txt_fasta.insert("1.0", str(payload.get("proteins_text", "")))
            self.txt_smiles.delete("1.0", "end")
            self.txt_smiles.insert("1.0", str(payload.get("ligands_text", "")))
            self.parse_proteins_now()
            self.parse_ligands_now()
            self._refresh_previews()
            messagebox.showinfo("Project Loaded", f"Loaded project:\n{path}")
        except Exception as exc:
            messagebox.showerror("Load Error", f"Failed to load project:\n{exc}")

    def _on_close(self) -> None:
        if self.runner is not None and self.runner.is_running:
            if not messagebox.askyesno(
                "Batch Running", "A Boltz-2 batch is currently running. Stop it and exit?"
            ):
                return
            self.runner.stop()
        self._save_user_config()
        self.destroy()


Boltz2BatchApp = EasyBoltzApp
