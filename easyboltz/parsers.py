"""FASTA protein and SMILES ligand parsers with optional RDKit validation & 2D drawing."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import re
from typing import Any, List, Optional, Sequence, Set, Tuple

from .models import LigandRecord, ProteinRecord

STANDARD_AA: Set[str] = set("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_AA: Set[str] = set("BJOUXZ")

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Descriptors, Draw, rdMolDescriptors
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize
    except ImportError:  # pragma: no cover - older RDKit builds
        rdMolStandardize = None

    RDLogger.DisableLog("rdApp.*")
    RDKIT_AVAILABLE = True
except ImportError:  # pragma: no cover - graceful fallback when RDKit missing
    Chem = None  # type: ignore[assignment]
    AllChem = None  # type: ignore[assignment]
    Descriptors = None  # type: ignore[assignment]
    Draw = None  # type: ignore[assignment]
    rdMolDescriptors = None  # type: ignore[assignment]
    rdMolStandardize = None  # type: ignore[assignment]
    RDKIT_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    PIL_AVAILABLE = False


def _ensure_unique_name(base: str, seen: Set[str]) -> str:
    """Return a unique name by appending _2, _3, ... when duplicates occur."""
    candidate = base.strip() or "entry"
    if candidate not in seen:
        seen.add(candidate)
        return candidate
    idx = 2
    while f"{candidate}_{idx}" in seen:
        idx += 1
    unique = f"{candidate}_{idx}"
    seen.add(unique)
    return unique


def _validate_protein_record(name: str, header: str, raw_seq: str) -> ProteinRecord:
    """Clean and validate an amino acid sequence string."""
    seq = re.sub(r"\s+", "", raw_seq).upper()
    if seq.endswith("*"):
        seq = seq.rstrip("*")
    if not seq:
        return ProteinRecord(
            name=name,
            header=header,
            sequence="",
            valid=False,
            warning="Empty sequence",
        )

    chars = set(seq)
    invalid = sorted(chars - STANDARD_AA - AMBIGUOUS_AA)
    ambiguous = sorted(chars & AMBIGUOUS_AA)

    if invalid:
        return ProteinRecord(
            name=name,
            header=header,
            sequence=seq,
            valid=False,
            warning=f"Invalid characters: {''.join(invalid)}",
        )
    if ambiguous:
        return ProteinRecord(
            name=name,
            header=header,
            sequence=seq,
            valid=True,
            warning=f"Non-standard residue(s): {''.join(ambiguous)}",
        )
    return ProteinRecord(name=name, header=header, sequence=seq, valid=True, warning="")


def parse_fasta_text(text: str) -> List[ProteinRecord]:
    """Parse multi-record FASTA text into validated ProteinRecord instances."""
    records: List[ProteinRecord] = []
    seen_names: Set[str] = set()

    current_header: Optional[str] = None
    seq_lines: List[str] = []
    unnamed_idx = 0

    def _flush() -> None:
        nonlocal unnamed_idx, current_header, seq_lines
        if current_header is None and not seq_lines:
            return
        if current_header is None:
            unnamed_idx += 1
            header = f"protein_{unnamed_idx:03d}"
            raw_name = header
        else:
            header = current_header.strip()
            if header:
                raw_name = header.split()[0]
            else:
                unnamed_idx += 1
                raw_name = f"protein_{unnamed_idx:03d}"
                header = raw_name
        unique_name = _ensure_unique_name(raw_name, seen_names)
        records.append(_validate_protein_record(unique_name, header, "".join(seq_lines)))
        current_header = None
        seq_lines = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            _flush()
            current_header = line[1:].strip()
        else:
            seq_lines.append(line)

    _flush()
    return records


def load_fasta_files(paths: Sequence[str]) -> List[ProteinRecord]:
    """Load and parse one or more FASTA files, preserving unique names across files."""
    combined_chunks: List[str] = []
    for path in paths:
        p = Path(path)
        content = p.read_text(encoding="utf-8-sig")
        if content.strip():
            combined_chunks.append(content)
    return parse_fasta_text("\n".join(combined_chunks))


def _basic_smiles_valid(smi: str) -> Tuple[bool, str]:
    """Minimal syntax fallback check when RDKit is not installed."""
    if not smi or re.search(r"\s", smi):
        return False, "Invalid SMILES"
    paren = 0
    bracket = 0
    for ch in smi:
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
            if paren < 0:
                return False, "Unbalanced parentheses"
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
            if bracket < 0:
                return False, "Unbalanced brackets"
    if paren != 0:
        return False, "Unbalanced parentheses"
    if bracket != 0:
        return False, "Unbalanced brackets"
    return True, ""


def _build_ligand_record(
    name: str,
    original_smiles: str,
    desalt: bool = True,
    canonicalize: bool = False,
) -> LigandRecord:
    """Validate, optionally desalt/canonicalize, and annotate a SMILES string."""
    orig = original_smiles.strip()
    if not orig:
        return LigandRecord(
            name=name,
            original_smiles=orig,
            smiles="",
            valid=False,
            warning="Empty SMILES",
        )

    has_salt = "." in orig
    warnings: List[str] = []
    working_smiles = orig

    if RDKIT_AVAILABLE:
        mol = Chem.MolFromSmiles(orig)
        if mol is None:
            return LigandRecord(
                name=name,
                original_smiles=orig,
                smiles=orig,
                valid=False,
                warning="Invalid SMILES",
                has_salt=has_salt,
            )

        if has_salt:
            if desalt:
                if rdMolStandardize is not None:
                    chooser = rdMolStandardize.LargestFragmentChooser()
                    mol = chooser.choose(mol)
                else:  # pragma: no cover
                    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
                    mol = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), Descriptors.MolWt(m)))
                working_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                warnings.append("Desalted (largest fragment)")
            else:
                warnings.append("Multi-component SMILES (salts break Boltz-2 affinity)")

        if canonicalize:
            working_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

        mw = float(Descriptors.MolWt(mol))
        formula = str(rdMolDescriptors.CalcMolFormula(mol))
        heavy_atoms = int(mol.GetNumHeavyAtoms())

        return LigandRecord(
            name=name,
            original_smiles=orig,
            smiles=working_smiles,
            valid=True,
            warning="; ".join(warnings),
            mw=round(mw, 2),
            formula=formula,
            heavy_atoms=heavy_atoms,
            has_salt=has_salt,
        )

    # Fallback without RDKit
    ok, msg = _basic_smiles_valid(orig)
    if not ok:
        return LigandRecord(
            name=name,
            original_smiles=orig,
            smiles=orig,
            valid=False,
            warning=msg,
            has_salt=has_salt,
        )
    if has_salt:
        if desalt:
            parts = [p for p in orig.split(".") if p]
            working_smiles = max(parts, key=len)
            warnings.append("Desalted (longest fragment; RDKit unavailable)")
        else:
            warnings.append("Multi-component SMILES (salts break Boltz-2 affinity)")
    return LigandRecord(
        name=name,
        original_smiles=orig,
        smiles=working_smiles,
        valid=True,
        warning="; ".join(warnings),
        has_salt=has_salt,
    )


_SMILES_HEADER_KEYS = {"smiles", "smi", "canonical_smiles", "isomeric_smiles", "structure"}
_NAME_HEADER_KEYS = {"name", "id", "compound_id", "ligand", "title", "mol_id", "ligand_id", "compound"}


def _looks_like_smiles(token: str) -> bool:
    """Heuristic check used to identify which column holds SMILES in headerless rows."""
    t = token.strip()
    if not t:
        return False
    if RDKIT_AVAILABLE:
        return Chem.MolFromSmiles(t) is not None
    ok, _ = _basic_smiles_valid(t)
    return ok and any(ch in t for ch in "cCNOSPFClBrI=()[]@#")


def _parse_delimited_smiles(
    text: str,
    delimiter: str,
    desalt: bool,
    canonicalize: bool,
) -> List[LigandRecord]:
    """Parse CSV/TSV text containing SMILES and optional name/ID columns."""
    stream = io.StringIO(text.strip())
    reader = csv.reader(stream, delimiter=delimiter)
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    if not rows:
        return []

    header_lower = [c.strip().lower() for c in rows[0]]
    smi_idx: Optional[int] = None
    name_idx: Optional[int] = None

    for i, col in enumerate(header_lower):
        if smi_idx is None and col in _SMILES_HEADER_KEYS:
            smi_idx = i
        if name_idx is None and col in _NAME_HEADER_KEYS:
            name_idx = i

    has_header = smi_idx is not None
    data_rows = rows[1:] if has_header else rows

    if smi_idx is None:
        # Infer from first non-empty row
        sample = rows[0]
        if len(sample) >= 2:
            if _looks_like_smiles(sample[0]) and not _looks_like_smiles(sample[1]):
                smi_idx, name_idx = 0, 1
            elif _looks_like_smiles(sample[1]) and not _looks_like_smiles(sample[0]):
                smi_idx, name_idx = 1, 0
            else:
                smi_idx, name_idx = 0, 1
        else:
            smi_idx = 0

    records: List[LigandRecord] = []
    seen_names: Set[str] = set()
    auto_idx = 0

    for row in data_rows:
        if smi_idx >= len(row):
            continue
        smi_raw = row[smi_idx].strip()
        if not smi_raw or smi_raw.startswith("#"):
            continue
        if name_idx is not None and name_idx < len(row) and row[name_idx].strip():
            raw_name = row[name_idx].strip()
        else:
            auto_idx += 1
            raw_name = f"lig_{auto_idx:03d}"
        unique_name = _ensure_unique_name(raw_name, seen_names)
        records.append(_build_ligand_record(unique_name, smi_raw, desalt=desalt, canonicalize=canonicalize))

    return records


def parse_smiles_text(
    text: str,
    desalt: bool = True,
    canonicalize: bool = False,
    source_ext: str = "",
) -> List[LigandRecord]:
    """Parse SMILES text from .csv, .tsv, .smi, .smiles, .txt, or pasted input."""
    stripped = text.strip()
    if not stripped:
        return []

    ext = source_ext.lower().lstrip(".")
    if ext == "csv":
        return _parse_delimited_smiles(stripped, ",", desalt=desalt, canonicalize=canonicalize)
    if ext == "tsv":
        return _parse_delimited_smiles(stripped, "\t", desalt=desalt, canonicalize=canonicalize)

    # Auto-detect CSV header in pasted text
    first_non_comment = next(
        (ln.strip() for ln in stripped.splitlines() if ln.strip() and not ln.strip().startswith("#")),
        "",
    )
    if "," in first_non_comment and "\t" not in first_non_comment:
        cols = [c.strip().lower() for c in next(csv.reader([first_non_comment]))]
        if any(c in _SMILES_HEADER_KEYS for c in cols):
            return _parse_delimited_smiles(stripped, ",", desalt=desalt, canonicalize=canonicalize)

    records: List[LigandRecord] = []
    seen_names: Set[str] = set()
    auto_idx = 0

    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if "\t" in line:
            parts = [p.strip() for p in line.split("\t") if p.strip()]
            smi_raw = parts[0]
            raw_name = parts[1] if len(parts) >= 2 else ""
        elif re.search(r"\s+", line):
            parts = line.split(None, 1)
            smi_raw = parts[0].strip()
            raw_name = parts[1].strip() if len(parts) >= 2 else ""
        elif "," in line:
            parts = [p.strip() for p in line.split(",", 1)]
            if len(parts) == 2:
                if _looks_like_smiles(parts[0]):
                    smi_raw, raw_name = parts[0], parts[1]
                elif _looks_like_smiles(parts[1]):
                    raw_name, smi_raw = parts[0], parts[1]
                else:
                    smi_raw, raw_name = parts[0], parts[1]
            else:
                smi_raw, raw_name = line, ""
        else:
            smi_raw, raw_name = line, ""

        if not raw_name:
            auto_idx += 1
            raw_name = f"lig_{auto_idx:03d}"

        unique_name = _ensure_unique_name(raw_name, seen_names)
        records.append(_build_ligand_record(unique_name, smi_raw, desalt=desalt, canonicalize=canonicalize))

    return records


def load_smiles_files(
    paths: Sequence[str],
    desalt: bool = True,
    canonicalize: bool = False,
) -> List[LigandRecord]:
    """Load and parse one or more SMILES/CSV/TSV files with unique ligand names."""
    all_records: List[LigandRecord] = []
    seen_names: Set[str] = set()
    for path in paths:
        p = Path(path)
        content = p.read_text(encoding="utf-8-sig")
        recs = parse_smiles_text(
            content,
            desalt=desalt,
            canonicalize=canonicalize,
            source_ext=p.suffix,
        )
        for rec in recs:
            rec.name = _ensure_unique_name(rec.name, seen_names)
            all_records.append(rec)
    return all_records


def check_3d_conformer(smiles: str) -> Tuple[bool, str]:
    """Pre-flight RDKit ETKDGv3 3D conformer embedding check."""
    if not RDKIT_AVAILABLE:
        return False, "RDKit unavailable — skipped 3D conformer check"

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, "INVALID_SMILES: RDKit cannot parse SMILES"

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42

    res = AllChem.EmbedMolecule(mol_h, params)
    if res >= 0:
        return True, "PASSED (ETKDGv3)"

    params.useRandomCoords = True
    params.maxAttempts = 1000
    params.enforceChirality = False
    res2 = AllChem.EmbedMolecule(mol_h, params)
    if res2 >= 0:
        return True, "WARNING (needed random coords)"

    return False, "FAILED: Could not embed 3D conformer"


def render_ligand_image(smiles: str, size: Tuple[int, int] = (240, 170)) -> Optional[Any]:
    """Render a 2D chemical structure PIL.Image for preview, or None if unavailable."""
    if not RDKIT_AVAILABLE or not PIL_AVAILABLE:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Draw.MolToImage(mol, size=size)
    except Exception:
        return None
