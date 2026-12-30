"""Environment detection, command building, backend verification, and threaded batch runner."""

from __future__ import annotations

import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import BatchJob, BoltzConfig, JobResult
from .results import scan_boltz_outputs


def windows_to_wsl_path(path: str) -> str:
    """Convert a Windows path (C:\\foo\\bar) into a WSL path (/mnt/c/foo/bar)."""
    if not path:
        return path
    p = path.strip()
    if p.startswith("/"):
        return p
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return p.replace("\\", "/")


def _is_file_safe(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _is_dir_safe(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _prefer_conda_exe(found: str) -> str:
    """Prefer Scripts/conda.exe over condabin/conda.bat on Windows to avoid batch overhead."""
    p = Path(found)
    if p.suffix.lower() in (".bat", ".cmd"):
        candidates = (
            p.parent.parent / "Scripts" / "conda.exe",
            p.parent.parent.parent / "Scripts" / "conda.exe",
        )
        for exe in candidates:
            if _is_file_safe(exe):
                return str(exe)
    return found


def _find_conda_executable() -> Optional[str]:
    """Locate conda or mamba executable on PATH or standard user install folders."""
    for name in ("conda", "mamba", "micromamba"):
        found = shutil.which(name)
        if found:
            return _prefer_conda_exe(found)
    home = Path.home()
    candidates = [
        home / "miniconda3" / "Scripts" / "conda.exe",
        home / "miniforge3" / "Scripts" / "conda.exe",
        home / "anaconda3" / "Scripts" / "conda.exe",
        home / "miniconda3" / "condabin" / "conda.bat",
        home / "miniforge3" / "condabin" / "conda.bat",
        home / "anaconda3" / "condabin" / "conda.bat",
    ]
    for cand in candidates:
        if _is_file_safe(cand):
            return str(cand)
    return None


def _conda_env_roots(conda_bin: Optional[str] = None) -> List[Path]:
    """Return deduplicated existing Conda `envs` directories."""
    home = Path.home()
    raw_roots = [
        home / "miniconda3" / "envs",
        home / "miniforge3" / "envs",
        home / "anaconda3" / "envs",
    ]
    if conda_bin:
        p = Path(conda_bin)
        raw_roots.append(p.parent.parent / "envs")

    roots: List[Path] = []
    seen: set[str] = set()
    for root in raw_roots:
        try:
            key = os.path.normcase(os.path.normpath(str(root)))
        except OSError:
            key = str(root)
        if key in seen:
            continue
        if _is_dir_safe(root):
            seen.add(key)
            roots.append(root)
    return roots


def _discover_conda_envs(conda_bin: Optional[str] = None) -> List[str]:
    """Enumerate Conda environment names from standard user directories."""
    envs: List[str] = []
    for root in _conda_env_roots(conda_bin):
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for child in children:
            if _is_dir_safe(child) and not child.name.startswith("."):
                if child.name not in envs:
                    envs.append(child.name)
    return envs


def _find_boltz_in_conda_envs(conda_bin: Optional[str] = None) -> Dict[str, str]:
    """Locate `boltz` CLI executables inside discovered Conda environments."""
    found: Dict[str, str] = {}
    rel_candidates = (
        (Path("Scripts") / "boltz.exe", Path("Scripts") / "boltz")
        if os.name == "nt"
        else (Path("bin") / "boltz",)
    )
    for root in _conda_env_roots(conda_bin):
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for child in children:
            if not _is_dir_safe(child) or child.name.startswith(".") or child.name in found:
                continue
            for rel in rel_candidates:
                exe = child / rel
                if _is_file_safe(exe):
                    found[child.name] = str(exe)
                    break
    return found


def _detect_gpu() -> Dict[str, Any]:
    """Probe NVIDIA GPU name and VRAM via nvidia-smi."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {"gpu_available": False, "gpu_name": "", "gpu_vram_mb": 0, "low_vram_warning": False}
    try:
        proc = subprocess.run(
            [nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"gpu_available": False, "gpu_name": "", "gpu_vram_mb": 0, "low_vram_warning": False}
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0] if parts else "NVIDIA GPU"
        vram_mb = 0
        if len(parts) >= 2:
            m = re.search(r"(\d+)", parts[1])
            if m:
                vram_mb = int(m.group(1))
        return {
            "gpu_available": True,
            "gpu_name": name,
            "gpu_vram_mb": vram_mb,
            "low_vram_warning": 0 < vram_mb < 8192,
        }
    except Exception:
        return {"gpu_available": False, "gpu_name": "", "gpu_vram_mb": 0, "low_vram_warning": False}


def detect_environment() -> Dict[str, Any]:
    """Detect local Boltz-2 backends, Conda environments, WSL, uvx, and GPU capabilities."""
    local_boltz = Path.home() / ".local" / "bin" / "boltz"
    boltz_bin = shutil.which("boltz") or (str(local_boltz) if _is_file_safe(local_boltz) else None)
    uvx_bin = shutil.which("uvx")
    wsl_bin = shutil.which("wsl") or shutil.which("wsl.exe")
    conda_bin = _find_conda_executable()
    conda_envs = _discover_conda_envs(conda_bin)
    conda_boltz_envs = _find_boltz_in_conda_envs(conda_bin)
    gpu_info = _detect_gpu()

    recommended_conda_env = ""
    if conda_boltz_envs:
        if "boltz2" in conda_boltz_envs:
            recommended_conda_env = "boltz2"
        elif "boltz" in conda_boltz_envs:
            recommended_conda_env = "boltz"
        else:
            recommended_conda_env = next(iter(conda_boltz_envs))
    elif conda_envs:
        for env_name in conda_envs:
            if "boltz" in env_name.lower():
                recommended_conda_env = env_name
                break

    recommended_backend = "boltz"
    if boltz_bin:
        recommended_backend = "boltz"
    elif conda_boltz_envs and conda_bin:
        recommended_backend = "conda"
    elif uvx_bin:
        recommended_backend = "uvx"
    elif any("boltz" in e.lower() for e in conda_envs) and conda_bin:
        recommended_backend = "conda"
    elif wsl_bin:
        recommended_backend = "wsl"
    elif conda_bin:
        recommended_backend = "conda"

    return {
        "boltz_path": boltz_bin,
        "uvx_path": uvx_bin,
        "conda_path": conda_bin,
        "conda_envs": conda_envs,
        "conda_boltz_envs": conda_boltz_envs,
        "recommended_conda_env": recommended_conda_env,
        "wsl_available": wsl_bin is not None,
        "recommended_backend": recommended_backend,
        **gpu_info,
    }


def resolve_accelerator(config: BoltzConfig) -> str:
    """Resolve 'auto' accelerator to 'gpu' or 'cpu' based on available VRAM."""
    if config.accelerator in ("gpu", "cpu"):
        return config.accelerator
    gpu = _detect_gpu()
    if gpu["gpu_available"] and gpu["gpu_vram_mb"] >= 6144:
        return "gpu"
    return "cpu"


_resolve_accelerator = resolve_accelerator


def _build_backend_prefix(config: BoltzConfig, include_predict: bool = True) -> List[str]:
    """Build the command prefix for the selected execution backend."""
    backend = config.backend
    if backend == "conda":
        conda_bin = _find_conda_executable() or "conda"
        prefix = [conda_bin, "run", "--no-capture-output"]
        if config.conda_env.strip():
            prefix.extend(["-n", config.conda_env.strip()])
        prefix.append("boltz")
    elif backend == "uvx":
        prefix = ["uvx", "--python", "3.11", "--from", "boltz", "boltz"]
    elif backend == "wsl":
        prefix = ["wsl"]
        if config.wsl_distro.strip():
            prefix.extend(["-d", config.wsl_distro.strip()])
        prefix.extend(shlex.split(config.wsl_command.strip() or "boltz"))
    elif backend == "custom":
        tokens = shlex.split(config.custom_prefix.strip() or "boltz")
        if include_predict and "predict" in tokens:
            return tokens
        prefix = tokens
    else:
        exe = config.executable_path.strip() or "boltz"
        prefix = [exe]

    if include_predict:
        prefix.append("predict")
    return prefix


def build_boltz_command(input_path: str, config: BoltzConfig) -> List[str]:
    """Construct the full `boltz predict` CLI invocation for a file or directory."""
    is_wsl = config.backend == "wsl"
    cmd = _build_backend_prefix(config, include_predict=True)

    target_in = windows_to_wsl_path(input_path) if is_wsl else str(input_path)
    target_out = windows_to_wsl_path(config.output_dir) if is_wsl else str(config.output_dir)
    accel = _resolve_accelerator(config)

    cmd.extend(
        [
            target_in,
            "--out_dir",
            target_out,
            "--model",
            config.model,
            "--accelerator",
            accel,
            "--devices",
            str(max(1, int(config.devices))),
            "--recycling_steps",
            str(max(1, int(config.recycling_steps))),
            "--sampling_steps",
            str(max(2, int(config.sampling_steps))),
            "--diffusion_samples",
            str(max(1, int(config.diffusion_samples))),
            "--output_format",
            config.output_format,
        ]
    )

    if config.model == "boltz2" and config.predict_affinity:
        cmd.extend(
            [
                "--sampling_steps_affinity",
                str(max(2, int(config.sampling_steps_affinity))),
                "--diffusion_samples_affinity",
                str(max(1, int(config.diffusion_samples_affinity))),
            ]
        )
        if config.affinity_mw_correction:
            cmd.append("--affinity_mw_correction")

    if config.msa_mode == "server":
        cmd.append("--use_msa_server")
        if config.msa_server_url.strip():
            cmd.extend(["--msa_server_url", config.msa_server_url.strip()])

    if config.use_potentials:
        cmd.append("--use_potentials")
    if config.no_kernels or (accel == "cpu" and config.model == "boltz2"):
        cmd.append("--no_kernels")
    if config.override:
        cmd.append("--override")
    if config.cache_dir.strip():
        cache_val = windows_to_wsl_path(config.cache_dir.strip()) if is_wsl else config.cache_dir.strip()
        cmd.extend(["--cache", cache_val])
    if config.extra_args.strip():
        cmd.extend(shlex.split(config.extra_args.strip()))

    return cmd


def test_backend(config: BoltzConfig, timeout: int = 90) -> Tuple[bool, str]:
    """Run `<backend> --help` to verify Boltz-2 is reachable and executable."""
    if config.backend == "conda" and not config.conda_env.strip():
        return False, "Please specify a Conda Env Name (e.g. 'boltz2')."
    cmd = _build_backend_prefix(config, include_predict=False) + ["--help"]
    creationflags = 0
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        creationflags = subprocess.CREATE_NO_WINDOW
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            creationflags=creationflags,
        )
        if proc.returncode == 0:
            return True, f"Backend ready! Command succeeded:\n{' '.join(cmd)}"
        snippet = (proc.stderr or proc.stdout).strip()[:400]
        return False, f"Exit code {proc.returncode} running:\n{' '.join(cmd)}\n\n{snippet}"
    except FileNotFoundError:
        return False, f"Executable not found: '{cmd[0]}'.\nInstall Boltz-2 or choose another backend."
    except subprocess.TimeoutExpired:
        return (
            False,
            f"Timed out after {timeout}s running:\n{' '.join(cmd)}\n\n"
            "Note: Cold PyTorch/Boltz imports via Conda on Windows can take 15–45s.",
        )
    except Exception as exc:
        return False, f"Error testing backend: {exc}"


def _clear_processed_cache(output_dir: str, target_name: str) -> bool:
    """Remove Boltz-2's cached `processed/` folder so updated YAMLs are re-parsed.

    Preserves sibling directories such as `msa/`.
    """
    processed_dir = Path(output_dir) / f"boltz_results_{target_name}" / "processed"
    if _is_dir_safe(processed_dir):
        shutil.rmtree(processed_dir, ignore_errors=True)
        return True
    return False


def _result_freshness(res: JobResult, min_mtime: Optional[float]) -> Tuple[bool, bool]:
    """Return (has_fresh_structure, has_fresh_affinity) for a parsed JobResult."""
    if not res.result_dir:
        return False, False
    job_dir = Path(res.result_dir)
    if not _is_dir_safe(job_dir):
        return False, False

    def _any_fresh(patterns: Sequence[str]) -> bool:
        for pat in patterns:
            try:
                matches = list(job_dir.glob(pat))
            except OSError:
                continue
            for p in matches:
                try:
                    if not p.is_file():
                        continue
                    if min_mtime is None or p.stat().st_mtime >= min_mtime:
                        return True
                except OSError:
                    continue
        return False

    has_struct = _any_fresh(("confidence_*.json", "*.cif", "*.pdb"))
    has_affinity = _any_fresh(("affinity_*.json",))
    return has_struct, has_affinity


def _classify_final_job_status(
    has_struct: bool,
    has_aff: bool,
    expect_affinity: bool,
    rc: int,
    cancelled: bool,
) -> Tuple[str, str]:
    """Determine final (status, error_message) for a job after subprocess exit."""
    complete = has_struct and (not expect_affinity or has_aff)
    if complete:
        return "Done", ""
    if cancelled:
        return "Cancelled", "Stopped by user"
    if has_struct and expect_affinity and not has_aff:
        msg = f"Affinity failed (exit code {rc})" if rc != 0 else "Affinity output missing"
        return "Failed", msg
    msg = f"No output (exit code {rc})" if rc != 0 else "Output missing"
    return "Failed", msg


class BoltzBatchRunner:
    """Runs Boltz-2 predictions in a background thread and emits live UI events."""

    def __init__(
        self,
        jobs: Sequence[BatchJob],
        config: BoltzConfig,
        inputs_dir: Path,
        event_queue: "queue.Queue[Dict[str, Any]]",
    ) -> None:
        self.jobs = list(jobs)
        self.config = config
        self.inputs_dir = Path(inputs_dir)
        self.event_queue = event_queue
        self._stop_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen[str]] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the batch worker thread."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="BoltzBatchWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Request cooperative cancellation and terminate the active subprocess tree."""
        self._stop_event.set()
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            self._terminate_process_tree(proc)

    def _emit(self, event_type: str, **payload: Any) -> None:
        self.event_queue.put({"type": event_type, **payload})

    @staticmethod
    def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    capture_output=True,
                    check=False,
                    timeout=10,
                )
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _run_subprocess(self, cmd: List[str]) -> int:
        self._emit("log", text=f"$ {' '.join(cmd)}\n")
        creationflags = 0
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW

        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        if _resolve_accelerator(self.config) == "cpu":
            n_threads = str(min(8, max(1, os.cpu_count() or 4)))
            env.setdefault("OMP_NUM_THREADS", n_threads)
            env.setdefault("MKL_NUM_THREADS", n_threads)

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
            )
        except FileNotFoundError:
            self._emit("log", text=f"[ERROR] Executable not found: {cmd[0]}\n")
            return 127
        except Exception as exc:
            self._emit("log", text=f"[ERROR] Failed to launch process: {exc}\n")
            return 1

        with self._proc_lock:
            self._active_proc = proc

        assert proc.stdout is not None
        for line in proc.stdout:
            if self._stop_event.is_set():
                break
            self._emit("log", text=line)

        if self._stop_event.is_set() and proc.poll() is None:
            self._terminate_process_tree(proc)

        rc = proc.wait()
        with self._proc_lock:
            self._active_proc = None
        return rc

    def _existing_completed_map(self) -> Dict[str, Any]:
        results = scan_boltz_outputs(self.config.output_dir)
        return {r.job_id: r for r in results}

    def _run(self) -> None:
        start_time = time.time()
        total = len(self.jobs)
        completed = 0
        failed = 0
        skipped = 0

        if self.config.dry_run:
            self._emit("log", text="[DRY RUN] YAMLs generated. Skipping subprocess execution.\n")
            for job in self.jobs:
                self._emit("job_status", job_id=job.job_id, status="Skipped", error="Dry run")
                skipped += 1
            self._emit(
                "finished",
                total=total,
                completed=completed,
                failed=failed,
                skipped=skipped,
                cancelled=False,
                elapsed=time.time() - start_time,
            )
            return

        job_ids = {j.job_id for j in self.jobs}
        expect_affinity = self.config.model == "boltz2" and self.config.predict_affinity
        min_mtime = (start_time - 1.0) if self.config.override else None

        try:
            if self.config.execution_mode == "directory":
                self._emit("log", text=f"[BATCH] Running directory mode on {self.inputs_dir}\n")
                if self.config.override and _clear_processed_cache(self.config.output_dir, self.inputs_dir.name):
                    self._emit(
                        "log",
                        text="[OVERRIDE] Cleared cached Boltz-2 processed/ inputs so updated YAML settings "
                        "(e.g. affinity, constraints) take effect.\n",
                    )
                for job in self.jobs:
                    self._emit("job_status", job_id=job.job_id, status="Running", error="")

                poll_stop = threading.Event()
                seen_struct: set[str] = set()
                seen_done: set[str] = set()

                def _poller() -> None:
                    while not poll_stop.wait(1.0):
                        if self._stop_event.is_set():
                            break
                        found = self._existing_completed_map()
                        for jid, res in found.items():
                            if jid not in job_ids:
                                continue
                            has_struct, has_affinity = _result_freshness(res, min_mtime)
                            if expect_affinity:
                                if has_struct and has_affinity and jid not in seen_done:
                                    seen_done.add(jid)
                                    self._emit("job_result", result=res)
                                    self._emit("job_status", job_id=jid, status="Done", error="")
                                elif has_struct and jid not in seen_struct and jid not in seen_done:
                                    seen_struct.add(jid)
                                    self._emit("job_result", result=res)
                                    self._emit("job_status", job_id=jid, status="Affinity...", error="")
                            else:
                                if has_struct and jid not in seen_done:
                                    seen_done.add(jid)
                                    self._emit("job_result", result=res)
                                    self._emit("job_status", job_id=jid, status="Done", error="")
                        self._emit(
                            "progress",
                            completed=len(seen_done),
                            failed=0,
                            skipped=0,
                            total=total,
                            elapsed=time.time() - start_time,
                        )

                poller = threading.Thread(target=_poller, daemon=True)
                poller.start()
                cmd = build_boltz_command(str(self.inputs_dir), self.config)
                rc = self._run_subprocess(cmd)
                poll_stop.set()
                poller.join(timeout=2.0)

                final_results = self._existing_completed_map()
                for job in self.jobs:
                    res = final_results.get(job.job_id)
                    has_struct, has_aff = _result_freshness(res, min_mtime) if res is not None else (False, False)
                    if res is not None and has_struct:
                        self._emit("job_result", result=res)
                    status, err = _classify_final_job_status(
                        has_struct=has_struct,
                        has_aff=has_aff,
                        expect_affinity=expect_affinity,
                        rc=rc,
                        cancelled=self._stop_event.is_set(),
                    )
                    self._emit("job_status", job_id=job.job_id, status=status, error=err)
                    if status == "Done":
                        completed += 1
                    elif status == "Failed":
                        failed += 1
            else:
                # Per-job sequential mode
                existing = self._existing_completed_map() if (self.config.skip_existing and not self.config.override) else {}
                hb_stop = threading.Event()

                def _heartbeat() -> None:
                    while not hb_stop.wait(1.0):
                        if self._stop_event.is_set():
                            break
                        self._emit(
                            "progress",
                            completed=completed,
                            failed=failed,
                            skipped=skipped,
                            total=total,
                            elapsed=time.time() - start_time,
                        )

                hb = threading.Thread(target=_heartbeat, daemon=True)
                hb.start()
                try:
                    for job in self.jobs:
                        if self._stop_event.is_set():
                            self._emit("job_status", job_id=job.job_id, status="Cancelled", error="Stopped by user")
                            continue

                        if job.job_id in existing:
                            skipped += 1
                            self._emit("job_result", result=existing[job.job_id])
                            self._emit("job_status", job_id=job.job_id, status="Skipped", error="Already completed")
                            self._emit(
                                "progress",
                                completed=completed,
                                failed=failed,
                                skipped=skipped,
                                total=total,
                                elapsed=time.time() - start_time,
                            )
                            continue

                        self._emit("log", text=f"\n=== [{completed + failed + skipped + 1}/{total}] {job.job_id} ===\n")
                        if self.config.override and _clear_processed_cache(self.config.output_dir, job.job_id):
                            self._emit(
                                "log",
                                text="[OVERRIDE] Cleared cached Boltz-2 processed/ inputs so updated YAML settings "
                                "(e.g. affinity, constraints) take effect.\n",
                            )
                        self._emit("job_status", job_id=job.job_id, status="Running", error="")
                        cmd = build_boltz_command(job.yaml_path, self.config)
                        rc = self._run_subprocess(cmd)

                        found = self._existing_completed_map()
                        res = found.get(job.job_id)
                        has_struct, has_aff = _result_freshness(res, min_mtime) if res is not None else (False, False)
                        if res is not None and has_struct:
                            self._emit("job_result", result=res)
                        status, err = _classify_final_job_status(
                            has_struct=has_struct,
                            has_aff=has_aff,
                            expect_affinity=expect_affinity,
                            rc=rc,
                            cancelled=self._stop_event.is_set(),
                        )
                        self._emit("job_status", job_id=job.job_id, status=status, error=err)
                        if status == "Done":
                            completed += 1
                        elif status == "Failed":
                            failed += 1

                        self._emit(
                            "progress",
                            completed=completed,
                            failed=failed,
                            skipped=skipped,
                            total=total,
                            elapsed=time.time() - start_time,
                        )
                finally:
                    hb_stop.set()
                    hb.join(timeout=2.0)
        except Exception as exc:
            self._emit("error", message=str(exc))

        self._emit(
            "finished",
            total=total,
            completed=completed,
            failed=failed,
            skipped=skipped,
            cancelled=self._stop_event.is_set(),
            elapsed=time.time() - start_time,
        )
