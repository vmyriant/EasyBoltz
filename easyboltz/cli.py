"""Command-line entry point for EasyBoltz."""

from __future__ import annotations

import argparse
import sys

from easyboltz import __version__, detect_environment
from easyboltz.parsers import PIL_AVAILABLE, RDKIT_AVAILABLE


def run_check() -> int:
    """Print environment and dependency diagnostics without opening the GUI."""
    env = detect_environment()
    print(f"EasyBoltz v{__version__}")
    print(f"Python:      {sys.version.split()[0]} ({sys.executable})")
    print(f"RDKit:       {'available' if RDKIT_AVAILABLE else 'not installed'}")
    print(f"Pillow:      {'available' if PIL_AVAILABLE else 'not installed'}")
    if env["boltz_path"]:
        print(f"boltz CLI:   {env['boltz_path']}")
    elif env.get("conda_boltz_envs"):
        envs_str = ", ".join(env["conda_boltz_envs"].keys())
        print(f"boltz CLI:   not on PATH (installed in conda env: {envs_str})")
    else:
        print("boltz CLI:   not found")
    print(f"uvx:         {env['uvx_path'] or 'not found'}")
    print(f"conda/mamba: {env['conda_path'] or 'not found'}")
    if env["conda_envs"]:
        print(f"conda envs:  {', '.join(env['conda_envs'])}")
    print(f"WSL:         {'available' if env['wsl_available'] else 'not found'}")
    if env["gpu_available"]:
        print(f"GPU:         {env['gpu_name']} ({env['gpu_vram_mb']} MiB VRAM)")
        if env["low_vram_warning"]:
            print("WARNING:     GPU VRAM < 8 GiB — consider CPU mode, WSL/HPC script export, or cloud GPU.")
    else:
        print("GPU:         not detected (CPU mode)")
    print(f"Recommended backend: {env['recommended_backend']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="EasyBoltz — Desktop GUI for batch Boltz-2 predictions",
        epilog=(
            "Compatibility note: In Boltz-2 (v2.2.1), --use_potentials on CPU triggers "
            "a Float/BFloat16 dtype error in potentials.py; leave 'Use Potentials' unchecked "
            "for CPU runs."
        ),
    )
    parser.add_argument("--example", action="store_true", help="Preload example FASTA & SMILES inputs")
    parser.add_argument("--check", action="store_true", help="Print environment diagnostics and exit")
    args = parser.parse_args()

    if args.check:
        return run_check()

    from easyboltz.app import EasyBoltzApp

    app = EasyBoltzApp(load_example=args.example)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
