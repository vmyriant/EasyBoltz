"""Entry point for EasyBoltz."""

from __future__ import annotations

from easyboltz.cli import main, run_check

__all__ = ["main", "run_check"]

if __name__ == "__main__":
    raise SystemExit(main())
