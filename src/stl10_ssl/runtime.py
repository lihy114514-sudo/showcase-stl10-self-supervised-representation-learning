from __future__ import annotations

import os
import sys
from pathlib import Path


def configure_torch_dlls() -> None:
    """Make CPU PyTorch load reliably when the project path contains non-ASCII text."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    environment_root = Path(sys.executable).resolve().parent.parent
    torch_lib = environment_root / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib.exists():
        os.add_dll_directory(str(torch_lib))
