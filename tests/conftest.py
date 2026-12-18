import os
import sys
from pathlib import Path


if os.name == "nt" and hasattr(os, "add_dll_directory"):
    torch_lib = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib.exists():
        os.add_dll_directory(str(torch_lib))
