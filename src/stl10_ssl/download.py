from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from .runtime import configure_torch_dlls

configure_torch_dlls()
from torchvision.datasets import STL10

from .config import ARCHIVE_URL, RAW_ROOT, STL10_URL


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_stl10(root: Path = RAW_ROOT) -> dict[str, object]:
    """Download the official STL-10 binary archive through torchvision."""
    root.mkdir(parents=True, exist_ok=True)
    STL10(root=str(root), split="unlabeled", download=True)
    STL10(root=str(root), split="train", folds=0, download=False)
    STL10(root=str(root), split="test", download=False)

    archive = root / "stl10_binary.tar.gz"
    manifest: dict[str, object] = {
        "dataset": "STL-10",
        "official_page": STL10_URL,
        "archive_url": ARCHIVE_URL,
        "accessed_on": date.today().isoformat(),
        "expected_splits": {"unlabeled": 100000, "train_fold_0": 1000, "test": 8000},
        "terms_note": "Use is subject to the STL-10 source terms; this repository does not redistribute images.",
    }
    if archive.exists():
        manifest["archive_sha256"] = sha256(archive)
        manifest["archive_bytes"] = archive.stat().st_size
    (root / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
