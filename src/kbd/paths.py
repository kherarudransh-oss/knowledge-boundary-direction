import os
from pathlib import Path


def _find_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("pyproject.toml not found in any parent directory")


ROOT = Path(os.environ.get("KBD_ROOT", _find_root()))
CONFIGS = ROOT / "configs"
DATA = Path(os.environ.get("KBD_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("KBD_RESULTS", ROOT / "results"))

RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ACTIVATIONS = DATA / "activations"


def ensure_dirs() -> None:
    for p in (RAW, PROCESSED, ACTIVATIONS, RESULTS):
        p.mkdir(parents=True, exist_ok=True)


ensure_dirs()
