"""Paths to the vendored yolov7/ tree and release weights.

Upstream uses top-level package names (models, utils), so yolov7/ has to be
at the front of sys.path. Keep all path handling in this file.
"""
import importlib.util
import subprocess
import sys
import urllib.request
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
YOLOV7_DIR = REPO_ROOT / "yolov7"
YOLOV7_COMMIT = "a207844b1ce82d204ab36d87d496728d3d2348e7"  # upstream main, 2023-11-03
WEIGHTS_DIR = REPO_ROOT / "weights"
RELEASE_URL = "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/"
RELEASE_ASSETS = {
    "yolov7.pt", "yolov7x.pt", "yolov7-w6.pt", "yolov7-e6.pt", "yolov7-d6.pt", "yolov7-e6e.pt",
    "yolov7-tiny.pt", "yolov7_training.pt", "yolov7x_training.pt", "yolov7-w6_training.pt",
    "yolov7-e6_training.pt", "yolov7-d6_training.pt", "yolov7-e6e_training.pt",
}

_test_module = None


def ensure_importable() -> None:
    if not (YOLOV7_DIR / "models" / "yolo.py").is_file():
        raise ImportError(f"Official YOLOv7 code not found at {YOLOV7_DIR}. It is checked in next to kd/; "
                          "see README 'Layout'.")
    path = str(YOLOV7_DIR)
    if sys.path[:1] != [path]:
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    for name in ("models", "utils"):
        mod = sys.modules.get(name)
        origin = getattr(mod, "__file__", None) or ""
        if mod is not None and not origin.startswith(path):
            raise ImportError(f"a different top-level module {name!r} ({origin or mod}) was imported before kd; "
                              "the official YOLOv7 code needs that name. Import kd first.")
    # upstream deprecation noise on torch 2.5
    warnings.filterwarnings("ignore", message=r".*torch\.meshgrid.*indexing", category=UserWarning)
    warnings.filterwarnings("ignore", message=r".*weights_only=False.*", category=FutureWarning)
    warnings.filterwarnings("ignore", message=r".*torch\.cuda\.amp\..*is deprecated", category=FutureWarning)
    warnings.filterwarnings("ignore", message=r".*np\.int.*", category=DeprecationWarning)


def official_test():
    # loaded by path: `import test` would pick up the stdlib package
    global _test_module
    if _test_module is None:
        spec = importlib.util.spec_from_file_location("yolov7_official_test", YOLOV7_DIR / "test.py")
        _test_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_test_module)
    return _test_module


def download_release(name: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {RELEASE_URL + name} -> {dest}")
    urllib.request.urlretrieve(RELEASE_URL + name, tmp)
    tmp.rename(dest)
    return dest


def resolve_weight(value, default_name: str):
    """True -> weights/<default_name>. Release asset names are downloaded if missing."""
    if value in (None, False, "", "none", "null"):
        return None
    path = WEIGHTS_DIR / default_name if value is True else Path(str(value))
    if not path.is_absolute():
        path = (WEIGHTS_DIR / path) if path.parent == Path(".") and path.name in RELEASE_ASSETS else REPO_ROOT / path
    if not path.is_file():
        if path.name in RELEASE_ASSETS:
            download_release(path.name, path)
        else:
            raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def git_info() -> dict:
    def _git(*args):
        try:
            return subprocess.run(
                ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=10, check=True
            ).stdout.strip()
        except Exception:
            return None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit or "unknown",
        "dirty": bool(status) if status is not None else None,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "yolov7_commit": YOLOV7_COMMIT,
    }
