"""Run provenance: git commit and library versions, recorded in every result/run JSON (P3.2).

Pure stdlib so it can be imported before unsloth/torch.
"""
import importlib.metadata as md
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LIBS = ("torch", "transformers", "trl", "peft", "unsloth", "unsloth_zoo", "bitsandbytes", "accelerate",
        "datasets", "torchao", "numpy", "evalplus")


def git_commit(repo: Path = REPO_ROOT) -> str:
    """HEAD sha, suffixed with '+dirty' if tracked files differ (untracked files are ignored)."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def lib_versions(libs=LIBS) -> dict:
    """Installed version per distribution name; missing packages are omitted."""
    out = {}
    for name in libs:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    return out


def provenance() -> dict:
    import platform
    return {"git_commit": git_commit(), "python": platform.python_version(), "lib_versions": lib_versions()}
