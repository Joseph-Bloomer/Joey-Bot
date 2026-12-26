"""Find the Python that has the project's dependencies, for the other hooks to import.

settings.json starts hooks with whatever `python` is on PATH. That is usually the system
Python, which has no pytest or ruff: those are installed in .venv.
"""
import sys
from pathlib import Path


def project_python(project: str | Path) -> str:
    """Return the project's .venv Python, or the current one if there is no .venv."""
    venv = Path(project) / ".venv"
    for python in (venv / "Scripts" / "python.exe", venv / "bin" / "python"):
        if python.is_file():
            return str(python)
    return sys.executable
