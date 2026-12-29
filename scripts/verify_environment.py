import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

if sys.version_info[:2] != (3, 12):
    raise SystemExit("Python 3.12 is required")

requirements = Path(__file__).resolve().parents[1] / "environment/requirements-core.txt"
for line in requirements.read_text(encoding="utf-8").splitlines():
    package, expected = line.split("==")
    actual = version(package)
    if actual != expected:
        raise SystemExit(f"{package}: expected {expected}, found {actual}")
    import_module("sklearn" if package == "scikit-learn" else package)
    print(f"{package}=={actual}")
