"""Build the exact reader payload using the checked-in SHA256SUMS manifest."""
import argparse
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def build(output):
    output = Path(output).resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("Place archive outside the source tree")
    specs = {}
    for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        p = ROOT / name
        if name in specs or not p.resolve().is_relative_to(ROOT) or p.is_symlink():
            raise ValueError(f"Unsafe or duplicate manifest path: {name}")
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
        specs[name] = p
    specs["SHA256SUMS.txt"] = ROOT / "SHA256SUMS.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, path in sorted(specs.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 29, 0, 0, 0))
            info.create_system = 3
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, path.read_bytes(), compresslevel=9)
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None or set(z.namelist()) != set(specs):
            raise ValueError("Archive integrity failure")
    print(f"{len(specs)} files; SHA256 {hashlib.sha256(output.read_bytes()).hexdigest()}")
    return output

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    build(parser.parse_args().output)
