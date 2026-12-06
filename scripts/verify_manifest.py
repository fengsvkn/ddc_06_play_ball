"""Verify delivered files without inference dependencies or hardware access."""
from pathlib import Path
import hashlib
import json


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    failures = []
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            failures.append({"file": name, "reason": "missing or outside project"})
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stat().st_size != expected["bytes"] or digest != expected["sha256"]:
            failures.append({"file": name, "reason": "size or SHA256 mismatch"})
    print(json.dumps({"verified_files": len(manifest["files"]),
                      "pass": not failures, "failures": failures,
                      "actuation": False}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
