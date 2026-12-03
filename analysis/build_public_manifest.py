"""Hash the allowlisted public text release, excluding its self-referential manifest."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    names = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, text=True).splitlines()
    files = {}
    for name in sorted(set(names) - {"PUBLIC_MANIFEST.json"}):
        path = ROOT / name
        if name.startswith(("manuscript/", "local_archive/", ".ssh/")) or path.is_symlink():
            raise RuntimeError(f"Not a public release path: {name}")
        if path.suffix.lower() not in {".py", ".md", ".csv", ".json", ".txt", ".yml"} and path.name not in {".gitignore", "LICENSE"}:
            raise RuntimeError(f"Review this unexpected file type before publishing: {name}")
        content = path.read_bytes()
        if re.search(rb"-----BEGIN (?:OPENSSH|RSA|EC|DSA)? ?PRIVATE KEY-----", content):
            raise RuntimeError(f"Private key material detected: {name}")
        files[name] = dict(sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))
    payload = dict(release="20261203-raw-reproduction", scope="Raw-source exact fitting workflow, recorded scientific code and aggregate results",
        self_reference_exclusion="PUBLIC_MANIFEST.json excludes itself; generated runs/datasets are not release files", files=files)
    (ROOT / "PUBLIC_MANIFEST.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"hashed {len(files)} public text/code/aggregate files")


if __name__ == "__main__":
    main()
