"""Maintain the release manifest from Git's tracked paths, on Linux or Windows."""

import argparse
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SHA256SUMS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace SHA256SUMS after review")
    args = parser.parse_args()
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--", ":!SHA256SUMS"], cwd=ROOT
    ).decode("utf-8").split("\0")[:-1]
    if not names or len(names) != len(set(names)) or any("\n" in p or "\r" in p for p in names):
        raise SystemExit("Expected unique, single-line tracked paths")
    if args.write:
        lines = []
        for name in names:
            with (ROOT / name).open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            lines.append(f"{digest}  {name}\n")
        MANIFEST.write_bytes("".join(lines).encode("utf-8"))
    else:
        # Content checks also run in a source archive, where Git isn't available.
        paths = [line.partition("  ")[2] for line in MANIFEST.read_text("utf-8").splitlines()]
        if paths != names:
            raise SystemExit("SHA256SUMS must list every tracked file in Git order except itself")
    print(f"Manifest covers {len(names)} tracked files.")


if __name__ == "__main__":
    main()
