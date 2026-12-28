"""Run the audit or verify its two outputs by exact recomputation."""

import argparse
import json
import sys
import warnings
from pathlib import Path

from sklearn.exceptions import ConvergenceWarning

from .evaluate import run
from .report import render
from .vendor.holdout import require


def artifacts(result):
    return {
        "manifest.json": (json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n").encode(),
        "report.md": render(result).encode(),
    }


def verify(directory, path=None):
    source = (directory / "manifest.json").read_bytes()
    record = json.loads(source)
    require(isinstance(record, dict) and isinstance(record.get("protocol"), dict),
            "Invalid manifest structure.")
    noise = record["protocol"].get("noise_percent")
    result = run(path, noise)
    for name, expected in artifacts(result).items():
        actual = source if name == "manifest.json" else (directory / name).read_bytes()
        require(actual == expected, f"Replay mismatch in {name}. Check input, code and runtime.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("run", help="Write an audit to a fresh directory")
    create.add_argument("--noise", type=int, default=20, help="Training label flips in percent, 0–40")
    check = commands.add_parser("verify", help="Retrain and compare both files byte for byte")
    for command in (create, check):
        command.add_argument("directory", type=Path)
        command.add_argument("--csv", type=Path, help="Custom UTF-8 binary dataset")
    args = parser.parse_args()
    warnings.simplefilter("error", ConvergenceWarning)
    try:
        if args.action == "verify":
            verify(args.directory, args.csv)
            print("Exact replay passed for manifest.json and report.md")
        else:
            files = artifacts(run(args.csv, args.noise))
            args.directory.mkdir(parents=True, exist_ok=False)
            for name, content in files.items():
                (args.directory / name).write_bytes(content)
            print(files["report.md"].decode())
    except (OSError, ValueError, ConvergenceWarning) as error:
        sys.exit(f"Audit stopped. {error}")


if __name__ == "__main__":
    main()
