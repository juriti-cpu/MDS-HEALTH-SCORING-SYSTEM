#!/usr/bin/env python3
"""Read all JSON files in a folder and print their contents."""

from __future__ import annotations

import json
from pathlib import Path
import sys


def main() -> int:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    if not folder.is_dir():
        print(f"Error: {folder} is not a directory")
        return 1

    json_files = sorted(folder.glob("*.json"))
    if not json_files:
        print(f"No JSON files found in {folder}")
        return 0

    for path in json_files:
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            print(f"\n=== {path.name} ===")
            print(json.dumps(data, indent=2, sort_keys=True))
        except json.JSONDecodeError as exc:
            print(f"\n=== {path.name} ===")
            print(f"Invalid JSON: {exc}")
        except OSError as exc:
            print(f"\n=== {path.name} ===")
            print(f"Read error: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
