#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import print_function

import argparse
import sys

try:
    from cli import cli
except ImportError:
    cli = None


SCP_USER = "juriti"
SCP_HOST = "173.39.52.149"
SCP_BASE_PATH = "ws/juriti-bgl/mds-llm-p2"
DEFAULT_DEST = "bootflash:"

DEFAULT_FILES = [
    "mds_ai_custom.py",
    "on_switch_inference.py",
    "on_switch_health_scorer.py",
]

EXPORTED_MODEL_FILES = [
    "exported_models/slowdrain_within_60s_logic.py",
    "exported_models/slowdrain_within_180s_logic.py",
    "exported_models/slowdrain_within_300s_logic.py",
    "exported_models/oversub_within_60s_logic.py",
    "exported_models/oversub_within_180s_logic.py",
    "exported_models/oversub_within_300s_logic.py",
    "exported_models/protocol_health_logic.py",
    "exported_models/system_resources_logic.py",
    "exported_models/sfp_transceiver_health_logic.py",
]


def _normalize_dest(dest):
    d = (dest or DEFAULT_DEST).strip()
    if not d:
        return DEFAULT_DEST
    if ":" in d and not d.startswith("/"):
        return d
    if d == "/bootflash" or d == "/bootflash/":
        return "bootflash:"
    return d


def _join_remote_path(rel_path):
    rel_path = rel_path.replace("\\", "/").lstrip("/")
    return "scp://{0}@{1}/{2}/{3}".format(
        SCP_USER,
        SCP_HOST,
        SCP_BASE_PATH.strip("/"),
        rel_path
    )


def _join_dest_path(dest, rel_path):
    rel_path = rel_path.replace("\\", "/").lstrip("/")
    if ":" in dest and not dest.startswith("/"):
        if dest.endswith(":"):
            return dest + rel_path
        return dest.rstrip("/") + "/" + rel_path
    return dest.rstrip("/") + "/" + rel_path


def _run_cli(cmd, allow_fail=False):
    print("+ {0}".format(cmd))
    if cli is None:
        raise RuntimeError("NX-OS cli module is not available in this Python environment")

    try:
        out = cli(cmd)
        if out:
            print(out)
        return 0
    except Exception as e:
        if allow_fail:
            print("WARN: {0}".format(e))
            return 1
        print("ERROR: command failed: {0}".format(e))
        return 1


def _ensure_parent_dirs(paths, dest, dry_run):
    made = set()

    for rel_path in paths:
        rel_path = rel_path.replace("\\", "/").lstrip("/")
        parts = rel_path.split("/")[:-1]
        if not parts:
            continue

        current = dest
        if ":" in dest and not dest.startswith("/"):
            for p in parts:
                if current.endswith(":"):
                    current = current + p
                else:
                    current = current.rstrip("/") + "/" + p
                made.add(current)
        else:
            current = dest.rstrip("/")
            for p in parts:
                current = current + "/" + p
                made.add(current)

    for directory in sorted(made):
        cmd = "mkdir {0}".format(directory)
        print("+ {0}".format(cmd))
        if dry_run:
            continue
        _run_cli(cmd, allow_fail=True)


def _build_file_list(no_models, extra_files_csv):
    files = list(DEFAULT_FILES)

    if not no_models:
        files.extend(EXPORTED_MODEL_FILES)

    if extra_files_csv:
        for f in extra_files_csv.split(","):
            f = f.strip()
            if f:
                files.append(f)

    seen = set()
    result = []
    for item in files:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _copy_files(file_list, dest, dry_run):
    _ensure_parent_dirs(file_list, dest, dry_run)

    for rel_path in file_list:
        src = _join_remote_path(rel_path)
        dst = _join_dest_path(dest, rel_path)
        cmd = "copy {0} {1}".format(src, dst)

        if dry_run:
            print("+ {0}".format(cmd))
            continue

        rc = _run_cli(cmd, allow_fail=False)
        if rc != 0:
            return rc

    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Pull inference files from SCP server onto switch (run on switch)"
    )
    parser.add_argument(
        "--dest",
        default=DEFAULT_DEST,
        help="Destination on switch (default: bootflash:)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing"
    )
    parser.add_argument(
        "--no-models",
        action="store_true",
        help="Do not copy exported_models files"
    )
    parser.add_argument(
        "--files",
        default="",
        help="Comma-separated extra relative files to copy from SCP base path"
    )
    args = parser.parse_args()

    dest = _normalize_dest(args.dest)
    files = _build_file_list(args.no_models, args.files)

    print("SCP source: scp://{0}@{1}/{2}/".format(SCP_USER, SCP_HOST, SCP_BASE_PATH))
    print("Destination: {0}".format(dest))
    print("Files to copy: {0}".format(len(files)))

    return _copy_files(files, dest, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())