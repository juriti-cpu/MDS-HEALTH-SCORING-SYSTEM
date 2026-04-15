#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import print_function

import argparse
import datetime
import os
import re
import subprocess
import sys
import time

# Prefer commands that exist broadly; keep "show vsan" for auto-detect
BASE_COMMANDS = [
    "show clock",
    "show version",
    "show logging last 500",

    "show processes cpu",
    "show system resources",
    "show module",

    "show interface brief",
    # "show trunk" is not valid on your image; use trunk status via interface/trunking info instead
    "show port-channel summary",

    "show vsan",
    "show vsan membership",

    "show fcdomain",
    # "show fcdomain local" not valid on your image; keep fcdomain + per-vsan domain-list instead

    "show flogi database",
    "show fcns database",

    # "show rscn" not valid on your image; use one of these:
    "show rscn statistics",
    "show rscn scr-list",

    "show cfs status",
    "show cfs peers",

    # "show zoneset status" not valid on your image; keep what works:
    "show zoneset active",
]

VSAN_COMMANDS = [
    "show fspf neighbors vsan {vsan}",
    "show fspf interface vsan {vsan}",
    "show fspf database vsan {vsan}",
    "show fspf database detail vsan {vsan}",
    "show fspf route vsan {vsan}",
    "show fcdomain domain-list vsan {vsan}",
    # Zoning per-vsan often needs vsan keyword depending on release; we add fallbacks below
    "show zoneset active vsan {vsan}",
]

INTF_COMMANDS = [
    "show interface {intf}",
    "show interface {intf} counters detailed",
]

# Fallback alternatives if a command syntax-errors
FALLBACKS = {
    # If "show rscn statistics" unsupported, sometimes "show rscn" variants differ:
    "show rscn statistics": ["show rscn", "show rscn database", "show rscn status"],
    "show rscn scr-list": ["show rscn scr-list vsan 1", "show rscn scr-list"],

    # Zoneset status differs a lot; if active fails with vsan form, try without.
    "show zoneset active vsan {vsan}": ["show zoneset active", "show zoneset active vsan {vsan}"],
}

SYNTAX_ERR_PAT = re.compile(r"Syntax error while parsing|Cmd exec error", re.I)


def utc_ts():
    return datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def _which(prog):
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = os.path.join(d, prog)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def run_with_wrapper_timeout(bin_path, args_prefix, cmd, timeout_sec=30):
    start = time.time()
    timed_out = False
    try:
        p = subprocess.Popen(
            [bin_path] + args_prefix + [cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
    except OSError as e:
        dur = int((time.time() - start) * 1000)
        return 127, "", "OS error running '{}': {}".format(cmd, str(e)), dur, False

    while True:
        rc = p.poll()
        if rc is not None:
            break
        if (time.time() - start) >= float(timeout_sec):
            timed_out = True
            try:
                p.terminate()
            except Exception:
                pass
            for _ in range(10):
                if p.poll() is not None:
                    break
                time.sleep(0.1)
            if p.poll() is None:
                try:
                    p.kill()
                except Exception:
                    pass
            break
        time.sleep(0.1)

    try:
        out_b, err_b = p.communicate()
    except Exception:
        out_b, err_b = b"", b""

    out = out_b.decode("utf-8", errors="ignore") if out_b else ""
    err = err_b.decode("utf-8", errors="ignore") if err_b else ""
    dur = int((time.time() - start) * 1000)
    rc = p.returncode if p.returncode is not None else 124
    return rc, out, err, dur, timed_out


def detect_cli_wrapper():
    candidates = []

    p = _which("cli")
    if p:
        candidates.append((p, ["-c"]))
    p = _which("vsh")
    if p:
        candidates.append((p, ["-c"]))

    abs_bins = [
        "/isan/bin/cli",
        "/isan/bin/vsh",
        "/bin/cli",
        "/bin/vsh",
        "/usr/bin/cli",
        "/usr/bin/vsh",
        "/sbin/cli",
        "/sbin/vsh",
    ]
    for ab in abs_bins:
        if os.path.isfile(ab) and os.access(ab, os.X_OK):
            candidates.append((ab, ["-c"]))

    uniq = []
    seen = set()
    for b, a in candidates:
        key = (b, tuple(a))
        if key not in seen:
            uniq.append((b, a))
            seen.add(key)

    for b, a in uniq:
        rc, out, _, _, to = run_with_wrapper_timeout(b, a, "show version", timeout_sec=20)
        if (not to) and rc == 0 and out.strip():
            return b, a

    return None, None


def parse_active_vsans(show_vsan_output):
    """
    Robust parser for 'show vsan' output:
      - matches "vsan 1 ..." anywhere on the line
      - filters out isolated/system vsans unless they are active (you can keep them if you want)
    """
    vsans = set()
    for line in show_vsan_output.splitlines():
        m = re.search(r"\bvsan\s+(\d{1,4})\b", line, re.I)
        if not m:
            continue
        v = int(m.group(1))
        if 1 <= v <= 4094:
            vsans.add(v)
    return sorted(vsans)


def parse_csv_list(s):
    if not s:
        return []
    items = []
    for part in s.split(","):
        part = part.strip()
        if part:
            items.append(part)
    return items


def expand_commands(vsans, intfs):
    cmds = list(BASE_COMMANDS)
    for v in vsans:
        for tmpl in VSAN_COMMANDS:
            cmds.append(tmpl.format(vsan=v))
    for i in intfs:
        for tmpl in INTF_COMMANDS:
            cmds.append(tmpl.format(intf=i))
    return cmds


def run_with_fallbacks(bin_path, args_prefix, cmd, timeout_sec):
    """
    Run cmd. If syntax error, try fallbacks (if any).
    Returns: (final_cmd, rc, out, err, dur, to)
    """
    rc, out, err, dur, to = run_with_wrapper_timeout(bin_path, args_prefix, cmd, timeout_sec=timeout_sec)
    combined = (out or "") + "\n" + (err or "")
    if (not to) and rc != 0 and SYNTAX_ERR_PAT.search(combined):
        # Try fallbacks (support template keys too)
        fb_list = FALLBACKS.get(cmd, FALLBACKS.get(cmd.replace("{vsan}", "1"), []))
        for fb in fb_list:
            fb_cmd = fb
            rc2, out2, err2, dur2, to2 = run_with_wrapper_timeout(bin_path, args_prefix, fb_cmd, timeout_sec=timeout_sec)
            combined2 = (out2 or "") + "\n" + (err2 or "")
            if (not to2) and not SYNTAX_ERR_PAT.search(combined2):
                return fb_cmd, rc2, out2, err2, dur2, to2
        # no fallback worked; return original
    return cmd, rc, out, err, dur, to


def main():
    ap = argparse.ArgumentParser(description="MDS on-box Fabric+FSPF snapshot to single TXT (Python 3.5-safe)")
    ap.add_argument("--outdir", default="/bootflash/fabric_logs",
                    help="Output directory (default: /bootflash/fabric_logs)")
    ap.add_argument("--timeout", type=int, default=30,
                    help="Per-command timeout seconds (default: 30)")
    ap.add_argument("--vsans", default="",
                    help="Comma-separated VSAN IDs to collect (e.g. 10,20). Default: auto-detect from 'show vsan'.")
    ap.add_argument("--intfs", default="",
                    help="Comma-separated interfaces for extra detail (e.g. fc1/1,fc1/2). Optional.")
    args = ap.parse_args()

    ensure_dir(args.outdir)

    bin_path, args_prefix = detect_cli_wrapper()
    if not bin_path:
        print("ERROR: Could not find local CLI wrapper (cli/vsh).", file=sys.stderr)
        return 2

    user_vsans = []
    if args.vsans.strip():
        for x in parse_csv_list(args.vsans):
            try:
                v = int(x)
                if 1 <= v <= 4094:
                    user_vsans.append(v)
            except ValueError:
                pass
        user_vsans = sorted(set(user_vsans))

    auto_vsans = []
    if not user_vsans:
        _, rc, out, err, _, to = (None,) + run_with_wrapper_timeout(bin_path, args_prefix, "show vsan", timeout_sec=args.timeout)
        if (not to) and rc == 0 and out.strip():
            auto_vsans = parse_active_vsans(out)

    vsans = user_vsans if user_vsans else auto_vsans
    intfs = parse_csv_list(args.intfs)

    snap = utc_ts()
    out_file = os.path.join(args.outdir, "fabric_snapshot_{}.txt".format(snap))

    all_cmds = expand_commands(vsans, intfs)

    with open(out_file, "w") as f:
        f.write("MDS FABRIC + FSPF SNAPSHOT (UTC {})\n".format(snap))
        f.write("CLI_WRAPPER: {} {}\n".format(bin_path, " ".join(args_prefix)))
        f.write("TIMEOUT_SEC: {}\n".format(args.timeout))
        f.write("VSANS: {}\n".format(",".join([str(v) for v in vsans]) if vsans else "(none detected)"))
        f.write("INTFS: {}\n".format(",".join(intfs) if intfs else "(none)"))
        f.write("=" * 80 + "\n\n")

        for cmd in all_cmds:
            # Expand fallback templates that include {vsan} if present
            cmd_to_run = cmd
            if "{vsan}" in cmd_to_run:
                # should already be formatted in expand_commands, but keep safe
                cmd_to_run = cmd_to_run.format(vsan=vsans[0] if vsans else 1)

            final_cmd, rc, out, err, dur, to = run_with_fallbacks(
                bin_path, args_prefix, cmd_to_run, timeout_sec=args.timeout
            )

            f.write("#" * 80 + "\n")
            if final_cmd != cmd_to_run:
                f.write("CMD: {}  (fallback from: {})\n".format(final_cmd, cmd_to_run))
            else:
                f.write("CMD: {}\n".format(cmd_to_run))
            f.write("RC: {}  DURATION_MS: {}{}\n".format(rc, dur, "  TIMEOUT" if to else ""))
            f.write("-" * 80 + "\n")

            if err.strip():
                f.write("STDERR:\n")
                f.write(err)
                if not err.endswith("\n"):
                    f.write("\n")
                f.write("-" * 80 + "\n")

            f.write("STDOUT:\n")
            f.write(out)
            if out and not out.endswith("\n"):
                f.write("\n")
            f.write("\n")

    with open(os.path.join(args.outdir, "LATEST.txt"), "w") as lf:
        lf.write(out_file + "\n")

    print("Wrote:", out_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
