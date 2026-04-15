#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import print_function

import argparse
import datetime
import os
import subprocess
import sys
import time

# Commands needed for instability modeling
COMMANDS = [
    "show clock",
    "show fspf interface",
    "show fspf database vsan 1",
    "show interface fc1/5 counters detailed",
    "show interface fc1/13 counters detailed",
    "show logging last 50 | include FSPF|PORT-5-IF_DOWN|IF_UP"
]


def utc_ts():
    return datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")


def detect_cli():
    candidates = [
        "/isan/bin/vsh",
        "/isan/bin/cli",
        "vsh",
        "cli"
    ]

    for c in candidates:
        try:
            p = subprocess.Popen([c, "-c", "show version"],
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE)
            out, err = p.communicate()
            if p.returncode == 0 and out:
                return c
        except Exception:
            continue
    return None


def run_cmd(cli, cmd):
    try:
        p = subprocess.Popen([cli, "-c", cmd],
                             stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
        out, err = p.communicate()
        return out.decode("utf-8", errors="ignore")
    except Exception as e:
        return "ERROR running {}: {}\n".format(cmd, str(e))


def main():
    parser = argparse.ArgumentParser(description="FSPF instability sampler (Python 3.5)")
    parser.add_argument("--interval", type=int, default=60,
                        help="Polling interval in seconds (default 60)")
    parser.add_argument("--duration", type=int, default=600,
                        help="Total run time in seconds (default 600)")
    parser.add_argument("--outdir", default="/bootflash/fspf_logs",
                        help="Output directory")

    args = parser.parse_args()

    if not os.path.isdir(args.outdir):
        os.makedirs(args.outdir)

    cli = detect_cli()
    if not cli:
        print("Could not find CLI wrapper (vsh/cli)")
        sys.exit(1)

    fname = os.path.join(
        args.outdir,
        "fspf_timeseries_{}.txt".format(
            datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ"))
    )

    end_time = time.time() + args.duration

    print("Writing to:", fname)
    print("Interval:", args.interval, "seconds")

    with open(fname, "w") as f:
        while time.time() < end_time:

            f.write("=" * 80 + "\n")
            f.write("TIMESTAMP: {}\n".format(utc_ts()))
            f.write("=" * 80 + "\n")

            for cmd in COMMANDS:
                f.write("\n### CMD: {}\n".format(cmd))
                f.write(run_cmd(cli, cmd))
                f.write("\n")

            f.flush()
            time.sleep(args.interval)

    print("Done.")


if __name__ == "__main__":
    main()
