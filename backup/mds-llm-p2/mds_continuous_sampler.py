#!/usr/bin/env python3
"""
mds_continuous_sampler.py
─────────────────────────
Continuous multi-cadence sampler for MDS system-resource metrics.
Stores every poll as a time-series row in SQLite for later ML use.
Supports multiple switches in parallel (one thread per host).

Cadences (all configurable via CLI):
  --cadence-sys    60s   : show system resources       (Stage 1)
  --cadence-proc   300s  : show processes cpu + memory (Stage 2a/2b)
  --cadence-log    900s  : show processes log          (Stage 2c)
  --cadence-uptime 3600s : show system uptime          (Stage 1.5)

Usage:
    # Single host
    python3 mds_continuous_sampler.py --host 10.197.155.114 --user admin \
        --out-db /tmp/mds_samples.db --duration 3600

    # Multiple hosts (comma-separated, shared password prompt)
    python3 mds_continuous_sampler.py \
        --host 10.197.155.114,10.105.184.12,10.197.111.187 \
        --user admin --out-db /tmp/mds_samples.db --duration 3600

    # Per-host passwords (comma-separated, same order as --host)
    python3 mds_continuous_sampler.py \
        --host 10.197.155.114,10.105.184.12 \
        --user admin --passwords pass1,pass2 \
        --out-db /tmp/mds_samples.db

Export to CSV for ML:
    python3 scripts/export_ml_csv.py --db /tmp/mds_samples.db --out ml_features.csv
"""
from __future__ import print_function

import argparse
import getpass
import signal
import sqlite3
import sys
import time
import threading
from datetime import datetime, timezone, timedelta

# ── Re-use parsers from companion collector script ────────────────────────────
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
sys.path.insert(0, _HERE)

try:
    from mds_sysresources_collect import (
        ssh_connect, ssh_run,
        parse_system_resources, parse_system_uptime,
        parse_processes_cpu, parse_processes_memory, parse_processes_log,
    )
except ImportError:
    sys.exit(
        "ERROR: mds_sysresources_collect.py not found in the same directory.\n"
        "Both scripts must live together."
    )

try:
    import paramiko  # noqa
except ImportError:
    sys.exit("ERROR: paramiko not installed.  Run: pip install paramiko")

try:
    import numpy as _np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False

# ── Global stop flag (set by SIGINT / duration expiry) ───────────────────────
_STOP = False
# ── DB write lock — one SQLite file, many threads ────────────────────────────
_DB_LOCK = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────────
# SQLite schema  (unchanged from single-host version)
# ─────────────────────────────────────────────────────────────────────────────

_DDL = """
CREATE TABLE IF NOT EXISTS system_metrics (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                     TEXT    NOT NULL,
    host                   TEXT    NOT NULL,
    mds_load_avg_1m        REAL,
    mds_load_avg_5m        REAL,
    mds_load_avg_15m       REAL,
    mds_processes_total    INTEGER,
    mds_processes_running  INTEGER,
    mds_cpu_user_pct       REAL,
    mds_cpu_kernel_pct     REAL,
    mds_cpu_idle_pct       REAL,
    mds_cpu_total_used_pct REAL,
    mds_mem_total_kb       INTEGER,
    mds_mem_used_kb        INTEGER,
    mds_mem_free_kb        INTEGER,
    mds_mem_buffers_kb     INTEGER,
    mds_mem_cache_kb       INTEGER,
    mds_mem_used_pct       REAL
);
CREATE TABLE IF NOT EXISTS process_cpu (
    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                        TEXT    NOT NULL,
    host                      TEXT    NOT NULL,
    pid                       INTEGER,
    process                   TEXT,
    mds_proc_cpu_1sec_pct     REAL,
    mds_proc_cpu_5sec_pct     REAL,
    mds_proc_runtime_ms       INTEGER,
    mds_proc_invoked          INTEGER,
    mds_proc_usecs_per_invoke INTEGER
);
CREATE TABLE IF NOT EXISTS process_memory (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                    TEXT    NOT NULL,
    host                  TEXT    NOT NULL,
    pid                   INTEGER,
    process               TEXT,
    mds_proc_mem_alloc    INTEGER,
    mds_proc_mem_limit    INTEGER,
    mds_proc_mem_used     INTEGER,
    mds_proc_mem_headroom INTEGER
);
CREATE TABLE IF NOT EXISTS process_log (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    ts               TEXT NOT NULL,
    host             TEXT NOT NULL,
    pid              INTEGER,
    process          TEXT,
    normal_exit      TEXT,
    stack            TEXT,
    core             TEXT,
    log_create_time  TEXT,
    log_create_ts    TEXT,
    is_new_event     INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS uptime (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                    TEXT NOT NULL,
    host                  TEXT NOT NULL,
    mds_system_start_time TEXT,
    mds_system_uptime     TEXT
);
CREATE TABLE IF NOT EXISTS poll_derived (
    id                          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                          TEXT NOT NULL,
    host                        TEXT NOT NULL,
    mds_cpu_sustained_high_10m  INTEGER,
    mds_mem_free_slope_30m      REAL,
    mds_top_proc_cpu_1sec_pct   REAL,
    mds_top_proc_mem_used       INTEGER,
    mds_proc_mem_headroom_min   INTEGER,
    mds_proc_faults_24h         INTEGER
);
CREATE INDEX IF NOT EXISTS ix_sys_ts_host   ON system_metrics (host, ts);
CREATE INDEX IF NOT EXISTS ix_pcpu_ts_host  ON process_cpu    (host, ts);
CREATE INDEX IF NOT EXISTS ix_pmem_ts_host  ON process_memory (host, ts);
CREATE INDEX IF NOT EXISTS ix_plog_ts_host  ON process_log    (host, log_create_ts);
CREATE INDEX IF NOT EXISTS ix_derived_ts_host ON poll_derived (host, ts);
"""


def setup_db(conn):
    conn.executescript(_DDL)
    conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
# Insert helpers  (all acquire _DB_LOCK before writing)
# ─────────────────────────────────────────────────────────────────────────────

def _insert_system_metrics(conn, ts, host, m):
    with _DB_LOCK:
        conn.execute(
            """INSERT INTO system_metrics (
                ts,host,
                mds_load_avg_1m,mds_load_avg_5m,mds_load_avg_15m,
                mds_processes_total,mds_processes_running,
                mds_cpu_user_pct,mds_cpu_kernel_pct,mds_cpu_idle_pct,
                mds_cpu_total_used_pct,
                mds_mem_total_kb,mds_mem_used_kb,mds_mem_free_kb,
                mds_mem_buffers_kb,mds_mem_cache_kb,mds_mem_used_pct
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (ts, host,
             m.get("mds_load_avg_1m"), m.get("mds_load_avg_5m"), m.get("mds_load_avg_15m"),
             m.get("mds_processes_total"), m.get("mds_processes_running"),
             m.get("mds_cpu_user_pct"), m.get("mds_cpu_kernel_pct"), m.get("mds_cpu_idle_pct"),
             m.get("mds_cpu_total_used_pct"),
             m.get("mds_mem_total_kb"), m.get("mds_mem_used_kb"), m.get("mds_mem_free_kb"),
             m.get("mds_mem_buffers_kb"), m.get("mds_mem_cache_kb"), m.get("mds_mem_used_pct")),
        )
        conn.commit()


def _insert_process_cpu(conn, ts, host, rows):
    with _DB_LOCK:
        conn.executemany(
            """INSERT INTO process_cpu (
                ts,host,pid,process,
                mds_proc_cpu_1sec_pct,mds_proc_cpu_5sec_pct,
                mds_proc_runtime_ms,mds_proc_invoked,mds_proc_usecs_per_invoke
            ) VALUES (?,?,?,?,?,?,?,?,?)""",
            [(ts, host, r["pid"], r["process"],
              r["mds_proc_cpu_1sec_pct"], r["mds_proc_cpu_5sec_pct"],
              r["mds_proc_runtime_ms"], r["mds_proc_invoked"],
              r["mds_proc_usecs_per_invoke"]) for r in rows],
        )
        conn.commit()


def _insert_process_memory(conn, ts, host, rows):
    with _DB_LOCK:
        conn.executemany(
            """INSERT INTO process_memory (
                ts,host,pid,process,
                mds_proc_mem_alloc,mds_proc_mem_limit,
                mds_proc_mem_used,mds_proc_mem_headroom
            ) VALUES (?,?,?,?,?,?,?,?)""",
            [(ts, host, r["pid"], r["process"],
              r["mds_proc_mem_alloc"], r.get("mds_proc_mem_limit"),
              r["mds_proc_mem_used"], r.get("mds_proc_mem_headroom")) for r in rows],
        )
        conn.commit()


def _insert_process_log(conn, ts, host, all_rows, new_ts_set):
    with _DB_LOCK:
        for r in all_rows:
            existing = conn.execute(
                """SELECT id FROM process_log
                   WHERE host=? AND process=? AND pid=? AND log_create_ts=?
                   LIMIT 1""",
                (host, r["process"], r["pid"], r.get("log_create_ts")),
            ).fetchone()
            if existing:
                continue
            is_new = 1 if r.get("log_create_ts") in new_ts_set else 0
            conn.execute(
                """INSERT INTO process_log (
                    ts,host,pid,process,
                    normal_exit,stack,core,
                    log_create_time,log_create_ts,is_new_event
                ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (ts, host, r["pid"], r["process"],
                 r["normal_exit"], r["stack"], r["core"],
                 r["log_create_time"], r.get("log_create_ts"), is_new),
            )
        conn.commit()


def _insert_uptime(conn, ts, host, m):
    with _DB_LOCK:
        conn.execute(
            "INSERT INTO uptime (ts,host,mds_system_start_time,mds_system_uptime) VALUES (?,?,?,?)",
            (ts, host, m.get("mds_system_start_time"), m.get("mds_system_uptime")),
        )
        conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
# Rolling-window derived features
# ─────────────────────────────────────────────────────────────────────────────

def _iso_minus(ts_iso, minutes):
    dt = datetime.fromisoformat(ts_iso)
    return (dt - timedelta(minutes=minutes)).isoformat()


def _compute_and_insert_derived(conn, ts, host, last_proc_ts):
    # mds_cpu_sustained_high_10m
    cutoff_10m = _iso_minus(ts, 10)
    rows_10m = conn.execute(
        "SELECT mds_cpu_total_used_pct FROM system_metrics WHERE host=? AND ts >= ? ORDER BY ts",
        (host, cutoff_10m),
    ).fetchall()
    cpu_high_10m = sum(1 for r in rows_10m if r[0] is not None and r[0] > 80)

    # mds_mem_free_slope_30m
    cutoff_30m = _iso_minus(ts, 30)
    rows_30m = conn.execute(
        "SELECT ts, mds_mem_free_kb FROM system_metrics WHERE host=? AND ts >= ? AND mds_mem_free_kb IS NOT NULL ORDER BY ts",
        (host, cutoff_30m),
    ).fetchall()
    mem_slope = None
    if len(rows_30m) >= 3:
        t0 = datetime.fromisoformat(rows_30m[0][0]).timestamp() / 60.0
        xs = [datetime.fromisoformat(r[0]).timestamp() / 60.0 - t0 for r in rows_30m]
        ys = [float(r[1]) for r in rows_30m]
        if _HAS_NUMPY:
            mem_slope = round(float(_np.polyfit(xs, ys, 1)[0]), 2)
        else:
            n = len(xs); sx = sum(xs); sy = sum(ys)
            sxy = sum(x*y for x, y in zip(xs, ys))
            sxx = sum(x*x for x in xs)
            denom = n*sxx - sx*sx
            mem_slope = round((n*sxy - sx*sy) / denom, 2) if denom != 0 else 0.0

    # per-process aggregates
    top_cpu = top_mem = headroom_min = None
    if last_proc_ts:
        top_cpu = (conn.execute(
            "SELECT MAX(mds_proc_cpu_1sec_pct) FROM process_cpu WHERE host=? AND ts=?",
            (host, last_proc_ts)).fetchone() or [None])[0]
        top_mem = (conn.execute(
            "SELECT MAX(mds_proc_mem_used) FROM process_memory WHERE host=? AND ts=?",
            (host, last_proc_ts)).fetchone() or [None])[0]
        headroom_min = (conn.execute(
            "SELECT MIN(mds_proc_mem_headroom) FROM process_memory WHERE host=? AND ts=? AND mds_proc_mem_headroom IS NOT NULL",
            (host, last_proc_ts)).fetchone() or [None])[0]

    # mds_proc_faults_24h
    cutoff_24h = (datetime.now(timezone.utc) - timedelta(hours=24)).replace(tzinfo=None).isoformat()
    faults_24h = (conn.execute(
        "SELECT COUNT(*) FROM process_log WHERE host=? AND normal_exit='N' AND log_create_ts >= ?",
        (host, cutoff_24h)).fetchone() or [0])[0]

    with _DB_LOCK:
        conn.execute(
            """INSERT INTO poll_derived (
                ts,host,
                mds_cpu_sustained_high_10m,mds_mem_free_slope_30m,
                mds_top_proc_cpu_1sec_pct,mds_top_proc_mem_used,
                mds_proc_mem_headroom_min,mds_proc_faults_24h
            ) VALUES (?,?,?,?,?,?,?,?)""",
            (ts, host, cpu_high_10m, mem_slope, top_cpu, top_mem, headroom_min, faults_24h),
        )
        conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
# SSH reconnect helper
# ─────────────────────────────────────────────────────────────────────────────

def _reconnect(host, user, password, port, timeout, attempt=1):
    delay = min(30, 5 * attempt)
    print("[{}] SSH lost — reconnecting in {}s (attempt {}) ...".format(host, delay, attempt),
          file=sys.stderr)
    time.sleep(delay)
    try:
        client = ssh_connect(host, user, password, port=port, timeout=timeout)
        print("[{}] Reconnected.".format(host), file=sys.stderr)
        return client
    except Exception as exc:
        print("[{}] Reconnect failed: {}".format(host, exc), file=sys.stderr)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Per-host worker  (runs in its own thread)
# ─────────────────────────────────────────────────────────────────────────────

def _host_worker(host, user, password, args, conn):
    """One thread per switch.  All writes go to the shared conn via _DB_LOCK."""
    global _STOP

    try:
        client = ssh_connect(host, user, password, port=args.port, timeout=args.ssh_timeout)
    except Exception as exc:
        print("[{}] Initial connect failed: {} — worker exiting.".format(host, exc),
              file=sys.stderr)
        return

    print("[{}] Connected.".format(host), file=sys.stderr)

    start_wall    = time.monotonic()
    last_sys      = start_wall - args.cadence_sys    - 1
    last_proc     = start_wall - args.cadence_proc   - 1
    last_log      = start_wall - args.cadence_log    - 1
    last_uptime   = start_wall - args.cadence_uptime - 1
    last_proc_ts  = None
    last_log_ts   = None
    reconnect_attempts = 0
    poll_count    = 0

    while not _STOP:
        now     = time.monotonic()
        elapsed = now - start_wall

        if args.duration > 0 and elapsed >= args.duration:
            break

        ts      = datetime.now(timezone.utc).isoformat()
        ran_sys = False

        # ── Stage 1 ──────────────────────────────────────────────────────
        if now - last_sys >= args.cadence_sys:
            try:
                raw = ssh_run(client, "show system resources", timeout=args.ssh_timeout)
                m   = parse_system_resources(raw)
                _insert_system_metrics(conn, ts, host, m)
                last_sys = now; ran_sys = True; reconnect_attempts = 0
                print("[{}][{}] cpu={:.1f}%  mem={:.1f}%  free={}KB".format(
                    host, ts[:19],
                    m.get("mds_cpu_total_used_pct") or 0.0,
                    m.get("mds_mem_used_pct")        or 0.0,
                    m.get("mds_mem_free_kb", "?")), file=sys.stderr)
            except Exception as exc:
                print("[{}] sys poll error: {}".format(host, exc), file=sys.stderr)
                reconnect_attempts += 1
                new_client = _reconnect(host, user, password,
                                        args.port, args.ssh_timeout, reconnect_attempts)
                if new_client:
                    client = new_client; reconnect_attempts = 0
                time.sleep(1); continue

        # ── Stage 2a+2b ───────────────────────────────────────────────────
        if now - last_proc >= args.cadence_proc:
            try:
                raw_cpu = ssh_run(client, "show processes cpu", timeout=args.ssh_timeout)
                cpu_rows, _ = parse_processes_cpu(raw_cpu)
                _insert_process_cpu(conn, ts, host, cpu_rows)

                raw_mem = ssh_run(client, "show processes memory", timeout=args.ssh_timeout)
                mem_rows, _ = parse_processes_memory(raw_mem)
                _insert_process_memory(conn, ts, host, mem_rows)

                last_proc = now; last_proc_ts = ts
                print("[{}][{}] proc cpu={} rows  mem={} rows".format(
                    host, ts[:19], len(cpu_rows), len(mem_rows)), file=sys.stderr)
            except Exception as exc:
                print("[{}] proc poll error: {}".format(host, exc), file=sys.stderr)

        # ── Stage 2c ──────────────────────────────────────────────────────
        if now - last_log >= args.cadence_log:
            try:
                raw_log = ssh_run(client, "show processes log", timeout=args.ssh_timeout)
                all_rows, new_rows, derived_log = parse_processes_log(
                    raw_log, last_seen_ts=last_log_ts)
                new_ts_set = {r.get("log_create_ts") for r in new_rows}
                _insert_process_log(conn, ts, host, all_rows, new_ts_set)
                last_log = now
                if derived_log.get("last_seen_log_time"):
                    try:
                        last_log_ts = datetime.fromisoformat(derived_log["last_seen_log_time"])
                    except Exception:
                        pass
                print("[{}][{}] log total={} new={} faults_24h={}".format(
                    host, ts[:19], len(all_rows), len(new_rows),
                    derived_log.get("mds_proc_faults_24h", 0)), file=sys.stderr)
            except Exception as exc:
                print("[{}] log poll error: {}".format(host, exc), file=sys.stderr)

        # ── Stage 1.5 ─────────────────────────────────────────────────────
        if now - last_uptime >= args.cadence_uptime:
            try:
                raw_up = ssh_run(client, "show system uptime", timeout=args.ssh_timeout)
                m_up   = parse_system_uptime(raw_up)
                _insert_uptime(conn, ts, host, m_up)
                last_uptime = now
                print("[{}][{}] uptime {}".format(
                    host, ts[:19], m_up.get("mds_system_uptime", "?")), file=sys.stderr)
            except Exception as exc:
                print("[{}] uptime poll error: {}".format(host, exc), file=sys.stderr)

        # ── Derived ───────────────────────────────────────────────────────
        if ran_sys:
            try:
                _compute_and_insert_derived(conn, ts, host, last_proc_ts)
                poll_count += 1
                if poll_count % 10 == 0:
                    with _DB_LOCK:
                        n = conn.execute(
                            "SELECT COUNT(*) FROM system_metrics WHERE host=?", (host,)
                        ).fetchone()[0]
                    print("[{}] {} system_metrics rows total.".format(host, n), file=sys.stderr)
            except Exception as exc:
                print("[{}] derived error: {}".format(host, exc), file=sys.stderr)

        # ── Sleep ─────────────────────────────────────────────────────────
        next_due = min(
            last_sys    + args.cadence_sys,
            last_proc   + args.cadence_proc,
            last_log    + args.cadence_log,
            last_uptime + args.cadence_uptime,
        )
        sleep_for = max(0.5, next_due - time.monotonic())
        if not _STOP:
            time.sleep(sleep_for)

    try:
        client.close()
    except Exception:
        pass
    print("[{}] Worker stopped.".format(host), file=sys.stderr)


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

def _print_summary(db_path, hosts):
    try:
        conn = sqlite3.connect(db_path)
        print("\n" + "=" * 64)
        print("COLLECTION SUMMARY  db={}".format(db_path))
        print("=" * 64)
        for host in hosts:
            print("\n  Host: {}".format(host))
            for table in ("system_metrics","process_cpu","process_memory",
                          "process_log","uptime","poll_derived"):
                n = (conn.execute("SELECT COUNT(*) FROM {} WHERE host=?".format(table),
                                  (host,)).fetchone() or [0])[0]
                print("    {:24s}  {:6d} rows".format(table, n))
            row = conn.execute(
                "SELECT MIN(ts),MAX(ts) FROM system_metrics WHERE host=?", (host,)
            ).fetchone()
            if row and row[0]:
                print("    Time range: {} → {}".format(row[0][:19], row[1][:19]))
        conn.close()
    except Exception as exc:
        print("[summary] error: {}".format(exc), file=sys.stderr)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def _prompt_password(user, host):
    """Prompt for a password via /dev/tty (survives stdout/stderr redirection)."""
    try:
        with open("/dev/tty", "r") as tty:
            import termios, tty as tty_mod
            old = termios.tcgetattr(tty)
            try:
                tty_mod.setraw(tty.fileno(), termios.TCSANOW)
                tty.write("Password for {}@{}: ".format(user, host))
                tty.flush()
                pw = ""
                while True:
                    ch = tty.read(1)
                    if ch in ("\n", "\r"):
                        break
                    pw += ch
            finally:
                termios.tcsetattr(tty, termios.TCSANOW, old)
        print("", file=sys.stderr)
        return pw
    except Exception:
        return getpass.getpass("Password for {}@{}: ".format(user, host))


def _handle_sigint(sig, frame):
    global _STOP
    print("\n[sampler] Ctrl+C — stopping all workers …", file=sys.stderr)
    _STOP = True


def main():
    global _STOP

    ap = argparse.ArgumentParser(
        description="Multi-switch continuous MDS system-resource sampler → SQLite",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--host",    required=True,
                    help="Switch IP(s), comma-separated: 10.0.0.1,10.0.0.2")
    ap.add_argument("--user",    default="admin")
    ap.add_argument("--passwords",
                    help="Comma-separated passwords (same order as --host). "
                         "If omitted, a single password is prompted and reused for all hosts.")
    ap.add_argument("--port",         type=int, default=22)
    ap.add_argument("--ssh-timeout",  type=int, default=60, dest="ssh_timeout")
    ap.add_argument("--out-db",       default="/tmp/mds_samples.db")
    ap.add_argument("--duration",     type=int, default=0,
                    help="Seconds to run (0 = forever)")
    ap.add_argument("--cadence-sys",    type=int, default=60)
    ap.add_argument("--cadence-proc",   type=int, default=300)
    ap.add_argument("--cadence-log",    type=int, default=900)
    ap.add_argument("--cadence-uptime", type=int, default=3600)
    args = ap.parse_args()

    hosts = [h.strip() for h in args.host.split(",") if h.strip()]

    # ── Password handling ────────────────────────────────────────────────
    if args.passwords:
        passwords = [p.strip() for p in args.passwords.split(",")]
        if len(passwords) != len(hosts):
            sys.exit("ERROR: --passwords count ({}) must match --host count ({})".format(
                len(passwords), len(hosts)))
    else:
        # Prompt individually for each host via /dev/tty so it works even
        # when stdout/stderr is redirected (e.g. tee, nohup, etc.)
        passwords = []
        for host in hosts:
            pw = _prompt_password(args.user, host)
            passwords.append(pw)

    # ── Shared SQLite connection (check_same_thread=False + _DB_LOCK) ────
    conn = sqlite3.connect(args.out_db, check_same_thread=False)
    setup_db(conn)

    signal.signal(signal.SIGINT, _handle_sigint)

    print("[sampler] Starting {} worker thread(s) …".format(len(hosts)), file=sys.stderr)
    for h in hosts:
        print("          {}".format(h), file=sys.stderr)

    # ── Launch one thread per host ───────────────────────────────────────
    threads = []
    for host, pw in zip(hosts, passwords):
        t = threading.Thread(
            target=_host_worker,
            args=(host, args.user, pw, args, conn),
            name="worker-{}".format(host),
            daemon=True,
        )
        t.start()
        threads.append(t)

    # ── Wait for all workers (or duration + small grace period) ──────────
    start = time.monotonic()
    while any(t.is_alive() for t in threads):
        if args.duration > 0 and time.monotonic() - start >= args.duration + 5:
            _STOP = True
        time.sleep(1)

    conn.close()
    _print_summary(args.out_db, hosts)


if __name__ == "__main__":
    main()
