#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""Interleaved KVM A/B microbenchmark check using bench_page_pool.ko."""

import fcntl
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time

KERNEL_PREFIXES = (
    "net/core/page_pool",
    "include/net/page_pool",
    "net/core/netmem",
    "include/net/netmem",
    "include/linux/ptr_ring.h",
)
MOD_SUBDIR = "tools/testing/selftests/net/bench/page_pool"

LOOPS = 2_000_000
RUN_FLAGS = 0xFFFFFFFE  # skip bit 0 (CPU loop/atomic baseline)
PAIRS = 4
WARMUP = 1
SAMPLES = 5
MAX_REG_PCT = 5.0
MIN_REG_CYC = 1.0
MAX_NOISE_PCT = 5.0

TYPE_RE = re.compile(
    r"Type:(\S+)\s+Per elem:\s+(\d+)\s+cycles\(tsc\)"
    r"(?:.*?invoke count:(\d+)\s+tsc_interval:(\d+))?")
ABORT_MARKERS = ("ABORT:", "ERR: need more", "ERR: Invoke cnt",
                 "benchmark failure(s)", "Call Trace:", "Oops:")


def write_desc(msg):
    print(msg, flush=True)
    if desc_fd := os.environ.get("DESC_FD"):
        os.write(int(desc_fd), (msg + "\n").encode())


def run(cmd, check=True, **kw):
    return subprocess.run(cmd, check=check, stdin=subprocess.DEVNULL, **kw)


def git(*args):
    return run(["git", *args], capture_output=True, text=True).stdout.strip()


def build_module(out_dir, mod_src):
    mod_dir = os.path.join(out_dir, "mod")
    shutil.rmtree(mod_dir, ignore_errors=True)
    shutil.copytree(mod_src, mod_dir)
    run(["make", "-C", out_dir, f"M={mod_dir}", "clean"])
    run(["make", "-C", out_dir, f"M={mod_dir}", "LOCALVERSION=-virtme", "modules"])
    return os.path.join(mod_dir, "bench_page_pool.ko")


def build_side(out_dir, mod_src=None):
    out_dir = os.path.abspath(out_dir)
    existed = os.path.isdir(out_dir)
    cmd = ["vng", "-b", "--configitem", "MODULES=y", f"O={out_dir}"]
    try:
        run(cmd)
    except subprocess.CalledProcessError:
        if not existed:
            raise
        shutil.rmtree(out_dir)
        run(cmd)

    try:
        ko = build_module(out_dir, mod_src or MOD_SUBDIR)
    except subprocess.CalledProcessError:
        if not mod_src or not os.path.isfile(f"{MOD_SUBDIR}/Makefile"):
            raise
        ko = build_module(out_dir, MOD_SUBDIR)
    return out_dir, ko


def pin_qemu(guest_name, cpus, stop_evt, status):
    marker = guest_name.encode()
    while not stop_evt.is_set():
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as fp:
                    if marker not in fp.read():
                        continue
                tids = {}
                for tid in os.listdir(f"/proc/{pid}/task"):
                    with open(f"/proc/{pid}/task/{tid}/comm", "r") as fp:
                        m = re.match(r"CPU (\d+)/KVM", fp.read())
                    if m:
                        tids[int(m.group(1))] = int(tid)
                if all(i in tids for i in range(len(cpus))):
                    for idx, cpu in enumerate(cpus):
                        os.sched_setaffinity(tids[idx], {cpu})
                    status.append(True)
                    return
            except OSError:
                continue
        stop_evt.wait(0.05)


def parse_boot(stdout):
    chunks = re.findall(r"===PP_RUN_START===\r?\n(.*?)===PP_RUN_END===",
                        stdout, re.DOTALL)
    if len(chunks) != WARMUP + SAMPLES:
        raise RuntimeError(f"expected {WARMUP + SAMPLES} runs, got {len(chunks)}")

    per_bench = {}
    for idx, chunk in enumerate(chunks):
        if any(m in chunk for m in ABORT_MARKERS):
            raise RuntimeError("bench_page_pool aborted or kernel oopsed")
        if idx < WARMUP:
            continue
        found = 0
        for name, cyc, inv, tsc in TYPE_RE.findall(chunk):
            if inv and tsc:
                inv_i, tsc_i = int(inv), int(tsc)
                if inv_i <= 0 or tsc_i <= 0:
                    raise RuntimeError(f"invalid timing record for {name}")
                val = tsc_i / inv_i
            else:
                val = float(cyc)
            per_bench.setdefault(name, []).append(val)
            found += 1
        if not found:
            raise RuntimeError("no benchmark lines parsed")

    return {name: min(vals) for name, vals in per_bench.items()}


def run_boot(out_dir, ko_path, cpus):
    iters = " ".join(str(i) for i in range(1, WARMUP + SAMPLES + 1))
    guest_cmd = (
        f"dmesg -n 1; cpu=$(( $(nproc) > 1 ? 1 : 0 )); "
        f"for i in {iters}; do "
        f"dmesg -C && taskset -c $cpu insmod {shlex.quote(ko_path)} "
        f"loops={LOOPS} run_flags={RUN_FLAGS} && rmmod bench_page_pool "
        "|| { dmesg >&2; exit 1; }; "
        'echo "===PP_RUN_START==="; dmesg; echo "===PP_RUN_END==="; done')
    guest_name = f"pp-bench-{os.getpid()}-{time.monotonic_ns()}"
    cmd = [
        "vng", "-r", out_dir, "--user", "root", "--cpus", "2", "--memory", "1G",
        "--force-9p", "--name", f"{guest_name},debug-threads=on",
        "-a", "mitigations=off", "-a", "nokaslr", "--", guest_cmd,
    ]

    stop_evt, pin_ok = threading.Event(), []
    pinner = None
    if cpus:
        pinner = threading.Thread(
            target=pin_qemu, args=(guest_name, cpus, stop_evt, pin_ok), daemon=True)
        pinner.start()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        try:
            stdout, stderr = proc.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            raise
    finally:
        stop_evt.set()
        if pinner:
            pinner.join(timeout=1.0)

    if proc.returncode != 0:
        sys.stderr.write(stdout + stderr)
        raise RuntimeError(f"vng exited with {proc.returncode}")
    if cpus and not pin_ok:
        print(f"WARN: failed to pin vCPUs for {guest_name}", flush=True)
    return parse_boot(stdout)


def iqr_pct(vals):
    med = statistics.median(vals)
    if len(vals) < 2 or not med:
        return 0.0
    q = statistics.quantiles(vals, n=4, method="inclusive")
    return (q[2] - q[0]) / med * 100.0


def run_pass(label, base_art, head_art, cpus):
    boots = {"base": {}, "head": {}}
    for pair in range(PAIRS):
        for side in (("base", "head") if pair % 2 == 0 else ("head", "base")):
            out_dir, ko_path = base_art if side == "base" else head_art
            for name, val in run_boot(out_dir, ko_path, cpus).items():
                boots[side].setdefault(name, []).append(val)

    common = sorted(set(boots["base"]) & set(boots["head"]))
    if not common:
        raise RuntimeError("no common benchmarks between base and head")

    pin_str = ",".join(map(str, cpus)) if cpus else "none"
    results, lines = {}, [f"\n=== {label} (pin={pin_str}) ==="]
    for name in common:
        bs, hs = boots["base"][name], boots["head"][name]
        b_med, h_med = statistics.median(bs), statistics.median(hs)
        d_cyc = h_med - b_med
        d_pct = (d_cyc / b_med) * 100.0 if b_med else 0.0
        spread = max(iqr_pct(bs), iqr_pct(hs))
        noisy = spread > MAX_NOISE_PCT and d_pct < 2.0 * spread
        reg = d_pct >= MAX_REG_PCT and d_cyc >= MIN_REG_CYC and d_pct >= 2.0 * spread
        tag = "NOISY" if noisy else ("REGRESSED" if reg else "ok")
        lines.append(f"  {name}: base={b_med:.2f} head={h_med:.2f} "
                     f"delta={d_pct + 0.0:+.2f}% ({d_cyc + 0.0:+.2f} cyc) "
                     f"iqr={spread:.2f}% [{tag}]")
        results[name] = {"delta": d_pct, "reg": reg}
    report = "\n".join(lines) + "\n"
    print(report, end="", flush=True)
    return results, report


def main():
    base = os.environ.get("BRANCH_BASE") or "HEAD~1"
    changed = git("diff", "--name-only", f"{base}..HEAD").splitlines()
    kernel_changed = any(f.startswith(KERNEL_PREFIXES) for f in changed)
    bench_changed = any(f.startswith(MOD_SUBDIR) for f in changed)
    if not kernel_changed and not bench_changed:
        write_desc("No page_pool files touched, skip")
        return 0

    if not os.path.isfile(f"{MOD_SUBDIR}/Makefile"):
        write_desc("bench_page_pool not present, skip")
        return 0
    if not shutil.which("vng") or not os.access("/dev/kvm", os.R_OK | os.W_OK):
        write_desc("vng or /dev/kvm not available, skip")
        return 0

    avail = sorted(os.sched_getaffinity(0))
    cpus = avail[-2:] if len(avail) >= 2 else None
    lock_path = os.path.join(tempfile.gettempdir(), f"nipa-pp-bench-{os.getuid()}.lock")

    if not kernel_changed:
        try:
            head_art = build_side("build_pp_bench/head")
            with open(lock_path, "a") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                smoke = run_boot(*head_art, cpus)
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            write_desc(f"smoke failed: {exc}")
            return 1
        summary = ", ".join(f"{n}:{v:.1f}c" for n, v in sorted(smoke.items()))
        write_desc(f"smoke pass: {summary}")
        return 0

    sym = run(["git", "symbolic-ref", "--short", "-q", "HEAD"],
              check=False, capture_output=True, text=True)
    head_ref = sym.stdout.strip() if sym.returncode == 0 else git("rev-parse", "HEAD")

    try:
        head_art = build_side("build_pp_bench/head")
        head_mod_src = os.path.join(head_art[0], "mod")
        git("checkout", "-q", "--detach", base)
        try:
            base_art = build_side("build_pp_bench/base", mod_src=head_mod_src)
        finally:
            git("checkout", "-q", head_ref)
    except subprocess.CalledProcessError as exc:
        write_desc(f"build failed (rc={exc.returncode})")
        return 1

    try:
        with open(lock_path, "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            p1, rep1 = run_pass("Pass 1", base_art, head_art, cpus)
            flagged = [n for n, r in p1.items() if r["reg"]]
            if flagged:
                p2, rep2 = run_pass("Pass 2 (confirm)", base_art, head_art, cpus)
            else:
                p2, rep2 = None, ""
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        write_desc(f"benchmark error: {exc}")
        return 1

    final = p2 or p1
    confirmed = [n for n in flagged if n in p2 and p2[n]["reg"]]
    summary = ", ".join(f"{n}:{r['delta'] + 0.0:+.1f}%" for n, r in final.items())
    if confirmed:
        sys.stderr.write(rep1 + rep2)
        write_desc(f"regression ({', '.join(confirmed)}): {summary}")
        return 1
    if flagged:
        write_desc(f"pass (unconfirmed on rerun): {summary}")
        return 0
    write_desc(f"pass: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
