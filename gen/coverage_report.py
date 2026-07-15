#!/usr/bin/env python3
"""Run sif2c over the whole mastsif collection and report coverage.

For each PROBLEM.SIF: try to generate C (parse + codegen) with a per-problem
timeout in a subprocess. Records outcome (ok / parse-fail / timeout) and, for
failures, a short error signature so we can see which SIF features are missing.
Stores only a summary report -- not the generated C.
"""
import os
import sys
import subprocess
import collections
import json
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SIFDIR = os.path.join(ROOT, "mastsif")
TIMEOUT = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
OUT = os.path.join(HERE, "coverage")
os.makedirs(OUT, exist_ok=True)


def signature(stderr: str) -> str:
    """Reduce a traceback/error to a short bucketable signature."""
    lines = [l for l in stderr.strip().splitlines() if l.strip()]
    if not lines:
        return "unknown"
    last = lines[-1]
    # keep exception type + a trimmed message
    if ":" in last:
        etype, msg = last.split(":", 1)
        msg = msg.strip()
        # drop specific tokens/values to bucket similar errors
        for junk in ("'", '"'):
            msg = msg.replace(junk, "")
        return f"{etype.strip()}: {msg[:60]}"
    return last[:70]


def main():
    sifs = sorted(f for f in os.listdir(SIFDIR) if f.endswith(".SIF"))
    total = len(sifs)
    print(f"running sif2c on {total} problems (timeout {TIMEOUT}s each)\n")

    results = {}
    counts = collections.Counter()
    sig_counts = collections.Counter()
    sig_examples = collections.defaultdict(list)
    t0 = time.time()

    for i, fn in enumerate(sifs, 1):
        prob = fn[:-4]
        path = os.path.join(SIFDIR, fn)
        try:
            p = subprocess.run(
                [sys.executable, "-m", "sif2c", path, "-o", os.devnull],
                cwd=HERE, capture_output=True, text=True, timeout=TIMEOUT,
            )
            if p.returncode == 0:
                outcome, sig = "ok", ""
            else:
                outcome, sig = "fail", signature(p.stderr)
        except subprocess.TimeoutExpired:
            outcome, sig = "timeout", "timeout"

        counts[outcome] += 1
        if sig:
            sig_counts[sig] += 1
            if len(sig_examples[sig]) < 5:
                sig_examples[sig].append(prob)
        results[prob] = {"outcome": outcome, "sig": sig}

        if i % 100 == 0 or i == total:
            el = time.time() - t0
            print(f"  [{i}/{total}] ok={counts['ok']} "
                  f"fail={counts['fail']} timeout={counts['timeout']} "
                  f"({el:.0f}s)")

    # write detailed json + human summary
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, sort_keys=True)

    with open(os.path.join(OUT, "summary.txt"), "w") as fh:
        def w(s=""):
            print(s); fh.write(s + "\n")
        w(f"sif2c coverage over mastsif ({total} problems, timeout {TIMEOUT}s)")
        w("=" * 60)
        w(f"  ok       : {counts['ok']:5d}  ({100*counts['ok']/total:.1f}%)")
        w(f"  fail     : {counts['fail']:5d}  ({100*counts['fail']/total:.1f}%)")
        w(f"  timeout  : {counts['timeout']:5d}  ({100*counts['timeout']/total:.1f}%)")
        w("")
        w("Top failure signatures (feature gaps):")
        for sig, c in sig_counts.most_common(30):
            ex = ", ".join(sig_examples[sig][:3])
            w(f"  {c:5d}  {sig}")
            w(f"         e.g. {ex}")
    print(f"\nwrote {OUT}/summary.txt and results.json")


if __name__ == "__main__":
    main()
