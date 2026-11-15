"""Write TEST_LOCK.json (FINAL_TEST_PROTOCOL.md §7 step 3). Run ONLY after the user's explicit approval of the final test.

  python radar_ldm/scripts/write_test_lock.py --approval "2026-11-15, user approved option T (one TPU session)"

Refuses if TEST_LOCK.json already exists, if the git tree is not clean, or if test_freeze.py verify reports a problem.
The lock binds the approval to the exact freeze file (freeze_sha256); both launchers and evaluate.py / claim_c_cpu.py /
b0_cfar.py refuse the test split without it. It reads no test frame, label, prediction or metric.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / "review" / "FINAL_TEST_FREEZE.json"
LOCK = ROOT / "TEST_LOCK.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approval", required=True, help="date and option of the user's approval, recorded verbatim")
    a = ap.parse_args()
    if LOCK.exists():
        sys.exit(f"{LOCK} already exists; not overwritten")
    if subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip():
        sys.exit("git tree not clean: commit first, so the lock names the exact code")
    if subprocess.run([sys.executable, str(ROOT / "radar_ldm/scripts/test_freeze.py"), "verify"]).returncode != 0:
        sys.exit("freeze verification failed")
    f = json.loads(FREEZE.read_text())
    lock = {
        "freeze_sha256": hashlib.sha256(FREEZE.read_bytes()).hexdigest(),
        "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "approved": True,
        "approval": a.approval,
        "tau_star": {m["key"]: m["tau_star"] for m in f["models"]} | {"sd2": f["sd2_reference"]["tau_star"]},
        "sampler": f["sampler"]["deployed"],
        "ema": True,
        "checkpoints": {m["key"]: m["sha256"] for m in f["models"]},
    }
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    print(f"wrote {LOCK.name}: freeze_sha256 {lock['freeze_sha256']} at {lock['git_commit'][:7]}")


if __name__ == "__main__":
    main()
