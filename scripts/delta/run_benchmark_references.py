"""Submit or inspect a bounded Delta job for a prepared benchmark suite."""
import argparse
from decimal import Decimal, InvalidOperation
import os
from pathlib import Path
import sys

import budget
from record_submission import git_identity, publish_intent

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))
from vpml.io.serialization import file_digest

ACCOUNT = "bhvw-delta-gpu"
MARGIN = 120
BATCH = "benchmark_references.batch.sh"


def record(args, scheduler, worker, runtime, wall):
    return publish_intent(args.data_root, {
        "record_type": "benchmark_reference_submission",
        "code": {"root": str(CODE_ROOT), **git_identity(CODE_ROOT)},
        "inputs": {str(path.relative_to(args.data_root)): file_digest(path) for path in (
            args.parameters, args.data_root / "gaussian" / "manifest.json",
            args.data_root / "landau-manifest.json",
        )},
        "python": str(args.python), "scheduler": scheduler,
        "wall_seconds": wall, "worker_seconds": runtime,
        "shutdown_margin_seconds": args.shutdown_margin_seconds,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("budget", "test-submit", "submit"))
    parser.add_argument("--out", required=True, type=Path, help="prepared reference suite directory")
    parser.add_argument("--budget-su", required=True, type=Decimal, help="cumulative SU allowance")
    parser.add_argument("--wall-minutes", type=int, default=55)
    args = parser.parse_args(argv)
    os.umask(0o077)
    args.data_root = args.out.resolve(strict=True)
    args.code_root = CODE_ROOT
    args.parameters = args.data_root / "suite.json"
    args.python = Path(sys.executable)
    args.wall_seconds = 60 * args.wall_minutes
    args.shutdown_margin_seconds = MARGIN
    args.worker_seconds = args.wall_seconds - MARGIN
    if any(c in str(args.data_root) for c in "%\n") or not args.parameters.is_file():
        parser.error("expected a prepared suite directory with a Slurm-safe path")
    if not args.budget_su.is_finite() or args.budget_su <= 0:
        parser.error("budget must be finite and positive")
    if not 3 <= args.wall_minutes <= 1555:
        parser.error("wall limit must be between 3 and 1555 minutes")
    if args.action == "budget":
        import json
        print(json.dumps(budget.accounting(budget.load_budget(
            args.data_root, args.budget_su, ACCOUNT, manifest=args.parameters)), indent=2))
        return
    args.arguments = [
        "--parsable", f"--account={ACCOUNT}", f"--qos={ACCOUNT}", "--partition=gpuA100x4",
        "--nodes=1", "--ntasks=1", "--cpus-per-task=16", "--gpus-per-node=1",
        "--mem=60G", f"--time={budget.wall_time(args.wall_seconds)}", f"--signal=USR1@{MARGIN}",
        "--no-requeue", "--constraint=work", "--export=NIL", "--job-name=vpml-kinetic-bench",
        f"--chdir={CODE_ROOT}", f"--output={args.data_root}/logs/slurm-%j.out",
        f"--error={args.data_root}/logs/slurm-%j.err", "--",
    ]
    with budget.submission_lock(args.data_root):
        budget.submit(args, manifest=args.parameters, batch_file=BATCH, record_intent=record)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, InvalidOperation) as exc:
        sys.exit(f"Benchmark submission failed: {exc}")
