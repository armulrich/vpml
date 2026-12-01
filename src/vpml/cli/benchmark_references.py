"""Prepare a wavenumber benchmark suite or execute its missing references."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time

from vpml.datasets.benchmark_references import LANDAU_NUMERICS, prepare_suite
from vpml.io.serialization import file_digest, json_digest, read_json


def _run(root, backend, max_seconds):
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("A positive finite worker deadline is required")
    deadline = time.monotonic() + max_seconds
    from vpml.datasets.runner import case_lock, run_dataset, stop_signals
    from vpml.datasets.provenance import runtime_record
    from vpml.datasets.wavenumber_reference import generate_reference_resumable

    suite = read_json(root / "suite.json")
    gaussian = read_json(root / "gaussian/manifest.json")
    landau = read_json(root / "landau-manifest.json")
    for source, manifest in (("gaussian_generated", gaussian), ("landau_generated", landau)):
        if json_digest(manifest) != suite["manifest_sha256"][source]:
            raise ValueError(f"Generated manifest changed: {source}")
        expected = [e["reference_id"] for e in suite["cases"] if e["source"] == source]
        if expected != [c["case_id"] for c in manifest["cases"]]:
            raise ValueError(f"Reference plan differs from generated case list: {source}")
    if landau["numerics"] != LANDAU_NUMERICS:
        raise ValueError("External cosine references require the archived numerical protocol")
    runtime_record(backend)
    with stop_signals() as signalled:
        def stopped():
            return time.monotonic() >= deadline or signalled()

        for case in landau["cases"]:
            if stopped():
                return 0
            ref_id = case["case_id"]
            if ref_id != "cosine_" + json_digest({k: v for k, v in case.items() if k != "case_id"})[:24]:
                raise ValueError("Cosine reference ID differs from physical initial condition")
            directory = root / "landau" / ref_id
            progress = directory / "progress.json"
            protocol = json_digest(dict(case_sha256=json_digest(case), **LANDAU_NUMERICS))
            with case_lock(root / "landau/locks" / (ref_id + ".lock")):
                if progress.exists():
                    receipt = read_json(progress)
                    if receipt.get("protocol_sha256") != protocol:
                        raise ValueError(f"Landau reference protocol differs: {ref_id}")
                    if receipt.get("status") == "complete":
                        if receipt["states_sha256"] != file_digest(directory / "states.npy"):
                            raise ValueError(f"Completed Landau reference changed: {ref_id}")
                        continue

                def report(state):
                    print(json.dumps({"case_id": ref_id, **state}), flush=True)

                state = generate_reference_resumable(
                    case, directory, **LANDAU_NUMERICS, stop_requested=stopped, on_block=report)
                if state["status"] != "complete":
                    return 0
        if gaussian["cases"] and not stopped():
            report = run_dataset(gaussian, root / "gaussian", backend=backend,
                                 max_seconds=max(0.001, deadline - time.monotonic()),
                                 stop_on_failure=True, stop_requested=stopped)
            print(json.dumps(report), flush=True)
            return int(any(c["status"] in {"failed", "busy"} for c in report["outcomes"]))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    for key in ("design", "gaussian-manifest", "landau-manifest", "out"):
        prepare.add_argument("--" + key, type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--backend", choices=("gpu", "cpu"), required=True)
    run.add_argument("--max-seconds", type=float, required=True)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        suite = prepare_suite(args.design, args.gaussian_manifest, args.landau_manifest, args.out)
        print(json.dumps({"cases": len(suite["cases"]), "sources": Counter(
            c["source"] for c in suite["cases"])}))
        return 0
    os.environ["VPML_JAX_BACKEND"] = args.backend
    os.environ["JAX_PLATFORMS"] = "cuda" if args.backend == "gpu" else "cpu"
    os.environ["JAX_ENABLE_X64"] = "1"
    return _run(args.out, args.backend, args.max_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
