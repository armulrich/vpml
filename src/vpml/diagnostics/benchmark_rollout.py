"""Evaluate a frozen moment closure on independently specified kinetic references."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import re

import jax
import numpy as np

from vpml.datasets.benchmark_references import LANDAU_NUMERICS
from vpml.datasets.manifest import read_manifest
from vpml.datasets.reader import _read_current_case
from vpml.datasets.training_index import read_completed_digest
from vpml.diagnostics.gaussian_rollout import electric_energy, forecast_energy
from vpml.io.atomic import atomic_write
from vpml.io.serialization import canonical_json_bytes, file_digest, json_digest, read_json
from vpml.training.wavenumber_evaluation import rollout_factory
from vpml.training.wavenumber_training import Configuration, initialize, read_checkpoint_parameters


def _source_manifest(root, source):
    if source.startswith("gaussian_"):
        return read_manifest(root / "manifest.json")
    if source == "landau_archive":
        return read_json(root.parent / "manifest.json")
    if source == "landau_generated":
        return read_json(root.parent / "landau-manifest.json")
    raise ValueError(f"Unknown reference source: {source}")


def load_reference(root, case, manifest, manifest_sha, config):
    """Return the t=0 state, kinetic energy trace, physical times and output digest."""
    ref_id = case["reference_id"]
    native = next((c for c in manifest["cases"] if c["case_id"] == ref_id), None)
    if native is None:
        raise ValueError(f"Unknown reference {ref_id}")
    k0 = case["k0"]
    if case["family"] == "gaussian" and case["source"].startswith("gaussian_"):
        if (any(case[k] != native[k] for k in ("k0", "strength", "seed", "mode_count"))
                or (case["source"] == "gaussian_validation" and native["split"] != "validation")):
            raise ValueError(f"Gaussian geometry or split mismatch for {ref_id}")
        digest = read_completed_digest(root, ref_id)
        arrays = _read_current_case(root, manifest, native, manifest_sha256=manifest_sha)
        if read_completed_digest(root, ref_id) != digest:
            raise ValueError(f"Reference changed while reading {ref_id}")
        moments = arrays["raw_moments"]
        times = arrays["times"]
        initial = moments[0].astype(np.float64, copy=True)
        initial[[0, 2]] -= 1
        energy = electric_energy(moments[:, 0] - 1, k0)
    elif case["family"] == "landau" and case["source"].startswith("landau_"):
        if (native["fundamental"] != k0 or native["epsilon"] != case["strength"]
                or native["modes"] != [k0] or native["relative_phases"] != [0.0]
                or not np.isclose(native["domain_length"], 2 * np.pi / k0)):
            raise ValueError(f"Landau geometry or amplitude mismatch for {ref_id}")
        receipt = read_json(root / ref_id / "progress.json")
        path = root / ref_id / "states.npy"
        digest = receipt.get("states_sha256")
        numerics = manifest.get("numerics", LANDAU_NUMERICS)
        expected_protocol = json_digest({"case_sha256": json_digest(native), **numerics})
        if (receipt.get("status") != "complete" or receipt.get("protocol_sha256") != expected_protocol
                or file_digest(path) != digest):
            raise ValueError(f"Incomplete or corrupt Landau reference {ref_id}")
        # wavenumber_reference exports centered raw moments on this fixed time grid.
        times = np.arange(4801) * 0.025
        moments = np.load(path, mmap_mode="r", allow_pickle=False)
        initial = moments[0].astype(np.float64, copy=True)
        energy = electric_energy(moments[:, 0], k0)
    else:
        raise ValueError(f"Unknown case family/source for {ref_id}")
    if (moments.shape != (len(times), 3, config.nx) or len(times) < 2
            or not np.array_equal(times, np.arange(len(times)) * config.dt)
            or not np.isfinite(initial).all() or not np.isfinite(energy).all()):
        raise ValueError(f"Reference disagrees with the rollout grid or is nonfinite: {ref_id}")
    return initial, energy, times, digest


def evaluate(manifest, reference_roots, protocol, normalization, checkpoint,
             checkpoint_sha256, output, *, case_ids=(), sources=()):
    """Publish one independent trace per case and checkpoint, resuming verified traces."""
    suite = read_json(manifest)
    training = read_json(protocol)
    training_sha = json_digest(training)
    suite_sha = json_digest(suite)
    if training["normalization_sha256"] != file_digest(normalization):
        raise ValueError("Normalization differs from training")
    config = Configuration(**training["model"])
    if config.preparation_steps != 0:
        raise ValueError("Autonomous benchmarks require a model initialized at t=0")
    case_ids, sources = set(case_ids), set(sources)
    ids = [case["case_id"] for case in suite["cases"]]
    if (len(set(ids)) != len(ids) or not case_ids.issubset(ids)
            or not sources.issubset({case["source"] for case in suite["cases"]})):
        raise ValueError("Unknown selection or duplicate benchmark case")
    selected = [case for case in suite["cases"] if (not case_ids or case["case_id"] in case_ids)
                and (not sources or case["source"] in sources)]
    if not selected:
        raise ValueError("No benchmark cases selected")
    output = Path(output).resolve()
    roots = {name: Path(path).resolve() for name, path in reference_roots.items()}
    protected = [*roots.values(), Path(checkpoint).resolve().parent]
    if any(output.is_relative_to(path) for path in protected):
        raise ValueError("Benchmark output must be outside input data and checkpoint directories")
    natives = {}
    for source in {case["source"] for case in selected}:
        native = _source_manifest(roots[source], source)
        if json_digest(native) != suite["manifest_sha256"][source]:
            raise ValueError(f"Benchmark source manifest changed: {source}")
        natives[source] = native
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    params, step = read_checkpoint_parameters(Path(checkpoint), checkpoint_sha256, training_sha,
                                               initialize(config))
    with np.load(normalization, allow_pickle=False) as archive:
        stats = dict(archive)
    output.mkdir(parents=True, exist_ok=True)
    rollouts = {}
    for case in selected:
        case_id = case["case_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", case_id):
            raise ValueError(f"Invalid case ID: {case_id}")
        source = case["source"]
        initial, reference, times, ref_digest = load_reference(
            roots[source], case, natives[source], suite["manifest_sha256"][source], config)
        identity = dict(**case, checkpoint_step=step, checkpoint_sha256=checkpoint_sha256,
                        suite_sha256=suite_sha, protocol_sha256=training_sha,
                        normalization_sha256=training["normalization_sha256"],
                        training_dataset_sha256=training["dataset_sha256"],
                        reference_manifest_sha256=suite["manifest_sha256"][source],
                        training_reference_same_manifest=(training["dataset_sha256"]
                                                          == suite["manifest_sha256"][source]),
                        reference_output_sha256=ref_digest)
        path = output / f"{case_id}.npz"
        receipt = output / f"{case_id}.json"
        with (output / f".{case_id}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if receipt.exists():
                record = read_json(receipt)
                if (any(record.get(k) != v for k, v in identity.items())
                        or file_digest(path) != record["curves_sha256"]):
                    raise ValueError(f"Existing benchmark output has a different identity: {case_id}")
                continue
            steps = len(times) - 1
            chunk_steps = math.gcd(steps, 200)
            if chunk_steps not in rollouts:
                rollouts[chunk_steps] = rollout_factory(config, stats, chunk_steps=chunk_steps)
            trained, failed = forecast_energy(params, initial, case["k0"], config, rollouts[chunk_steps],
                                               steps=steps, chunk_steps=chunk_steps)
            # The JSON receipt commits this pair. An interrupted NPZ write may be safely redone.
            atomic_write(path, lambda f: np.savez_compressed(f, times=times, reference_energy=reference,
                                                             trained_energy=trained))
            record = dict(identity, curves_sha256=file_digest(path), backend=jax.default_backend(),
                          status="complete" if failed is None else "nonfinite", first_nonfinite_step=failed)
            atomic_write(receipt, lambda f: f.write(canonical_json_bytes(record, newline=True)))
            print(json.dumps(dict(case_id=case_id, step=step, status=record["status"])), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "protocol", "normalization", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--reference-root", action="append", required=True, metavar="SOURCE=PATH")
    parser.add_argument("--case-id", dest="case_ids", action="append", default=[])
    parser.add_argument("--source", dest="sources", action="append", default=[])
    args = vars(parser.parse_args(argv))
    roots = {}
    for value in args.pop("reference_root"):
        name, sep, path = value.partition("=")
        if not sep or not path or name in roots:
            parser.error("--reference-root requires a unique SOURCE=PATH")
        roots[name] = path
    evaluate(reference_roots=roots, **args)


if __name__ == "__main__":
    main()
