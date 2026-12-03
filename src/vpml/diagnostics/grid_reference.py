"""Regenerate one benchmark's kinetic moments on a specified observation grid."""
from __future__ import annotations

import argparse
from dataclasses import replace
from math import gcd
from pathlib import Path
import time

import jax
import numpy as np

from vpml.datasets.benchmark_references import LANDAU_NUMERICS
from vpml.datasets.evolution import ReferenceEvolution
from vpml.datasets.manifest import Numerics
from vpml.datasets.wavenumber_reference import reference_kernel
from vpml.io.atomic import atomic_write
from vpml.io.serialization import canonical_json_bytes, json_digest, read_json


def _time_samples(history, numerics):
    """Interpolate centered moments after spatial projection, in their stored precision."""
    times = np.arange(numerics.nsamples, dtype=np.float64) * numerics.save_dt
    indices = np.clip(times / numerics.dt, 0, numerics.nsteps)
    lower = np.floor(indices).astype(int)
    upper = np.minimum(lower + 1, numerics.nsteps)
    weight = (indices - lower).astype(history.dtype)[:, None, None]
    return times, (1 - weight) * history[lower] + weight * history[upper]


def _kernels(case, native, manifest, output_nx):
    if case["family"] == "gaussian":
        if (any(case[key] != native[key] for key in ("k0", "strength", "seed", "mode_count"))
                or (case["source"] == "gaussian_validation" and native["split"] != "validation")):
            raise ValueError("Gaussian case disagrees with the native initial condition or split")
        numerics = replace(Numerics(**manifest["numerics"]), output_nx=output_nx)
        evolution = ReferenceEvolution(native, numerics, manifest["amplitudes"])
        state = evolution.initial_state()
        initial = evolution.observe(state)["raw_moments"]
        steps = gcd(numerics.block_steps, numerics.nsteps)

        @jax.jit
        def advance(state):
            state, observations = evolution.advance(state, steps)
            return state, observations["raw_moments"]

    elif case["family"] == "landau":
        if (native["fundamental"] != case["k0"] or native["epsilon"] != case["strength"]
                or native["modes"] != [case["k0"]] or native["relative_phases"] != [0.]
                or not np.isclose(native["domain_length"], 2 * np.pi / case["k0"])):
            raise ValueError("Landau case disagrees with the native initial condition")
        settings = dict(manifest.get("numerics", LANDAU_NUMERICS))
        prefilter = settings.pop("batched_v_prefilter")
        numerics = Numerics(**settings, output_nx=output_nx)
        steps = gcd(numerics.block_steps, numerics.nsteps)
        state, observe, advance = reference_kernel(
            native, nx=numerics.nx, nv=numerics.nv, dt=numerics.dt,
            steps=steps, output_nx=output_nx, batched_v_prefilter=prefilter,
        )
        initial = observe(state)
    else:
        raise ValueError(f"Unknown kinetic reference family: {case['family']}")
    return numerics, state, initial, steps, advance


def generate(manifest, native_manifest, case_id, output_nx, output):
    """Publish a new, self-contained reference. Existing files are never replaced."""
    suite = read_json(manifest)
    source = read_json(native_manifest)
    case, = (entry for entry in suite["cases"] if entry["case_id"] == case_id)
    source_sha = json_digest(source)
    if suite["manifest_sha256"][case["source"]] != source_sha:
        raise ValueError("Native source manifest digest differs from the benchmark suite")
    native, = (c for c in source["cases"] if c["case_id"] == case["reference_id"])
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"Reference output directory must be empty: {directory}")
    numerics, state, initial, steps, advance = _kernels(case, native, source, output_nx)
    jax.block_until_ready((state, initial))
    history = np.empty((numerics.nsteps + 1, 3, output_nx), dtype=initial.dtype)
    history[0] = np.asarray(initial)

    start = time.perf_counter()
    compiled = advance.lower(state).compile()
    compile_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for offset in range(0, numerics.nsteps, steps):
        state, samples = compiled(state)
        history[offset + 1:offset + steps + 1] = np.asarray(samples)
    jax.block_until_ready(state)
    rollout_seconds = time.perf_counter() - start
    if not np.isfinite(history).all():
        raise FloatingPointError("Nonfinite kinetic moments")
    if case["family"] == "gaussian":
        # Landau's solver integrates moments of f minus its equilibrium already.
        history[:, 0, :] -= 1.
        history[:, 2, :] -= 1.
    times, moments = _time_samples(history, numerics)
    device = next(iter(jax.tree.leaves(state)[0].devices()))
    metadata = dict(
        **case, status="complete", suite_sha256=json_digest(suite),
        native_manifest_sha256=source_sha, output_nx=output_nx, kinetic_nx=numerics.nx,
        kinetic_nv=numerics.nv, dt=numerics.dt, save_dt=numerics.save_dt,
        compile_seconds=compile_seconds, rollout_seconds=rollout_seconds,
        timing_scope="compiled stepping, observation and moment transfer",
        backend=device.platform, device=device.device_kind,
    )
    path = directory / "reference.npz"
    atomic_write(path, lambda f: np.savez(
        f, times=times, moments=moments, metadata=canonical_json_bytes(metadata).decode(),
    ), replace=False)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="The benchmark suite JSON")
    parser.add_argument("--native-manifest", required=True, type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output-nx", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    print(generate(**vars(parser.parse_args(argv))), flush=True)


if __name__ == "__main__":
    main()
