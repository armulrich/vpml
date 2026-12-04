"""Run one frozen closure on a selected spatial grid from a kinetic initial state."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from vpml.diagnostics.gaussian_rollout import forecast_chunks
from vpml.fourier import restrict_rfft_numpy
from vpml.io.atomic import atomic_write
from vpml.io.serialization import canonical_json_bytes, file_digest, json_digest, read_json
from vpml.training.wavenumber_evaluation import rollout_factory
from vpml.training.wavenumber_training import Configuration, initialize, read_checkpoint_parameters


def initial_on_grid(initial, nx):
    """Restrict centered periodic raw moments while retaining the coarse Nyquist mode."""
    initial = np.asarray(initial, dtype=np.float64)
    if initial.ndim != 2 or initial.shape[0] != 3 or not np.isfinite(initial).all():
        raise ValueError("Expected three finite initial moment fields")
    if nx < 2 or nx % 2 or nx > initial.shape[-1]:
        raise ValueError("Use an even grid no finer than the kinetic output grid")
    if nx == initial.shape[-1]:
        return initial
    coeffs = restrict_rfft_numpy(np.fft.rfft(initial), source_nx=initial.shape[-1], target_nx=nx)
    return np.fft.irfft(coeffs, n=nx)


def evaluate(reference, protocol, normalization, checkpoint, checkpoint_sha256, output, *,
             nx, substeps=1, require_gpu=False):
    """Write a new trajectory from the reference IC and a receipt for paired comparisons."""
    reference, protocol, normalization, checkpoint, output = (
        Path(p).resolve() for p in (reference, protocol, normalization, checkpoint, output)
    )
    if output.exists():
        raise FileExistsError(output)
    training = read_json(protocol)
    training_model = Configuration(**training["model"])
    if training_model.preparation_steps != 0 or type(substeps) is not int or substeps < 1:
        raise ValueError("Use autonomous t=0 initialization and positive integer substeps")
    if nx // 2 + 1 < training_model.modes:
        raise ValueError("Evaluation grid cannot represent all learned Fourier modes")
    if file_digest(normalization) != training["normalization_sha256"]:
        raise ValueError("Normalization differs from training")
    with np.load(normalization, allow_pickle=False) as archive:
        stats = dict(archive)
    reference_sha = file_digest(reference)
    with np.load(reference, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        times = archive["times"]
        moments = archive["moments"]
    if (meta["status"] != "complete" or not np.isfinite(meta["k0"]) or meta["k0"] <= 0
            or times.ndim != 1 or len(times) < 2 or moments.shape != (len(times), 3, meta["output_nx"])
            or not np.allclose(times, np.arange(len(times)) * training_model.dt, atol=1e-12, rtol=0)):
        raise ValueError("Reference must cover the training sample times with three kinetic moments")
    initial = initial_on_grid(moments[0], nx)
    del moments
    config = replace(training_model, nx=nx, dt=training_model.dt / substeps,
                     memory_stride=training_model.memory_stride * substeps)
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    backend = jax.default_backend()
    if require_gpu and backend != "gpu":
        raise RuntimeError("Evaluation requested a GPU")
    protocol_sha = json_digest(training)
    params, step = read_checkpoint_parameters(checkpoint, checkpoint_sha256, protocol_sha,
                                              initialize(training_model))
    jax.block_until_ready(params)
    steps = (len(times) - 1) * substeps
    chunk_steps = math.gcd(len(times) - 1, 200) * substeps
    kernel = rollout_factory(config, stats, chunk_steps)
    # JAX compiles two signatures: initial latent=None and subsequent carried latent.
    executables = {}
    compile_seconds = 0.

    def run(params, state, history, closure_history, counter, previous, latent, amplitude, modes):
        nonlocal compile_seconds
        arguments = (params, state, history, closure_history, counter, previous, latent, amplitude, modes)
        first = latent is None
        if first not in executables:
            started = perf_counter()
            executables[first] = kernel.lower(*arguments).compile()
            compile_seconds += perf_counter() - started
        return executables[first](*arguments)

    pieces = []
    count = 0
    started = perf_counter()
    for fields, _ in forecast_chunks(params, initial, meta["k0"], config, run,
                                    steps=steps, chunk_steps=chunk_steps):
        # Chunk conversion inside forecast_chunks synchronizes with the device.
        pieces.append(fields[(-count) % substeps::substeps])
        count += len(fields)
    elapsed = perf_counter() - started - compile_seconds
    saved = np.concatenate(pieces)
    failed = count if count <= steps else None
    if file_digest(reference) != reference_sha:
        raise ValueError("Kinetic reference changed during the rollout")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "moments.npz"
    atomic_write(path, lambda f: np.savez(f, times=times[:len(saved)], centered_moments=saved),
                 replace=False)
    record = dict(case_id=meta["case_id"], k0=meta["k0"], training_nx=training_model.nx, nx=nx,
                  reference_sha256=reference_sha, protocol_sha256=protocol_sha,
                  checkpoint_step=step, checkpoint_sha256=checkpoint_sha256,
                  normalization_sha256=training["normalization_sha256"], moments_sha256=file_digest(path),
                  evaluation_dt=config.dt, sample_dt=training_model.dt, memory_stride=config.memory_stride,
                  status="complete" if failed is None else "nonfinite", first_nonfinite_step=failed,
                  backend=backend, device=jax.devices()[0].device_kind,
                  compile_seconds=compile_seconds, rollout_seconds=elapsed)
    atomic_write(output / "receipt.json", lambda f: f.write(canonical_json_bytes(record, newline=True)),
                 replace=False)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "protocol", "normalization", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--nx", type=int, required=True)
    parser.add_argument("--substeps", type=int, default=1,
                        help="Internal integration steps per original training sample")
    parser.add_argument("--require-gpu", action="store_true")
    print(json.dumps(evaluate(**vars(parser.parse_args(argv)))), flush=True)


if __name__ == "__main__":
    main()
