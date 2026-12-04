"""Frozen closure inference on a different spatial grid and an unchanged physical history."""
from dataclasses import asdict, replace
import json

import jax
import numpy as np
import pytest

from vpml.diagnostics.gaussian_rollout import electric_energy, forecast_energy
from vpml.diagnostics.grid_rollout import evaluate, initial_on_grid
from vpml.io.serialization import file_digest, json_digest
from vpml.training.gaussian_training import E10_MODEL
from vpml.training.optimization import adam_init
from vpml.training.wavenumber_evaluation import rollout_factory
from vpml.training.wavenumber_training import initialize, save_snapshot


def test_restriction_preserves_target_nyquist_and_removes_unresolved_modes():
    fine_phase = 2 * np.pi * np.arange(32) / 32
    field = np.cos(4 * fine_phase) + np.sin(fine_phase) + np.cos(10 * fine_phase)
    initial = np.stack((field, field, field))
    coarse_phase = fine_phase[::4]
    expected = np.cos(4 * coarse_phase) + np.sin(coarse_phase)
    np.testing.assert_allclose(initial_on_grid(initial, 8), np.tile(expected, (3, 1)), atol=1e-13)


def test_128_forecast_reproduces_energy_and_256_substeps_preserve_time_coordinates(tmp_path):
    jax.config.update("jax_enable_x64", True)
    config = replace(E10_MODEL, nx=128, width=2, depth=1, modes=2, latent_dim=2,
                     memory_steps=2, memory_stride=2)
    stats = dict(input_scale=np.ones(4), heat_flux_gradient_scale=np.ones(1),
                 amplitude_center=np.zeros(1), amplitude_scale=np.ones(1))
    normalization = tmp_path / "normalization.npz"
    np.savez(normalization, **stats)
    training = dict(model=asdict(config), normalization_sha256=file_digest(normalization))
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(training))
    params = initialize(config)
    checkpoint = tmp_path / "checkpoint.npz"
    digest = save_snapshot(checkpoint, params, adam_init(params),
                           dict(protocol_sha256=json_digest(training), accepted_updates=0), [])
    phase = 2 * np.pi * np.arange(256) / 256
    initial = np.stack((.02 * np.cos(phase), .01 * np.sin(phase), .03 * np.cos(phase)))
    times = np.arange(7) * config.dt
    k0 = .4
    # All later kinetic samples are intentionally irrelevant to the autonomous solution.
    moments = np.zeros((len(times), 3, 256))
    moments[0] = initial
    reference = tmp_path / "reference.npz"
    meta = dict(status="complete", k0=k0, case_id="test", output_nx=256)
    np.savez(reference, times=times, moments=moments, metadata=json.dumps(meta))
    args = (reference, protocol, normalization, checkpoint, digest)
    for nx, substeps in [(128, 1), (256, 2)]:
        output = tmp_path / f"new-{nx}"
        receipt = evaluate(*args, output, nx=nx, substeps=substeps)
        assert receipt["status"] == "complete"
        assert receipt["evaluation_dt"] * receipt["memory_stride"] == config.dt * config.memory_stride
        assert receipt["moments_sha256"] == file_digest(output / "moments.npz")
        assert receipt["reference_sha256"] == file_digest(reference)
        with np.load(output / "moments.npz") as saved:
            prediction = saved["centered_moments"]
            assert prediction.shape == (len(times), 3, nx)
            np.testing.assert_array_equal(saved["times"], times)
            np.testing.assert_allclose(prediction[0], initial_on_grid(initial, nx))
        if nx == 128:
            original, failed = forecast_energy(
                params, initial_on_grid(initial, nx), k0, config, rollout_factory(config, stats, 2),
                steps=len(times) - 1, chunk_steps=2,
            )
            assert failed is None
            np.testing.assert_allclose(electric_energy(prediction[:, 0], k0), original, rtol=1e-12)
        with pytest.raises(FileExistsError):
            evaluate(*args, output, nx=nx, substeps=substeps)
