"""Check native reference conventions and checkpoint-bound benchmark continuation."""
from dataclasses import replace
import json

import numpy as np
import pytest

from vpml.diagnostics import benchmark_rollout as benchmark
from vpml.io.serialization import file_digest, json_digest
from vpml.training.gaussian_training import E10_MODEL


def test_archived_reference_is_centered_and_uses_the_physical_grid(tmp_path):
    root = tmp_path / "reference"
    directory = root / "pure"
    directory.mkdir(parents=True)
    k0, epsilon, nx = 0.35, 0.001, 8
    case = dict(case_id="wave", reference_id="pure", family="landau",
                source="landau_archive", k0=k0, strength=epsilon)
    native = dict(case_id="pure", fundamental=k0, epsilon=epsilon, modes=[k0],
                  relative_phases=[0.0], domain_length=2 * np.pi / k0)
    manifest = {"cases": [native]}
    states = np.zeros((4801, 3, nx), dtype=np.float32)
    states[:, 0] = epsilon * np.cos(2 * np.pi * np.arange(nx) / nx)
    states[:, 2] = states[:, 0]
    np.save(directory / "states.npy", states)
    digest = file_digest(directory / "states.npy")
    protocol = json_digest({"case_sha256": json_digest(native), **benchmark.LANDAU_NUMERICS})
    (directory / "progress.json").write_text(json.dumps(
        {"status": "complete", "states_sha256": digest, "protocol_sha256": protocol}))
    config = replace(E10_MODEL, nx=nx)
    initial, energy, times, returned_digest = benchmark.load_reference(
        root, case, manifest, json_digest(manifest), config)
    assert returned_digest == digest
    np.testing.assert_array_equal(initial, states[0])
    np.testing.assert_allclose(energy, (2 * np.pi / k0) * epsilon**2 / (4 * k0**2), rtol=1e-6)
    assert (times[0], times[-1]) == (0.0, 120.0)
    with pytest.raises(ValueError, match="mismatch"):
        benchmark.load_reference(root, dict(case, k0=0.45), manifest, json_digest(manifest), config)
    (directory / "states.npy").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="corrupt"):
        benchmark.load_reference(root, case, manifest, json_digest(manifest), config)


def test_existing_curve_is_checked_and_reused(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    run = tmp_path / "run"
    run.mkdir()
    output = tmp_path / "output"
    native = {"cases": [{"case_id": "native"}]}
    case = dict(case_id="example", reference_id="native", family="gaussian",
                source="gaussian_validation", k0=0.4)
    manifest = {"cases": [case], "manifest_sha256": {"gaussian_validation": json_digest(native)}}
    (tmp_path / "suite.json").write_text(json.dumps(manifest))
    normalization = tmp_path / "normalization.npz"
    np.savez(normalization, a=1)
    protocol = dict(dataset_sha256=json_digest({"cases": ["new training data"]}), normalization_sha256=file_digest(normalization),
                    model=vars(replace(E10_MODEL, nx=8)))
    (run / "protocol.json").write_text(json.dumps(protocol))
    monkeypatch.setattr(benchmark, "_source_manifest", lambda *_: native)
    times = np.arange(3) * E10_MODEL.dt
    expected = np.array([0.1, 0.08, 0.05])
    mon = []
    def forecast(params, initial, *args, **kwargs):
        mon.append(initial.shape)
        return expected.copy(), None
    monkeypatch.setattr(benchmark, "load_reference", lambda *_: (np.zeros((3, 8)), expected, times, "digest"))
    monkeypatch.setattr(benchmark, "initialize", lambda *_: {})
    monkeypatch.setattr(benchmark, "rollout_factory", lambda *_, **kw: None)
    monkeypatch.setattr(benchmark, "read_checkpoint_parameters", lambda *_: ({}, 2342))
    monkeypatch.setattr(benchmark, "forecast_energy", forecast)
    args = (tmp_path / "suite.json", {"gaussian_validation": source}, run / "protocol.json",
            normalization, run / "checkpoint.npz", "digest", output)
    benchmark.evaluate(*args)
    benchmark.evaluate(*args)
    assert mon == [(3, 8)]
    record = json.loads((output / "example.json").read_text())
    assert record["checkpoint_step"] == 2342
    assert not record["training_reference_same_manifest"]
    with (output / "example.npz").open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError, match="different identity"):
        benchmark.evaluate(*args)
