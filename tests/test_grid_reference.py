"""Fine observations must retain the original kinetic evolution and time sampling."""
import json

import numpy as np
import pytest

from vpml.datasets.benchmark_references import LANDAU_NUMERICS, _landau_case
from vpml.datasets.evolution import ReferenceEvolution
from vpml.datasets.manifest import Numerics, build_manifest
from vpml.datasets.wavenumber_reference import reference_kernel
from vpml.diagnostics.grid_reference import generate
from vpml.io.serialization import json_digest


def _manifests(path, case, source):
    suite = {"cases": [case], "manifest_sha256": {case["source"]: json_digest(source)}}
    paths = (path / "suite.json", path / "source.json")
    for name, data in zip(paths, (suite, source)):
        name.write_text(json.dumps(data))
    return paths


def test_landau_matches_archive_on_128_grid_including_half_steps(tmp_path):
    k0 = 0.35
    native = dict(_landau_case(k0, .001), case_id="wave")
    case = dict(case_id="wave", reference_id="wave", k0=k0, family="landau",
                strength=.001, source="landau_archive")
    settings = dict(nx=256, nv=32, dt=.01, final_time=.05, block_steps=5,
                    batched_v_prefilter=True)
    source = {"numerics": settings, "cases": [native]}
    paths = _manifests(tmp_path, case, source)
    f, observe, advance = reference_kernel(native, nx=256, nv=32, steps=5, batched_v_prefilter=True)
    _, after = advance(f)
    after = np.asarray(after)
    expected = np.stack([np.asarray(observe(f)), .5*(after[1] + after[2]), after[-1]])
    dest = tmp_path / "fine"
    path = generate(*paths, "wave", 128, dest)
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["times"], [0., .025, .05])
        np.testing.assert_array_equal(archive["moments"], expected)
        meta = json.loads(str(archive["metadata"]))
        assert meta["kinetic_nx"] == 256 and meta["output_nx"] == 128
        assert (meta["source_kinetic_nx"], meta["source_kinetic_nv"]) == (256, 32)
        assert meta["rollout_seconds"] > 0 and meta["compile_seconds"] > 0
    contents = path.read_bytes()
    with pytest.raises(FileExistsError):
        generate(*paths, "wave", 128, dest)
    assert path.read_bytes() == contents
    source["cases"][0]["epsilon"] = .002
    paths[1].write_text(json.dumps(source))
    with pytest.raises(ValueError, match="digest"):
        generate(*paths, "wave", 128, tmp_path / "other")


def test_landau_uses_explicit_solver_grid_with_historical_manifest(tmp_path, monkeypatch):
    native = dict(_landau_case(.35, .001), case_id="wave")
    case = dict(case_id="wave", reference_id="wave", k0=.35, family="landau",
                strength=.001, source="landau_archive")
    paths = _manifests(tmp_path, case, {"cases": [native]})
    manifest_before = paths[1].read_bytes()
    monkeypatch.setitem(LANDAU_NUMERICS, "final_time", .05)
    with pytest.raises(ValueError, match="together"):
        generate(*paths, "wave", 32, tmp_path / "missing", kinetic_nx=32)
    path = generate(*paths, "wave", 32, tmp_path / "overridden", kinetic_nx=32, kinetic_nv=24)
    f, observe, advance = reference_kernel(native, nx=32, nv=24, steps=5, dt=.01,
                                          output_nx=32, batched_v_prefilter=True)
    _, after = advance(f)
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["moments"][[0, -1]],
                                      np.stack([np.asarray(observe(f)), np.asarray(after[-1])]))
        meta = json.loads(str(archive["metadata"]))
        assert (meta["kinetic_nx"], meta["kinetic_nv"], meta["output_nx"]) == (32, 24, 32)
        assert (meta["source_kinetic_nx"], meta["source_kinetic_nv"]) == (1024, 8192)
        assert (meta["dt"], meta["save_dt"]) == (.01, .025)
    assert paths[1].read_bytes() == manifest_before


def test_gaussian_resolves_same_case_on_finer_grid(tmp_path):
    config = Numerics(nx=32, nv=32, final_time=.05, dt=.0125, save_dt=.025,
                      output_nx=8, block_steps=4, storage_dtype="float64")
    source = build_manifest(k0_values=[.4], mode_counts=[3], strengths=[.1], decays=[1.2],
                            draws_per_combination=1, split_counts=[0, 1, 0], numerics=config)
    native = source["cases"][0]
    case = {key: native[key] for key in ("case_id", "k0", "strength", "mode_count", "seed")}
    case.update(reference_id=native["case_id"], family="gaussian", source="gaussian_validation")
    paths = _manifests(tmp_path, case, source)
    path = generate(*paths, case["case_id"], 16, tmp_path / "fine")
    with np.load(path, allow_pickle=False) as archive:
        moments = archive["moments"]
    evolution = ReferenceEvolution(native, config, source["amplitudes"])
    state = evolution.initial_state()
    _, history = evolution.advance(state, 4)
    expected = np.asarray(history["raw_moments"])[[1, 3]].copy()
    expected[:, [0, 2]] -= 1
    # The common low Fourier coefficients must agree across both observation grids.
    np.testing.assert_allclose(np.fft.rfft(moments[1:])[:, :, :4]/16,
                               np.fft.rfft(expected)[:, :, :4]/8, atol=2e-13)
