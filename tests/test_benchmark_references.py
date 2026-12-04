from copy import deepcopy
from math import pi

import pytest

from vpml.datasets.benchmark_references import build_reference_suite, prepare_suite
from vpml.datasets.manifest import build_manifest
from vpml.io.serialization import canonical_json_bytes, json_digest, read_json


def inputs():
    gaussian = build_manifest(k0_values=[0.4], mode_counts=[3], decays=[1.2],
                              strengths=[0.1, 1.0], draws_per_combination=2,
                              base_seed=10, split_counts=[1, 1, 0])
    case = dict(case_id="known", fundamental=0.4, domain_length=2 * pi / 0.4,
                epsilon=0.001, modes=[0.4], mode_weights=[1.0],
                relative_phases=[0.0], shape_normalization=1.0)
    landau = {"cases": [case, dict(case, case_id="other-phase", relative_phases=[1.2])]}
    design = dict(wavenumbers=[0.4, 0.55], validation_seeds=[11],
                  strengths=[0.1, 1.0], landau_epsilon=0.001)
    return design, gaussian, landau


def test_same_coefficients_reused_across_scales_with_native_identity():
    design, gaussian, landau = inputs()
    original = deepcopy(gaussian)
    suite, new_g, new_l = build_reference_suite(design, gaussian, landau)
    assert original == gaussian
    expected = [c for c in gaussian["cases"] if c["split"] == "validation"]
    assert len(suite["cases"]) == 6
    assert suite["training_wavenumbers"] == [0.4]
    assert suite["manifest_sha256"]["gaussian_validation"] == json_digest(gaussian)
    assert {c["case_id"] for c in expected} == {
        e["reference_id"] for e in suite["cases"] if e["source"] == "gaussian_validation"}
    for case, base in zip(new_g["cases"], expected, strict=True):
        assert case["coefficients"] == base["coefficients"] and case["strength"] == base["strength"]
        assert case["case_id"] != base["case_id"] and case["k0"] == 0.55
    assert len(new_l["cases"]) == 1
    assert new_l["cases"][0]["modes"] == [0.55]
    assert [e["reference_id"] for e in suite["cases"] if e["source"] == "landau_archive"] == ["known"]
    assert not any(c["case_id"] in {e["case_id"] for e in suite["cases"]}
                   for c in gaussian["cases"] if c["split"] == "train")


def test_prepare_is_idempotent_and_pinned_to_sources(tmp_path):
    inputs_paths = [tmp_path / name for name in ("design.json", "gaussian.json", "landau.json")]
    material = inputs()
    for path, obj in zip(inputs_paths, material, strict=True):
        path.write_bytes(canonical_json_bytes(obj))
    root = tmp_path / "suite"
    expected = prepare_suite(*inputs_paths, root)
    assert expected == prepare_suite(*inputs_paths, root)
    assert expected == read_json(root / "suite.json")
    # Modifying an archived phase changes both reuse and the source manifest identity.
    material[2]["cases"][0]["relative_phases"] = [0.5]
    inputs_paths[2].write_bytes(canonical_json_bytes(material[2]))
    with pytest.raises(ValueError, match="Existing manifest differs"):
        prepare_suite(*inputs_paths, root)


def test_reject_training_seed_and_ambiguous_reference():
    design, gaussian, landau = inputs()
    with pytest.raises(ValueError, match="No validation case"):
        build_reference_suite(dict(design, validation_seeds=[10]), gaussian, landau)
    with pytest.raises(ValueError, match="Ambiguous"):
        build_reference_suite(design, gaussian, {"cases": [landau["cases"][0]] * 2})


def test_landau_stop_preserves_last_committed_block(tmp_path, monkeypatch):
    import numpy as np
    from vpml.datasets import wavenumber_reference as legacy

    def observations(f):
        return np.full((3, 128), int(f[0]), dtype=np.float32)

    def advance(f):
        f = np.asarray(f) + 1
        return f, np.broadcast_to(observations(f), (100, 3, 128))

    monkeypatch.setattr(legacy, "reference_kernel",
                        lambda *args, **kwargs: (np.array([0]), observations, advance))
    committed = []
    case = {"case_id": "test"}
    receipt = legacy.generate_reference_resumable(
        case, tmp_path, stop_requested=lambda: committed == [0, 1],
        on_block=lambda record: committed.append(record["completed_blocks"]))
    assert receipt["completed_blocks"] == 1 and receipt["status"] == "running"
    receipt = legacy.generate_reference_resumable(case, tmp_path, max_blocks=1)
    assert receipt["completed_blocks"] == 2
    np.testing.assert_array_equal(np.load(tmp_path / "kinetic_0002.npy"), [2])
