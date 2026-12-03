import csv
import json

import numpy as np
import pytest

from vpml.diagnostics.grid_comparison import compare_case, field_errors, main
from vpml.io.serialization import file_digest


def _moments(nx, times, *, extra_mode=False):
    x = 2 * np.pi * np.arange(nx) / nx
    phase = x[None, :] - 0.1 * times[:, None]
    n1 = 0.2 * np.cos(phase)
    velocity = 0.4 * np.sin(phase)
    pressure1 = 0.1 * np.sin(2 * phase)
    if extra_mode:
        n1 += 0.05 * np.sin(6 * phase)
    momentum = (1 + n1) * velocity
    return np.stack((n1, momentum, pressure1 + momentum * velocity), axis=1)


def test_interpolate_native_primitives_before_scoring():
    times = np.arange(3)
    coarse = _moments(8, times)
    fine = _moments(16, times)
    assert max(field_errors(fine, coarse).values()) < 2e-15
    with_extra_mode = field_errors(_moments(16, times, extra_mode=True), coarse)
    assert with_extra_mode["density_relative_l2"] > .2
    assert with_extra_mode["velocity_relative_l2"] < 2e-15
    assert with_extra_mode["pressure_relative_l2"] < 2e-15


def _case_directories(tmp_path):
    ref, coarse, fine = (tmp_path / p for p in ("reference", "coarse", "fine"))
    for folder in (ref, coarse, fine):
        folder.mkdir()
    times = np.arange(0., 121., 40.)
    meta = dict(case_id="a", family="landau", strength=.001, k0=.35, status="complete",
                save_dt=40., output_nx=16, compile_seconds=1., rollout_seconds=2., device="CPU")
    np.savez(ref / "reference.npz", metadata=json.dumps(meta), times=times, moments=_moments(16, times))
    for directory, nx, observed in ((coarse, 8, times[:2]), (fine, 16, times)):
        states = _moments(nx, observed)
        if nx == 16:
            states[2:, 0] += 1  # Outside shared horizon; still belongs on energy curve.
        path = directory / "moments.npz"
        np.savez(path, times=observed, centered_moments=states)
        receipt = dict(case_id="a", k0=.35, status="nonfinite" if nx == 8 else "complete",
                       nx=nx, training_nx=8, checkpoint_sha256="same", checkpoint_step=2342,
                       reference_sha256=file_digest(ref / "reference.npz"), moments_sha256=file_digest(path),
                       normalization_sha256="norm", protocol_sha256="protocol", sample_dt=40.,
                       memory_stride=4, evaluation_dt=.025, compile_seconds=1., rollout_seconds=2., device="CPU")
        (directory / "receipt.json").write_text(json.dumps(receipt))
    return ref, coarse, fine


def test_common_horizon_scores_and_separate_full_curves(tmp_path):
    ref, coarse, fine = _case_directories(tmp_path)
    rows, (_, times, kinetic, prediction) = compare_case(ref, coarse, fine)
    assert [row["last_forecast_time"] for row in rows] == [40., 120.]
    assert [row["scored_through"] for row in rows] == [40., 40.]
    assert all(row["density_relative_l2"] < 1e-14 for row in rows)
    assert len(kinetic) == len(prediction) == len(times) == 4
    output = tmp_path / "figures"
    argv = ["--case", str(ref), str(coarse), str(fine), "--output", str(output)]
    main(argv)
    with (output / "field-errors.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert [row["prediction_nx"] for row in rows] == ["8", "16"]
    assert (output / "grid-transfer-energy.pdf").is_file()
    assert (output / "grid-transfer-energy.png").is_file()
    with pytest.raises(FileExistsError):
        main(argv)


def test_mixed_references_are_rejected(tmp_path):
    ref, coarse, fine = _case_directories(tmp_path)
    receipt = fine / "receipt.json"
    meta = json.loads(receipt.read_text())
    meta["reference_sha256"] = "different"
    receipt.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="identity mismatch"):
        compare_case(ref, coarse, fine)


@pytest.mark.parametrize(("key", "new"), [("evaluation_dt", .0125), ("normalization_sha256", "other"),
                                           ("protocol_sha256", "other")])
def test_spatial_comparison_requires_matched_model_and_timestep(tmp_path, key, new):
    ref, coarse, fine = _case_directories(tmp_path)
    receipt = fine / "receipt.json"
    meta = json.loads(receipt.read_text())
    meta[key] = new
    receipt.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=key):
        compare_case(ref, coarse, fine)
