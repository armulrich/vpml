"""Compare frozen moment forecasts on two spatial grids against a fine kinetic history."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.signal import resample

from vpml.diagnostics.benchmark_energy_plot import ENERGY_LABEL
from vpml.diagnostics.gaussian_rollout import electric_energy
from vpml.io.serialization import file_digest, read_json


def _primitive_perturbations(centered):
    """Recover n-1, u and p-1 from M0-1, M1 and M2-1 without clipping."""
    density_perturbation, momentum, second_perturbation = np.moveaxis(centered, 1, 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        velocity = momentum / (1.0 + density_perturbation)
        pressure_perturbation = second_perturbation - momentum * velocity
    return np.stack((density_perturbation, velocity, pressure_perturbation), axis=1)


def field_errors(reference, prediction):
    """Relative space-time L2 errors per primitive field on matching sample times.

    Fourier-interpolate each predicted primitive field from its native grid.
    A zero reference norm or undefined primitive yields no score for that field.
    """
    target = _primitive_perturbations(reference)
    fields = _primitive_perturbations(prediction)
    if fields.shape[:2] != target.shape[:2] or fields.shape[2] > target.shape[2]:
        raise ValueError("Field errors require matching times and a finer or equal reference grid")
    if fields.shape[-1] < target.shape[-1]:
        fields = resample(fields, target.shape[-1], axis=-1)
    error = {}
    for i, name in enumerate(("density", "velocity", "pressure")):
        denominator = np.hypot.reduce(target[:, i, :].ravel())
        numerator = np.hypot.reduce((fields[:, i, :] - target[:, i, :]).ravel())
        error[f"{name}_relative_l2"] = (float(numerator / denominator)
                                        if 0 < denominator < np.inf and np.isfinite(numerator) else None)
    return error


def _load_prediction(directory, reference, reference_hash, times):
    receipt = read_json(directory / "receipt.json")
    path = directory / "moments.npz"
    if (receipt["case_id"] != reference["case_id"] or receipt["k0"] != reference["k0"]
            or receipt["reference_sha256"] != reference_hash or file_digest(path) != receipt["moments_sha256"]):
        raise ValueError(f"Prediction or reference identity mismatch in {directory}")
    with np.load(path, allow_pickle=False) as archive:
        observed, moments = archive["times"], archive["centered_moments"]
    count = len(observed)
    if (observed.shape != (count,) or not 0 < count <= len(times)
            or not np.allclose(observed, times[:count], atol=1e-10, rtol=0)
            or moments.shape != (count, 3, receipt["nx"]) or not np.isfinite(moments).all()
            or receipt["status"] != ("complete" if count == len(times) else "nonfinite")):
        raise ValueError(f"Invalid saved trajectory in {directory}")
    return receipt, moments


def compare_case(reference_dir, coarse_dir, fine_dir):
    """Score both forecasts over their shared time interval; plot the full fine prefix."""
    path = reference_dir / "reference.npz"
    with np.load(path, allow_pickle=False) as archive:
        reference = json.loads(str(archive["metadata"]))
        times, moments = archive["times"], archive["moments"]
    nx = reference["output_nx"]
    if (reference["status"] != "complete" or times.ndim != 1 or len(times) < 2
            or times[0] != 0 or not np.isfinite(times).all() or not np.isclose(times[-1], 120)
            or not np.allclose(np.diff(times), reference["save_dt"], rtol=0, atol=1e-10)
            or moments.shape != (len(times), 3, nx) or not np.isfinite(moments).all()):
        raise ValueError(f"Invalid kinetic reference in {reference_dir}")
    digest = file_digest(path)
    coarse = _load_prediction(coarse_dir, reference, digest, times)
    fine = _load_prediction(fine_dir, reference, digest, times)
    if not coarse[0]["nx"] == fine[0]["training_nx"] == coarse[0]["training_nx"] < nx == fine[0]["nx"]:
        raise ValueError("Expected forecasts at training resolution and reference resolution")
    for key in ("checkpoint_sha256", "checkpoint_step", "protocol_sha256", "normalization_sha256",
                "evaluation_dt", "sample_dt", "memory_stride"):
        if coarse[0][key] != fine[0][key]:
            raise ValueError(f"Paired forecast receipts disagree on {key}")
    common = min(len(coarse[1]), len(fine[1]))
    rows = []
    for meta, predicted in (coarse, fine):
        rows.append(dict(case_id=reference["case_id"], family=reference["family"], k0=reference["k0"],
                         checkpoint_step=meta["checkpoint_step"], prediction_nx=meta["nx"], comparison_nx=nx,
                         evaluation_dt=meta["evaluation_dt"], status=meta["status"],
                         last_forecast_time=times[len(predicted) - 1], scored_through=times[common - 1],
                         **field_errors(moments[:common], predicted[:common]),
                         model_device=meta["device"], model_compile_seconds=meta["compile_seconds"],
                         model_rollout_seconds=meta["rollout_seconds"], kinetic_device=reference["device"],
                         kinetic_compile_seconds=reference["compile_seconds"],
                         kinetic_rollout_seconds=reference["rollout_seconds"]))
    kinetic_energy = electric_energy(moments[:, 0], reference["k0"])
    fine_energy = electric_energy(fine[1][:, 0], reference["k0"])
    return rows, (reference, times, kinetic_energy, fine_energy)


def energy_figure(cases):
    fig = Figure(figsize=(4.8*len(cases), 3.4), layout="constrained")
    for ax, (case, times, kinetic, fine) in zip(fig.subplots(1, len(cases), squeeze=False)[0], cases):
        k = rf"$k_0={case['k0']:.2f}$"
        if case["family"] == "landau":
            title = rf"Landau damping, {k}, $\epsilon={case['strength']:g}$"
        else:
            title = rf"Mixture, {k}, $J={case['mode_count']},\ \lambda={case['strength']:g}$"
        ax.set_title(title, fontsize=11)
        ax.plot(times, kinetic, color="#224D71", lw=1.2, label="Kinetic", rasterized=True)
        ax.plot(times[:len(fine)], fine, color="#B95020", lw=.8, alpha=.85, label="Fluid + FNO", rasterized=True)
        ax.set_yscale("log", nonpositive="mask")
        ax.set(xlim=(0, 120), xticks=[0, 40, 80, 120], xlabel=r"$\omega_p t$", ylabel=ENERGY_LABEL)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", which="major", color="#D7DBE0", linewidth=.6)
        ax.set_axisbelow(True)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, handlelength=3.5)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=3, type=Path, action="append", required=True,
                        metavar=("REFERENCE", "COARSE", "FINE"), help="Repeat once per physical initial condition")
    parser.add_argument("--output", required=True, type=Path, help="New comparison directory")
    args = parser.parse_args(argv)
    rows, panels = [], []
    for paths in args.case:
        scores, panel = compare_case(*paths)
        rows.extend(scores)
        panels.append(panel)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "field-errors.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    fig = energy_figure(panels)
    for ext in ("pdf", "png"):
        fig.savefig(args.output / f"grid-transfer-energy.{ext}", dpi=220)


if __name__ == "__main__":
    main()
