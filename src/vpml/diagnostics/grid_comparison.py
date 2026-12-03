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


def density_mode_errors(reference, coarse, fine, k0):
    """Time RMS of normalized complex density coefficients and their differences.

    Inputs contain n-1 on a shared time interval. Coefficients use exp(-ikx)
    and 1/N normalization. The coarse even-grid Nyquist cosine splits equally
    between positive and negative frequencies when interpolated. Higher coarse
    coefficients vanish exactly. Errors retain both amplitude and phase.
    """
    ntime, nx = reference.shape
    coarse_nx = coarse.shape[-1]
    if fine.shape != reference.shape or coarse.shape[0] != ntime or not 1 < coarse_nx < nx:
        raise ValueError("Expected paired density histories on coarse and fine spatial grids")
    target = np.fft.rfft(np.asarray(reference, dtype=np.float64), axis=-1, norm="forward")
    predicted = np.fft.rfft(np.asarray(fine, dtype=np.float64), axis=-1, norm="forward")
    interpolated = np.zeros_like(target)
    coarse_hat = np.fft.rfft(np.asarray(coarse, dtype=np.float64), axis=-1, norm="forward")
    if coarse_nx % 2 == 0:
        coarse_hat[:, -1] *= 0.5
    interpolated[:, :coarse_hat.shape[1]] = coarse_hat
    rms = [np.hypot.reduce(np.abs(values), axis=0) / np.sqrt(ntime)
           for values in (target, interpolated - target, predicted - target)]
    modes = []
    for mode, (amplitude, coarse_error, fine_error) in enumerate(zip(*rms)):
        modes.append(dict(mode=mode, k=k0 * mode, reference_rms=amplitude,
                          coarse_error_rms=coarse_error, fine_error_rms=fine_error,
                          coarse_relative_error=coarse_error / amplitude if amplitude > 0 else None,
                          fine_relative_error=fine_error / amplitude if amplitude > 0 else None))
    # Parseval on the fine grid: positive/negative frequency pairs both count.
    weights = np.full(target.shape[-1], np.sqrt(2.))
    if nx % 2 == 0:
        weights[-1] = 1.
    band = slice(coarse_nx // 2 + 1, None)
    high_band = [float(np.hypot.reduce(weights[band] * values[band], initial=0.)) for values in rms]
    return modes, high_band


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


def compare_case(reference_dir, coarse_dir, fine_dir, *, mode_rows=None):
    """Score both forecasts over their shared interval and optionally collect per-mode rows."""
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
    modes, (high_signal, coarse_high_error, fine_high_error) = density_mode_errors(
        moments[:common, 0], coarse[1][:common, 0], fine[1][:common, 0], reference["k0"])
    if mode_rows is not None:
        density = moments[:common, 0]
        storage_scale = (np.finfo(density.dtype).eps * np.hypot.reduce(density.ravel(), dtype=np.float64)
                         / np.sqrt(density.size))
        mode_rows.extend(dict(case_id=reference["case_id"], k0=reference["k0"], coarse_nx=coarse[0]["nx"],
                              fine_nx=nx, checkpoint_step=fine[0]["checkpoint_step"],
                              scored_through=times[common - 1], reference_dtype=str(density.dtype),
                              reference_storage_precision_scale=float(storage_scale), **mode) for mode in modes)
    rows = []
    for (meta, predicted), high_error in zip((coarse, fine), (coarse_high_error, fine_high_error)):
        rows.append(dict(case_id=reference["case_id"], family=reference["family"], k0=reference["k0"],
                         checkpoint_step=meta["checkpoint_step"], prediction_nx=meta["nx"], comparison_nx=nx,
                         evaluation_dt=meta["evaluation_dt"], status=meta["status"],
                         last_forecast_time=times[len(predicted) - 1], scored_through=times[common - 1],
                         **field_errors(moments[:common], predicted[:common]),
                         above_coarse_nyquist_reference_rms=high_signal,
                         above_coarse_nyquist_density_error_rms=high_error,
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


def density_spectrum_figure(cases, modes):
    """Absolute, phase-sensitive errors over the shared interval, including roundoff-scale tails."""
    fig = Figure(figsize=(4.8 * len(cases), 3.6), layout="constrained")
    axes = fig.subplots(1, len(cases), squeeze=False)[0]
    for ax, (case, *_) in zip(axes, cases):
        rows = [row for row in modes if row["case_id"] == case["case_id"] and row["mode"] > 0]
        first = rows[0]
        k = np.array([row["k"] for row in rows])
        ax.set_xscale("log")
        ax.set_yscale("log", nonpositive="mask")
        for field, color, label in (("reference_rms", "#224D71", "Kinetic amplitude"),
                                    ("coarse_error_rms", "#757575", f"{first['coarse_nx']}-point error"),
                                    ("fine_error_rms", "#B95020", f"{first['fine_nx']}-point error")):
            values = np.array([row[field] for row in rows])
            ax.plot(k, np.ma.masked_less_equal(values, 0), color=color, lw=1.0, label=label,
                    ls="--" if field == "coarse_error_rms" else "-")
        nyquist = case["k0"] * first["coarse_nx"] / 2
        ax.axvline(nyquist, color="#888888", lw=.7, ls=":")
        ax.text(nyquist, .96, "Coarse Nyquist ", ha="right", va="top", size=8, transform=ax.get_xaxis_transform())
        if first["reference_storage_precision_scale"] > 0:
            ax.axhline(first["reference_storage_precision_scale"], color="#888888", ls="-.", lw=.85,
                       label="Storage precision guide")
        name = "Landau damping" if case["family"] == "landau" else "Mixture"
        ax.set(title=rf"{name}, $k_0={case['k0']:.2f}$", xlabel=r"Wavenumber $k=j k_0$",
               ylabel=r"Time RMS of density coefficient", xlim=(k[0], k[-1]))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", which="major", color="#D7DBE0", linewidth=.6)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, handlelength=3.5)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=3, type=Path, action="append", required=True,
                        metavar=("REFERENCE", "COARSE", "FINE"), help="Repeat once per physical initial condition")
    parser.add_argument("--output", required=True, type=Path, help="New comparison directory")
    args = parser.parse_args(argv)
    rows, modes, panels = [], [], []
    for paths in args.case:
        scores, panel = compare_case(*paths, mode_rows=modes)
        rows.extend(scores)
        panels.append(panel)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in (("field-errors.csv", rows), ("density-modes.csv", modes)):
        with (args.output / name).open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
    fig = energy_figure(panels)
    spectrum = density_spectrum_figure(panels, modes)
    spectrum_note = ("Time RMS of the unit-normalized complex Fourier coefficient of n-1 and of its "
                     "prediction errors, including phase. All three curves use the same time interval per case. "
                     "The precision guide is the stored reference dtype epsilon times the space-time RMS of n-1. "
                     "It indicates a scale for rounding of stored fields, not a measured kinetic solver noise "
                     "floor. Weak reference harmonics in Landau damping can be dominated by numerical noise. "
                     "The zero mode and exact zeros are included in density-modes.csv.")
    for ext in ("pdf", "png"):
        fig.savefig(args.output / f"grid-transfer-energy.{ext}", dpi=220)
        spectrum.savefig(args.output / f"density-mode-errors.{ext}", dpi=220,
                         metadata={"Subject" if ext == "pdf" else "Description": spectrum_note})


if __name__ == "__main__":
    main()
