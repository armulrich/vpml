"""Compare saved frozen-checkpoint energy forecasts across a wavenumber suite."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator

from vpml.diagnostics.benchmark_energy_scores import landau_fit, landau_fit_window, relative_energy_error
from vpml.io.serialization import file_digest, json_digest, read_json


PALETTE = ("#176F77", "#A9402E", "#5D51A2", "#926A18")
MODEL_COLOR = "#9D402C"
KINETIC_COLOR = "#224D71"
ENERGY_LABEL = r"$W_E(t)=\frac{1}{2}\int_0^L E(x,t)^2\,\mathrm{d}x$"


def read_runs(suite, paths, allow_partial):
    """Load per-case sidecars and their verified curves, retaining missing cells."""
    runs = {}
    suite_sha = json_digest(suite)
    for path in paths:
        curves = {}
        checkpoint = None
        for case in suite["cases"]:
            cid = case["case_id"]
            meta_path = path / f"{cid}.json"
            if allow_partial and not meta_path.exists():
                continue
            meta = read_json(meta_path)
            if meta["suite_sha256"] != suite_sha or any(meta[key] != value for key, value in case.items()):
                raise ValueError(f"Case metadata differs from suite for {cid}")
            identity = (meta["checkpoint_step"], meta["checkpoint_sha256"])
            if checkpoint and checkpoint != identity:
                raise ValueError(f"Mixed checkpoints in {path}")
            checkpoint = identity
            npz = path / f"{cid}.npz"
            if file_digest(npz) != meta["curves_sha256"]:
                raise ValueError(f"Curve digest mismatch for {cid}")
            with np.load(npz, allow_pickle=False) as arrays:
                t, ref, pred = (arrays[key] for key in ("times", "reference_energy", "trained_energy"))
            if (t.ndim != 1 or len(t) < 2 or t[0] != 0 or not np.isclose(t[-1], 120)
                    or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0) or ref.shape != t.shape
                    or pred.ndim != 1 or len(pred) > len(t) or not np.isfinite(ref).all()
                    or not np.isfinite(pred).all() or min(ref) < 0 or np.any(pred < 0)
                    or meta["status"] not in {"complete", "nonfinite"}
                    or (meta["status"] == "complete") != (len(pred) == len(t))
                    or meta["first_nonfinite_step"] != (None if len(t) == len(pred) else len(pred))):
                raise ValueError(f"Invalid or inconsistent full-horizon curves for {cid}")
            curves[cid] = t, ref, pred
        if checkpoint is None or checkpoint[0] in runs:
            raise ValueError(f"Empty or duplicate checkpoint directory: {path}")
        runs[checkpoint[0]] = curves
    return runs


def scores(suite, runs):
    for step, results in sorted(runs.items()):
        for case in suite["cases"]:
            row = {key: case[key] for key in ("case_id", "family", "k0", "strength", "mode_count", "seed")}
            row.update(checkpoint_step=step, status="unavailable")
            data = results.get(case["case_id"])
            if data is None:
                yield row
                continue
            t, ref, pred = data
            row.update(status="complete" if len(pred) == len(t) else "nonfinite",
                       last_forecast_time=float(t[len(pred) - 1]) if len(pred) else None)
            for name, start, end in (("early", 0, 15), ("late", 60, 120), ("full", 0, 120)):
                row[f"{name}_energy_relative_l2"] = relative_energy_error(t, ref, pred, start, end)
            if case["family"] == "landau":
                start, end = landau_fit_window(t, ref)
                row.update(fit_start=start, fit_end=end)
                for name, curve in (("kinetic", ref), ("model", pred)):
                    fit = landau_fit(t, curve, start, end)
                    row.update({f"{name}_{key}": value for key, value in fit.items()})
            yield row


def _axes_style(ax, k, training, *, label=True):
    if any(np.isclose(k, known) for known in training):
        regime = "Training scale"
    elif k < min(training):
        regime = "Below range"
    elif k > max(training):
        regime = "Above range"
    else:
        regime = "Between scales"
    if label:
        ax.set_title(rf"$k_0={k:.2f}$" + f"\n{regime}", fontsize=10, pad=6)
    ax.set_yscale("log", nonpositive="mask")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0, 120)
    ax.set_xticks([0, 40, 80, 120])
    ax.set_xlabel(r"$\omega_p t$", fontsize=11)
    ax.tick_params(labelsize=8, length=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", which="major", color="#D7DBE0", linewidth=.6)
    ax.set_axisbelow(True)


def _common_scale(axes):
    """Use every finite positive sample on the same log range for comparisons."""
    bounds = []
    for ax in axes:
        for line in ax.lines:
            positive = np.ma.masked_less_equal(line.get_ydata(), 0).compressed()
            if positive.size:
                bounds.extend((positive.min(), positive.max()))
    if not bounds:
        # State an explicit log interval so an all-missing row can be rendered.
        for ax in axes:
            ax.set_ylim(1e-3, 1.)
        return
    lo, hi = np.log10([min(bounds), max(bounds)])
    pad = max(.12, .04 * (hi - lo))
    lower = 10 ** max(-323., lo - pad)
    upper = 10 ** min(308., hi + pad)
    lower, upper = min(lower, min(bounds)), max(upper, max(bounds))
    exponents = MaxNLocator(nbins=6, steps=[1, 2, 4, 5, 10], integer=True).tick_values(lo - pad, hi + pad)
    ticks = 10. ** exponents[(exponents >= np.log10(lower)) & (exponents <= np.log10(upper))]
    for ax in axes:
        ax.set_ylim(lower, upper)
        ax.set_yticks(ticks)


def _line(ax, t, energy, color, *, model):
    ax.plot(t[:len(energy)], np.ma.masked_less_equal(energy, 0), color=color,
            ls=(0, (3.8, 2.2)) if model else "-", lw=1.03 if model else .93,
            rasterized=True, zorder=3 if model else 2)
    if not len(energy):
        _empty(ax, "No finite forecast")
    if len(energy) and len(energy) < len(t):
        ax.annotate(rf"$t={t[len(energy) - 1]:g}$", (t[len(energy) - 1], energy[-1]),
                    xytext=(2, 4), textcoords="offset points", color=color, fontsize=7)
        ax.plot(t[len(energy) - 1], energy[-1], marker="x", color=color, ms=5)


def _empty(ax, text):
    ax.text(.5, .48, text, transform=ax.transAxes, ha="center", va="center",
            fontsize=8, color="#656B72", bbox=dict(facecolor="white", edgecolor="none", pad=2))


def _legend(fig, handles):
    if any(line.get_marker() == "x" for ax in fig.axes for line in ax.lines):
        handles.append(Line2D([], [], color="#333B42", marker="x", linestyle="", label="Last finite step"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles),
               frameon=False, fontsize=10, handlelength=3.5)


def mixture_figure(suite, results, step):
    cases = [case for case in suite["cases"] if case["family"] == "gaussian"]
    strengths = sorted({c["strength"] for c in cases})
    ks = sorted({c["k0"] for c in cases})
    shapes = sorted({(c["mode_count"], c["seed"]) for c in cases})
    colors = dict(zip(shapes, PALETTE))
    if len(shapes) > len(colors):
        raise ValueError("More independent mixtures than plotting colors")
    fig = Figure(figsize=(2.50 * len(ks) + .5, 2.50 * len(strengths) + .47), layout="constrained")
    axes = fig.subplots(len(strengths), len(ks), sharey="row", squeeze=False)
    for i, strength in enumerate(strengths):
        for j, k in enumerate(ks):
            ax = axes[i, j]
            _axes_style(ax, k, suite["training_wavenumbers"], label=i == 0)
            if j == 0:
                ax.set_ylabel(rf"$\lambda={strength:g}$" + "\n" + ENERGY_LABEL, fontsize=11)
            missing = []
            for modes, seed in shapes:
                selected = [c for c in cases if (c["strength"], c["k0"], c["mode_count"], c["seed"])
                            == (strength, k, modes, seed)]
                if len(selected) != 1:
                    raise ValueError("Expected one case at each strength, wavenumber, and mixture")
                data = results.get(selected[0]["case_id"])
                if data is None:
                    missing.append(modes)
                    continue
                t, ref, pred = data
                _line(ax, t, ref, colors[modes, seed], model=False)
                _line(ax, t, pred, colors[modes, seed], model=True)
            if missing:
                _empty(ax, "Awaiting curves" if len(missing) == len(shapes)
                       else f"Awaiting {', '.join(map(str, missing))}-mode curves")
    for row in axes:
        _common_scale(list(row))
    handles = [Line2D([], [], color=color, lw=2, label=f"{modes}-mode mixture")
               for (modes, _), color in colors.items()]
    handles.extend([Line2D([], [], color="#333B42", label="Kinetic reference"),
                    Line2D([], [], color="#333B42", ls="--", label=f"Closure · update {step}")])
    _legend(fig, handles)
    return fig


def landau_figure(suite, results, step, featured_k):
    cases = sorted((c for c in suite["cases"] if c["family"] == "landau"), key=lambda c: c["k0"])
    featured = [c for c in cases if np.isclose(c["k0"], featured_k)]
    if len(featured) != 1:
        raise ValueError("Expected one Landau case for the featured wavenumber")
    small = [c for c in cases if c is not featured[0]]
    columns = (len(small) + 1) // 2
    fig = Figure(figsize=(6.4 + 2.75 * columns, 5.3), layout="constrained")
    grid = fig.add_gridspec(2, columns + 1, width_ratios=[2.15] + [1] * columns)
    for idx, case in enumerate(featured + small):
        slot = grid[:, 0] if idx == 0 else grid[(idx - 1) // columns, 1 + (idx - 1) % columns]
        ax = fig.add_subplot(slot)
        _axes_style(ax, case["k0"], suite["training_wavenumbers"])
        if idx == 0:
            ax.set_title(rf"$k_0={featured_k:.2f}$", fontsize=15)
            ax.set_ylabel(ENERGY_LABEL, fontsize=13)
        data = results.get(case["case_id"])
        if data is None:
            _empty(ax, "Awaiting curves")
            continue
        t, ref, pred = data
        _line(ax, t, ref, KINETIC_COLOR, model=False)
        _line(ax, t, pred, MODEL_COLOR, model=True)
        if idx == 0:
            start, end = landau_fit_window(t, ref)
            rates = [landau_fit(t, x, start, end) for x in (ref, pred)]
            if all(x["gamma"] is not None for x in rates):
                label = (rf"Fit over ${start:g} \leq \omega_p t \leq {end:g}$" + "\n"
                         + "\n".join(rf"{name}   $\gamma/\omega_p={x['gamma']:.4f}$,  "
                                     rf"$\omega/\omega_p={x['omega']:.3f}$"
                                     for name, x in zip(("Kinetic", "Closure"), rates)))
                ax.text(.025, .035, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=9,
                        bbox=dict(facecolor="white", alpha=.9, edgecolor="none", pad=3))
    _common_scale(fig.axes[:1])
    _common_scale(fig.axes[1:])
    _legend(fig, [Line2D([], [], color=KINETIC_COLOR, label="Kinetic reference"),
                  Line2D([], [], color=MODEL_COLOR, ls="--", label=f"Closure · update {step}")])
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append", required=True, help="Repeat per checkpoint")
    parser.add_argument("--show-step", type=int, required=True)
    parser.add_argument("--featured-k", type=float, default=.35)
    parser.add_argument("--training-k", nargs="+", type=float, metavar="K",
                        help="Actual training fundamentals for the displayed checkpoint, overriding suite defaults")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true", help="Label unavailable cases in figures and scores")
    args = parser.parse_args(argv)
    suite = read_json(args.suite)
    runs = read_runs(suite, args.run, args.allow_partial)
    if args.training_k:
        if not all(np.isfinite(k) and k > 0 for k in args.training_k):
            parser.error("--training-k values must be finite and positive")
        suite = dict(suite, training_wavenumbers=sorted(set(args.training_k)))
    selected = runs[args.show_step]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = list(scores(suite, runs))
    with (args.output / "checkpoint-scores.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    for name, fig in (("mixture-energy", mixture_figure(suite, selected, args.show_step)),
                      ("landau-energy", landau_figure(suite, selected, args.show_step, args.featured_k))):
        for extension in ("pdf", "png"):
            fig.savefig(args.output / f"{name}.{extension}", dpi=220)


if __name__ == "__main__":
    main()
