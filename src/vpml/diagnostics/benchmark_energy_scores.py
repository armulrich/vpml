"""Electric-energy errors and peak-based mode fits for autonomous forecasts."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def relative_energy_error(times, reference, prediction, start, end):
    """Return a discrete relative L2 error only for a fully observed interval."""
    mask = (times >= start) & (times <= end)
    if not mask.any() or not len(prediction) or times[len(prediction) - 1] < end:
        return None
    target = reference[mask]
    denom = np.linalg.norm(target)
    if denom == 0:
        return None
    return float(np.hypot.reduce(prediction[mask[:len(prediction)]] - target) / denom)


def _peaks(energy):
    # A relative prominence threshold preserves decaying oscillations and
    # suppresses tiny ripples on top of large residual fields.
    peaks, props = find_peaks(energy, prominence=(None, None))
    return peaks[(energy[peaks] > 0) & (props["prominences"] >= .05 * energy[peaks])]


def landau_fit_window(times, reference):
    """Use t=10..70, stopping before kinetic peaks drop 6 decades in energy.

    This is a reproducible amplitude cutoff for fitting, not a measured
    accuracy floor of the kinetic solver. The stored traces remain full length.
    """
    peaks = _peaks(reference)
    low = peaks[(times[peaks] >= 10) & (reference[peaks] < reference[0] * 1e-6)]
    end = min(70., times[low[0]] - .5 * (times[1] - times[0])) if len(low) else 70.
    return 10., float(end)


def landau_fit(times, energy, start, end):
    """Infer amplitude damping and wave frequency from a standing wave's energy.

    Peaks of W_E recur twice per field cycle. Regress their times on peak
    number for the half-period and regress log peak energy on time for 2 gamma.
    """
    peaks = _peaks(energy)
    peaks = peaks[(times[peaks] >= start) & (times[peaks] <= end)]
    fit = dict(gamma=None, omega=None, peak_count=len(peaks))
    if len(peaks) < 4 or len(energy) == 0 or times[len(energy) - 1] < end:
        return fit
    t = times[peaks]
    slope = np.polyfit(t, np.log(energy[peaks]), 1)[0]
    half_period = np.polyfit(np.arange(len(t)), t, 1)[0]
    fit.update(gamma=float(.5 * slope), omega=float(np.pi / half_period))
    return fit
