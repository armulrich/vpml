import numpy as np
import unittest

from vpml.diagnostics.benchmark_energy_plot import landau_figure, mixture_figure, scores
from vpml.diagnostics.benchmark_energy_scores import landau_fit, landau_fit_window, relative_energy_error


class BenchmarkPlotTests(unittest.TestCase):
    def test_energy_peaks_give_field_damping_and_frequency(self):
        times = np.linspace(0, 120, 4801)
        gamma, omega = -.02, 1.2
        ref = np.exp(2 * gamma * times) * np.cos(omega * times) ** 2
        start, end = landau_fit_window(times, ref)
        assert (start, end) == (10, 70)
        fit = landau_fit(times, ref, start, end)
        np.testing.assert_allclose(fit["gamma"], gamma, atol=1e-5, rtol=0)
        np.testing.assert_allclose(fit["omega"], omega, atol=1e-4, rtol=0)
        assert landau_fit(times, ref[:100], start, end)["gamma"] is None
        assert relative_energy_error(times, ref, ref[:1000], 0, 120) is None
        assert relative_energy_error(times, ref, ref[:1000], 0, 15) == 0


    def test_wavenumber_panels_show_range_and_missing_cases(self):
        t = np.linspace(0, 120, 4801)
        energy = np.exp(-.01 * t) * np.cos(t) ** 2
        suite = {"training_wavenumbers": [.4], "cases": []}
        run = {}
        for k in (.35, .4, .55):
            for family, seed in (("gaussian", 41), ("landau", None)):
                cid = f"{family}-{k}"
                case = dict(case_id=cid, k0=k, strength=.1 if seed else .001,
                            mode_count=3 if seed else 1, seed=seed, family=family)
                suite["cases"].append(case)
                if k != .55:
                    run[cid] = (t, energy, energy)
        rows = list(scores(suite, {2342: run}))
        assert sum(r["status"] == "unavailable" for r in rows) == 2
        assert next(r for r in rows if r["case_id"] == "landau-0.35")["full_energy_relative_l2"] == 0.
        for fig in (mixture_figure(suite, run, 2342), landau_figure(suite, run, 2342, .35)):
            assert len(fig.axes) == 3
            assert all(ax.get_xlim() == (0, 120) and ax.get_xlabel() for ax in fig.axes)
            assert any("Awaiting curves" in t.get_text() for ax in fig.axes for t in ax.texts)

    def test_featured_landau_panel_keeps_its_own_energy_scale(self):
        t = np.linspace(0, 120, 4801)
        canonical = np.exp(-.03 * t) * np.cos(t) ** 2
        suite = {"training_wavenumbers": [.4], "cases": []}
        results = {}
        for k, scale in ((.25, 1e8), (.35, 1.), (.55, 1e-3)):
            case_id = f"landau-{k}"
            suite["cases"].append(dict(case_id=case_id, family="landau", k0=k))
            results[case_id] = t, canonical, canonical * scale
        featured, low, high = landau_figure(suite, results, 2342, .35).axes
        self.assertEqual(low.get_ylim(), high.get_ylim())
        self.assertGreaterEqual(low.get_ylim()[1], 1e8)
        self.assertLess(featured.get_ylim()[1], 1e4)
