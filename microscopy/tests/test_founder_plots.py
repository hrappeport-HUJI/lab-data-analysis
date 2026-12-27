import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from microscopy import founder_plots as fp


@pytest.fixture
def result(tmp_path):
    rng = np.random.default_rng(0)
    founders, rows = [], []
    for c in ["A", "B", "NOYFP"]:
        for i in range(12):
            fid = f"{c}-{i}"
            divides = i < 9
            lower = 5 + i % 4
            founders.append({"id": fid, "field": 0, "condition": c, "decision": "division" if divides else "no_division",
                             "lower_frame": lower if divides else np.nan,
                             "division_midpoint_s": (lower + .5) * 420 if divides else np.nan,
                             "excluded_reason": "", "flags": "[]"})
            pi0 = 50 + 10 * i
            rows.append({"founder_id": fid, "condition": c, "measurement": "baseline_PI", "frame": 0, "time_s": 0,
                         "status": "ok", "value": pi0})
            rows.append({"founder_id": fid, "condition": c, "measurement": "baseline_YFP", "frame": 0, "time_s": 0,
                         "status": "ok", "value": 0.3 if c == "NOYFP" else 30 + i})
            for frame in range(12):
                # PI falls by 1 ADU/min for the first frames; daughters (after lower_frame) are much brighter
                value = pi0 - 7 * frame + (500 if divides and frame > lower else 0) + rng.normal(0, .01)
                rows.append({"founder_id": fid, "condition": c, "measurement": "PI_series", "frame": frame,
                             "time_s": 420 * frame, "status": "ok", "value": value})
                if frame % 4 == 0:
                    rows.append({"founder_id": fid, "condition": c, "measurement": "YFP_series", "frame": frame,
                                 "time_s": 420 * frame + 2, "status": "ok", "value": 30 + i + frame})
    pd.DataFrame(founders).to_csv(tmp_path / "founders.csv", index=False)
    pd.DataFrame(rows).to_csv(tmp_path / "measurements.csv", index=False)
    return tmp_path


def test_metrics_follow_definitions(result):
    d = fp.load(result, rate_window_min=30, relative_rate_min_PI=60)
    f = d.founders.set_index("id")
    # 7 ADU per 7-min frame = 1 ADU/min falling, and daughters never enter the window
    assert np.allclose(f.PI_rate.dropna(), -1, atol=1e-3)
    assert np.isnan(f.loc["A-0", "relative_rate"])  # initial PI 50 is below the 60 floor
    assert f.loc["A-2", "relative_rate"] == pytest.approx(-1 / 70 * 100, rel=1e-3)
    assert np.isnan(f.loc["A-10", "lag_h"]) and f.loc["A-1", "lag_h"] == pytest.approx(6.5 * 420 / 3600)


def test_every_figure_draws_and_settings_override(result, tmp_path):
    d = fp.load(result)
    common = dict(show=False, no_yfp=["NOYFP"], exclude_outliers=True, comparisons=[("A", "B"), ("A", "NOYFP")])
    for figure in fp.FIGURES:
        stats = fp.plot(d, figure, common, dict(x_scale="log"), save_to=tmp_path / figure)
        assert (tmp_path / f"{figure}.png").exists()
        if "initial_YFP" in fp.FIGURES[figure]:
            assert "NOYFP" not in set(stats.condition)
    with_non = fp.plot(d, "initial_PI_vs_lag", common, dict(include_non_dividers=True))
    assert (with_non.n_not_shown_in_stats > 0).all()
    assert fp.yfp_histograms(d, common, times_h=[0, 1.5, 40]) [-1] is None
    tables = [fp.plot(d, f, common) for f in ("initial_PI_vs_lag", "PI_rate_vs_lag")]
    pd.concat(tables)  # combining tables must work
    assert set(fp.removed_outliers(d, tables).columns) >= {"id", "figure"}
    with pytest.raises(ValueError, match="Unknown setting"):
        fp.plot(d, "initial_PI_vs_lag", common, dict(typo=1))


def test_strain_differences_and_lane_marginals(result, tmp_path):
    d = fp.load(result)
    s = dict(show=False, panels=[["A", "B", "NOYFP"]])
    t = fp.strain_differences(d, "initial_PI_vs_lag", s)
    summary = t[(t.kind == "summary") & (t.variable == "initial_PI")].set_index("condition")
    assert summary.loc["A", "n"] == 9 and summary.loc["A", "median"] == pytest.approx(90)
    assert set(t.kind) == {"summary"}  # no test unless one is requested
    for style in ["lanes", "overlay"]:
        fp.plot(d, "initial_PI_vs_lag", s, marginal_style=style, save_to=tmp_path / style)
        assert (tmp_path / f"{style}.png").exists()
    fp.plot(d, "initial_PI_vs_lag", s, strain_summary=False)

def test_common_endpoint_uses_founder_followup(result, monkeypatch):
    path = result / "founders.csv"
    founders = pd.read_csv(path)
    founders["upper_s"] = 21600
    founders.to_csv(path, index=False)
    assert fp.load(result).recording_end_h == 6
    founders.loc[founders.decision == "no_division", "upper_s"] = np.arange(9)
    founders.to_csv(path, index=False)
    data = fp.load(result)
    assert np.isnan(data.recording_end_h)

    labels = []
    def collect_labels(fig, settings):
        labels.extend(text.get_text() for ax in fig.axes for text in ax.texts)
        fp.plt.close(fig)

    monkeypatch.setattr(fp, "_finish", collect_labels)
    fp.plot(data, "initial_PI_vs_lag", include_non_dividers=True)
    assert "no division by end of follow-up" in labels
    assert all("nan h" not in label for label in labels)


@pytest.mark.parametrize("name", ["None", "NA", "null", "nan", "N/A"])
def test_condition_names_that_look_missing_are_kept(result, tmp_path, name):
    for file in ["founders.csv", "measurements.csv"]:
        table = pd.read_csv(result / file)
        table["condition"] = table.condition.replace({"A": name})
        table.to_csv(result / file, index=False)
    d = fp.load(result)
    assert set(d.founders.condition) == set(d.measurements.condition) == {name, "B", "NOYFP"}
    assert np.isnan(d.founders.set_index("id").loc["B-10", "lag_h"])  # empty numeric cells stay missing
    stats = fp.plot(d, "initial_PI_vs_lag", show=False, save_to=tmp_path / "figure")
    assert stats.set_index("condition").n[name] == 9


@pytest.mark.parametrize("file", ["founders.csv", "measurements.csv"])
@pytest.mark.parametrize("empty", ["", "  "])
def test_empty_condition_is_an_error(result, file, empty):
    table = pd.read_csv(result / file)
    n = int((table.condition == "A").sum())
    table["condition"] = table.condition.replace({"A": empty})
    table.to_csv(result / file, index=False)
    with pytest.raises(ValueError, match=f"{file}: {n} of {len(table)} rows have an empty condition"):
        fp.load(result)


def _figure_texts(monkeypatch, data, *settings, figure="initial_PI_vs_lag", **overrides):
    texts = []

    def collect(fig, _settings):
        for ax in fig.axes:
            texts.extend(text.get_text() for text in ax.texts)
            legend = ax.get_legend()
            texts.extend(text.get_text() for text in legend.get_texts()) if legend else None
        fp.plt.close(fig)

    monkeypatch.setattr(fp, "_finish", collect)
    table = fp.plot(data, figure, *settings, **overrides)
    return table, "\n".join(texts)


def _with_replicates(result, per_condition, column="biological_replicate", shift=0):
    """Give each condition its own replicate IDs; ``shift`` separates condition B from the others."""
    founders = pd.read_csv(result / "founders.csv")
    number = founders.groupby("condition").cumcount() % per_condition
    founders[column] = founders.condition + "-" + number.astype(str)
    founders["division_midpoint_s"] += shift * (founders.condition == "B")
    founders.to_csv(result / "founders.csv", index=False)
    return fp.load(result)


def test_figures_are_descriptive_by_default(result, monkeypatch):
    assert fp.DEFAULTS["comparisons"] == () and fp.DEFAULTS["test_unit"] == "biological_replicate"
    assert fp.DEFAULTS["allow_field_inference"] is False and fp.DEFAULTS["min_units"] == 3
    assert fp.DEFAULTS["exclude_outliers"] is False
    table, text = _figure_texts(monkeypatch, _with_replicates(result, 4), panels=[["A", "B", "NOYFP"]])
    assert not {"p", "p_holm"} & set(table.columns)
    assert "Descriptive only: no comparison requested for this panel" in text
    assert "ρ" in text and "p =" not in text and "*" not in text and "Mann" not in text and "Kruskal" not in text


def test_outliers_are_kept_unless_exclusion_is_requested(result):
    measurements = pd.read_csv(result / "measurements.csv")
    measurements.loc[(measurements.founder_id == "A-3") & (measurements.measurement == "baseline_PI"), "value"] = 1e6
    measurements.to_csv(result / "measurements.csv", index=False)
    data = fp.load(result)
    n = [fp.plot(data, "initial_PI_vs_lag", show=False, **s).set_index("condition").n["A"]
         for s in ({}, {"exclude_outliers": True})]
    assert n == [9, 8]


def test_requested_comparison_uses_replicate_medians(result, monkeypatch):
    data = _with_replicates(result, 4, shift=20000)
    pair = dict(comparisons=[("A", "B")])
    table = fp.strain_differences(data, "initial_PI_vs_lag", pair, panels=[["A", "B"]])
    tests = table[table.kind == "unit-level test"].set_index("variable")
    assert (tests.status == "ok").all() and (tests[["n_units_1", "n_units_2"]] == 4).all().all()
    assert tests.p["lag_h"] == pytest.approx(2 / 70)  # 4 vs 4 fully separated units, not 9 vs 9 founders
    assert tests.p_holm["lag_h"] == pytest.approx(4 / 70)  # two variables tested
    # More founders in the same replicates change nothing.
    copies = [data.founders.assign(id=data.founders.id + f"-{i}") for i in range(20)]
    more = fp.Data(pd.concat(copies, ignore_index=True), data.measurements, data.recording_end_h, data.result)
    again = fp.strain_differences(more, "initial_PI_vs_lag", pair, panels=[["A", "B"]])
    assert np.allclose(again[again.kind == "unit-level test"].p, tests.p)
    _, text = _figure_texts(monkeypatch, data, pair)
    assert "First division, A vs B: p = 0.0286, Holm p = 0.0571, n = 4 vs 4" in text


@pytest.mark.parametrize(("replicates", "settings", "reason"), [
    (2, {}, "2 vs 2 units, fewer than min_units=3"),
    (3, {"min_units": 4}, "3 vs 3 units, fewer than min_units=4"),
    (None, {}, "some founders have no biological replicate ID"),
    ("shared", {}, "the same biological replicate is in both conditions"),
    (3, {"test_unit": "field"}, "fields are not confirmed as independent units"),
    (3, {"comparisons": [("A", "B")], "no_yfp": ["B"], "figure": "initial_YFP_vs_lag"}, "no founders in this figure"),
])
def test_untested_comparison_says_why(result, monkeypatch, replicates, settings, reason):
    data = _with_replicates(result, replicates if isinstance(replicates, int) else 3)
    if replicates is None:
        data.founders = data.founders.drop(columns="biological_replicate")
    if replicates == "shared":
        data.founders["biological_replicate"] = data.founders.biological_replicate.str[-1]
    _, text = _figure_texts(monkeypatch, data, {"comparisons": [("A", "B")]}, settings.copy() if "figure" not in settings
                            else {k: v for k, v in settings.items() if k != "figure"},
                            figure=settings.get("figure", "initial_PI_vs_lag"))
    text = " ".join(text.split())
    assert "Descriptive only: " in text and reason in text and "Holm p" not in text


def test_field_inference_needs_explicit_permission(result):
    data = _with_replicates(result, 4, column="field")
    settings = dict(comparisons=[("A", "B")], test_unit="field", allow_field_inference=True, panels=[["A", "B"]])
    table = fp.strain_differences(data, "initial_PI_vs_lag", settings)
    assert (table[table.kind == "unit-level test"].status == "ok").all()


@pytest.mark.parametrize("pairs", [[("A", "typo")], [("A", "A")], ("A", "B")])
def test_wrong_comparison_names_are_an_error(result, pairs):
    with pytest.raises(ValueError, match="comparisons needs pairs"):
        fp.plot(fp.load(result), "initial_PI_vs_lag", show=False, comparisons=pairs)


def test_every_founder_outcome_is_counted(result, monkeypatch):
    path = result / "founders.csv"
    founders = pd.read_csv(path)
    decisions = dict(zip(["A-9", "A-10", "A-11", "A-8", "A-7", "A-6"],
                         ["lost", "lost", "no_division", "exclude", "exclude", "pi_positive_death"]))
    founders["decision"] = founders.id.map(decisions).fillna(founders.decision)
    founders.to_csv(path, index=False)
    data = fp.load(result)
    for summary in (True, False):
        table, text = _figure_texts(monkeypatch, data, strain_summary=summary)
        assert "A  6 divided, 1 no division, 2 lost, 2 excluded, 1 other" in text
        assert "B  9 divided, 3 no division, 0 lost, 0 excluded" in text
    row = table.set_index("condition").loc["A"]
    assert (row.n_divided, row.n_no_division, row.n_lost, row.n_excluded, row.n_other) == (6, 1, 2, 2, 1)


def test_importing_figures_or_tests_keeps_the_matplotlib_backend():
    code = ("import sys, matplotlib; matplotlib.use('svg'); import microscopy.founder_plots, microscopy.stats; "
            "assert matplotlib.get_backend() == 'svg'; assert 'microscopy.analysis' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
    code = "import sys, microscopy.stats; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
    from microscopy import analysis, stats
    assert analysis.pairwise is stats.pairwise is fp.pairwise
