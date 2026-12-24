import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader
from scipy import stats as scipy_stats

from bioformulas import StatsReport, stats_summary
from bioformulas.stats import _adjust_pvalues


def _text(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _report(df, tmp_path, name, **kwargs):
    options = {"output": tmp_path / f"{name}.pdf", "plot_types": ()}
    options.update(kwargs)
    return stats_summary(df, **options)


def test_summary_statistics_are_correct_and_input_is_not_modified(tmp_path):
    df = pd.DataFrame(
        {
            "response": [1.0, 2.0, 3.0, np.nan, 5.0, 9.0],
            "mass": [10.0, 20.0, np.nan, 40.0, 50.0, 60.0],
            "label": list("aabbcc"),
            "flag": [True, False, True, False, True, False],
        }
    )
    snapshot = df.copy(deep=True)
    report = _report(
        df, tmp_path, "descriptive", title="Descriptive test", author="Test Author"
    )
    pd.testing.assert_frame_equal(df, snapshot)
    assert isinstance(report, StatsReport)
    assert report.output_path == (tmp_path / "descriptive.pdf").resolve()
    assert report.metadata["outcome_columns"] == ["response", "mass"]
    assert report.metadata["n_rows"] == 6
    assert report.metadata["n_outcomes"] == 2
    assert report.metadata["n_groups"] is None
    assert report.group_summary is None
    assert report.comparisons.empty
    assert report.metadata["comparisons_requested"] == 0
    assert report.metadata["comparisons_completed"] == 0

    clean = np.array([1.0, 2.0, 3.0, 5.0, 9.0])
    row = report.summary.set_index("variable").loc["response"]
    assert row["n_total"] == 6
    assert row["n"] == 5
    assert row["missing"] == 1
    assert row["mean"] == pytest.approx(clean.mean())
    assert row["median"] == pytest.approx(3.0)
    assert row["sd"] == pytest.approx(clean.std(ddof=1))
    assert row["sem"] == pytest.approx(clean.std(ddof=1) / math.sqrt(5))
    assert row["min"] == pytest.approx(1.0)
    assert row["q1"] == pytest.approx(np.percentile(clean, 25))
    assert row["q3"] == pytest.approx(np.percentile(clean, 75))
    assert row["max"] == pytest.approx(9.0)
    assert row["cv_percent"] == pytest.approx(clean.std(ddof=1) / clean.mean() * 100)
    critical = scipy_stats.t.ppf(0.975, df=4)
    assert row["ci_low"] == pytest.approx(clean.mean() - critical * row["sem"])
    assert row["ci_high"] == pytest.approx(clean.mean() + critical * row["sem"])
    mass = report.summary.set_index("variable").loc["mass"]
    assert mass["n"] == 5
    assert mass["missing"] == 1
    assert mass["mean"] == pytest.approx(np.mean([10, 20, 40, 50, 60]))
    assert mass["median"] == pytest.approx(40.0)

    data = report.output_path.read_bytes()
    assert data.startswith(b"%PDF")
    reader = PdfReader(str(report.output_path))
    assert len(reader.pages) == report.metadata["pages"]
    assert report.metadata["pages"] >= 3
    assert reader.metadata.title == "Descriptive test"
    assert reader.metadata.author == "Test Author"
    assert "Descriptive test" in _text(report.output_path)
    assert "No hypothesis tests were requested" in _text(report.output_path)
    assert report.metadata["alpha"] == 0.05


def test_grouped_summary_and_welch_pairwise_comparisons(tmp_path):
    values = {
        "A": [4.9, 5.1, 5.0, 5.3, 5.2, 5.4, 5.1, 5.0],
        "B": [5.8, 6.0, 5.7, 6.1, 6.2, 5.9, 6.0, 5.8],
        "C": [6.5, 6.9, 6.7, 6.4, 7.0, 6.8, 6.6, 6.9],
    }
    df = pd.DataFrame(
        [(group, value) for group, group_values in values.items() for value in group_values],
        columns=["treatment", "response"],
    )
    report = _report(
        df,
        tmp_path,
        "grouped",
        group_column="treatment",
        comparisons="all",
        test="auto",
        correction="holm",
        title="Grouped assay",
    )
    assert report.metadata["groups"] == ["A", "B", "C"]
    assert report.metadata["n_groups"] == 3
    assert len(report.group_summary) == 3
    a_row = report.group_summary.set_index("group").loc["A"]
    assert a_row["n"] == 8
    assert a_row["mean"] == pytest.approx(np.mean(values["A"]))
    assert a_row["sd"] == pytest.approx(np.std(values["A"], ddof=1))
    assert report.summary.iloc[0]["n"] == 24
    assert report.summary.iloc[0]["n_total"] == 24
    comparisons = report.comparisons
    assert len(comparisons) == 3
    assert [tuple(x) for x in comparisons["groups"]] == [("A", "B"), ("A", "C"), ("B", "C")]
    assert set(comparisons["test"]) == {"welch_t"}
    assert set(comparisons["status"]) == {"ok"}
    assert all(comparisons["n_total"] == 16)
    assert all(comparisons["alternative"] == "two-sided")
    expected_p = []
    expected_d = []
    for first, second in [("A", "B"), ("A", "C"), ("B", "C")]:
        x = np.array(values[first])
        y = np.array(values[second])
        expected_p.append(scipy_stats.ttest_ind(x, y, equal_var=False).pvalue)
        pooled = math.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
        expected_d.append((x.mean() - y.mean()) / pooled)
    assert comparisons["p_value"].to_numpy() == pytest.approx(expected_p)
    assert comparisons["effect_size"].to_numpy() == pytest.approx(expected_d)
    assert set(comparisons["effect_size_type"]) == {"cohen_d"}
    assert comparisons["p_adjusted"].to_numpy() == pytest.approx(_adjust_pvalues(np.array(expected_p), "holm"))
    assert comparisons["significant"].tolist() == (comparisons["p_adjusted"] < 0.05).tolist()
    text = _text(report.output_path)
    assert "Welch" in text and "Holm" in text


def test_explicit_student_t_mann_whitney_and_wide_paired_t(tmp_path):
    df = pd.DataFrame(
        {
            "control": [5.1, 5.2, 5.4, 5.0, 5.3, 5.5],
            "treated": [6.1, 6.4, 6.0, 6.8, 6.5, 6.9],
        }
    )
    student = _report(df, tmp_path, "student", comparisons=["control", "treated"], test="student_t")
    row = student.comparisons.iloc[0]
    assert row["test"] == "student_t"
    assert row["p_value"] == pytest.approx(
        scipy_stats.ttest_ind(df["control"], df["treated"], equal_var=True).pvalue
    )
    x, y = df["control"].to_numpy(), df["treated"].to_numpy()
    pooled = math.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    assert row["effect_size"] == pytest.approx((x.mean() - y.mean()) / pooled)
    assert row["outcome"] == "(wide)"
    assert tuple(row["groups"]) == ("control", "treated")

    mann = _report(df, tmp_path, "mann", comparisons=["control", "treated"], test="mann_whitney")
    row = mann.comparisons.iloc[0]
    expected_u = scipy_stats.mannwhitneyu(x, y, alternative="two-sided", method="auto")
    assert row["test"] == "mann_whitney"
    assert row["statistic"] == pytest.approx(expected_u.statistic)
    assert row["p_value"] == pytest.approx(expected_u.pvalue)
    assert row["effect_size"] == pytest.approx(2 * expected_u.statistic / (len(x) * len(y)) - 1)
    assert row["effect_size_type"] == "rank_biserial"

    paired_df = pd.DataFrame(
        {
            "before": [10.0, 12.0, 11.0, 9.0, 10.0, 8.0, 7.0],
            "after": [9.0, 10.0, 11.0, 8.0, 9.0, 7.0, np.nan],
        }
    )
    paired = _report(
        paired_df, tmp_path, "paired", comparisons=["before", "after"], paired=True
    )
    row = paired.comparisons.iloc[0]
    clean = paired_df.dropna()
    diff = clean["before"].to_numpy() - clean["after"].to_numpy()
    assert row["test"] == "paired_t"
    assert row["n_pairs"] == 6
    assert row["n_total"] == 12
    assert row["p_value"] == pytest.approx(
        scipy_stats.ttest_rel(clean["before"], clean["after"]).pvalue
    )
    assert row["effect_size"] == pytest.approx(diff.mean() / diff.std(ddof=1))
    assert row["effect_size_type"] == "cohen_dz"
    assert "excluded" in row["notes"]


def test_wilcoxon_and_alternative_and_effect_direction(tmp_path):
    df = pd.DataFrame(
        {
            "before": [10.0, 12.0, 11.0, 9.0, 10.0, 8.0],
            "after": [9.0, 10.0, 12.0, 8.0, 9.0, 7.0],
            "control": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "treated": [2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
        }
    )
    paired = _report(
        df, tmp_path, "wilcoxon", columns=["before", "after"],
        comparisons=["before", "after"], test="wilcoxon",
    )
    row = paired.comparisons.iloc[0]
    expected = scipy_stats.wilcoxon(
        df["before"], df["after"], alternative="two-sided", zero_method="wilcox", correction=False, method="auto"
    )
    assert row["test"] == "wilcoxon"
    assert row["p_value"] == pytest.approx(expected.pvalue)
    assert row["effect_size_type"] == "matched_rank_biserial"
    assert -1 <= row["effect_size"] <= 1
    diff = (df["before"] - df["after"]).to_numpy()
    ranks = scipy_stats.rankdata(np.abs(diff))
    positive = ranks[diff > 0].sum()
    negative = ranks[diff < 0].sum()
    assert row["effect_size"] == pytest.approx(
        (positive - negative) / (positive + negative)
    )
    # An explicit `alternative` reaches scipy and changes the directional p-value.
    less = _report(
        df, tmp_path, "less", columns=["control", "treated"],
        comparisons=["control", "treated"], test="welch_t", alternative="less",
    )
    assert less.comparisons.iloc[0]["alternative"] == "less"
    assert less.comparisons.iloc[0]["p_value"] == pytest.approx(
        scipy_stats.ttest_ind(df["control"], df["treated"], equal_var=False, alternative="less").pvalue
    )
    assert less.comparisons.iloc[0]["effect_size"] < 0


def test_omnibus_tests_and_wide_all_semantics(tmp_path):
    groups = [
        np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        np.array([2.0, 3.0, 4.0, 5.0, 6.0]),
        np.array([5.0, 6.0, 7.0, 8.0, 9.0]),
    ]
    df = pd.DataFrame({"A": groups[0], "B": groups[1], "C": groups[2]})
    anova = _report(df, tmp_path, "anova", comparisons=["A", "B", "C"], test="anova")
    row = anova.comparisons.iloc[0]
    expected = scipy_stats.f_oneway(*groups)
    all_values = np.concatenate(groups)
    ss_total = np.sum((all_values - all_values.mean()) ** 2)
    ss_between = sum(len(g) * (g.mean() - all_values.mean()) ** 2 for g in groups)
    assert row["test"] == "anova"
    assert row["statistic"] == pytest.approx(expected.statistic)
    assert row["p_value"] == pytest.approx(expected.pvalue)
    assert row["effect_size"] == pytest.approx(ss_between / ss_total)
    assert row["effect_size_type"] == "eta_squared"
    assert row["n_groups"] == 3
    assert row["n_total"] == 15

    welch = _report(df, tmp_path, "welch_anova", comparisons=["A", "B", "C"], test="welch_anova")
    row = welch.comparisons.iloc[0]
    assert row["test"] == "welch_anova"
    if "equal_var" in scipy_stats.f_oneway.__code__.co_varnames:
        expected_welch = scipy_stats.f_oneway(*groups, equal_var=False)
        assert row["statistic"] == pytest.approx(expected_welch.statistic)
        assert row["p_value"] == pytest.approx(expected_welch.pvalue)
    assert 0 <= row["p_value"] <= 1
    assert 0 <= row["effect_size"] <= 1

    kruskal = _report(df, tmp_path, "kruskal", comparisons=["A", "B", "C"], test="kruskal")
    row = kruskal.comparisons.iloc[0]
    expected_k = scipy_stats.kruskal(*groups)
    assert row["test"] == "kruskal"
    assert row["statistic"] == pytest.approx(expected_k.statistic)
    assert row["p_value"] == pytest.approx(expected_k.pvalue)
    assert row["effect_size"] == pytest.approx((expected_k.statistic - 3 + 1) / (15 - 3))
    assert row["effect_size_type"] == "epsilon_squared"

    # comparisons='all' with an explicit omnibus test means one omnibus per outcome.
    all_wide = _report(df, tmp_path, "all_wide", comparisons="all", test="anova")
    assert len(all_wide.comparisons) == 1
    assert tuple(all_wide.comparisons.iloc[0]["groups"]) == ("A", "B", "C")
    # With auto, 'all' means all pairwise Welch tests.
    pairwise = _report(df, tmp_path, "all_pairs", comparisons="all", test="auto")
    assert len(pairwise.comparisons) == 3
    assert set(pairwise.comparisons["test"]) == {"welch_t"}

    long = df.melt(var_name="group", value_name="value")
    all_grouped = _report(
        long, tmp_path, "all_grouped", group_column="group", comparisons="all", test="anova"
    )
    assert len(all_grouped.comparisons) == 1
    assert tuple(all_grouped.comparisons.iloc[0]["groups"]) == ("A", "B", "C")


def test_paired_group_column_uses_pair_column_and_excludes_incomplete_pairs(tmp_path):
    rows = []
    base_control = {1: 10.0, 2: 12.0, 3: 11.0, 4: 9.0, 5: 10.0, 6: 8.0}
    base_treatment = {1: 9.0, 2: 10.0, 3: 12.0, 4: 8.0, 5: 9.0, 6: 7.0}
    for subject in range(1, 7):
        rows.append({"subject": subject, "group": "control", "response": base_control[subject]})
        rows.append(
            {
                "subject": subject,
                "group": "treatment",
                "response": np.nan if subject == 2 else base_treatment[subject],
            }
        )
    df = pd.DataFrame(rows)
    report = _report(
        df, tmp_path, "paired_grouped", group_column="group", pair_column="subject",
        comparisons=["control", "treatment"], paired=True, test="auto",
    )
    row = report.comparisons.iloc[0]
    subjects = [1, 3, 4, 5, 6]
    control = np.array([base_control[s] for s in subjects])
    treatment = np.array([base_treatment[s] for s in subjects])
    assert row["test"] == "paired_t"
    assert row["n_pairs"] == 5
    assert row["n_total"] == 10
    assert row["p_value"] == pytest.approx(scipy_stats.ttest_rel(control, treatment).pvalue)
    assert "incomplete pair" in row["notes"]
    # Group summary counts include the missing observation but summary uses all 12 rows.
    assert report.summary.iloc[0]["n_total"] == 12
    assert report.summary.iloc[0]["n"] == 11
    assert report.group_summary.set_index("group").loc["treatment", "n"] == 5

    with pytest.raises(ValueError, match="pair_column"):
        stats_summary(
            df, output=tmp_path / "missing_pair.pdf", plot_types=(), group_column="group",
            comparisons=["control", "treatment"], paired=True,
        )
    duplicate = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        stats_summary(
            duplicate, output=tmp_path / "duplicate_pair.pdf", plot_types=(),
            group_column="group", pair_column="subject",
            comparisons=["control", "treatment"], paired=True,
        )


def test_multiplicity_adjustments_match_manual_values():
    raw = np.array([0.01, 0.04, 0.03, 0.002])
    assert _adjust_pvalues(raw, "none") == pytest.approx(raw)
    assert _adjust_pvalues(raw, "bonferroni") == pytest.approx([0.04, 0.16, 0.12, 0.008])
    assert _adjust_pvalues(raw, "holm") == pytest.approx([0.03, 0.06, 0.06, 0.008])
    assert _adjust_pvalues(raw, "fdr_bh") == pytest.approx([0.02, 0.04, 0.04, 0.008])
    harmonic = sum(1 / i for i in range(1, 5))
    assert _adjust_pvalues(raw, "fdr_by") == pytest.approx(
        np.array([0.02, 0.04, 0.04, 0.008]) * harmonic
    )
    # All methods stay in [0, 1], preserve input order, and handle ties/stability.
    many = np.array([0.001, 0.02, 0.02, 0.5, 0.9, 1.0])
    for method in ("bonferroni", "holm", "fdr_bh", "fdr_by"):
        adjusted = _adjust_pvalues(many, method)
        assert np.all(adjusted >= many - 1e-15)
        assert np.all(adjusted <= 1)
    correlated = np.array([0.04, 0.01, 0.03])
    for method in ("bonferroni", "holm", "fdr_bh", "fdr_by"):
        adjusted = _adjust_pvalues(correlated, method)
        assert np.all(adjusted >= correlated - 1e-15)
    with pytest.raises(ValueError):
        _adjust_pvalues(raw, "unknown")


def test_validation_errors_do_not_leave_partial_outputs(tmp_path):
    valid = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0]})
    bad_output = tmp_path / "should_not_exist.pdf"
    with pytest.raises(TypeError):
        stats_summary([1, 2, 3], output=bad_output)
    with pytest.raises(ValueError):
        stats_summary(pd.DataFrame(), output=bad_output)
    with pytest.raises(ValueError):
        stats_summary(pd.DataFrame({"text": ["a", "b"]}), output=bad_output)
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, columns="missing")
    with pytest.raises(TypeError):
        stats_summary(pd.DataFrame({"x": [1, 2], "name": ["a", "b"]}), columns=["name"], output=bad_output)
    with pytest.raises(ValueError):
        stats_summary(valid.rename(columns={"y": "x"}), output=bad_output)
    with pytest.raises(TypeError):
        stats_summary(pd.DataFrame({0: [1, 2], 1: [2, 3]}), output=bad_output)
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, columns=["x", "x"])
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, columns=[])
    with pytest.raises(ValueError):
        stats_summary(valid, output=tmp_path / "no_suffix.txt")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, group_column="unknown")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, pair_column="id")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, group_column="x", pair_column="x")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, columns=["x", "y"], test="not_a_test")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, alpha=0)
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, alpha=1)
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, alternative="both")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, correction="magic")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, plot_types=["density"])
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, correlation_method="cosine")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, bins=0)
    with pytest.raises(TypeError):
        stats_summary(valid, output=bad_output, show_kde="yes")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, max_groups_in_plot=0)
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, max_heatmap_variables=1)
    with pytest.raises(TypeError):
        stats_summary(valid, output=bad_output, paired="yes")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, comparisons=["x", "missing"])
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, comparisons=["x"])
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, comparisons=[("x", "x")])
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, columns=["x"], comparisons="all")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, comparisons=[("x", "y")], test="anova", alternative="less")
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, comparisons=[("x", "y")], paired=True, test="paired_t", pair_column="id")
    # The invalid paired wide call above raises because pair_column cannot be used without group_column.
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, comparisons=[("x", "y")], test="anova", paired=True)
    with pytest.raises(ValueError):
        stats_summary(valid, output=bad_output, units={"missing": "mV"})
    with pytest.raises(TypeError):
        stats_summary(valid, output=bad_output, units=["mV"])
    with pytest.raises(TypeError):
        stats_summary(valid, output=bad_output, units={"x": 5})
    # An infinite value is rejected by default before any PDF is created.
    infinite = pd.DataFrame({"x": [1.0, np.inf, 3.0], "y": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        stats_summary(infinite, output=bad_output)
    assert not bad_output.exists()
    # A requested comparison with unknown group labels is also rejected before writing.
    grouped = pd.DataFrame({"group": ["a", "a", "b", "b"], "x": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError):
        stats_summary(
            grouped, output=bad_output, group_column="group",
            comparisons=["a", "not_a_group"], plot_types=(),
        )
    assert not bad_output.exists()


def test_nonfinite_drop_group_labels_overwrite_and_zero_variance_skip(tmp_path):
    df = pd.DataFrame(
        {
            "group": ["0", "0", "1", "1", None],
            "x": [1.0, 2.0, np.inf, 4.0, 5.0],
            "y": [1.0, 1.0, 2.0, 2.0, 3.0],
        }
    )
    report = _stats_nonfinite_report(df, tmp_path)
    assert report.metadata["dropped_nonfinite"] == 1
    assert report.metadata["rows_with_missing_group"] == 1
    assert report.metadata["groups"] == ["0", "1"]
    assert report.metadata["outcome_columns"] == ["x", "y"]
    x_overall = report.summary.set_index("variable").loc["x"]
    assert x_overall["n_total"] == 5
    assert x_overall["n"] == 4
    assert x_overall["missing"] == 1
    assert len(report.group_summary) == 4
    assert report.group_summary.set_index(["variable", "group"]).loc[("x", "1"), "n"] == 1
    assert report.group_summary.set_index(["variable", "group"]).loc[("x", "0"), "n"] == 2
    final_text = _text(report.output_path)
    assert "Infinite outcome values were converted to missing" in final_text

    # overwrite=False protects an existing file.
    existing = tmp_path / "existing.pdf"
    existing.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        stats_summary(pd.DataFrame({"x": [1.0, 2.0]}), output=existing, plot_types=(), overwrite=False)
    assert existing.read_bytes() == b"original"
    stats_summary(pd.DataFrame({"x": [1.0, 2.0]}), output=existing, plot_types=())
    assert existing.read_bytes().startswith(b"%PDF")

    constant = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 1.0, 1.0]})
    skipped = _report(
        constant, tmp_path, "constant", comparisons=["a", "b"], test="auto"
    )
    row = skipped.comparisons.iloc[0]
    assert row["status"] == "not_estimable"
    assert math.isnan(row["p_value"])
    assert math.isnan(row["p_adjusted"])
    assert not bool(row["significant"])
    assert "zero variance" in row["notes"]
    assert "Not estimable" in " ".join(_text(skipped.output_path).split())


def _stats_nonfinite_report(df, tmp_path):
    return stats_summary(
        df,
        output=tmp_path / "nonfinite.pdf",
        group_column="group",
        comparisons=["0", "1"],
        test="welch_t",
        nonfinite="drop",
        plot_types=(),
    )


def test_pdf_with_grouped_charts_units_correlation_and_special_title(tmp_path):
    rng = np.random.default_rng(1234)
    rows = []
    for subject in range(1, 7):
        for index, group in enumerate(["control", "drug", "vehicle"]):
            rows.append(
                {
                    "subject": subject,
                    "group": group,
                    "response": 5 + index * 0.8 + rng.normal(0, 0.35),
                    "mass_mg": 10 + index * 1.1 + rng.normal(0, 0.55),
                    "alive": 400 + index * 30 + rng.normal(0, 25),
                }
            )
    df = pd.DataFrame(rows)
    report = stats_summary(
        df,
        output=tmp_path / "nested" / "visual.pdf",
        group_column="group",
        pair_column="subject",
        comparisons=[("control", "drug"), ("drug", "vehicle")],
        test="auto",
        correction="holm",
        units={"response": "mV", "mass_mg": "mg", "alive": "CFU/mL"},
        plot_types=("histogram", "boxplot", "correlation"),
        correlation_method="spearman",
        bins=6,
        show_kde=True,
        title="Growth & survival <assay>",
        author="Lab Team",
        max_groups_in_plot=2,
    )
    assert report.output_path.exists()
    reader = PdfReader(str(report.output_path))
    assert len(reader.pages) == report.metadata["pages"] >= 5
    assert reader.metadata.title == "Growth & survival <assay>"
    assert reader.metadata.author == "Lab Team"
    text = _text(report.output_path)
    normalized = " ".join(text.split())
    for expected in (
        "Growth & survival <assay>",
        "Descriptive statistics by group",
        "response (mV)",
        "alive (CFU/mL)",
        "Group comparisons",
        "Welch t",
        "Holm",
        "Visual profile",
        "Histograms",
        "Box plots",
        "Correlation heatmap",
        "Spearman correlation",
        "Methods and interpretation",
        "Units are presentation labels only",
    ):
        assert expected in normalized, expected
    # At least the histogram, box-plot, and heatmap figures must be embedded.
    image_counts = [len(page.images) for page in reader.pages]
    assert sum(image_counts) >= 3
    assert report.metadata["comparisons_completed"] == 6
    assert report.metadata["comparisons_requested"] == 6
    assert report.metadata["plot_types"] == ["histogram", "boxplot", "correlation"]
    assert report.metadata["correlation_method"] == "spearman"
    assert report.metadata["units"] == {"response": "mV", "mass_mg": "mg", "alive": "CFU/mL"}
    assert len(report.comparisons) == 6


def test_correlation_skipped_with_one_outcome_and_text_only_plots(tmp_path):
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    report = stats_summary(
        df, output=tmp_path / "single.pdf", plot_types=("correlation",), title="One variable"
    )
    assert report.output_path.exists()
    text = _text(report.output_path)
    assert "requires at least two numeric outcomes" in text
    reader = PdfReader(str(report.output_path))
    assert sum(len(page.images) for page in reader.pages) == 0
    text_only = stats_summary(
        pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 3.0, 2.0]}),
        output=tmp_path / "text_only.pdf",
        plot_types=(),
    )
    assert "No chart types were selected" in _text(text_only.output_path)
    assert sum(len(page.images) for page in PdfReader(str(text_only.output_path)).pages) == 0


def test_ungrouped_histograms_boxplots_and_correlation_render(tmp_path):
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [2.0, 4.0, 3.0, 6.0, 5.0, 9.0],
        }
    )
    report = stats_summary(
        df,
        output=tmp_path / "ungrouped_charts.pdf",
        plot_types=("histogram", "boxplot", "correlation"),
        title="Ungrouped charts",
    )
    reader = PdfReader(str(report.output_path))
    assert report.output_path.exists()
    assert sum(len(page.images) for page in reader.pages) >= 3
    text = " ".join(_text(report.output_path).split())
    assert "Histograms" in text
    assert "Box plots" in text
    assert "Correlation heatmap" in text
